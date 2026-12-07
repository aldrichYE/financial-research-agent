#!/usr/bin/env python3
"""Measure one local financial RAG worker with real imported indexes and offline providers."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
from hashlib import sha256
import importlib.metadata
import ipaddress
import json
import os
from pathlib import Path
import platform
import re
import resource
import runpy
import socket
import sqlite3
import subprocess
import sys
from threading import Event, Lock, RLock, local
from time import perf_counter, process_time, sleep
from types import SimpleNamespace
from uuid import uuid4

ROOT = Path(os.environ.get("FINANCIAL_RAG_CAPACITY_CODE_ROOT") or Path(__file__).resolve().parents[2]).resolve()
sys.path.insert(0, str(ROOT / "src"))

FACT = "比亚迪2024年合并营业收入是多少？"
COMPARE = "比亚迪和长安汽车2024年合并营业收入各是多少？"
SESSION_FIRST = "上汽集团2024年合并营业收入是多少？"
FOLLOWUP = "那2023年呢？"
OUTSIDE = "比亚迪2026年一季度营业收入是多少？"
STAGES = ("prepare", "retrieval", "answer")
CAPACITY_ROUTE = "/v1/ops/_capacity_instrumentation"
TERMINAL_JOB = {"published", "prepared", "failed", "noop_duplicate"}
ISSUERS = ("比亚迪", "长安汽车", "上海汽车集团")
CONCURRENCIES = (1, 4, 8, 16)
WRITER_REPORTS = "writer-reports"


def allow_only_loopback(events):
    """Apply before loading providers. Include a receipt for denied attempts."""
    name_events = {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo"}
    address_events = {"socket.bind", "socket.connect", "socket.sendto", "socket.sendmsg"}

    def audit(event, args):
        if event not in name_events and event not in address_events:
            return
        address = args[0] if event in name_events else args[1]
        if address is None and event == "socket.sendmsg":  # Connected socket checked at connect time.
            return
        host = address[0] if isinstance(address, tuple) else address
        if host == "localhost":
            return
        try:
            if ipaddress.ip_address(host).is_loopback:
                return
        except (TypeError, ValueError):
            pass
        events.append(event)
        raise RuntimeError("Capacity harness blocked a non-loopback network operation")
    sys.addaudithook(audit)


def peak_rss_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2**20 if sys.platform == "darwin" else 2**10)


def use_offline_ingest_vectors():
    from financial_report_rag.ingestion import hybrid_index
    from financial_report_rag.retrieval.deterministic_vectors import DeterministicVectors

    fill_vectors = hybrid_index._fill_vectors

    def offline_fill(db, jobs, config, report, *, model_factory=None):
        return fill_vectors(db, jobs, config, report,
                            model_factory=lambda cfg: DeterministicVectors(cfg.dimension))

    hybrid_index._fill_vectors = offline_fill


def run_offline_writer(report, launcher_args):
    """Guard the separate interpreter before invoking the production worker."""
    blocked = []
    started = perf_counter()
    allow_only_loopback(blocked)
    try:
        use_offline_ingest_vectors()
        sys.argv = ["financial_report_rag.service.job_worker", *launcher_args]
        runpy.run_module("financial_report_rag.service.job_worker", run_name="__main__", alter_sys=True)
    finally:
        # The supervisor waits for this process before the harness reads the report.
        report.write_text(json.dumps({"pid": os.getpid(), "parent_pid": os.getppid(), "peak_rss_mib": peak_rss_mib(),
                                      "cpu_seconds": process_time(), "elapsed_seconds": perf_counter() - started,
                                      "blocked_network_attempts": len(blocked)}, indent=2) + "\n", encoding="utf-8")


class FixtureAnswer:
    """Quote the actual prompt for each issuer to exercise the normal verifier."""
    config = SimpleNamespace(model="capacity-offline-fixture")

    def generate_response(self, messages, **_):
        prompt = messages[-1]["content"]
        question, _, context = prompt.partition("可用资料：")
        wanted = {name for name in ISSUERS if name in question or (name == "上海汽车集团" and "上汽" in question)}
        candidates = defaultdict(list)
        blocks = re.split(r"(?m)^\[资料(\d+)\] source=[^\n]*\n", context)
        for ref, body in zip(blocks[1::2], blocks[2::2], strict=True):
            for name in wanted:
                if re.search(rf"(?m)^来源公司：[^\n]*{name}", body):
                    lines = [line.strip() for line in body.splitlines()
                             if ("营业收入" in line or "营业总收入" in line) and re.search(r"\d", line)]
                    candidates[name].extend((int(ref), line[:220]) for line in lines)
        points = [{"kind": "source_fact", "point": quote, "refs": [ref], "quotes": [quote]}
                  for name in sorted(candidates) if candidates[name] for ref, quote in candidates[name][:1]]
        absent = sorted(wanted - {name for name in candidates if candidates[name]})
        status = ("partial" if absent else "answered") if points else "insufficient"
        body = {"status": status, "facts": [], "calculations": [], "analysis": points,
                "missing": [f"{name}缺少可摘录的营业收入行" for name in absent]}
        return SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(content=json.dumps(body, ensure_ascii=False)))])


class Metrics:
    def __init__(self, blocked):
        self.blocked = blocked
        self.data = defaultdict(list)
        self.lock = Lock()

    def observe(self, key, seconds):
        with self.lock:
            self.data[key].append(seconds * 1000)

    def wrap(self, fn, name):
        @wraps(fn)
        def measured(*args, **kwargs):
            start = perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                self.observe(name, perf_counter() - start)
        return measured

    def snapshot(self):
        with self.lock:
            return {"pid": os.getpid(), "observations_ms": dict(self.data), "cpu_seconds": process_time(),
                    "peak_rss_mib": peak_rss_mib(),
                    "blocked_network_attempts": len(self.blocked)}


class MeasuredEvidenceLock:
    def __init__(self, metrics):
        self.metrics = metrics
        self.lock = RLock()
        self.thread = local()

    def __enter__(self):
        started = perf_counter()
        self.lock.acquire()
        acquired = perf_counter()
        self.metrics.observe("evidence_lock_wait", acquired - started)
        self.thread.acquired = acquired
        return self

    def __exit__(self, *_):
        held = perf_counter() - self.thread.acquired
        self.lock.release()
        self.metrics.observe("evidence_lock_hold", held)


def serve(launcher_args, writer_reports):
    """Invoke the production launcher with process-local offline providers and counters."""
    blocked = []
    allow_only_loopback(blocked)
    metrics = Metrics(blocked)
    from financial_report_rag.facts import answer_path
    from financial_report_rag.retrieval.bm25_store import BM25Store
    from financial_report_rag.retrieval.deterministic_vectors import DeterministicVectors
    from financial_report_rag.retrieval.routed_retriever import RoutedRetriever
    from financial_report_rag.service import api
    from financial_report_rag.service.job_runner import JobRunner
    from financial_report_rag.service.retriever_pool import RetrieverPool
    from financial_report_rag.retrieval.vector_backends import FaissVectorStore, QdrantVectorStore

    # Keep the v3.1 document workload comparable. Current releases can
    # answer these exact questions with SQL before reaching retrieval.
    answer_path.run_fact_query = lambda *_args, **_options: None

    class BenchRetriever(RoutedRetriever):
        def __init__(self, config):
            stopped_at = perf_counter()
            super().__init__(config)
            self._evidence_query_lock = MeasuredEvidenceLock(metrics)
            metrics.observe("retriever_init", perf_counter() - stopped_at)

        def _load_embedder(self):
            return DeterministicVectors(self._embedding_config().dimension)

    for store in (FaissVectorStore, QdrantVectorStore):
        store.__init__ = metrics.wrap(store.__init__, "vector_open")
        store.search = metrics.wrap(store.search, "vector_search")
    BM25Store.search = metrics.wrap(BM25Store.search, "bm25_search")
    BM25Store._search_channel = metrics.wrap(BM25Store._search_channel, "bm25_search")
    use_offline_ingest_vectors()
    worker_command = getattr(JobRunner, "_subprocess_command", None)
    if worker_command is not None:
        writer_reports.mkdir()

        def guarded_worker_command(runner, job_id):
            command = worker_command(runner, job_id)
            worker_args = command[command.index("financial_report_rag.service.job_worker") + 1:]
            return [command[0], "-B", str(Path(__file__).resolve()), "_write",
                    str(writer_reports / f"{job_id}.json"), *worker_args]

        JobRunner._subprocess_command = guarded_worker_command
    create_app = api.create_app

    def instrumented_app(**kwargs):
        pool = RetrieverPool(factory=BenchRetriever)
        app = create_app(**kwargs, pool=pool, client_factory=FixtureAnswer)

        @app.get(CAPACITY_ROUTE)
        def instrumented_stats():
            return {**metrics.snapshot(), "pool": pool.stats(), "subprocess_writer": worker_command is not None}

        return app

    api.create_app = instrumented_app
    launcher = ROOT / "scripts/service/run_api.py"
    sys.argv = [str(launcher), *launcher_args]
    runpy.run_path(str(launcher), run_name="__main__")


def local_environment(token):
    """Pass only ordinary process settings and the private loopback benchmark token."""
    keys = ("PATH", "HOME", "USER", "TMPDIR", "LANG", "LC_ALL", "SYSTEMROOT")
    return {**{key: os.environ[key] for key in keys if key in os.environ},
            "FINANCIAL_RAG_API_TOKEN": token, "PYTHONDONTWRITEBYTECODE": "1",
            "FINANCIAL_RAG_CAPACITY_CODE_ROOT": str(ROOT),
            "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}


@contextmanager
def local_service(backend_dir, scenario, *, rate_limit=0):
    import httpx

    data = backend_dir / scenario
    data.mkdir()
    with socket.socket() as lease:
        lease.bind(("127.0.0.1", 0))
        port = lease.getsockname()[1]
    token = uuid4().hex
    launch = [sys.executable, "-B", str(Path(__file__).resolve()), "_serve", str(data / WRITER_REPORTS),
              "--host", "127.0.0.1", "--port", str(port), "--index-dir", str(backend_dir / "kb"),
              "--session-db", str(data / "sessions.sqlite"), "--ops-db", str(data / "ops.sqlite"),
              "--feedback-dir", str(data / "feedback"), "--rate-limit-per-minute", str(rate_limit)]
    log = data / "server.log"
    with log.open("wb") as output:
        started = perf_counter()
        process = subprocess.Popen(launch, cwd=ROOT, env=local_environment(token), stdout=output, stderr=output)
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", headers={"Authorization": f"Bearer {token}"},
                              timeout=httpx.Timeout(120, connect=2), trust_env=False, limits=httpx.Limits(
                                  max_connections=24, max_keepalive_connections=24)) as client:
                while perf_counter() - started < 50 and process.poll() is None:
                    try:
                        ready = client.get("/readyz")
                        if ready.status_code == 200:
                            yield client, data, ready.json(), (perf_counter() - started) * 1000
                            return
                    except httpx.ConnectError:
                        pass
                    sleep(.05)
                raise RuntimeError(f"未能启动回环服务，查看 {log}")
        finally:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def ask(client, case, question, mode, *, session=None, kb_version=None):
    started = perf_counter()
    try:
        response = client.post("/v1/qa", json={"question": question, "retrieval_mode": mode, "rerank_mode": "off",
                                                "session_id": session, "kb_version": kb_version, "agent_mode": "off"})
        body = response.json()
    except Exception as exc:
        return {"case": case, "elapsed_ms": (perf_counter() - started) * 1000, "transport_error": type(exc).__name__}
    return {"case": case, "elapsed_ms": (perf_counter() - started) * 1000,
            "request_id": response.headers.get("X-Request-ID"), "http_status": response.status_code,
            "started_monotonic": started, "finished_monotonic": perf_counter(),
            **{key: body.get(key) for key in ("run_id", "kb_version_id", "status", "retrieval_mode_actual",
                                               "session_rewrite", "pipeline_trace_summary")},
            "citations": len(body.get("references", ()))}


def run_work_item(client, item, mode, *, pin_followup=False):
    case = item % 4
    if case == 0:
        return [ask(client, "fact", FACT, mode)]
    if case == 1:
        return [ask(client, "compare", COMPARE, mode)]
    if case == 2:
        response = client.post("/v1/sessions", json={"title": "容量基线"})
        response.raise_for_status()
        session = response.json()["session_id"]
        first = ask(client, "session_first", SESSION_FIRST, mode, session=session)
        version = first.get("kb_version_id") if pin_followup else None
        return [first, ask(client, "session_followup", FOLLOWUP, mode, session=session, kb_version=version)]
    return [ask(client, "outside_period", OUTSIDE, mode)]


def distribution(values):
    from financial_report_rag.governance.telemetry import percentile

    values = [value for value in values if value is not None]
    return {"samples": len(values), **{f"p{p}": percentile(values, p / 100) for p in (50, 95, 99)}}


def ok_read(row, mode):
    trace = row.get("pipeline_trace_summary") or {}
    if row.get("http_status") != 200 or row.get("status") == "error" or not trace:
        return False
    if row["case"] == "outside_period":
        return row["status"] == "not_found" and all(trace.get(name) == 0
                for name in ("retrieval_calls", "embedding_requests", "generation_requests", "agent_steps"))
    if row["case"] == "session_followup" and not (row.get("session_rewrite") or {}).get("rewritten"):
        return False
    return (row["status"] in {"answered", "partial"} and row.get("citations", 0) > 0
            and trace["generation_requests"] == 1 and row["retrieval_mode_actual"] == mode)


def phase_metrics(run_dir, rows, before, after, seconds, mode, concurrency):
    observations = {name: values[len(before["observations_ms"].get(name, ())):]
                    for name, values in after["observations_ms"].items()}
    successful = [row for row in rows if ok_read(row, mode)]
    traces = [json.loads((run_dir / "traces" / f"{row['run_id']}.json").read_text())
              for row in rows if row.get("run_id")]
    stages = {name: distribution(node.get("elapsed_ms") for trace in traces for node in trace["stages"]
                                  if node["stage"] == name and node["status"] == "executed") for name in STAGES}
    hits, misses = (after["pool"][key] - before["pool"][key] for key in ("hits", "misses"))
    return {"mode": mode, "concurrency": concurrency, "seconds": seconds, "requests": len(rows),
            "successful_requests": len(successful), "throughput_rps": len(rows) / seconds,
            "effective_rps": len(successful) / seconds, "error_count": len(rows) - len(successful),
            "error_rate": (len(rows) - len(successful)) / len(rows),
            "http_429": sum(row.get("http_status") == 429 for row in rows),
            "qa_latencies_ms": distribution(row["elapsed_ms"] for row in rows),
            "qa_kind_count": dict(Counter(row["case"] for row in rows)),
            "answer_states": dict(Counter(str(row.get("status")) for row in rows)), "stage_latency_ms": stages,
            "peak_rss_mib": after["peak_rss_mib"], "process_cpu_seconds": after["cpu_seconds"] - before["cpu_seconds"],
            "retriever_pool": {"hits": hits, "misses": misses, "hit_rate": hits / (hits + misses) if hits + misses else None},
            "offline_model_responses": sum((row.get("pipeline_trace_summary") or {}).get("generation_requests", 0) for row in rows),
            "blocked_network_attempts": after["blocked_network_attempts"] - before["blocked_network_attempts"],
            "kb_versions_observed": dict(Counter(str(row.get("kb_version_id")) for row in rows)),
            "instrumentation_ms": {key: {**distribution(values), "sum": sum(values)} for key, values in observations.items()},
            "failures": [row for row in rows if not ok_read(row, mode)]}


def stats(client):
    return client.get(CAPACITY_ROUTE).raise_for_status().json()


def run_read_phase(client, run_dir, mode, concurrency, operations):
    before = stats(client)
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as readers:
        work = readers.map(lambda i: run_work_item(client, i, mode), range(operations))
        rows = [row for result in work for row in result]
    elapsed = perf_counter() - started
    return phase_metrics(run_dir, rows, before, stats(client), elapsed, mode, concurrency)


def upload_fixture(path):
    import pymupdf

    with pymupdf.open() as doc:
        page = doc.new_page()
        for y, line in enumerate(("比亚迪股份有限公司", "2022年年度报告", "离线容量演练合成样本", "营业收入为123元。"), 2):
            page.insert_text((50, 30 * y), line, fontname="china-s", fontsize=12)
        doc.save(path)


def run_mixed(client, run_dir, concurrency, fixture_path, *, publication_timeout=120):
    before = stats(client)
    active = Event()
    stop = Event()

    def reader(worker):
        active.set()
        rows = []
        item = worker
        while not stop.is_set():
            rows.extend(run_work_item(client, item, "hybrid", pin_followup=True))
            item += 1
        return rows

    started = perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as readers:
        work = [readers.submit(reader, worker) for worker in range(concurrency)]
        try:
            if not active.wait(5):
                raise RuntimeError("读写压测未启动读取线程")
            sleep(.1)
            submitted_at = perf_counter()
            with fixture_path.open("rb") as stream:
                receipt = client.post("/v1/kb/documents", files={"file": (fixture_path.name, stream, "application/pdf")},
                                      data={"filing_date": "2023-03-28"}).raise_for_status()
            acknowledged = perf_counter()
            job = receipt.json()
            while perf_counter() - acknowledged < publication_timeout:
                job = client.get(f"/v1/kb/jobs/{job['job_id']}").raise_for_status().json()
                if job["status"] in TERMINAL_JOB:
                    break
                sleep(.1)
            terminal_at = perf_counter()
        finally:
            stop.set()
        rows = [row for result in work for row in result.result()]
    elapsed = perf_counter() - started
    metrics = phase_metrics(run_dir, rows, before, stats(client), elapsed, "hybrid", concurrency)
    version_check = ask(client, "fact", FACT, "hybrid")
    overlap = [row for row in rows if submitted_at <= row.get("finished_monotonic", 0) < terminal_at
               and ok_read(row, "hybrid") and row.get("kb_version_id") != job.get("kb_version_id")]
    return {**metrics, "kb_write": {"operation": "async_add", "http_status": receipt.status_code,
            "ack_latency_ms": (acknowledged - submitted_at) * 1000, "publish_observed_ms": (terminal_at - submitted_at) * 1000,
            "publication_timeout_seconds": publication_timeout,
            "terminal_status_observed": job["status"] in TERMINAL_JOB,
            "job": job, "successful_prior_version_reads_during_write": len(overlap),
            "next_read_sees_published_version": (job.get("kb_version_id") == version_check.get("kb_version_id")
                                                  and ok_read(version_check, "hybrid"))}}


def limiter_probe(backend_dir):
    with local_service(backend_dir, "rate-limit", rate_limit=2) as (client, _, _, _):
        responses = [client.get("/v1/sessions") for _ in range(3)]
        return {"settings_per_minute": 2, "http_statuses": [response.status_code for response in responses],
                "retry_after": responses[-1].headers.get("Retry-After"),
                "request_id": responses[-1].headers.get("X-Request-ID")}


def benchmark_backend(output, index, backend, operations, *, mixed_only=False):
    from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
    from financial_report_rag.retrieval.index_identity import read_index_identity

    backend_dir = output / backend
    backend_dir.mkdir()
    kb = KnowledgeBase(backend_dir / "kb")
    start = perf_counter()
    receipt = kb.init(from_index=index, vector_backend=backend)
    import_ms = (perf_counter() - start) * 1000
    identity = read_index_identity(kb.root)
    if (receipt.get("status") != "published" or identity["chunk_count"] != 6460 or
            (receipt.get("stats") or {}).get("request_count") != 0):
        raise RuntimeError(f"{backend} 初始化需要真实 6,460 块及零向量重算")
    fixture_path = backend_dir / "byd_2022_annual_capacity.pdf"
    upload_fixture(fixture_path)
    with local_service(backend_dir, "capacity") as (client, run_dir, ready, ready_ms):
        if ready["kb_version_id"] != identity["kb_version_id"] or ready["vector_backend"] != backend:
            raise RuntimeError("回环服务当前版本与刚导入的测试快照不一致")
        first = ask(client, "fact", FACT, "hybrid")
        cold = stats(client)
        if not ok_read(first, "hybrid"):
            print(json.dumps(first, ensure_ascii=False), file=sys.stderr)
            raise RuntimeError(f"{backend} 首次混合检索或引文烟测失败")
        matrix = []
        for mode in (("hybrid",) if mixed_only else ("bm25", "hybrid")):
            warm = [row for i in range(4) for row in run_work_item(client, i, mode)]
            if not all(ok_read(row, mode) for row in warm):
                print(json.dumps(warm, ensure_ascii=False), file=sys.stderr)
                raise RuntimeError(f"{backend}/{mode} 问句、会话、越期或引文预热验收失败")
            if not mixed_only:
                for concurrency in CONCURRENCIES:
                    measure = run_read_phase(client, run_dir, mode, concurrency, operations)
                    print(f"{backend} {mode} x{concurrency} {measure['effective_rps']:.2f} QA/s "
                          f"p95 {measure['qa_latencies_ms']['p95']:.1f}ms", flush=True)
                    matrix.append(measure)
        mixed = run_mixed(client, run_dir, 8, fixture_path)
        final = stats(client)
    with sqlite3.connect((run_dir / "ops.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        telemetry_rows, = db.execute("SELECT count(*) FROM runs").fetchone()
    trace_count = sum(1 for _ in (run_dir / "traces").glob("*.json"))
    job_id = mixed["kb_write"]["job"]["job_id"]
    report = run_dir / WRITER_REPORTS / f"{job_id}.json"
    worker = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else None
    mixed["kb_write"]["worker_process"] = worker
    print(f"{backend} hybrid + async add {mixed['effective_rps']:.2f} QA/s, "
          f"{mixed['kb_write']['successful_prior_version_reads_during_write']} reads overlapped publication", flush=True)
    return {"backend": backend, "index_identity": {key: identity[key] for key in (
                "kb_version_id", "manifest_sha256", "identity_id", "chunk_count", "dimension", "index_mode")},
            "init_ms": import_ms, "init_reused_vectors": receipt["stats"]["reused_snapshot_vectors"],
            "cold_start": {"time_to_ready_ms": ready_ms, "first_hybrid_qa_ms": first["elapsed_ms"],
                           "pool": ready["pool_stats"], "peak_rss_mib": cold["peak_rss_mib"],
                           "retriever_init_ms": distribution(cold["observations_ms"].get("retriever_init", [])),
                           "vector_open_ms": distribution(cold["observations_ms"].get("vector_open", []))},
            "read_only": matrix, "read_write": mixed, "server_pid": final["pid"],
            "subprocess_writer": final["subprocess_writer"],
            "benchmark_blocked_egress_attempts": (final["blocked_network_attempts"]
                                                  + (worker or {}).get("blocked_network_attempts", 0)),
            "telemetry_rows": telemetry_rows, "trace_count": trace_count}


def environment():
    ram = None
    if platform.system() == "Darwin":
        ram = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))
    elif hasattr(os, "sysconf"):
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    deps = {name: importlib.metadata.version(name) for name in
            ("fastapi", "uvicorn", "faiss-cpu", "qdrant-client", "numpy", "httpx")}
    code = ("scripts/service/run_api.py", "src/financial_report_rag/service/api.py",
            "src/financial_report_rag/service/retriever_pool.py", "src/financial_report_rag/retrieval/query_service.py",
            "src/financial_report_rag/retrieval/routed_retriever.py", "src/financial_report_rag/service/job_runner.py",
            "src/financial_report_rag/service/job_worker.py")
    return {"os": platform.platform(), "architecture": platform.machine(), "logical_cores": os.cpu_count(),
            "physical_memory_bytes": ram, "python": platform.python_version(), "dependencies": deps, "server_workers": 1,
            "numeric_library_threads": 1, "http_protocol": "HTTP/1.1 loopback keep-alive",
            "steady_state_rate_limit": 0, "connection_pool_max": 24,
            "benchmark_git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "instrumentation_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "executed_source_sha256": {file: sha256((ROOT / file).read_bytes()).hexdigest()
                                       for file in code if (ROOT / file).is_file()}}


def attribution(results):
    rows = []
    for data in results:
        if not data["read_only"]:
            continue
        for mode in ("bm25", "hybrid"):
            single, _, _, saturated = (row for row in data["read_only"] if row["mode"] == mode)
            timings = saturated["instrumentation_ms"]
            wait = timings.get("evidence_lock_wait", {}).get("p95", 0)
            hold = timings.get("evidence_lock_hold", {}).get("p95", 0)
            scale = saturated["effective_rps"] / single["effective_rps"] if single["effective_rps"] else 0
            bm25 = timings.get("bm25_search", {}).get("sum", 0)
            vector = timings.get("vector_search", {}).get("sum", 0)
            queue_limited = wait > hold and scale < 2
            rows.append({"backend": data["backend"], "mode": mode, "throughput_scale_16_to_1": scale,
                         "lock_wait_p95_ms_at_16": wait, "lock_hold_p95_ms_at_16": hold,
                         "lock_acquisitions_at_16": timings.get("evidence_lock_hold", {}).get("samples", 0),
                         "bm25_search_sum_ms_at_16": bm25, "vector_search_sum_ms_at_16": vector,
                         "first_observed_bottleneck": "single shared retriever evidence lock" if queue_limited else
                                                      "no shared-lock saturation conclusion at measured load",
                         "dominant_measured_search_path_at_16": "bm25" if bm25 >= vector else "vector"})
    return rows


def passed(result):
    backend_ok = all(
        row["error_count"] == 0 and row["http_429"] == 0 and row["blocked_network_attempts"] == 0
        for backend in result["backends"] for row in (*backend["read_only"], backend["read_write"]))
    write_ok = all(
        data["read_write"]["kb_write"]["job"]["status"] == "published"
        and data["read_write"]["kb_write"]["job"]["stats"]["request_count"] == 0
        and data["read_write"]["kb_write"]["http_status"] == 202
        and data["read_write"]["kb_write"]["successful_prior_version_reads_during_write"] > 0
        and data["read_write"]["kb_write"]["next_read_sees_published_version"]
        and data["telemetry_rows"] == data["trace_count"]
        and data["benchmark_blocked_egress_attempts"] == 0 for data in result["backends"])
    worker_ok = all(
        not data["subprocess_writer"] or (
            (worker := data["read_write"]["kb_write"]["worker_process"]) is not None
            and worker["pid"] != data["server_pid"] == worker["parent_pid"]
        ) for data in result["backends"])
    limiter = result["controlled_rate_limit_probe"]
    return (backend_ok and write_ok and worker_ok and limiter["http_statuses"] == [200, 200, 429]
            and bool(limiter["retry_after"]) and result["parent_blocked_egress_attempts"] == 0)


def report_md(result):
    env = result["environment"]
    tail = "40 个样本的 p99 等于当档最大值。" if result["workload"]["operations_per_lane"] == 32 else ""
    lines = ["# 本机文档检索容量与瓶颈", "",
             f"{result['measured_at']} · {env['os']} · {env['logical_cores']} 逻辑核 · "
             f"{env['physical_memory_bytes'] / 2**30:.0f} GiB · Python {env['python']}", "",
             "单进程 FastAPI/Uvicorn，HTTP/1.1 回环长连接，每后端导入同一份真实年报 6,460 块及既有 1,024 维向量。"
             "容量进程禁用 SQL 快路，保留 v3.1 文档检索工作负载。生成使用确定性证据摘录，"
             "Hybrid 查询与新增演练块使用确定性测试向量，精排关闭，出站仅允许回环。"
             "这些向量用于执行真实索引检索和入库路径。该测试衡量容量，Hybrid 相关性、外网延迟和付费模型质量需独立验证。", "",
             ("仅复跑 8 并发读写混合档。" if result["workload"]["mixed_only"] else
              f"各档 {result['workload']['operations_per_lane']} 个工作项。")
             + "单公司查数、双公司对比、"
             "两轮会话、越期守卫各占四分之一。吞吐分母含会话初始化，分子按实际成功 QA 请求计，延迟统计仅 QA。"
             f"p99 使用最近秩并保留样本量。{tail if not result['workload']['mixed_only'] else ''}"
             "RSS 是服务进程至当前档的累计峰值，写入子进程单独列出峰值。"
             "混合读写时，多轮会话的追问显式沿用首问快照。", "",
             "| 后端 | 模式 | 并发 | QA 数 | 有效 req/s | 客户端 p50/p95/p99 ms | 准备/检索/回答 p95 ms | 错误 / 429 | RSS 峰值 MiB | 池命中 |",
             "|---|---|---:|---:|---:|---|---|---|---:|---:|"]
    for backend in result["backends"]:
        for row in (*backend["read_only"], backend["read_write"]):
            lag = row["qa_latencies_ms"]
            durations = "/".join(f'{row["stage_latency_ms"][stage]["p95"]:.1f}' for stage in STAGES)
            mode = "Hybrid+写" if "kb_write" in row else row["mode"]
            lines.append(f"| {backend['backend']} | {mode} | {row['concurrency']} | {row['requests']} | "
                         f"{row['effective_rps']:.2f} | {lag['p50']:.1f}/{lag['p95']:.1f}/{lag['p99']:.1f} | "
                         f"{durations} | {row['error_count']} / {row['http_429']} | {row['peak_rss_mib']:.1f} | "
                         f"{row['retriever_pool']['hit_rate']:.1%} |")
    lines.extend(("", "## 冷启动、写入与限流", ""))
    for backend in result["backends"]:
        cold, write = backend["cold_start"], backend["read_write"]["kb_write"]
        publication = "观察到发布" if write["job"]["status"] == "published" else "后台作业观察耗时"
        lines.append(f"- {backend['backend']} · 首次 `/readyz` {cold['time_to_ready_ms']:.0f} ms，首次 Hybrid "
                     f"问答 {cold['first_hybrid_qa_ms']:.0f} ms，向量冷打开 {cold['vector_open_ms']['p95']:.0f} ms。"
                     f"异步上传 HTTP {write['http_status']}，应答 {write['ack_latency_ms']:.0f} ms，{publication} "
                     f"{write['publish_observed_ms']:.0f} ms，写入窗口内成功的旧版读请求 "
                     f"{write['successful_prior_version_reads_during_write']} 条，发布后新请求看到新版本为 "
                     f"{write['next_read_sees_published_version']}。")
        if worker := write["worker_process"]:
            lines.append(f"- {backend['backend']} · 写入 PID {worker['pid']}，服务 PID {backend['server_pid']}，"
                         f"单独峰值 {worker['peak_rss_mib']:.1f} MiB，出站阻断次数 {worker['blocked_network_attempts']}。")
    probe = result["controlled_rate_limit_probe"]
    lines.extend((f"- 独立限流探针 · 每分钟 2 次，依次得到 {probe['http_statuses']}，"
                  f"`Retry-After={probe['retry_after']}`。压测主阶段关限流以测容量。",
                  "", "## 首个瓶颈与升级触发线", ""))
    for row in result["attribution"]:
        lines.append(f"- {row['backend']}/{row['mode']} · 并发 16 对 1 的吞吐倍率 "
                     f"{row['throughput_scale_16_to_1']:.2f}×，并发 16 时证据锁等待/持有 p95 "
                     f"{row['lock_wait_p95_ms_at_16']:.1f}/{row['lock_hold_p95_ms_at_16']:.1f} ms。"
                     f"可见搜索耗时累计 BM25 {row['bm25_search_sum_ms_at_16']:.0f} ms，"
                     f"向量 {row['vector_search_sum_ms_at_16']:.0f} ms。归因 {row['first_observed_bottleneck']}。")
    lines.extend(("", "容量触发线按真实 p95 SLO 配置。在相同问题组合下增加并发，若 p95 超过目标且有效吞吐连续两档增幅小于 10%，"
                  "证据锁等待 p95 同时超过持有时间，优先拆分请求私有计量与共享锁后重测。"
                  "若锁外主要消耗来自 Qdrant 冷开放或向量查找，再用实际语料做远端 Qdrant 对照。"
                  "本次单机短时结果只建立这一配置的基线。", "",
                  f"验收结果 `{result['passed']}` · 真实云调用 0 · [结构化数据](capacity-baseline.json)", ""))
    return "\n".join(lines)


def optional_cloud_probe(output):
    """Use the opt-in two-request release smoke in its own process."""
    receipt_path = output / "optional-live-smoke.json"
    process = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/ci/run_release_checks.py"),
         "--mode", "live-smoke", "--output", str(receipt_path)], cwd=ROOT, check=False, timeout=90,
    )
    return {"return_code": process.returncode, "request_upper_bound": 2, "report": receipt_path.name,
            "scope": "单独的在线就绪探针，未进入容量流量或指标"}


def main():
    global ROOT
    if len(sys.argv) > 1 and sys.argv[1] == "_serve":
        serve(sys.argv[3:], Path(sys.argv[2]))
        return 0
    if len(sys.argv) > 1 and sys.argv[1] == "_write":
        run_offline_writer(Path(sys.argv[2]), sys.argv[3:])
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, required=True, help="独立已建成的真实 6,460 块混合索引")
    parser.add_argument("--output-dir", type=Path, required=True, help="新建的独立基线目录")
    parser.add_argument("--operations", type=int, default=32, help="每档工作项数，至少 16 且为 4 的倍数")
    parser.add_argument("--mixed-only", action="store_true", help="仅复跑 8 并发 Hybrid 与异步入库混合档。")
    parser.add_argument("--code-root", type=Path, help="可选的本地对照代码检出目录，使用同一测量工具。")
    parser.add_argument("--with-cloud-probe", action="store_true", help="另跑显式云端探针，不计入容量流量，至多 2 次")
    args = parser.parse_args()
    if args.code_root is not None:
        ROOT = args.code_root.resolve()
        if not (ROOT / "scripts/service/run_api.py").is_file():
            parser.error("--code-root 缺少正式 API 启动器")
        sys.path[0] = str(ROOT / "src")
    index, output = args.index_dir.resolve(), args.output_dir.resolve()
    if args.operations < 16 or args.operations % 4:
        parser.error("--operations 须至少为 16 且为 4 的倍数")
    if output.is_relative_to(index) or index.is_relative_to(output):
        parser.error("产物目录与导入索引须相互独立")
    output.mkdir(parents=True)
    blocked = []
    allow_only_loopback(blocked)
    result = {"schema": "financial.capacity_baseline.v1", "measured_at": datetime.now(timezone.utc).isoformat(),
              "args": [str(Path(__file__).resolve()), *sys.argv[1:]],
              "environment": environment(), "source_index_dir": str(index),
              "source_index_manifest_sha256": sha256((index / "index_manifest.json").read_bytes()).hexdigest(),
              "cloud_requests": 0, "workload": {"operations_per_lane": args.operations, "mixed_only": args.mixed_only,
                  "concurrency": [] if args.mixed_only else CONCURRENCIES,
                  "modes": ["hybrid"] if args.mixed_only else ["bm25", "hybrid"], "read_write_concurrency": 8,
                  "generation": "deterministic_evidence_excerpt", "hybrid_query_embedding": "deterministic_surrogate",
                  "new_document_embedding": "deterministic_surrogate", "rerank": "off", "structured_fact_shortcut": False,
                  "questions": [FACT, COMPARE, SESSION_FIRST, FOLLOWUP, OUTSIDE]},
              "backends": [benchmark_backend(output, index, backend, args.operations, mixed_only=args.mixed_only)
                           for backend in ("qdrant", "faiss")]}
    result["controlled_rate_limit_probe"] = limiter_probe(output / "faiss")
    result["parent_blocked_egress_attempts"] = len(blocked)
    result["attribution"] = attribution(result["backends"])
    result["passed"] = passed(result)
    if args.with_cloud_probe:
        result["optional_live_probe"] = optional_cloud_probe(output)
    (output / "capacity-baseline.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "CAPACITY_REPORT.md").write_text(report_md(result), encoding="utf-8")
    return 0 if result["passed"] and not result.get("optional_live_probe", {}).get("return_code") else 1


if __name__ == "__main__":
    raise SystemExit(main())
