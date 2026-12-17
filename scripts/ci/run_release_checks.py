"""Run the frozen financial-RAG release gates, or opt into two small cloud probes."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from time import perf_counter
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests"), str(ROOT)]

from scripts.ci.check_runtime import PYTHON_MINOR, RUNTIME_REQUIREMENTS, credentials_status


SUITES = (
    ("benchmark", ROOT / "data/eval/auto_financial_benchmark_v1.jsonl", 24),
    ("holdout", ROOT / "data/eval/auto_financial_holdout_v1.jsonl", 8),
)
FORMAL_MODULES = ("test_conversational_research_flow", "test_multimarket_ingestion", "test_qdrant_batch_ingestion",
                  "test_answer_service", "test_daily_entry", "test_query_service", "test_query_trace",
                  "test_original_statement_row", "test_v31_delivery_and_reliability", "test_v40_m1_fact_layer",
                  "test_v41_memory_context_modes", "test_v42_retrieval_concurrency",
                  "test_v42_filing_dates", "test_v42_exact_cache", "test_v42_job_subprocess",
                  "test_fact_version_diff", "test_ops_audit_and_gateway", "test_v44_memory_propose_confirm",
                  "test_v44_cross_session_bookmarks", "test_v45_financial_graph_store", "test_v45_graph_rag_integration",
                  "test_universal_memory_skeleton", "test_api_idempotency", "test_analysis_engine_stage1",
                  "test_analysis_engine_stage2_and_entries", "test_readonly_mcp_server", "test_vue_qa", "test_native_qa")
HISTORICAL_EXCLUSIONS = (
    "test_generation_provider.GenerationProviderTests.test_cli_rejects_bad_route_before_retrieving_or_reading_credentials",
    "test_generation_provider.GenerationProviderTests.test_deepseek_default_uses_only_its_own_key_and_endpoint",
    "test_generation_provider.GenerationProviderTests.test_explicit_deepseek_and_custom_judge",
    "test_generation_provider.GenerationProviderTests.test_judge_rejects_implicit_and_explicit_cross_provider_credentials",
    "test_generation_provider.GenerationProviderTests.test_legacy_openai_environment_cannot_redirect_key_to_deepseek",
    "test_index_integration.MockIndexContractTests.test_failed_embedding_attempt_remains_in_usage",
)
CORE_IMPORTS = (
    "financial_report_rag.generation.answer_service", "financial_report_rag.ingestion.kb_lifecycle",
    "financial_report_rag.ingestion.kb_maintenance", "financial_report_rag.pipeline_trace",
    "financial_report_rag.retrieval.routed_retriever", "financial_report_rag.service.api",
    "financial_report_rag.service.retriever_pool", "financial_report_rag.service.context_mode",
    "financial_report_rag.service.memory_store", "financial_report_rag.service.audit",
    "financial_report_rag.service.idempotency",
    "financial_report_rag.facts.exact_cache", "financial_report_rag.facts.version_diff",
    "financial_report_rag.service.job_worker", "financial_report_rag.graph.store",
    "financial_report_rag.graph.retriever",
)
CLOUD_CALL_LIMIT = 2
OFFLINE_NETWORK_LOG = "FINANCIAL_RAG_OFFLINE_NETWORK_LOG"


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True, check=False)


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_command(command, *, environment, logfile):
    completed = subprocess.run(command, cwd=ROOT, env=environment, text=True, encoding="utf-8",
                               errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               timeout=600, check=False)
    logfile.write_text(completed.stdout, encoding="utf-8")
    return completed


def offline_environment(artifacts, blocked_log):
    paths = [ROOT / "scripts/ci/_offline", ROOT / "src", ROOT / "tests", ROOT]
    # Pin the local fixtures and storage. Credentials and call-routing overrides
    # from the interactive shell are unnecessary for reproducible dry runs.
    env = {name: value for name, value in os.environ.items()
           if not (name.endswith(("_API_KEY", "_API_TOKEN")) or name.startswith("FINANCIAL_RAG_"))}
    env.update(PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONDONTWRITEBYTECODE="1",
               FINANCIAL_RAG_ANSWER_ENGINE="", FINANCIAL_RAG_QUERY_LOG_DIR=str(artifacts / "journals"),
               FINANCIAL_RAG_OPS_DB=str(artifacts / "ops.sqlite"),
               FINANCIAL_RAG_SESSION_DB=str(artifacts / "sessions.sqlite"),
               FINANCIAL_RAG_MEMORY_DB=str(artifacts / "memory.sqlite"),
               FINANCIAL_RAG_FEEDBACK_DIR=str(artifacts / "feedback"), STREAMLIT_BROWSER_GATHER_USAGE_STATS="false")
    env[OFFLINE_NETWORK_LOG] = str(blocked_log)
    return env


def formal_tests(artifacts, env):
    stage_modules = sorted(path.stem for path in (ROOT / "tests").glob("test_stage*.py"))
    modules = [*stage_modules, *FORMAL_MODULES]
    log = artifacts / "formal-tests.log"
    result = run_command([sys.executable, "-B", "-m", "unittest", *modules], environment=env, logfile=log)
    total = re.search(r"^Ran (\d+) tests? in ", result.stdout, re.MULTILINE)
    skipped = re.search(r"skipped=(\d+)", result.stdout)
    checks = int(total[1]) if total else 0
    counts = {key: int(value) for key, value in re.findall(r"(failures|errors|skipped)=(\d+)", result.stdout)}
    # A missing optional integration dependency must not silently remove a formal test.
    ok = result.returncode == 0 and checks >= 239 and skipped is None
    return {"status": "passed" if ok else "failed", "total": checks,
            "passed": max(0, checks - sum(counts.values())), "skipped": counts.get("skipped", 0),
            "returncode": result.returncode, "log": str(log), "modules": modules,
            "historical_cases_excluded": list(HISTORICAL_EXCLUSIONS)}


def source_checks(artifacts, env):
    diff_checks = [git("diff", "--check"), git("diff", "--cached", "--check")]
    base = os.getenv("RELEASE_CHECK_DIFF_BASE", "").strip()
    if base and base != "0" * 40:
        if not re.fullmatch(r"[0-9a-f]{40}", base):
            raise ValueError("RELEASE_CHECK_DIFF_BASE 须为完整 Git 提交 SHA")
        diff_checks.append(git("diff", "--check", base, "HEAD", "--"))
    log = artifacts / "git-diff-check.log"
    log.write_text("".join(result.stdout + result.stderr for result in diff_checks), encoding="utf-8")
    paths = [*ROOT.joinpath("src/financial_report_rag").rglob("*.py"),
             ROOT / "demo/app.py", ROOT / "scripts/generation/generate_answers.py",
             ROOT / "scripts/service/run_api.py", ROOT / "scripts/retrieval/manage_kb.py",
             ROOT / "scripts/evaluation/run_benchmark.py", ROOT / "scripts/evaluation/benchmark_capacity.py",
             *ROOT.joinpath("scripts/ci").rglob("*.py")]
    for path in paths:
        compile(path.read_bytes(), str(path), "exec")
    smoke = "from importlib import import_module\n" + "\n".join(
        f"import_module({name!r}); print({name!r})" for name in CORE_IMPORTS)
    imports_log = artifacts / "core-imports.log"
    result = run_command([sys.executable, "-B", "-c", smoke], environment=env, logfile=imports_log)
    imported = [name for name in CORE_IMPORTS if name in result.stdout.splitlines()]
    failed = sum(item.returncode != 0 for item in diff_checks) + len(CORE_IMPORTS) - len(imported)
    total = len(paths) + len(CORE_IMPORTS) + len(diff_checks)
    return {"status": "failed" if failed or result.returncode else "passed", "passed": total - failed, "total": total,
            "compiled": len(paths), "imported": imported, "logs": [str(log), str(imports_log)]}


def frozen_index_path():
    from financial_report_rag.retrieval.index_identity import _checkout_roots

    for checkout in _checkout_roots(ROOT):
        candidate = checkout / "data/processed/bm25_auto_2023_2025_stage5a_v3/index"
        if (candidate / "index_manifest.json").is_file():
            return candidate
    return None


def benchmark_run(dataset, index, kb_version, output, env):
    version = ["--kb-version", kb_version] if kb_version else []
    command = [sys.executable, "-B", "scripts/evaluation/run_benchmark.py", "--eval", str(dataset),
               "--index-dir", str(index), "--dry-run", "--retrieval-mode", "bm25", "--rerank-mode",
               "off", "--agent-mode", "off", "--output-dir", str(output), *version]
    log = output.parent / f"{output.name}.log"
    result = run_command(command, environment=env, logfile=log)
    if result.returncode:
        raise RuntimeError(f"评测进程失败，详见 {log}")
    return json.loads((output / "evaluation.json").read_text(encoding="utf-8"))


def compare_predictions(baseline, candidate, old, new):
    fields = ("dataset_size", "eval_sha256", "metrics", "generation_requests", "embedding_usage",
              "retrieval_modes_actual", "complete", "agent_usage")
    differences = [name for name in fields if old[name] != new[name]]
    if old["index_identity"]["identity_id"] != new["index_identity"]["identity_id"]:
        differences.append("index_identity")
    skip_prediction = {"run_id", "pipeline_trace", "elapsed_seconds", "rerank_usage"}
    tracked_stages = {"prepare", "rewrite", "classify", "route", "retrieval",
                      "boundary", "truncation", "answer", "judge"}
    old_preds, new_preds = [read_rows(path / "predictions.jsonl") for path in (baseline, candidate)]
    old_traces, new_traces = [read_rows(path / "traces.jsonl") for path in (baseline, candidate)]
    if not (len(old_preds) == len(new_preds) == len(old_traces) == len(new_traces)
            == len(old["cases"]) == len(new["cases"]) == new["dataset_size"]):
        return [*differences, "question_count"]
    for before, after, earlier, later, scored_before, scored_after in zip(
            old_preds, new_preds, old_traces, new_traces, old["cases"], new["cases"], strict=True):
        def omit(row, excluded):
            return {key: val for key, val in row.items() if key not in excluded}

        stable = (omit(before, skip_prediction) == omit(after, skip_prediction)
                  and omit(scored_before, {"run_id"}) == omit(scored_after, {"run_id"}))
        left, right = ({node["stage"]: node["output"] for node in trace["stages"]
                        if node["stage"] in tracked_stages} for trace in (earlier, later))
        if not stable or left != right:
            differences.append(after["question_id"])
    return differences


def frozen_benchmark(index, kb_version, artifacts, env, baselines):
    if index is None:
        return {"status": "skipped", "passed": 0, "total": 32, "reason": "未找到冻结 BM25 索引"}
    cohorts, drift = {}, []
    for name, dataset, expected in SUITES:
        output = artifacts / name
        evaluation = benchmark_run(dataset, index, kb_version, output, env)
        guards = evaluation["metrics"]
        if (evaluation["dataset_size"] != expected or not evaluation["complete"]
                or evaluation["generation_requests"] != 0 or evaluation["embedding_usage"]["attempts"] != 0
                or evaluation["rerank_usage"]["attempts"] != 0
                or guards["no_error"]["passed"] != expected
                or guards["zero_retrieval_ok"]["passed"] != guards["zero_retrieval_ok"]["total"]
                or guards["zero_embedding_ok"]["passed"] != expected):
            drift.append(f"{name}:offline_guard")
        cohort = {"output_dir": str(output), "questions": evaluation["dataset_size"], "metrics": guards,
                  "index_identity_id": evaluation["index_identity"]["identity_id"], "eval_sha256": evaluation["eval_sha256"]}
        if baselines[name]:
            baseline = baselines[name]
            baseline_eval = json.loads((baseline / "evaluation.json").read_text(encoding="utf-8"))
            changed = compare_predictions(baseline, output, baseline_eval, evaluation)
            drift.extend(f"{name}:{item}" for item in changed)
            cohort.update(baseline_commit=baseline_eval["git_commit"], differences=changed)
        cohorts[name] = cohort
    return {"status": "failed" if drift else "passed", "passed": 0 if drift else 32, "total": 32,
            "comparison_performed": all(baselines.values()), "cohorts": cohorts, "differences": drift}


def synthetic_trace(artifacts, env):
    # Reuse the maintained Stage-8 PDF source fixture in assetless CI. Exercise
    # the same index builder, production benchmark and persisted trace decoder.
    from financial_report_rag.ingestion.bm25_corpus import build_corpus
    from test_stage3b_bm25_corpus import fixture

    pdf = artifacts / "synthetic.pdf"
    fixture(pdf)
    index = artifacts / "synthetic-index"
    build_corpus([pdf], index)
    dataset = artifacts / "synthetic.jsonl"
    case = {"question_id": "ci-trace", "category": "single_fact", "query": "经营活动现金净额",
            "expected_status": ["answered"], "expected_retrieval_tokens": ["经营活动现金净额"],
            "expected_values": [], "forbidden_values": [], "expect_zero_retrieval": False,
            "expected_sources": [{"filename": pdf.name, "pages": [2]}], "verification_note": "CI synthetic PDF"}
    dataset.write_text(json.dumps(case, ensure_ascii=False) + "\n", encoding="utf-8")
    output = artifacts / "synthetic-trace"
    benchmark_run(dataset, index, None, output, env)
    return output / "traces.jsonl", dataset


def trace_replays(artifacts, env, use_frozen):
    from financial_report_rag.pipeline_trace import current_trace_stages
    from scripts.evaluation.replay_trace import load_trace, replay

    trace_file, dataset = ((artifacts / "benchmark/traces.jsonl", SUITES[0][1]) if use_frozen
                           else synthetic_trace(artifacts, env))
    question = next(trace["question_id"] for trace in read_rows(trace_file)
                    if current_trace_stages(trace)["truncation"]["output"]["final_contexts"])
    flags = {"truncation": ("selected_ids_match", "final_contexts_match", "skipped_match"),
             "answer": ("messages_match",), "judge": ("matches_original_score", "matches_original_stage")}
    receipts = {}
    for stage, keys in flags.items():
        result = replay(load_trace(trace_file, question), stage, dataset=dataset)
        calls = {name: result[name] for name in ("retrieval_calls", "embedding_requests",
                                                 "rerank_requests", "generation_requests")}
        matched = result["status"] == "executed" and all(result.get(key) is True for key in keys)
        report = artifacts / f"replay-{stage}.json"
        report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        receipts[stage] = {"passed": matched and not any(calls.values()), "calls": calls, "report": str(report)}
    passed = sum(entry["passed"] for entry in receipts.values())
    return {"status": "passed" if passed == len(flags) else "failed", "passed": passed,
            "total": len(flags), "question_id": question, "source": "frozen" if use_frozen else "synthetic",
            "trace_path": str(trace_file), "receipts": receipts}


def cloud_probes():
    from financial_report_rag.generation.answer_service import default_deepseek_model
    from financial_report_rag.generation.llm_client import OpenAIChatClient, OpenAIChatConfig
    from financial_report_rag.generation.provider import resolve_provider_route
    from financial_report_rag.retrieval.embeddings import EmbeddingConfig, FlagEmbeddingModel, cloud_endpoint
    import httpx

    ready = credentials_status()
    if not all(ready.values()):
        return {"status": "failed", "passed": 0, "total": CLOUD_CALL_LIMIT, "cloud_requests": 0,
                "missing_credentials": [name for name, exists in ready.items() if not exists]}
    embedding = EmbeddingConfig(backend="openai-compatible", dimension=1024, batch_size=1,
                                max_retries=0, timeout=15)
    host = urlsplit(cloud_endpoint(embedding)).hostname or ""
    if host not in {"dashscope.aliyuncs.com", "dashscope-intl.aliyuncs.com", "dashscope-us.aliyuncs.com"}:
        return {"status": "failed", "passed": 0, "total": CLOUD_CALL_LIMIT, "cloud_requests": 0,
                "error": "百炼探针仅接受官方 DashScope 域名"}

    attempted = 0

    def deepseek():
        nonlocal attempted
        key_env, url, model = resolve_provider_route(provider="deepseek", key_env=None, base_url="",
                                                      model=default_deepseek_model())
        config = OpenAIChatConfig(api_key=os.environ[key_env], base_url=url, model=model,
                                  timeout=15, max_retries=0, max_tokens=12)
        with httpx.Client(follow_redirects=False, trust_env=False) as transport:
            client = OpenAIChatClient(config, http_client=transport)
            attempted += 1
            receipt = client.generate_response([{"role": "user", "content": "只输出 OK"}])
        return {"model": model, "responded": bool(receipt.choices and receipt.choices[0].message.content),
                "total_tokens": getattr(receipt.usage, "total_tokens", None)}

    def bailian():
        nonlocal attempted
        model = FlagEmbeddingModel(embedding)
        attempted += 1
        vectors = model.encode_queries(["financial retrieval readiness"])
        return {"model": model.config.model_name, "responded": tuple(vectors.shape) == (1, 1024),
                "dimension": int(vectors.shape[1]), "total_tokens": model.requests[-1].get("total_tokens")}

    outputs = {}
    for name, probe in (("deepseek", deepseek), ("bailian", bailian)):
        started = perf_counter()
        try:
            result = probe()
        except Exception as exc:
            # Vendor exception messages can contain credentials or complete request bodies.
            result = {"responded": False, "error_type": type(exc).__name__}
        outputs[name] = {**result, "elapsed_seconds": round(perf_counter() - started, 3)}
    passed = sum(item["responded"] for item in outputs.values())
    return {"status": "passed" if passed == CLOUD_CALL_LIMIT else "failed", "passed": passed,
            "total": CLOUD_CALL_LIMIT, "cloud_requests": attempted, "probes": outputs}


def route_auth_gate(artifacts):
    from financial_report_rag.service.api import create_app, validate_route_auth_policy

    gate_dir = artifacts / "route-auth-gate"
    gate_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(
        index_dir=gate_dir / "kb",
        session_db=gate_dir / "sessions.sqlite",
        memory_db=gate_dir / "memory.sqlite",
        feedback_dir=gate_dir / "feedback",
        ops_db=gate_dir / "ops.sqlite",
        execution_mode="thread",
    )
    summary = validate_route_auth_policy(app)
    return {"status": "passed", "passed": summary["checked_routes"], "total": summary["checked_routes"], **summary}


def evaluate(name, run):
    started = perf_counter()
    try:
        result = run()
    except Exception as exc:
        result = {"status": "failed", "passed": 0, "error_type": type(exc).__name__}
        if name != "cloud_probe":
            result["error"] = str(exc)
    return {**result, "elapsed_seconds": round(perf_counter() - started, 3)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("offline", "live-smoke"), default="offline")
    parser.add_argument("--index-dir", type=Path, help="冻结 BM25 索引目录或指定受管 KB")
    parser.add_argument("--kb-version")
    parser.add_argument("--baseline-benchmark-dir", type=Path)
    parser.add_argument("--baseline-holdout-dir", type=Path)
    parser.add_argument("--output", type=Path, help="JSON 检查报告路径")
    args = parser.parse_args(argv)
    baselines = {"benchmark": args.baseline_benchmark_dir, "holdout": args.baseline_holdout_dir}
    if bool(baselines["benchmark"]) != bool(baselines["holdout"]):
        parser.error("两份冻结题的对照报告须一起提供")
    if args.mode == "live-smoke" and (args.index_dir or args.kb_version or any(baselines.values())):
        parser.error("索引和对照报告参数仅适用于 offline")
    if args.kb_version and not args.index_dir:
        parser.error("--kb-version 需要显式 --index-dir")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    default = ROOT / "work/v31_verification" / stamp / "release-checks.json"
    output = (args.output or default).expanduser().resolve()
    artifacts = output.with_name(output.stem + "-artifacts")
    if output.exists() or artifacts.exists():
        parser.error("检查报告和产物目录须为新路径")
    artifacts.mkdir(parents=True)
    report = {"schema": "financial.release_checks.v1", "mode": args.mode, "git_commit": git("rev-parse", "HEAD").stdout.strip(),
              "python_version": platform.python_version(), "requirements_sha256": digest(RUNTIME_REQUIREMENTS),
              "kb_version_id": None, "cloud_requests": 0, "artifacts": str(artifacts)}
    check = {"status": "passed" if sys.version_info[:2] == PYTHON_MINOR else "failed",
             "passed": int(sys.version_info[:2] == PYTHON_MINOR), "total": 1, "required": "3.12"}
    checks = {"python_version": check}
    config = {"mode": args.mode, "supported_python": "3.12", "requirements_sha256": report["requirements_sha256"]}
    if args.mode == "offline" and check["status"] == "passed":
        from scripts.ci._offline.sitecustomize import install

        blocked_log = artifacts / "blocked-network.log"
        install(blocked_log)
        env = offline_environment(artifacts, blocked_log)
        index = args.index_dir.expanduser().resolve() if args.index_dir else frozen_index_path()
        config.update(index_dir=str(index) if index else None, kb_version=args.kb_version,
                      retrieval_mode="bm25", rerank_mode="off", agent_mode="off",
                      git_diff_base=os.getenv("RELEASE_CHECK_DIFF_BASE") or None,
                      dev_requirements_sha256=digest(ROOT / "requirements-dev.txt"),
                      dataset_sha256={name: digest(dataset) for name, dataset, _ in SUITES},
                      baselines={name: str(path.expanduser().resolve()) if path else None for name, path in baselines.items()})
        checks["formal_tests"] = evaluate("formal_tests", lambda: formal_tests(artifacts, env))
        checks["source_checks"] = evaluate("source_checks", lambda: source_checks(artifacts, env))
        checks["route_auth_gate"] = evaluate("route_auth_gate", lambda: route_auth_gate(artifacts))
        if index is None and any(baselines.values()):
            checks["frozen_bm25"] = {"status": "failed", "passed": 0, "total": 32,
                                      "error": "对照需要可用的冻结 BM25 索引"}
        else:
            checks["frozen_bm25"] = evaluate(
                "frozen_bm25", lambda: frozen_benchmark(index, args.kb_version, artifacts, env, baselines))
        if (artifacts / "benchmark/evaluation.json").is_file():
            identity = json.loads((artifacts / "benchmark/evaluation.json").read_text(encoding="utf-8"))["index_identity"]
            report["kb_version_id"] = identity.get("kb_version_id")
            report["index_identity_id"] = identity["identity_id"]
        checks["replays"] = evaluate("replays", lambda: trace_replays(
            artifacts, env, checks["frozen_bm25"]["status"] == "passed"))
        denied = blocked_log.read_text(encoding="utf-8").splitlines() if blocked_log.exists() else []
        checks["offline_network"] = {"status": "failed" if denied else "passed", "passed": int(not denied),
                                     "total": 1, "blocked_attempts": len(denied)}
    if args.mode == "live-smoke" and check["status"] == "passed":
        config["cloud_request_limit"] = CLOUD_CALL_LIMIT
        checks["cloud_probe"] = evaluate("cloud_probe", cloud_probes)
        report["cloud_requests"] = checks["cloud_probe"].get("cloud_requests", 0)
    report["config_digest"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    report["config"] = config
    report["checks"] = checks
    report["status"] = "failed" if any(row["status"] == "failed" for row in checks.values()) else "passed"
    encoded = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
