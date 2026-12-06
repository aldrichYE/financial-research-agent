"""Deterministic run sampling and signed offline release decisions."""
from contextlib import closing, contextmanager
import fcntl
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
import re
import secrets
from uuid import uuid4

from ..evaluation.benchmark import score_case
from ..evaluation.benchmark_runtime import MeasuredRetriever, load_cases, predict, source_page_counts
from ..evaluation.feedback_loop import _clean_feedback
from ..ingestion.kb_lifecycle import _write, verify_snapshot_consistency
from ..retrieval.index_identity import _file_hash, read_index_identity, resolve_snapshot
from ..retrieval.routed_retriever import RoutedRetrieverConfig
from .telemetry import evaluate_slo, percentile, timestamp


@contextmanager
def _locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _pool_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []


def sample_runs(telemetry_store, feedback_store, *, window_hours=24, pool_path=None, limit=50,
                normal_sample_rate=.1, latency_threshold_ms=None):
    if not 0 <= normal_sample_rate <= 1 or type(limit) is not int or not 1 <= limit <= 1000:
        raise ValueError("无效的抽样参数")
    if latency_threshold_ms is not None and latency_threshold_ms < 0:
        raise ValueError("无效的延迟抽样阈值")
    events = telemetry_store.runs(window_hours)
    excluded = ({row["run_id"] for row in _pool_rows(Path(pool_path))} if pool_path else set())
    votes = sorted(feedback_store.list(), key=lambda item: (item["created_at"], item["feedback_id"]))
    negative = {item["run_id"]: item["feedback_id"] for item in votes if item["rating"] == "negative"}
    chosen = []
    cutoff = latency_threshold_ms if latency_threshold_ms is not None else percentile(
        [row["total_latency_ms"] for row in events], .95)
    for row in events:
        key = row["run_id"]
        if key in excluded:
            continue
        digest = sha256(key.encode()).hexdigest()
        if key in negative:
            order, priority = 0, "negative_feedback"
        elif row["status"] == "error" or row["fallback_occurred"] or (
                cutoff is not None and row["total_latency_ms"] > cutoff):
            order, priority = 1, "operational_anomaly"
        elif row["agent_triggered"] or row["status"] == "partial":
            order, priority = 2, "boundary_case"
        elif int(digest[:16], 16) / (1 << 64) < normal_sample_rate:
            order, priority = 3, "normal"
        else:
            continue
        chosen.append((order, digest, {**{name: row[name] for name in ("run_id", "kb_version_id", "trace_path")},
                                       "priority": priority, "feedback_id": negative.get(key)}))
    return [_clean_feedback(item) for _, _, item in sorted(chosen)[:limit]]


def export_samples_to_pool(samples, pool_path):
    path = Path(pool_path)
    with _locked(path.with_suffix(".lock")):
        existing = _pool_rows(path)
        selected, seen = [], {row["run_id"] for row in existing}
        for row in samples:
            if row["run_id"] in seen:
                continue
            selected.append(_clean_feedback({name: row.get(name) for name in (
                "run_id", "kb_version_id", "priority", "trace_path", "feedback_id")}))
            seen.add(row["run_id"])
        if selected:
            # One atomic replacement preserves prior rows and avoids half-written JSONL on crash.
            temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
            with temporary.open("x", encoding="utf-8") as output:
                for row in [*existing, *selected]:
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                os.fsync(output.fileno())
            from ..ingestion.kb_lifecycle import _fsync_dir

            os.replace(temporary, path)
            _fsync_dir(path.parent)
    return {"exported": len(selected), "total": len(existing) + len(selected), "samples": selected}


class GateStore:
    """Authenticate immutable local receipts without exposing the signing secret."""
    def __init__(self, directory):
        self.directory = Path(directory).expanduser().resolve()

    def _key(self, *, provision=False):
        if not provision:
            return (self.directory / ".receipt-key").read_bytes()
        with _locked(self.directory / ".receipts.lock"):
            path = self.directory / ".receipt-key"
            if not path.is_file():
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as output:
                    output.write(secrets.token_bytes(32))
                    output.flush()
                    os.fsync(output.fileno())
            return path.read_bytes()

    @staticmethod
    def _signature(key, row):
        payload = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hmac.digest(key, payload.encode(), "sha256").hex()

    def save(self, row):
        key = self._key(provision=True)
        path = self.directory / f"{row['gate_id']}.json"
        _write(path, {**row, "signature": self._signature(key, row)})
        return row

    def load(self, gate_id):
        if not isinstance(gate_id, str) or not re.fullmatch(r"[a-f0-9]{32}", gate_id):
            raise ValueError("无效的门禁单 ID")
        try:
            row = json.loads((self.directory / f"{gate_id}.json").read_text())
            signature = row.pop("signature")
            if row["gate_id"] != gate_id or not hmac.compare_digest(signature, self._signature(self._key(), row)):
                raise ValueError("门禁单一致性校验失败")
        except (OSError, KeyError, TypeError) as exc:
            raise ValueError("门禁单不存在或签名无效") from exc
        return row

    def list(self):
        records = []
        for path in self.directory.glob("*.json"):
            try:
                records.append(self.load(path.stem))
            except ValueError:
                continue
        return sorted(records, key=lambda item: (item["created_at"], item["gate_id"]), reverse=True)


def _no_client():
    raise RuntimeError("Offline gate cannot generate")


def _score_snapshot(identity, datasets):
    router = MeasuredRetriever(RoutedRetrieverConfig(index_dir=identity["index_dir"], retrieval_mode="bm25",
                                                      rerank_mode="off"))
    pages = source_page_counts(identity)
    scores = {}
    with closing(router):
        for suite, cases in datasets:
            for case in cases:
                row = predict(case["question_id"], case["query"], router, identity, _no_client, True,
                              as_of_date=case.get("as_of_date"))
                score = score_case(case, row, dry_run=True, pdf_pages=pages)
                scores[(suite, case["question_id"])] = {
                    "hit": score["retrieval_hit"], "zero_retrieval_ok": score["zero_retrieval_ok"],
                    "zero_embedding_ok": score["zero_embedding_ok"], "no_error": score["no_error"],
                    "status": row["status"], "generation_requests": row["generation_requests"],
                    "expected_refusal": set(case["expected_status"]) == {"not_found"},
                }
    return scores


def _compare(baseline, candidate, eval_paths, max_regressions):
    suites, datasets = [], []
    for i, file in enumerate(eval_paths, 1):
        path = Path(file)
        digest = _file_hash(path)
        suite = str(i)
        cases = load_cases(path)
        if digest != _file_hash(path):
            raise ValueError("评测输入在读取期间发生变化")
        suites.append({"suite": suite, "sha256": digest, "cases": len(cases)})
        datasets.append((suite, cases))
    if not datasets:
        raise ValueError("门禁需要非空评测集")
    old, new = (_score_snapshot(identity, datasets) for identity in (baseline, candidate))
    regressions, hard_failures = [], []
    pairs = []
    for key, present in new.items():
        prior = old[key]
        case = {"suite": key[0], "question_id": key[1]}
        if prior["hit"] is True and present["hit"] is not True:
            regressions.append(case)
        if (present["zero_retrieval_ok"] is False or present["zero_embedding_ok"] is not True
                or not present["no_error"] or present["generation_requests"] != 0
                or (prior["expected_refusal"] and prior["status"] == "not_found"
                    and present["status"] != "not_found")):
            hard_failures.append(case)
        pairs.append({**case, "baseline": prior, "candidate": present})
    before_hits = sum(s["hit"] is True for s in old.values())
    after_hits = sum(s["hit"] is True for s in new.values())
    return {"passed": bool(before_hits) and not hard_failures and len(regressions) <= max_regressions,
            "suites": suites, "baseline_hits": before_hits, "candidate_hits": after_hits,
            "evidence_cases": sum(s["hit"] is not None for s in old.values()), "cases": len(new),
            "regressions": regressions, "hard_failures": hard_failures, "per_case": pairs,
            "max_regression_count": max_regressions, "mode": "bm25_dry_run"}


def evaluate_release_gate(kb_root, candidate_version_id, *, gate_store, eval_paths, telemetry_store,
                          feedback_store=None, thresholds=None, baseline_version_id=None,
                          max_regression_count=0, window_hours=24):
    if type(max_regression_count) is not int or max_regression_count < 0:
        raise ValueError("无效的回归容忍量")
    baseline = read_index_identity(kb_root, kb_version=baseline_version_id)
    stable = baseline.get("kb_version_id")
    if not stable or not candidate_version_id or stable == candidate_version_id:
        raise ValueError("门禁需要两个已登记且不同的受管快照")
    record = {"schema": "financial.release_gate.v1", "gate_id": uuid4().hex,
              "candidate_version_id": candidate_version_id, "baseline_version_id": stable,
              "kb_root": baseline["kb_root"], "candidate_manifest_sha256": None,
              "baseline_manifest_sha256": baseline["manifest_sha256"], "created_at": timestamp(),
              "checks": {}, "reasons": []}
    checks, reasons = record["checks"], record["reasons"]
    try:
        resolved = resolve_snapshot(kb_root, candidate_version_id)
        record["candidate_manifest_sha256"] = _file_hash(resolved[0] / "index_manifest.json")
        candidate = read_index_identity(kb_root, kb_version=candidate_version_id, _resolved=resolved)
        if candidate["manifest_sha256"] != record["candidate_manifest_sha256"]:
            raise ValueError("门禁期间候选清单发生变化")
        checks["consistency"] = {"passed": True, **verify_snapshot_consistency(candidate["snapshot_dir"])}
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        checks["consistency"] = {"passed": False, "error_type": type(exc).__name__}
        reasons.append("candidate_consistency_failed")
    if not reasons:
        try:
            checks["regression"] = _compare(baseline, candidate, eval_paths, max_regression_count)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            checks["regression"] = {"passed": False, "error_type": type(exc).__name__}
        if not checks["regression"]["passed"]:
            reasons.append("offline_regression_failed")
    summary = telemetry_store.summarize(window_hours, candidate_version_id, feedback_store, production_only=True)
    checks["slo"] = {**evaluate_slo(summary, thresholds), "requests": summary["requests"]}
    if checks["slo"]["status"] == "breach":
        reasons.append("candidate_slo_breach")
    record["decision"] = "block" if reasons else "pass"
    return gate_store.save(record)
