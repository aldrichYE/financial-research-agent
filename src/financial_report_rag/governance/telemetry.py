"""Structured run receipts, estimated costs and deterministic SLO checks."""
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import json
import math
import os
from pathlib import Path
import re
import sqlite3

from ..evaluation.feedback_loop import _clean_feedback
from ..pipeline_trace import current_trace_stages

STAGES = ("prepare", "retrieval", "rerank", "answer")
TOKEN_FIELDS = ("embedding_tokens", "rerank_tokens", "llm_prompt_tokens", "llm_completion_tokens", "llm_total_tokens")
PRICE_FIELDS = TOKEN_FIELDS[:-1]
DEFAULT_THRESHOLDS = {"min_samples": 5, "max_error_rate": .05, "max_p95_latency_ms": 15000,
                      "max_fallback_rate": .15, "max_negative_feedback_rate": .50, "max_window_cost_cny": None}
_MODES = {"bm25", "auto", "hybrid", "dense", "bm25_fallback", "skipped"}
_STATUS = {"answered", "partial", "not_found", "error"}
_BUCKETS = {"stable", "canary", "pinned", "default"}
_ID = re.compile(r"[A-Za-z0-9_.-]{1,128}")


def _safe_identifier(value):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        return None
    return value if _clean_feedback(value) == value else None


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def _integer(value):
    return value if type(value) is int and value >= 0 else None


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def percentile(values, level):
    """Nearest rank, with exact sample values and no tail extrapolation."""
    ordered = sorted(value for value in values if value is not None)
    return ordered[math.ceil(len(ordered) * level) - 1] if ordered else None


def slo_thresholds(overrides=None):
    data = {**DEFAULT_THRESHOLDS, **(overrides or {})}
    if (data.keys() != DEFAULT_THRESHOLDS.keys() or type(data["min_samples"]) is not int
            or data["min_samples"] < 1):
        raise ValueError("无效 SLO 阈值")
    for name, value in data.items():
        if name == "max_window_cost_cny" and value is None:
            continue
        if _number(value) is None or (name.endswith("_rate") and value > 1):
            raise ValueError("无效 SLO 阈值")
    return data


class OpsTelemetryStore:
    def __init__(self, path=None, *, rate_card=None):
        self.path = Path(path or os.getenv("FINANCIAL_RAG_OPS_DB") or "work/governance/ops.sqlite").expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        supplied = rate_card if rate_card is not None else json.loads(os.getenv("FINANCIAL_RAG_OPS_RATE_CARD", "{}"))
        if not isinstance(supplied, dict) or supplied.keys() - set(PRICE_FIELDS):
            raise ValueError("费率键须为受支持的 Token 字段")
        try:
            self.rates = {key: Decimal(str(value)) for key, value in supplied.items()}
        except InvalidOperation as exc:
            raise ValueError("费率须为有限非负数，单位为元/百万 Token") from exc
        if any(not value.is_finite() or value < 0 or value > 1_000_000 for value in self.rates.values()):
            raise ValueError("费率须为有限非负数，单位为元/百万 Token")
        with self._db() as db:
            db.executescript("""
              PRAGMA journal_mode=WAL;
              CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
                kb_version_id TEXT, rollout_id TEXT, rollout_bucket TEXT,
                dry_run INTEGER NOT NULL, record TEXT NOT NULL
              );
              CREATE INDEX IF NOT EXISTS runs_window ON runs(created_at);
              CREATE INDEX IF NOT EXISTS runs_version_window ON runs(kb_version_id,created_at);
            """)

    @contextmanager
    def _db(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            yield db

    def make_run(self, result, *, elapsed_ms, entrypoint, request_id=None, trace_path=None, rollout_id=None):
        trace = result["pipeline_trace"]
        stages = current_trace_stages(trace)
        run_id = _safe_identifier(trace.get("run_id"))
        if run_id is None or entrypoint not in {"api", "api_stream", "ui", "cli"} or _number(elapsed_ms) is None:
            raise ValueError("无效的运行遥测身份或耗时")
        prep, retr, rank = (stages[stage]["output"] for stage in ("prepare", "retrieval", "rerank"))
        loop = trace.get("agent_loop") or {}
        usage = result.get("usage") or {}
        totals = loop.get("totals") or {}
        embedding = totals.get("embedding_usage") or retr.get("embedding_usage") or {}
        rerank = totals.get("rerank_usage") or rank
        tokens = {
            "embedding_tokens": _integer(embedding.get("prompt_eval_count")),
            "rerank_tokens": _integer(rerank.get("total_tokens")),
            "llm_prompt_tokens": _integer(usage.get("prompt_tokens")),
            "llm_completion_tokens": _integer(usage.get("completion_tokens")),
            "llm_total_tokens": _integer(usage.get("total_tokens")),
        }
        estimate = sum(self.rates[field] * tokens[field] / Decimal(1_000_000)
                       for field in self.rates if tokens[field] is not None)
        missing_rates = [field for field in PRICE_FIELDS if tokens[field] and field not in self.rates]
        unknown_usage = []
        if embedding.get("request_count") and tokens["embedding_tokens"] is None:
            unknown_usage.append("embedding_tokens")
        if (rerank.get("attempts") or rerank.get("batches")) and tokens["rerank_tokens"] is None:
            unknown_usage.append("rerank_tokens")
        if result.get("generation_requests"):
            unknown_usage.extend(field for field in PRICE_FIELDS[2:] if tokens[field] is None)
        raw_modes = stages["route"]["output"]
        actual = result.get("retrieval_mode_actual") or raw_modes.get("retrieval_mode_actual")
        requested = result.get("retrieval_mode_requested") or raw_modes.get("retrieval_mode_requested")
        if not actual:
            actual = retr.get("mode_actual")
        if not requested:
            requested = retr.get("mode_requested")
        followups = (current_trace_stages(child) for item in loop.get("rounds", [])
                     for child in item.get("retrieval_traces", []))
        fallback = (actual == "bm25_fallback" or stages["route"]["status"] == "fallback"
                    or rank.get("status") == "fallback" or stages["rerank"]["status"] == "fallback"
                    or any(child["route"]["status"] == "fallback" or child["rerank"]["status"] == "fallback"
                           or child["rerank"]["output"].get("status") == "fallback" for child in followups))
        bucket = prep.get("rollout_bucket")
        backend = prep.get("vector_backend")
        status = result.get("status")
        return {
            "run_id": run_id, "request_id": _safe_identifier(request_id), "entrypoint": entrypoint,
            "session_id": _safe_identifier(prep.get("session_id")),
            "kb_version_id": _safe_identifier(prep.get("kb_version_id")), "rollout_id": _safe_identifier(rollout_id),
            "rollout_bucket": bucket if bucket in _BUCKETS else "default",
            "vector_backend": backend if backend in {"faiss", "qdrant", "bm25"} else None,
            "status": status if status in _STATUS else "dry_run",
            "dry_run": bool(stages["answer"]["input"].get("dry_run")),
            "retrieval_mode_requested": requested if requested in _MODES else None,
            "retrieval_mode_actual": actual if actual in _MODES else None,
            "fallback_occurred": fallback, "agent_triggered": bool(loop.get("triggered")),
            "agent_steps": _integer(loop.get("steps_executed")) or 0,
            "total_latency_ms": round(elapsed_ms, 3),
            "stage_elapsed_ms": {name: _number(stages[name].get("elapsed_ms")) for name in STAGES},
            **tokens, "estimated_cost_cny": float(estimate), "cost_basis": "estimated_rate_card",
            "cost_rate_cny_per_million": {field: float(rate) for field, rate in self.rates.items()},
            "cost_missing_rates": missing_rates, "cost_unknown_usage": unknown_usage,
            "trace_path": _clean_feedback(str(trace_path)) if trace_path else None, "created_at": timestamp(),
        }

    def record_run(self, result, **kwargs):
        row = self.make_run(result, **kwargs)
        self._insert(row)
        return row

    def _insert(self, row):
        with self._db() as db:
            db.execute("INSERT OR IGNORE INTO runs VALUES (?,?,?,?,?,?,?)", (
                row["run_id"], row["created_at"], row["kb_version_id"], row["rollout_id"], row["rollout_bucket"],
                row["dry_run"], json.dumps(row, ensure_ascii=False, allow_nan=False)))

    def runs(self, window_hours=24, *, kb_version_id=None, rollout_id=None, rollout_bucket=None, production_only=False):
        if _number(window_hours) is None or not 0 < window_hours <= 24 * 366:
            raise ValueError("遥测时间窗口超出范围")
        since = (datetime.now(timezone.utc) - timedelta(hours=window_hours)).isoformat()
        clauses, values = ["created_at >= ?"], [since]
        for key, value in (("kb_version_id", kb_version_id), ("rollout_id", rollout_id),
                           ("rollout_bucket", rollout_bucket)):
            if value is not None:
                clauses.append(f"{key} = ?")
                values.append(value)
        if production_only:
            clauses.append("dry_run = 0")
        query = "SELECT record FROM runs WHERE " + " AND ".join(clauses) + " ORDER BY created_at,run_id"
        with self._db() as db:
            return [json.loads(row[0]) for row in db.execute(query, values)]

    def summarize(self, window_hours=24, kb_version_id=None, feedback_store=None, **scope):
        events = self.runs(window_hours, kb_version_id=kb_version_id, **scope)
        feedback = feedback_store.list() if feedback_store is not None else []
        rated = {item["run_id"] for item in feedback}
        negative = {item["run_id"] for item in feedback if item["rating"] == "negative"}
        by_version = defaultdict(list)
        for row in events:
            by_version[row["kb_version_id"] or "unmanaged"].append(row)
        return {"window_hours": window_hours, "kb_version_id": kb_version_id,
                **_aggregate(events, rated, negative),
                "by_kb_version": {key: _aggregate(rows, rated, negative) for key, rows in sorted(by_version.items())}}


def _aggregate(events, rated, negative):
    count = len(events)
    status = Counter(row["status"] for row in events)
    ids = {row["run_id"] for row in events}
    rates = {
        "error_rate": status["error"] / count if count else 0,
        "fallback_rate": sum(row["fallback_occurred"] for row in events) / count if count else 0,
        "agent_trigger_rate": sum(row["agent_triggered"] for row in events) / count if count else 0,
        "negative_feedback_rate": len(ids & negative) / len(ids & rated) if ids & rated else 0,
    }
    elapsed = [row["total_latency_ms"] for row in events]
    timing = {}
    for stage in STAGES:
        values = [row["stage_elapsed_ms"][stage] for row in events if row["stage_elapsed_ms"][stage] is not None]
        timing[stage] = {"mean": sum(values) / len(values) if values else None, "p95": percentile(values, .95)}
    return {"requests": count, "statuses": dict(status), "rated_requests": len(ids & rated),
            "negative_feedback_requests": len(ids & negative), **rates,
            "latency_ms": {f"p{p}": percentile(elapsed, p / 100) for p in (50, 95, 99)}, "stage_latency_ms": timing,
            "tokens": {field: sum(row[field] or 0 for row in events) for field in TOKEN_FIELDS},
            "estimated_cost_cny": float(sum(Decimal(str(row["estimated_cost_cny"])) for row in events)),
            "cost_basis": "estimated_rate_card",
            "incomplete_cost_runs": sum(bool(row["cost_missing_rates"] or row["cost_unknown_usage"]) for row in events)}


def evaluate_slo(summary, thresholds=None):
    policy = slo_thresholds(thresholds)
    version = summary.get("kb_version_id")
    count = summary["requests"]
    enough = count >= policy["min_samples"]
    metrics = {"error_rate": summary["error_rate"], "p95_latency_ms": summary["latency_ms"]["p95"],
               "fallback_rate": summary["fallback_rate"], "negative_feedback_rate": summary["negative_feedback_rate"],
               "window_cost_cny": summary["estimated_cost_cny"]}
    alerts = [{"metric": key, "actual": actual, "threshold": policy[f"max_{key}"],
               "severity": "breach" if enough else "warning", "kb_version_id": version}
              for key, actual in metrics.items() if actual is not None and policy[f"max_{key}"] is not None
              and actual > policy[f"max_{key}"]]
    if not enough:
        alerts.append({"metric": "min_samples", "actual": count, "threshold": policy["min_samples"],
                       "severity": "warning", "kb_version_id": version})
    if summary["incomplete_cost_runs"] and policy["max_window_cost_cny"] is not None:
        alerts.append({"metric": "incomplete_cost_runs", "actual": summary["incomplete_cost_runs"], "threshold": 0,
                       "severity": "warning", "kb_version_id": version})
    return {"status": ("breach" if any(item["severity"] == "breach" for item in alerts) else
                       "warning" if alerts else "ok"), "alerts": alerts, "thresholds": policy}
