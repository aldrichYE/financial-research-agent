"""Bind product feedback to an immutable run and track independent regression cases."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from uuid import uuid4

from financial_report_rag.pipeline_trace import PIPELINE_STAGES, _safe_snapshot, current_trace_stages

FEEDBACK_SCHEMA = "financial.feedback_item.v1"
TRIAGE_CATEGORIES = ("knowledge_gap", "wrong_answer", "data_error", "analysis_bias",
                     "product_request", "bug", "ux_issue", "invalid")
FEEDBACK_STATUSES = ("open", "triaged", "fixed", "verified_regression", "wont_fix")
ANSWER_STATUSES = ("answered", "partial", "not_found")
CASE_ARRAYS = ("expected_retrieval_tokens", "expected_values", "forbidden_values", "expected_sources")


def load_run_trace(path, run_id=None):
    """Read a Stage-8+ trace, an answer receipt, or a benchmark JSONL by run ID."""
    raw = Path(path).read_text(encoding="utf-8")
    try:
        decoded = json.loads(raw)
        rows = decoded if isinstance(decoded, list) else [decoded]
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    traces = [row.get("pipeline_trace", row) for row in rows if isinstance(row, dict)]
    selected = [trace for trace in traces if isinstance(trace, dict)
                and (trace.get("run_id") == run_id if run_id else bool(trace.get("run_id")))]
    if len(selected) != 1:
        raise ValueError("须指定唯一的 Trace 和匹配的 run_id")
    current_trace_stages(selected[0])
    return selected[0]


def pipeline_stage_hint(trace):
    stages = current_trace_stages(trace)
    hint = stages["judge"]["output"].get("failed_stage_hint")
    if hint in PIPELINE_STAGES:
        return hint
    error = stages["answer"]["output"].get("error") or {}
    stage = {"generation": "answer", "context": "truncation", "readback": "boundary"}.get(error.get("stage"),
                                                                                      error.get("stage"))
    if stage in PIPELINE_STAGES:
        return stage
    if stages["answer"]["output"].get("status") == "partial":
        return "answer"
    return None


def _now():
    return datetime.now(timezone.utc).isoformat()


def _category(value):
    if value not in TRIAGE_CATEGORIES:
        raise ValueError("无效的反馈分诊类别")
    return value


def _required_text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}不能为空")
    return value.strip()


def _clean_feedback(value):
    def scrub(item):
        if isinstance(item, dict):
            return {key: scrub(value) for key, value in item.items()}
        if isinstance(item, list):
            return [scrub(value) for value in item]
        if isinstance(item, str):
            item = re.sub(r"(?i)\b((?:[A-Z]+_)?API[_ -]?KEY\s*[:=]\s*)[^\s,;]+", r"\1[REDACTED]", item)
            return re.sub(r"\bsk-[A-Za-z0-9_-]{12,}\b", "[REDACTED]", item)
        return item
    return scrub(_safe_snapshot(value))


def _read_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _replace_rows(path, rows):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        tmp = Path(stream.name)
    tmp.replace(path)


def _find(rows, feedback_id):
    row = next((row for row in rows if row["feedback_id"] == feedback_id), None)
    if row is None:
        raise ValueError("未找到该反馈")
    return row


def _regression_case(item, expectations):
    statuses = expectations.get("expected_status", [])
    if not isinstance(statuses, list) or not statuses or any(s not in ANSWER_STATUSES for s in statuses):
        raise ValueError("回归题须明确给出合法 expected_status")
    arrays = {name: expectations.get(name, []) for name in CASE_ARRAYS}
    if any(not isinstance(value, list) for value in arrays.values()):
        raise ValueError("回归题的证据、数值和来源须为数组")
    if not all(isinstance(token, str) and token.strip() for token in arrays["expected_retrieval_tokens"]):
        raise ValueError("回归题证据关键词须为非空字符串")
    for key in ("expected_values", "expected_sources"):
        if not all(isinstance(value, dict) for value in arrays[key]):
            raise ValueError(f"{key} 须为对象数组")
    for src in arrays["expected_sources"]:
        if not isinstance(src.get("filename"), str) or not isinstance(src.get("pages"), list):
            raise ValueError("回归题预期来源须登记 filename 和 pages")
    zero = expectations.get("expect_zero_retrieval", False)
    if type(zero) is not bool:
        raise ValueError("expect_zero_retrieval 须为布尔值")
    return {"question_id": f"feedback_{item['feedback_id']}", "query": item["query"], "question_type": "auto",
            "category": expectations.get("category") or item["triage_category"], "expected_status": statuses,
            "expect_zero_retrieval": zero,
            "verification_note": _required_text(expectations.get("verification_note") or item["root_cause"]["summary"],
                                                "核验说明"), **arrays,
            **{key: expectations[key] for key in ("guard", "missing_target", "as_of_date", "expected_analysis_tokens")
               if key in expectations}}


class FeedbackStore:
    """Local JSONL journal. Serialize writers and publish each snapshot atomically."""

    def __init__(self, directory):
        self.directory = Path(directory).expanduser().resolve()
        self.log = self.directory / "feedback_log.jsonl"
        self.cases = self.directory / "regression_cases.jsonl"

    @contextmanager
    def _writer(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / ".feedback.lock").open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def submit(self, *, trace_path, run_id=None, rating, category, comment=""):
        if rating not in {"positive", "negative"}:
            raise ValueError("rating 须为 positive 或 negative")
        _category(category)
        path = Path(trace_path).expanduser().resolve(strict=True)
        if _clean_feedback(str(path)) != str(path):
            raise ValueError("Trace 路径包含凭据信息")
        trace = load_run_trace(path, run_id)
        prepare = current_trace_stages(trace)["prepare"]["output"]
        timestamp = _now()
        item = _clean_feedback({
            "schema": FEEDBACK_SCHEMA, "feedback_id": uuid4().hex, "created_at": timestamp, "updated_at": timestamp,
            "rating": rating, "triage_category": category, "user_comment": comment.strip(),
            "run_id": trace["run_id"], "question_id": trace["question_id"], "query": prepare["query"],
            "kb_version_id": trace.get("kb_version_id"),
            "index_identity_id": (prepare.get("index_identity") or {}).get("identity_id"), "trace_path": str(path),
            "pipeline_stage_hint": pipeline_stage_hint(trace), "status": "open", "root_cause": None,
            "fix_record": None, "regression_case_id": None, "verification": None,
        })
        with self._writer():
            _replace_rows(self.log, [*_read_rows(self.log), item])
        return item

    def list(self, *, status=None, category=None, stage=None):
        return [item for item in _read_rows(self.log) if (status is None or item["status"] == status)
                and (category is None or item["triage_category"] == category)
                and (stage is None or ((item.get("root_cause") or {}).get("stage") or item["pipeline_stage_hint"]) == stage)]

    def get(self, feedback_id):
        return _find(_read_rows(self.log), feedback_id)

    def _change(self, feedback_id, change):
        with self._writer():
            rows = _read_rows(self.log)
            item = _find(rows, feedback_id)
            item.update(_clean_feedback(change(item)), updated_at=_now())
            _replace_rows(self.log, rows)
            return item

    def triage(self, feedback_id, *, category, stage=None, summary, evidence_notes=""):
        _category(category)
        def change(item):
            if item["status"] not in {"open", "triaged"}:
                raise ValueError("只可分诊待处理或已分诊的反馈")
            trace = load_run_trace(item["trace_path"], item["run_id"])
            chosen = stage or pipeline_stage_hint(trace)
            if chosen not in PIPELINE_STAGES:
                raise ValueError("须选定十阶段之一作为根因阶段")
            return {"status": "triaged", "triage_category": category,
                    "root_cause": {"stage": chosen, "summary": _required_text(summary, "根因摘要"),
                                   "evidence_notes": evidence_notes}}
        return self._change(feedback_id, change)

    def mark_fixed(self, feedback_id, *, commit_or_patch, change_summary):
        def change(item):
            if item["status"] not in {"triaged", "fixed"}:
                raise ValueError("须先分诊，再登记修复")
            return {"status": "fixed", "fix_record": {"commit_or_patch": _required_text(commit_or_patch, "修复提交或补丁"),
                                                      "change_summary": _required_text(change_summary, "修复说明")},
                    "verification": None}
        return self._change(feedback_id, change)

    def promote(self, feedback_id, expectations):
        with self._writer():
            rows = _read_rows(self.log)
            item = _find(rows, feedback_id)
            if item["status"] not in {"triaged", "fixed", "verified_regression"}:
                raise ValueError("须先分诊才能导出回归题")
            trace = load_run_trace(item["trace_path"], item["run_id"])
            policy = current_trace_stages(trace)["prepare"]["output"].get("governance") or {}
            if policy.get("as_of_date") and "as_of_date" not in expectations:
                expectations = {**expectations, "as_of_date": policy["as_of_date"]}
            case = _clean_feedback(_regression_case(item, expectations))
            cases = _read_rows(self.cases)
            previous = next((row for row in cases if row["question_id"] == case["question_id"]), None)
            if previous is not None and previous != case:
                raise ValueError("该回归题已冻结，不能覆盖已登记的验收标准")
            if previous is None:
                _replace_rows(self.cases, [*cases, case])
            if item["regression_case_id"] != case["question_id"]:
                item.update(regression_case_id=case["question_id"], updated_at=_now())
                _replace_rows(self.log, rows)
            return case

    def regression_case(self, item):
        case = next((row for row in _read_rows(self.cases) if row["question_id"] == item["regression_case_id"]), None)
        if case is None:
            raise ValueError("须先导出独立回归题")
        return case

    def record_verification(self, item, verification):
        def change(current):
            if current["updated_at"] != item["updated_at"] or current["status"] not in {"fixed", "verified_regression"}:
                raise ValueError("反馈记录已变更或尚未登记修复，请重新验证")
            return {"status": "verified_regression" if verification["passed"] else "fixed",
                    "verification": {**verification, "verified_at": _now()}}
        return self._change(item["feedback_id"], change)
