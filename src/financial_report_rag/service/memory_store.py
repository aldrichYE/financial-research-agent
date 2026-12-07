"""Persist explicit preferences and verified, version-bound session bookmarks."""

from contextlib import closing, contextmanager
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
from uuid import uuid4

from ..evaluation.feedback_loop import _clean_feedback
from ..facts.query_plan import METRIC_LABELS, _ALIASES
from ..pipeline_trace import current_trace_stages
from .audit import AuditWriter


_PROFILE_ID = re.compile(r"[A-Za-z0-9_.-]{1,80}")
_DEFAULT_PROFILE = {
    "watchlist_companies": [],
    "default_statement_scope": None,
    "default_display_unit": "auto",
    "default_metrics": [],
    "explicit_notes": [],
}
_LIST_PREFERENCES = {"watchlist_companies", "default_metrics", "explicit_notes"}
_SCOPE = {"consolidated", "parent"}
_UNITS = {"auto", "yuan", "yi_yuan"}
_SCOPE_LABELS = {"合并": "consolidated", "母公司": "parent",
                 "consolidated": "consolidated", "parent": "parent"}
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_WORKING_SCHEMA = """
    CREATE TABLE IF NOT EXISTS session_constraints (
        session_id TEXT PRIMARY KEY REFERENCES sessions(session_id) ON DELETE CASCADE,
        record TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS pinned_findings (
        finding_id TEXT PRIMARY KEY,
        turn_id TEXT NOT NULL UNIQUE REFERENCES turns(turn_id) ON DELETE CASCADE,
        session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
        record TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS session_findings ON pinned_findings(session_id);
"""


def validate_profile_id(profile_id):
    if (not isinstance(profile_id, str) or not _PROFILE_ID.fullmatch(profile_id)
            or _clean_feedback(profile_id) != profile_id):
        raise ValueError("profile_id 须为 1–80 个字母、数字、下划线、点或连字符，且不得包含凭据")
    return profile_id


def _text_list(value, field):
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{field} 必须是非空文本项的列表")
    return list(dict.fromkeys(_clean_feedback(item.strip()) for item in value))


def _profile_lists(field, value):
    items = _text_list(value, field)
    if field == "explicit_notes" and (len(value) > 10 or any(len(note) > 200 for note in [*value, *items])):
        raise ValueError("explicit_notes 最多 10 条，每条最多 200 字")
    if field == "default_metrics" and not set(items) <= METRIC_LABELS.keys():
        raise ValueError("default_metrics 须使用受支持的指标代码")
    return items


def _enum(value, choices, field):
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{field} 无效")
    return value


def _validate_profile(values):
    result = {}
    for field, value in values.items():
        if field in _LIST_PREFERENCES:
            result[field] = _profile_lists(field, value)
        elif field == "default_statement_scope":
            result[field] = None if value is None else _enum(value, _SCOPE, field)
        elif field == "default_display_unit":
            result[field] = _enum(value, _UNITS, field)
        else:
            raise ValueError("未知的 profile 偏好字段")
    return result


def _list_changes(changes):
    if changes is None:
        return {}
    if not isinstance(changes, dict) or set(changes) - _LIST_PREFERENCES:
        raise ValueError("仅支持增删列表类型偏好")
    return {key: _profile_lists(key, [value] if isinstance(value, str) else value)
            for key, value in changes.items()}


class ProfileMemoryStore:
    def __init__(self, path=None):
        self.path = Path(path or os.getenv("FINANCIAL_RAG_MEMORY_DB") or "work/service/memory.sqlite").expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        except FileExistsError:
            pass
        with self._db() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS profiles (
                    profile_id TEXT PRIMARY KEY,
                    record TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
            """)

    @contextmanager
    def _db(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA secure_delete=ON")
            yield db

    @staticmethod
    def _decode(row):
        if row is None:
            return None
        return {"profile_id": row["profile_id"], **json.loads(row["record"]), "updated_at": row["updated_at"]}

    def get_profile(self, profile_id):
        with self._db() as db:
            row = db.execute("SELECT * FROM profiles WHERE profile_id=?", (validate_profile_id(profile_id),)).fetchone()
            return self._decode(row)

    @staticmethod
    def _audit_summary(record: dict | None) -> dict | None:
        if record is None:
            return None
        return {
            "watchlist_count": len(record.get("watchlist_companies") or []),
            "default_metrics": list(record.get("default_metrics") or []),
            "default_statement_scope": record.get("default_statement_scope"),
            "default_display_unit": record.get("default_display_unit"),
            "explicit_notes_count": len(record.get("explicit_notes") or []),
        }

    def upsert_profile(self, profile_id, updates=None, *, add=None, remove=None, audit_context=None, **fields):
        profile_id = validate_profile_id(profile_id)
        if updates is not None and not isinstance(updates, dict):
            raise ValueError("profile 偏好必须为对象")
        changes = _validate_profile({**(updates or {}), **fields})
        additions, removals = _list_changes(add), _list_changes(remove)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT record FROM profiles WHERE profile_id=?", (profile_id,)).fetchone()
            before = json.loads(row["record"]) if row else None
            record = {**_DEFAULT_PROFILE, **(before or {}), **changes}
            for field, removed in removals.items():
                record[field] = [value for value in record[field] if value not in removed]
            for field, added in additions.items():
                record[field] = _profile_lists(field, list(dict.fromkeys([*record[field], *added])))
            updated_at = datetime.now(timezone.utc).isoformat()
            db.execute("""
                INSERT INTO profiles VALUES (?, ?, ?)
                ON CONFLICT(profile_id) DO UPDATE SET record=excluded.record, updated_at=excluded.updated_at
            """, (profile_id, json.dumps(record, ensure_ascii=False), updated_at))
            if audit_context is not None:
                AuditWriter.write_in_transaction(
                    db,
                    category="mutation",
                    action=audit_context.get("action", "profile.upsert"),
                    status_code=audit_context.get("status_code", 200),
                    request_id=audit_context.get("request_id"),
                    actor=audit_context.get("actor", "system"),
                    method=audit_context.get("method", "PUT"),
                    path=audit_context.get("path", f"/v1/memory/profiles/{profile_id}"),
                    resource_id=profile_id,
                    before=self._audit_summary(before),
                    after=self._audit_summary(record),
                    detail=audit_context.get("detail", ""),
                )
        return {"profile_id": profile_id, **record, "updated_at": updated_at}

    def delete_profile(self, profile_id, *, audit_context=None):
        profile_id = validate_profile_id(profile_id)
        with self._db() as db:
            row = db.execute("SELECT record FROM profiles WHERE profile_id=?", (profile_id,)).fetchone()
            before = json.loads(row["record"]) if row else None
            deleted = db.execute("DELETE FROM profiles WHERE profile_id=?", (profile_id,)).rowcount == 1
            if deleted:
                AuditWriter.ensure_table(db)
                # Preserve audit trail while honoring physical erasure of forgotten profile content.
                db.execute(
                    "UPDATE audit_events SET before_json = NULL, after_json = NULL, detail = 'erased_by_forget' "
                    "WHERE resource_id = ?",
                    (profile_id,),
                )
                if audit_context is not None:
                    AuditWriter.write_in_transaction(
                        db,
                        category="mutation",
                        action=audit_context.get("action", "profile.delete"),
                        status_code=audit_context.get("status_code", 204),
                        request_id=audit_context.get("request_id"),
                        actor=audit_context.get("actor", "system"),
                        method=audit_context.get("method", "DELETE"),
                        path=audit_context.get("path", f"/v1/memory/profiles/{profile_id}"),
                        resource_id=profile_id,
                        before=self._audit_summary(before),
                        after=None,
                        detail=audit_context.get("detail", "profile_forgotten"),
                    )
            db.commit()
            if deleted:
                db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        return deleted

    def list_profiles(self):
        with self._db() as db:
            return [self._decode(row) for row in db.execute("SELECT * FROM profiles ORDER BY profile_id")]


def _optional_date(value):
    if type(value) is date:
        return value.isoformat()
    if isinstance(value, str):
        try:
            parsed = date.fromisoformat(value)
        except ValueError:
            pass
        else:
            if parsed.isoformat() == value:
                return value
    raise ValueError("as_of_date 必须为 YYYY-MM-DD")


def validate_constraints(updates):
    if not isinstance(updates, dict):
        raise ValueError("会话约束必须是对象")
    result = {}
    for field, value in updates.items():
        if field == "statement_scope":
            result[field] = None if value is None else _enum(value, _SCOPE, field)
        elif field == "display_unit":
            result[field] = None if value is None else _enum(value, _UNITS, field)
        elif field == "as_of_date":
            result[field] = None if value is None else _optional_date(value)
        elif field == "focus_companies":
            result[field] = None if value is None else _text_list(value, field)
        else:
            raise ValueError("未知的会话约束字段")
    return result


def _require_session(db, session_id):
    if not db.execute("SELECT 1 FROM sessions WHERE session_id=?", (session_id,)).fetchone():
        raise KeyError("session")


def _get_constraints(db, session_id):
    row = db.execute("SELECT record FROM session_constraints WHERE session_id=?", (session_id,)).fetchone()
    return json.loads(row["record"]) if row else {}


def _update_constraints(db, session_id, updates, *, include_before=False):
    current = _get_constraints(db, session_id)
    merged = {key: value for key, value in {**current, **validate_constraints(updates)}.items() if value is not None}
    if merged != current:
        db.execute("""
            INSERT INTO session_constraints VALUES (?, ?)
            ON CONFLICT(session_id) DO UPDATE SET record=excluded.record
        """, (session_id, json.dumps(merged, ensure_ascii=False)))
    return (current, merged) if include_before else merged


def _save_finding(db, session_id, turn, finding):
    finding_id = str(uuid4())
    record = {"finding_id": finding_id, "turn_id": turn["turn_id"], "created_at": turn["created_at"], **finding}
    db.execute("INSERT INTO pinned_findings VALUES (?, ?, ?, ?)",
               (finding_id, turn["turn_id"], session_id, json.dumps(record, ensure_ascii=False)))


class SessionWorkingMemory:
    def __init__(self, session_store):
        self.store = session_store

    def get(self, session_id):
        with self.store._db() as db:
            db.execute("BEGIN")
            _require_session(db, session_id)
            rows = db.execute("""
                SELECT f.record FROM pinned_findings f JOIN turns t USING (turn_id)
                WHERE f.session_id=? ORDER BY t.sequence
            """, (session_id,))
            return {"session_constraints": _get_constraints(db, session_id),
                    "pinned_findings": [json.loads(row["record"]) for row in rows]}

    def get_constraints(self, session_id):
        with self.store._db() as db:
            db.execute("BEGIN")
            _require_session(db, session_id)
            return _get_constraints(db, session_id)

    def get_findings(self, session_id):
        return self.get(session_id)["pinned_findings"]

    def set_constraints(self, session_id, updates=None, *, include_before=False, **fields):
        if updates is not None and not isinstance(updates, dict):
            raise ValueError("会话约束必须是对象")
        with self.store._db() as db:
            db.execute("BEGIN IMMEDIATE")
            _require_session(db, session_id)
            return _update_constraints(db, session_id, {**(updates or {}), **fields},
                                       include_before=include_before)

    def clear(self, session_id):
        with self.store._db() as db:
            db.execute("BEGIN IMMEDIATE")
            _require_session(db, session_id)
            db.execute("DELETE FROM pinned_findings WHERE session_id=?", (session_id,))
            db.execute("DELETE FROM session_constraints WHERE session_id=?", (session_id,))


def evaluate_findings(findings, current_kb_version_id, current_as_of_date):
    if isinstance(current_as_of_date, date):
        current_as_of_date = current_as_of_date.isoformat()
    evaluated = []
    for finding in findings:
        reason = None
        if not current_kb_version_id or finding.get("kb_version_id") != current_kb_version_id:
            reason = "kb_version_changed"
        elif finding.get("as_of_date") != current_as_of_date:
            reason = "as_of_date_changed"
        row = {**finding, "status": "stale" if reason else "valid", "stale_reason": reason}
        if reason:
            row.update(verified_summary=[], references=[])
        evaluated.append(row)
    return evaluated


def _physical_reference(reference):
    source, pages = reference.get("source"), reference.get("pages") or []
    if (not isinstance(source, str) or not source.lower().endswith(".pdf") or "://" in source
            or _clean_feedback(source) != source or not isinstance(pages, list)
            or not pages or any(type(page) is not int or page < 1 for page in pages)):
        return None
    return {key: reference[key] for key in ("ref_id", "doc_id", "chunk_id", "observation_id", "source", "pages")
            if reference.get(key) is not None}


def _reference_key(value):
    return f"资料{value}" if type(value) is int else value


def _labels(entries, *keys):
    return list(dict.fromkeys(value for row in entries for key in keys
                              for value in (row[key] if isinstance(row.get(key), list) else [row.get(key)])
                              if isinstance(value, str) and value.strip()))


def _summary(row, *, calculation=False):
    value_key, unit_key = ("computed_value", "result_unit") if calculation else ("value", "unit")
    value = row.get(value_key)
    if not isinstance(value, (str, int, float)) or isinstance(value, bool) or not str(value).strip():
        return None
    label = row.get("label") or METRIC_LABELS.get(row.get("metric_code")) or row.get("operation") or row.get("op")
    company = "、".join(_labels([row], "company", "companies"))
    period = row.get("period") or "–".join(map(str, row.get("periods") or []))
    unit = row.get(unit_key) or ""
    return " ".join(str(field) for field in (company, period, row.get("scope"), label, f"{value}{unit}") if field)


def make_verified_finding(result, *, as_of_date):
    """Read only signed structures from a trusted current pipeline result."""
    trace = result.get("pipeline_trace")
    kb_version = result.get("kb_version_id")
    run_id = result.get("run_id")
    if not isinstance(trace, dict) or not kb_version or not run_id:
        return None
    if (trace.get("kb_version_id"), trace.get("run_id")) != (kb_version, run_id):
        return None
    try:
        answer = current_trace_stages(trace)["answer"]["output"]
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    if (answer.get("dry_run") or not answer.get("citation_anchored") or
            answer.get("status") not in {"answered", "partial"} or result.get("status") != answer["status"]):
        return None
    references = {}
    for row in answer.get("references") or []:
        reference = _physical_reference(row)
        if reference and reference.get("ref_id"):
            references[_reference_key(reference["ref_id"])] = reference
    summary, rows, evidence = [], [], []
    for fact in answer.get("facts") or []:
        if (reference := references.get(_reference_key(fact.get("ref")))) and (line := _summary(fact)):
            summary.append(line)
            rows.append(fact)
            evidence.append(reference)
    for calculation in answer.get("calculations") or []:
        if calculation.get("status") != "verified":
            continue
        operands = [row for row in calculation.get("operands") or [] if isinstance(row, dict)]
        operand_refs = [references.get(_reference_key(row.get("ref"))) for row in operands]
        if operands and all(operand_refs) and (line := _summary(calculation, calculation=True)):
            summary.append(line)
            rows.extend([calculation, *operands])
            evidence.extend(operand_refs)
    if not summary:
        return None
    scopes = {_SCOPE_LABELS[scope] for scope in _labels(rows, "scope", "statement_scope") if scope in _SCOPE_LABELS}
    metrics = list(dict.fromkeys(_ALIASES.get(label, label)
                                for label in _labels(rows, "metric_code", "label")))
    periods = sorted({int(year) for row in rows for period in [row.get("period"), *(row.get("periods") or [])]
                      for year in _YEAR.findall(str(period))})
    if isinstance(as_of_date, date):
        as_of_date = as_of_date.isoformat()
    profile_fields = (result.get("memory_applied") or {}).get("profile_fields_applied")
    return _clean_feedback({"run_id": run_id, "kb_version_id": kb_version, "as_of_date": as_of_date,
                            **({"profile_derived": True} if profile_fields else {}),
                            "company": _labels(rows, "company", "companies"), "metrics": metrics, "periods": periods,
                            "statement_scope": next(iter(scopes)) if len(scopes) == 1 else None,
                            "observation_ids": _labels([*rows, *evidence], "observation_id"),
                            "references": list({row["ref_id"]: row for row in evidence}.values()),
                            "verified_summary": list(dict.fromkeys(summary))})
