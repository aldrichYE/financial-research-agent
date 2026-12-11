"""Persist explicit preferences and verified, version-bound session bookmarks."""

from contextlib import closing, contextmanager
from datetime import date, datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
from uuid import uuid4

from ..evaluation.feedback_loop import _clean_feedback
from ..facts.query_plan import METRIC_LABELS, _ALIASES, _METRIC
from ..generation.calculator import parse_decimal
from ..pipeline_trace import current_trace_stages
from ..retrieval.index_identity import read_index_identity, resolve_snapshot
from .audit import AuditWriter
from .query_contextualizer import _TRACKED_METRIC_RE, topic_metadata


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
_MEMORY_TYPES = tuple(_DEFAULT_PROFILE)
_PROPOSAL_STATUSES = ("pending", "confirmed", "rejected", "revoked", "deleted")
_SOURCE_KINDS = ("user_utterance", "explicit_api", "cli")
BOOKMARK_PROGRESS = ("open", "in_progress", "needs_recheck", "completed")
_BOOKMARK_JSON_FIELDS = ("companies", "periods", "metrics", "research_context", "evidence_refs", "verified_summary")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_MEMORY_SCHEMA = f"""
    CREATE TABLE IF NOT EXISTS memory_proposals (
        proposal_id TEXT PRIMARY KEY,
        profile_id TEXT NOT NULL,
        memory_type TEXT NOT NULL CHECK (memory_type IN {_MEMORY_TYPES}),
        value_json TEXT NOT NULL,
        dedupe_key TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN {_PROPOSAL_STATUSES}),
        source_kind TEXT NOT NULL CHECK (source_kind IN {_SOURCE_KINDS}),
        source_session_id TEXT,
        source_turn_id TEXT,
        source_run_id TEXT,
        source_excerpt TEXT NOT NULL DEFAULT '',
        confirmed_memory_id TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS memory_proposals_status
        ON memory_proposals(profile_id, status, updated_at DESC);
    CREATE INDEX IF NOT EXISTS memory_proposals_dedupe
        ON memory_proposals(profile_id, memory_type, dedupe_key);
    CREATE TABLE IF NOT EXISTS confirmed_memories (
        memory_id TEXT PRIMARY KEY,
        profile_id TEXT NOT NULL,
        memory_type TEXT NOT NULL CHECK (memory_type IN {_MEMORY_TYPES}),
        value_json TEXT NOT NULL,
        dedupe_key TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('active', 'revoked', 'deleted')),
        source_kind TEXT NOT NULL,
        source_proposal_id TEXT,
        source_session_id TEXT,
        source_turn_id TEXT,
        source_run_id TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS confirmed_memories_status
        ON confirmed_memories(profile_id, status, updated_at DESC);
    CREATE INDEX IF NOT EXISTS confirmed_memories_dedupe
        ON confirmed_memories(profile_id, memory_type, dedupe_key);
    CREATE TABLE IF NOT EXISTS research_bookmarks (
        bookmark_id TEXT PRIMARY KEY,
        profile_id TEXT NOT NULL,
        source_session_id TEXT,
        source_turn_id TEXT,
        source_run_id TEXT,
        title TEXT NOT NULL,
        original_query TEXT NOT NULL,
        standalone_query TEXT NOT NULL,
        companies_json TEXT NOT NULL,
        periods_json TEXT NOT NULL,
        statement_scope TEXT CHECK (statement_scope IS NULL OR statement_scope IN ('consolidated', 'parent')),
        metrics_json TEXT NOT NULL,
        as_of_date TEXT,
        kb_version_id TEXT NOT NULL,
        index_identity_id TEXT,
        research_context_json TEXT NOT NULL,
        evidence_refs_json TEXT NOT NULL,
        verified_summary_json TEXT NOT NULL,
        user_notes TEXT NOT NULL DEFAULT '',
        progress_status TEXT NOT NULL CHECK (progress_status IN {BOOKMARK_PROGRESS}),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS research_bookmarks_profile
        ON research_bookmarks(profile_id, updated_at DESC);
"""
_NOTE_INTENT = re.compile(r"(?:请记住备注|记住我的研究备注)\s*[:：]\s*(.+)", re.S)
_DEFAULT_INTENT = r"(?:以后(?:我)?都?\s*默认|记住我(?:默认|以后)(?:都?默认)?)\s*"
_SCOPE_INTENT = re.compile(_DEFAULT_INTENT + r"(?:用|按|看)\s*(母公司|单体|合并)(?:口径)?")
_UNIT_INTENT = re.compile(_DEFAULT_INTENT + r"(?:用|按|以)\s*(亿元|元)(?:为单位)?(?:展示|显示)?")
_METRIC_INTENT = re.compile(r"(?:以后(?:我)?都?\s*默认|记住我(?:重点|默认))\s*(?:看|关注)\s*(.+)")
_WATCH_INTENT = re.compile(r"(?:(?:以后(?:我)?都?|记住我)\s*关注\s*(.+)|把\s*(.+?)\s*加入(?:我的)?关注(?:列表|清单))")
_PREFERENCE_BOUNDARY = re.compile(r"[。；;！!？?\n]")
_COMPANY_SEPARATOR = re.compile(r"\s*(?:[、，,]|以及|和|与|及)\s*")
_COMPANY_NAME = re.compile(r"[\w·&()（）.\-]+(?: +[\w·&()（）.\-]+)*")
_LOOKUP_WORD = re.compile(r"(?:19|20)\d{2}年|多少|什么|哪些|是否|怎么样|对比|比较|同比|季报|年报")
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


def _memory_value(memory_type, value):
    _enum(memory_type, _MEMORY_TYPES, "memory_type")
    if memory_type in _LIST_PREFERENCES and isinstance(value, str):
        value = [value]
    normalized = _validate_profile({memory_type: value})[memory_type]
    if not normalized:
        raise ValueError(f"{memory_type} 不能为空")
    return normalized


def _preference_clause(clause):
    if match := _SCOPE_INTENT.fullmatch(clause):
        return "default_statement_scope", "consolidated" if match[1] == "合并" else "parent"
    if match := _UNIT_INTENT.fullmatch(clause):
        return "default_display_unit", "yi_yuan" if match[1] == "亿元" else "yuan"
    if _LOOKUP_WORD.search(clause):
        return None
    if match := _METRIC_INTENT.fullmatch(clause):
        return "default_metrics", [_ALIASES[item.group()] for item in _METRIC.finditer(match[1])]
    if match := _WATCH_INTENT.fullmatch(clause):
        companies = _COMPANY_SEPARATOR.split(match[1] or match[2])
        if all(_COMPANY_NAME.fullmatch(company) for company in companies):
            return "watchlist_companies", companies
    return None


def extract_memory_proposals(user_query: str) -> list[dict]:
    """Extract opt-in preferences from the original user text, without QA context."""
    remaining = user_query.strip()
    proposals = []
    while remaining:
        if note := _NOTE_INTENT.fullmatch(remaining):
            candidate = "explicit_notes", note[1].strip()
            remaining = ""
        else:
            boundary = _PREFERENCE_BOUNDARY.search(remaining)
            if boundary is None:
                clause, remaining = remaining, ""
            else:
                if boundary[0] in {"？", "?"}:
                    break
                clause, remaining = remaining[:boundary.start()], remaining[boundary.end():]
            candidate = _preference_clause(clause.strip())
            remaining = remaining.strip()
            if candidate is None:
                break
        try:
            memory_type, value = candidate
            value = _memory_value(memory_type, value)
        except ValueError:
            continue
        proposals.append({"memory_type": memory_type, "value": value})
    return proposals


def _encode_memory(memory_type, value):
    value_json = json.dumps(_memory_value(memory_type, value), ensure_ascii=False, separators=(",", ":"))
    key = sha256(f"{memory_type}:{value_json}".encode()).hexdigest()
    return value_json, key


def _decode_memory(row):
    if row is None:
        return None
    record = dict(row)
    record["value"] = json.loads(record.pop("value_json"))
    return record


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _bookmark_text(value, field, limit=None, *, allow_empty=False):
    if not isinstance(value, str) or (limit is not None and len(value) > limit):
        raise ValueError(f"{field} 文本无效")
    cleaned = _clean_feedback(value.strip())
    if not allow_empty and not cleaned:
        raise ValueError(f"{field} 不能为空")
    if limit is not None and len(cleaned) > limit:
        raise ValueError(f"{field} 文本过长")
    return cleaned


def _bookmark_evidence(evidence_refs):
    if not isinstance(evidence_refs, list):
        raise ValueError("evidence_refs 必须是列表")
    refs = []
    for ref in evidence_refs:
        reference = _physical_reference(ref) if isinstance(ref, dict) else None
        if reference is None or any(
                not isinstance(value, str) or not value.strip()
                for key, value in reference.items() if key not in {"source", "pages", "ref_id"}
        ):
            raise ValueError("evidence_refs 必须引用实体 PDF 与物理页码")
        if "ref_id" in reference and not (type(reference["ref_id"]) is int or
                                          isinstance(reference["ref_id"], str) and reference["ref_id"].strip()):
            raise ValueError("evidence_refs 的 ref_id 无效")
        if "source_sha256" in ref:
            digest = ref["source_sha256"]
            if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
                raise ValueError("evidence_refs 的 source_sha256 须为 64 位十六进制字符串")
            reference["source_sha256"] = digest
        refs.append(_clean_feedback(reference))
    return refs


def _bookmark_context(value):
    if not isinstance(value, dict):
        raise ValueError("research_context 必须是 JSON 对象")
    try:
        return _clean_feedback(json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False)))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("research_context 必须是 JSON 对象") from exc


def _decode_bookmark(row):
    bookmark = dict(row)
    for field in _BOOKMARK_JSON_FIELDS:
        bookmark[field] = json.loads(bookmark.pop(f"{field}_json"))
    return bookmark


def bookmark_audit_summary(bookmark):
    return {key: bookmark[key] for key in ("bookmark_id", "kb_version_id", "progress_status")} | {
        "evidence_count": len(bookmark["evidence_refs"]),
    }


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
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS profiles (
                    profile_id TEXT PRIMARY KEY,
                    record TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
            """ + _MEMORY_SCHEMA + "COMMIT;")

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
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT record FROM profiles WHERE profile_id=?", (profile_id,)).fetchone()
            counts = {
                "profiles": db.execute("DELETE FROM profiles WHERE profile_id=?", (profile_id,)).rowcount,
                "proposals": db.execute("DELETE FROM memory_proposals WHERE profile_id=?", (profile_id,)).rowcount,
                "memories": db.execute("DELETE FROM confirmed_memories WHERE profile_id=?", (profile_id,)).rowcount,
                "bookmarks": db.execute("DELETE FROM research_bookmarks WHERE profile_id=?", (profile_id,)).rowcount,
            }
            deleted = any(counts.values())
            audit_exists = db.execute(
                "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='audit_events'"
            ).fetchone()
            if deleted or audit_exists:
                AuditWriter.ensure_table(db)
                db.execute(
                    "UPDATE audit_events SET before_json = NULL, after_json = NULL, detail = 'erased_by_forget' "
                    "WHERE resource_id = ?",
                    (profile_id,),
                )
            if deleted and audit_context is not None:
                AuditWriter.write_in_transaction(
                    db, category="mutation", action=audit_context.get("action", "profile.delete"),
                    status_code=audit_context.get("status_code", 204), request_id=audit_context.get("request_id"),
                    actor=audit_context.get("actor", "system"), method=audit_context.get("method", "DELETE"),
                    path=audit_context.get("path", f"/v1/memory/profiles/{profile_id}"), resource_id=profile_id,
                    before=self._audit_summary(json.loads(row["record"])) if row else counts,
                    detail=audit_context.get("detail", "profile_forgotten"),
                )
            self._checkpoint(db)
        return deleted

    def list_profiles(self):
        with self._db() as db:
            return [self._decode(row) for row in db.execute("SELECT * FROM profiles ORDER BY profile_id")]

    def create_bookmark(self, profile_id, *, title, original_query, standalone_query=None, companies=(),
                        periods=(), statement_scope=None, metrics=(), as_of_date=None, kb_version_id,
                        index_identity_id=None, research_context=None, evidence_refs=(), verified_summary=(),
                        user_notes="", progress_status="open", source_session_id=None, source_turn_id=None,
                        source_run_id=None, audit_context=None) -> dict:
        profile_id = validate_profile_id(profile_id)
        title = _bookmark_text(title, "title", 160)
        original_query = _bookmark_text(original_query, "original_query", 4000)
        standalone_query = (original_query if standalone_query is None
                            else _bookmark_text(standalone_query, "standalone_query", 4000))
        kb_version = _bookmark_text(kb_version_id, "kb_version_id", 80)
        if not _PROFILE_ID.fullmatch(kb_version):
            raise ValueError("kb_version_id 无效")
        if statement_scope is not None:
            _enum(statement_scope, _SCOPE, "statement_scope")
        as_of_date = None if as_of_date is None else _optional_date(as_of_date)
        user_notes = _bookmark_text(user_notes, "user_notes", 2000, allow_empty=True)
        progress_status = _enum(progress_status, BOOKMARK_PROGRESS, "progress_status")
        periods = [] if periods == () else periods
        if not isinstance(periods, list) or any(type(year) is not int or not 2000 <= year <= 2099 for year in periods):
            raise ValueError("periods 必须是 2000–2099 年的整数列表")
        verified_summary = [] if verified_summary == () else verified_summary
        if not isinstance(verified_summary, list):
            raise ValueError("verified_summary 必须是文本列表")
        optional_ids = {
            field: _bookmark_text(value, field) if value is not None else None
            for field, value in (
                ("index_identity_id", index_identity_id), ("source_session_id", source_session_id),
                ("source_turn_id", source_turn_id), ("source_run_id", source_run_id),
            )
        }
        now = _utc_now()
        bookmark = {
            "bookmark_id": str(uuid4()), "profile_id": profile_id, **optional_ids,
            "title": title, "original_query": original_query, "standalone_query": standalone_query,
            "companies": _text_list([] if companies == () else companies, "companies"),
            "periods": sorted(set(periods)), "statement_scope": statement_scope,
            "metrics": _text_list([] if metrics == () else metrics, "metrics"),
            "as_of_date": as_of_date, "kb_version_id": kb_version,
            "research_context": _bookmark_context({} if research_context is None else research_context),
            "evidence_refs": _bookmark_evidence([] if evidence_refs == () else evidence_refs),
            "verified_summary": [_bookmark_text(item, "verified_summary", allow_empty=True) for item in verified_summary],
            "user_notes": user_notes, "progress_status": progress_status, "created_at": now, "updated_at": now,
        }
        insert = bookmark.copy()
        for field in _BOOKMARK_JSON_FIELDS:
            insert[f"{field}_json"] = json.dumps(insert.pop(field), ensure_ascii=False, allow_nan=False)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""
                INSERT INTO research_bookmarks (
                    bookmark_id, profile_id, source_session_id, source_turn_id, source_run_id, title,
                    original_query, standalone_query, companies_json, periods_json, statement_scope, metrics_json,
                    as_of_date, kb_version_id, index_identity_id, research_context_json, evidence_refs_json,
                    verified_summary_json, user_notes, progress_status, created_at, updated_at
                ) VALUES (
                    :bookmark_id, :profile_id, :source_session_id, :source_turn_id, :source_run_id, :title,
                    :original_query, :standalone_query, :companies_json, :periods_json, :statement_scope, :metrics_json,
                    :as_of_date, :kb_version_id, :index_identity_id, :research_context_json, :evidence_refs_json,
                    :verified_summary_json, :user_notes, :progress_status, :created_at, :updated_at
                )
            """, insert)
            self._audit_lifecycle(db, profile_id, {"status_code": 201, **(audit_context or {})}, "bookmark.create",
                                  after=bookmark_audit_summary(bookmark))
        return bookmark

    def list_bookmarks(self, profile_id, *, progress_status=None) -> list[dict]:
        profile_id = validate_profile_id(profile_id)
        query = "SELECT * FROM research_bookmarks WHERE profile_id=?"
        params = (profile_id,)
        if progress_status is not None:
            query += " AND progress_status=?"
            params += (_enum(progress_status, BOOKMARK_PROGRESS, "progress_status"),)
        with self._db() as db:
            rows = db.execute(query + " ORDER BY updated_at DESC, bookmark_id", params)
            return [_decode_bookmark(row) for row in rows]

    @staticmethod
    def _bookmark_row(db, profile_id, bookmark_id):
        row = db.execute("SELECT * FROM research_bookmarks WHERE profile_id=? AND bookmark_id=?",
                         (profile_id, bookmark_id)).fetchone()
        if row is None:
            raise KeyError("not_found")
        return _decode_bookmark(row)

    def get_bookmark(self, profile_id, bookmark_id) -> dict | None:
        profile_id = validate_profile_id(profile_id)
        with self._db() as db:
            return self._bookmark_row(db, profile_id, bookmark_id)

    def update_bookmark(self, profile_id, bookmark_id, *, title=..., user_notes=..., progress_status=...,
                        audit_context=None) -> dict:
        profile_id = validate_profile_id(profile_id)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            before = self._bookmark_row(db, profile_id, bookmark_id)
            updated = {
                **before, "updated_at": _utc_now(),
                "title": before["title"] if title is ... else _bookmark_text(title, "title", 160),
                "user_notes": (before["user_notes"] if user_notes is ...
                               else _bookmark_text(user_notes, "user_notes", 2000, allow_empty=True)),
                "progress_status": (before["progress_status"] if progress_status is ...
                                    else _enum(progress_status, BOOKMARK_PROGRESS, "progress_status")),
            }
            db.execute("""
                UPDATE research_bookmarks
                SET title=:title, user_notes=:user_notes, progress_status=:progress_status, updated_at=:updated_at
                WHERE profile_id=:profile_id AND bookmark_id=:bookmark_id
            """, updated)
            self._audit_lifecycle(db, profile_id, audit_context or {}, "bookmark.update",
                                  before=bookmark_audit_summary(before), after=bookmark_audit_summary(updated))
        return updated

    def delete_bookmark(self, profile_id, bookmark_id, *, audit_context=None) -> bool:
        profile_id = validate_profile_id(profile_id)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            before = self._bookmark_row(db, profile_id, bookmark_id)
            db.execute("DELETE FROM research_bookmarks WHERE profile_id=? AND bookmark_id=?",
                       (profile_id, bookmark_id))
            self._audit_lifecycle(db, profile_id, {"status_code": 204, **(audit_context or {})}, "bookmark.delete",
                                  before=bookmark_audit_summary(before))
            self._checkpoint(db)
        return True

    @staticmethod
    def _checkpoint(db):
        db.commit()
        busy, _, _ = db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if busy:
            raise sqlite3.OperationalError("memory WAL checkpoint could not truncate")

    @staticmethod
    def _audit_lifecycle(db, profile_id, audit_context, action, *, before=None, after=None):
        if audit_context is None:
            return
        AuditWriter.write_in_transaction(
            db, category="mutation", action=action,
            status_code=audit_context.get("status_code", 200), request_id=audit_context.get("request_id"),
            actor=audit_context.get("actor", "system"), method=audit_context.get("method", "POST"),
            path=audit_context.get("path", f"/v1/memory/profiles/{profile_id}"), resource_id=profile_id,
            before=before, after=after,
        )

    @staticmethod
    def _lifecycle_summary(record):
        return {key: record[key] for key in ("proposal_id", "memory_id", "memory_type", "status", "source_kind")
                if key in record.keys()}

    @staticmethod
    def _active_match(db, profile_id, memory_type, key):
        return db.execute("""
            SELECT * FROM confirmed_memories
            WHERE profile_id=? AND memory_type=? AND dedupe_key=? AND status='active'
        """, (profile_id, memory_type, key)).fetchone()

    def propose_memory(self, profile_id, *, memory_type, value, source_kind="explicit_api", source_session_id=None,
                       source_turn_id=None, source_run_id=None, source_excerpt="", audit_context=None):
        profile_id = validate_profile_id(profile_id)
        _enum(source_kind, _SOURCE_KINDS, "source_kind")
        value_json, key = _encode_memory(memory_type, value)
        sources = _clean_feedback([source_session_id, source_turn_id, source_run_id, source_excerpt])
        if any(source is not None and not isinstance(source, str) for source in sources[:3]):
            raise ValueError("来源 ID 必须是文本")
        if not isinstance(sources[3], str):
            raise ValueError("来源摘录必须是文本")
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            pending = db.execute("""
                SELECT * FROM memory_proposals
                WHERE profile_id=? AND memory_type=? AND dedupe_key=? AND status='pending'
            """, (profile_id, memory_type, key)).fetchone()
            deduplicated = pending is not None
            if not deduplicated:
                active = self._active_match(db, profile_id, memory_type, key)
                if active is not None:
                    self._audit_lifecycle(db, profile_id, audit_context, "memory.propose", after={
                        **self._lifecycle_summary(active), "status": "already_active",
                    })
                    return {"status": "already_active", "memory_id": active["memory_id"], "proposal": None}
                now, proposal_id = _utc_now(), str(uuid4())
                pending = db.execute("""
                    INSERT INTO memory_proposals (
                        proposal_id, profile_id, memory_type, value_json, dedupe_key, status,
                        source_kind, source_session_id, source_turn_id, source_run_id, source_excerpt, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?) RETURNING *
                """, (proposal_id, profile_id, memory_type, value_json, key, source_kind, *sources[:3],
                      sources[3][:200], now, now)).fetchone()
            proposal = _decode_memory(pending)
            self._audit_lifecycle(db, profile_id, audit_context, "memory.propose",
                                  after={**self._lifecycle_summary(proposal), "deduplicated": deduplicated})
            return {**proposal, "deduplicated": deduplicated}

    @staticmethod
    def _proposal_row(db, profile_id, proposal_id):
        return db.execute("SELECT * FROM memory_proposals WHERE proposal_id=? AND profile_id=?",
                          (proposal_id, profile_id)).fetchone()

    @staticmethod
    def _memory_row(db, profile_id, memory_id):
        return db.execute("SELECT * FROM confirmed_memories WHERE memory_id=? AND profile_id=?",
                          (memory_id, profile_id)).fetchone()

    def list_proposals(self, profile_id, *, status=None):
        profile_id = validate_profile_id(profile_id)
        if status is not None:
            _enum(status, _PROPOSAL_STATUSES, "status")
        with self._db() as db:
            return [_decode_memory(row) for row in db.execute("""
                SELECT * FROM memory_proposals WHERE profile_id=? AND (? IS NULL OR status=?)
                ORDER BY updated_at DESC, proposal_id ASC
            """, (profile_id, status, status))]

    def get_proposal(self, profile_id, proposal_id):
        profile_id = validate_profile_id(profile_id)
        with self._db() as db:
            return _decode_memory(self._proposal_row(db, profile_id, proposal_id))

    def confirm_proposal(self, profile_id, proposal_id, *, audit_context=None):
        profile_id = validate_profile_id(profile_id)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            proposal = self._proposal_row(db, profile_id, proposal_id)
            if proposal is None:
                raise KeyError("proposal")
            if proposal["status"] == "confirmed" and proposal["confirmed_memory_id"]:
                memory = self._memory_row(db, profile_id, proposal["confirmed_memory_id"])
                return {"proposal": _decode_memory(proposal), "memory": _decode_memory(memory), "idempotent": True}
            if proposal["status"] in {"rejected", "deleted"}:
                raise ValueError("已拒绝或已删除的提议不能直接确认")
            if proposal["status"] != "pending":
                raise ValueError("仅待确认的提议可以确认")
            now = _utc_now()
            memory = self._active_match(db, profile_id, proposal["memory_type"], proposal["dedupe_key"])
            if memory is None:
                memory = db.execute("""
                    INSERT INTO confirmed_memories (
                        memory_id, profile_id, memory_type, value_json, dedupe_key, status, source_kind,
                        source_proposal_id, source_session_id, source_turn_id, source_run_id, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?) RETURNING *
                """, (str(uuid4()), profile_id, proposal["memory_type"], proposal["value_json"], proposal["dedupe_key"],
                      proposal["source_kind"], proposal_id, proposal["source_session_id"], proposal["source_turn_id"],
                      proposal["source_run_id"], now, now)).fetchone()
            confirmed = db.execute("""
                UPDATE memory_proposals SET status='confirmed', confirmed_memory_id=?, updated_at=?
                WHERE proposal_id=? AND profile_id=? RETURNING *
            """, (memory["memory_id"], now, proposal_id, profile_id)).fetchone()
            self._audit_lifecycle(db, profile_id, audit_context, "memory.confirm",
                                  before=self._lifecycle_summary(proposal),
                                  after={**self._lifecycle_summary(confirmed), "memory_id": memory["memory_id"]})
            return {"proposal": _decode_memory(confirmed), "memory": _decode_memory(memory), "idempotent": False}

    def reject_proposal(self, profile_id, proposal_id, *, audit_context=None):
        profile_id = validate_profile_id(profile_id)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            proposal = self._proposal_row(db, profile_id, proposal_id)
            if proposal is None:
                raise KeyError("proposal")
            if proposal["status"] == "rejected":
                return {**_decode_memory(proposal), "idempotent": True}
            if proposal["status"] != "pending":
                raise ValueError("仅待确认的提议可以拒绝")
            rejected = db.execute("""
                UPDATE memory_proposals SET status='rejected', updated_at=?
                WHERE proposal_id=? AND profile_id=? RETURNING *
            """, (_utc_now(), proposal_id, profile_id)).fetchone()
            self._audit_lifecycle(db, profile_id, audit_context, "memory.reject",
                                  before=self._lifecycle_summary(proposal), after=self._lifecycle_summary(rejected))
            return {**_decode_memory(rejected), "idempotent": False}

    def list_memories(self, profile_id, *, status="active"):
        profile_id = validate_profile_id(profile_id)
        _enum(status, ("active", "revoked", "all"), "status")
        with self._db() as db:
            return [_decode_memory(row) for row in db.execute("""
                SELECT * FROM confirmed_memories WHERE profile_id=? AND (?='all' OR status=?)
                ORDER BY updated_at DESC, memory_id ASC
            """, (profile_id, status, status))]

    def get_memory(self, profile_id, memory_id):
        profile_id = validate_profile_id(profile_id)
        with self._db() as db:
            return _decode_memory(self._memory_row(db, profile_id, memory_id))

    def update_memory(self, profile_id, memory_id, *, value, audit_context=None):
        profile_id = validate_profile_id(profile_id)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            memory = self._memory_row(db, profile_id, memory_id)
            if memory is None:
                raise KeyError("not_found")
            if memory["status"] != "active":
                raise ValueError("仅生效的记忆可以更新")
            value_json, key = _encode_memory(memory["memory_type"], value)
            duplicate = self._active_match(db, profile_id, memory["memory_type"], key)
            if duplicate is not None and duplicate["memory_id"] != memory_id:
                raise ValueError("已有相同的生效记忆")
            updated = db.execute("""
                UPDATE confirmed_memories SET value_json=?, dedupe_key=?, updated_at=?
                WHERE memory_id=? AND profile_id=? RETURNING *
            """, (value_json, key, _utc_now(), memory_id, profile_id)).fetchone()
            self._audit_lifecycle(db, profile_id, audit_context, "memory.update",
                                  before=self._lifecycle_summary(memory), after=self._lifecycle_summary(updated))
            return _decode_memory(updated)

    def revoke_memory(self, profile_id, memory_id, *, audit_context=None):
        profile_id = validate_profile_id(profile_id)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            memory = self._memory_row(db, profile_id, memory_id)
            if memory is None:
                raise KeyError("not_found")
            if memory["status"] == "revoked":
                return {**_decode_memory(memory), "idempotent": True}
            if memory["status"] != "active":
                raise ValueError("仅生效的记忆可以撤销")
            now = _utc_now()
            revoked = db.execute("""
                UPDATE confirmed_memories SET status='revoked', updated_at=?
                WHERE memory_id=? AND profile_id=? RETURNING *
            """, (now, memory_id, profile_id)).fetchone()
            db.execute("""
                UPDATE memory_proposals SET status='revoked', updated_at=?
                WHERE profile_id=? AND confirmed_memory_id=? AND status='confirmed'
            """, (now, profile_id, memory_id))
            self._audit_lifecycle(db, profile_id, audit_context, "memory.revoke",
                                  before=self._lifecycle_summary(memory), after=self._lifecycle_summary(revoked))
            return {**_decode_memory(revoked), "idempotent": False}

    def delete_memory(self, profile_id, memory_id, *, audit_context=None):
        profile_id = validate_profile_id(profile_id)
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            deleted = db.execute("DELETE FROM confirmed_memories WHERE memory_id=? AND profile_id=? RETURNING *",
                                 (memory_id, profile_id)).fetchone()
            if deleted is None:
                # A prior delete may have committed while a reader held the WAL open.
                tombstone = db.execute("""
                    SELECT 1 FROM memory_proposals
                    WHERE profile_id=? AND confirmed_memory_id=? AND status='deleted'
                """, (profile_id, memory_id)).fetchone()
                if tombstone is None:
                    raise KeyError("not_found")
                self._checkpoint(db)
                return True
            db.execute("""
                UPDATE memory_proposals SET status='deleted', value_json='null', source_excerpt='',
                    dedupe_key='', updated_at=?
                WHERE profile_id=? AND confirmed_memory_id=?
            """, (_utc_now(), profile_id, memory_id))
            self._audit_lifecycle(db, profile_id, audit_context, "memory.delete",
                                  before=self._lifecycle_summary(deleted), after={"status": "deleted"})
            self._checkpoint(db)
        return True

    def get_effective_profile(self, profile_id):
        profile_id = validate_profile_id(profile_id)
        with self._db() as db:
            db.execute("BEGIN")
            base = self._decode(db.execute("SELECT * FROM profiles WHERE profile_id=?", (profile_id,)).fetchone())
            memories = db.execute("""
                SELECT memory_type, value_json, updated_at FROM confirmed_memories
                WHERE profile_id=? AND status='active' ORDER BY updated_at ASC, memory_id ASC
            """, (profile_id,)).fetchall()
        if base is None and not memories:
            return None
        profile = {**_DEFAULT_PROFILE, **(base or {}), "profile_id": profile_id}
        for row in memories:
            field, value = row["memory_type"], json.loads(row["value_json"])
            if field in _LIST_PREFERENCES:
                value = list(dict.fromkeys([*profile[field], *value]))
            profile[field] = value
        if memories:
            profile["updated_at"] = max(profile.get("updated_at", ""), memories[-1]["updated_at"])
        return profile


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
            row.update(verified_summary=[], references=[], payload={})
        evaluated.append(row)
    return evaluated


def _catalog_by_id(catalog):
    if isinstance(catalog, list):
        return {doc["doc_id"]: doc for doc in catalog if doc.get("doc_id")}
    return {} if catalog is None else catalog


def evaluate_bookmark(bookmark: dict, *, current_kb_version_id: str | None,
                      current_as_of_date: str | date | None = None, current_catalog: dict | list | None = None) -> dict:
    cutoff = None if current_as_of_date is None else _optional_date(current_as_of_date)
    reasons = []
    if not current_kb_version_id or bookmark["kb_version_id"] != current_kb_version_id:
        reasons.append("kb_version_changed")
    if bookmark.get("as_of_date") != cutoff:
        reasons.append("as_of_date_changed")
    if current_catalog is not None:
        catalog = _catalog_by_id(current_catalog)
        superseded = set()
        for doc_id, doc in catalog.items():
            if doc.get("status") == "active":
                links = doc.get("supersedes_doc_id") or []
                superseded.update(old for old in ([links] if isinstance(links, str) else links) if old != doc_id)
        for ref in bookmark["evidence_refs"]:
            if not (doc_id := ref.get("doc_id")):
                continue
            doc = catalog.get(doc_id)
            if doc is None or doc.get("status") != "active":
                reasons.append("source_doc_missing_or_deprecated")
            if doc_id in superseded:
                reasons.append("source_doc_superseded")
            if doc is not None and ref.get("source_sha256") and ref["source_sha256"] != doc.get("source_sha256"):
                reasons.append("source_sha256_changed")
    return {**bookmark, "freshness_status": "stale" if reasons else "valid",
            "stale_reasons": list(dict.fromkeys(reasons)), "requires_reverification": bool(reasons),
            "historical_snapshot_only": True}


def restore_bookmark_to_session(profile_store, session_working_memory, *, profile_id, bookmark_id, target_session_id,
                                current_kb_version_id, current_as_of_date=None, current_catalog=None,
                                audit_context=None) -> dict:
    try:
        bookmark = profile_store.get_bookmark(profile_id, bookmark_id)
    except KeyError as exc:
        raise KeyError("bookmark") from exc
    if bookmark is None:
        raise KeyError("bookmark")
    session_working_memory.get_constraints(target_session_id)
    evaluated = evaluate_bookmark(bookmark, current_kb_version_id=current_kb_version_id,
                                  current_as_of_date=current_as_of_date, current_catalog=current_catalog)
    constraints = {field: bookmark[key] for field, key in (
        ("focus_companies", "companies"), ("statement_scope", "statement_scope"), ("as_of_date", "as_of_date"),
    ) if bookmark.get(key)}
    display_unit = bookmark["research_context"].get("display_unit")
    if isinstance(display_unit, str) and display_unit in _UNITS:
        constraints["display_unit"] = display_unit
    applied = session_working_memory.set_constraints(target_session_id, constraints)
    if audit_context is not None:
        with profile_store._db() as db:
            db.execute("BEGIN IMMEDIATE")
            profile_store._audit_lifecycle(db, profile_id, audit_context, "bookmark.restore",
                                           after=bookmark_audit_summary(bookmark))
    return {"action": "restore_scene", "reverified": False, "historical_snapshot_only": True,
            "target_session_id": target_session_id, "restored_constraints": applied, "bookmark": evaluated}


def resolve_bookmark_snapshot(index_dir, kb_version=None):
    """Read the published catalog for one pinned snapshot without opening a retriever."""
    selected = Path(index_dir).expanduser().resolve()
    if kb_version is not None and selected.parent.name == "snapshots":
        _, kb_root, _ = resolve_snapshot(selected)
        selected = kb_root or selected
    directory, root, version = resolve_snapshot(selected, kb_version)
    path = directory / "catalog.json"
    catalog = json.loads(path.read_text(encoding="utf-8")) if version or path.is_file() else None
    return (directory, root, version), catalog


def _with_source_sha256(refs, catalog):
    documents = _catalog_by_id(catalog)
    return [{**ref, **({"source_sha256": digest} if (
        digest := documents.get(ref.get("doc_id"), {}).get("source_sha256")
    ) else {})} for ref in refs]


def bookmark_source_fields(session_working_memory, *, session_id, run_id, index_dir):
    """Hydrate trustworthy evidence and query fields from a single saved run."""
    session = session_working_memory.store.get_session(session_id)
    if session is None:
        raise KeyError("session")
    turn = next((row for row in reversed(session["turns"]) if row.get("run_id") == run_id), None)
    board = session_working_memory.get(session_id)
    finding = next((row for row in board["pinned_findings"] if turn and row["turn_id"] == turn["turn_id"]
                    and row.get("run_id") == run_id and row["kb_version_id"] == turn["kb_version_id"]), None)
    if finding is None:
        raise KeyError("finding")
    resolved, catalog = resolve_bookmark_snapshot(index_dir, finding["kb_version_id"])
    identity = read_index_identity(index_dir, _resolved=resolved)
    context = {"session_constraints": board["session_constraints"]}
    context.update({key: finding[key] for key in ("finding_type", "topic", "payload") if key in finding})
    if unit := board["session_constraints"].get("display_unit"):
        context["display_unit"] = unit
    return {
        "source_session_id": session_id, "source_turn_id": turn["turn_id"], "source_run_id": run_id,
        "original_query": turn["original_query"], "standalone_query": turn["standalone_query"],
        "companies": finding["company"], "periods": finding["periods"], "metrics": finding["metrics"],
        "statement_scope": finding["statement_scope"], "as_of_date": finding["as_of_date"],
        "kb_version_id": finding["kb_version_id"], "index_identity_id": identity["identity_id"],
        "research_context": context, "evidence_refs": _with_source_sha256(finding["references"], catalog),
        "verified_summary": finding["verified_summary"],
    }


def bookmark_verification_receipt(bookmark, result, *, finding, catalog):
    def evidence_keys(refs):
        return {(ref.get("doc_id") or ref["source"], tuple(ref["pages"]), ref.get("observation_id"),
                 ref.get("source_sha256")) for ref in refs}

    if result.get("status") == "dry_run":
        changed = False
    elif finding is None:
        changed = bool(bookmark.get("verified_summary") or bookmark.get("evidence_refs"))
    else:
        changed = (
            set(finding["verified_summary"]) != set(bookmark["verified_summary"])
            or evidence_keys(_with_source_sha256(finding["references"], catalog))
            != evidence_keys(bookmark["evidence_refs"])
        )
    return {"action": "reverify_evidence", "reverified": True, "request_id": result["request_id"],
            "bookmark_id": bookmark["bookmark_id"], "historical_bookmark": bookmark,
            "verification_result": result, "changed_from_snapshot": changed}


def _physical_reference(reference):
    if not isinstance(reference, dict):
        return None
    source, pages = reference.get("source"), reference.get("pages") or []
    if (not isinstance(source, str) or not source.lower().endswith(".pdf") or "://" in source
            or _clean_feedback(source) != source or not isinstance(pages, list)
            or not pages or any(type(page) is not int or page < 1 for page in pages)):
        return None
    return {key: reference[key] for key in ("ref_id", "doc_id", "chunk_id", "observation_id", "source", "pages")
            if reference.get(key) is not None}


def _reference_key(value):
    return f"资料{value}" if type(value) is int else value if isinstance(value, str) else None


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


def _reference_slots(evidence, documents):
    """Resolve only metadata attached to the physical PDFs actually cited."""
    companies, periods = [], []
    for ref in evidence:
        matches = [doc for doc in documents
                   if (doc.get("doc_id") == ref["doc_id"] if ref.get("doc_id")
                       else ref["source"] in (doc.get("sources") or ()))]
        if len(matches) != 1:
            return [], []
        doc = matches[0]
        owners = _labels([doc], "companies", "company")
        if len(owners) != 1:
            return [], []
        companies.extend(owners)
        spans = doc.get("periods") or []
        report_period = doc.get("report_period") or {}
        end = spans[0][1] if len(spans) == 1 and len(spans[0]) == 2 else report_period.get("end")
        if isinstance(end, str) and re.fullmatch(r"20\d{2}-\d{2}-\d{2}", end):
            try:
                periods.append(date.fromisoformat(end).year)
            except ValueError:
                pass
    return list(dict.fromkeys(companies)), sorted(set(periods)) if len(periods) == len(evidence) else []


def _payload_references(references):
    return [{key: ref[key] for key in ("ref_id", "pages")} for ref in references]


def _analysis_points(answer, references, documents):
    for ordinal, item in enumerate(answer.get("analysis") or (), start=1):
        if not isinstance(item, dict) or item.get("kind") not in {"source_fact", "inference"}:
            continue
        point, refs, quotes = item.get("point"), item.get("refs"), item.get("quotes")
        if (not isinstance(point, str) or not point.strip() or not isinstance(refs, list) or not refs
                or not isinstance(quotes, list) or len(refs) != len(quotes)
                or not all(isinstance(quote, str) and quote.strip() for quote in quotes)):
            continue
        evidence = [references.get(key) for key in dict.fromkeys(map(_reference_key, refs))]
        if not all(evidence):
            continue
        companies, periods = _reference_slots(evidence, documents)
        yield ({"ordinal": ordinal, "text": " ".join(point.split())[:1000], "kind": item["kind"],
                "references": _payload_references(evidence), "company": companies, "periods": periods}, evidence)


def _numeric_fact(fact):
    try:
        parse_decimal(str(fact.get("value", "")))
    except ValueError:
        return False
    return True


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
        stages = current_trace_stages(trace)
        answer_node = stages["answer"]
        answer = answer_node["output"]
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    if (answer_node.get("version") in {"answer.session_recap.v1", "answer.session_constraint.v1"}
            or answer.get("dry_run") is not False or answer.get("citation_anchored") is not True or
            answer.get("status") not in {"answered", "partial"} or result.get("status") != answer["status"]):
        return None
    prepare = stages["prepare"].get("output") or {}
    documents = (prepare.get("coverage") or {}).get("documents") or []
    references = {}
    for row in answer.get("references") or []:
        reference = _physical_reference(row)
        if isinstance(row, dict) and (key := _reference_key(row.get("ref_id"))):
            references[key] = reference if key not in references or references[key] == reference else None
    summary, rows, evidence = [], [], []
    payload = {"facts": [], "calculations": [], "points": []}
    for fact in answer.get("facts") or []:
        if (reference := references.get(_reference_key(fact.get("ref")))) and (line := _summary(fact)):
            summary.append(line)
            rows.append(fact)
            evidence.append(reference)
            payload["facts"].append({"summary": line, "references": _payload_references([reference])})
    for calculation in answer.get("calculations") or []:
        if calculation.get("status") != "verified":
            continue
        operands = [row for row in calculation.get("operands") or [] if isinstance(row, dict)]
        operand_refs = [references.get(_reference_key(row.get("ref"))) for row in operands]
        if operands and all(operand_refs) and (line := _summary(calculation, calculation=True)):
            summary.append(line)
            rows.extend([calculation, *operands])
            evidence.extend(operand_refs)
            payload["calculations"].append({"summary": line, "references": _payload_references(operand_refs)})
    for point, point_refs in _analysis_points(answer, references, documents):
        prefix = "【基于原文推断】" if point["kind"] == "inference" else ""
        summary.append(prefix + point["text"])
        evidence.extend(point_refs)
        payload["points"].append(point)
    if not summary:
        return None
    scopes = {_SCOPE_LABELS[scope] for scope in _labels(rows, "scope", "statement_scope") if scope in _SCOPE_LABELS}
    metrics = list(dict.fromkeys(_ALIASES.get(label, label)
                                for label in _labels(rows, "metric_code", "label")))
    periods = sorted({int(year) for row in rows for period in [row.get("period"), *(row.get("periods") or [])]
                      for year in _YEAR.findall(str(period))})
    companies = _labels(rows, "company", "companies")
    if not rows:
        companies, periods = _reference_slots(evidence, documents)
    query = prepare.get("query") or ""
    intent = (prepare.get("session_rewrite") or {}).get("original_query") or query
    labels = list(dict.fromkeys(match[0] for match in _TRACKED_METRIC_RE.finditer(query)))
    question_type = (stages["classify"].get("output") or {}).get("question_type_actual")
    points = payload["points"]
    kind, topic = topic_metadata(intent, labels or [METRIC_LABELS.get(label, label) for label in metrics],
                                 question_type=question_type, narrative=bool(points),
                                 inference=any(point["kind"] == "inference" for point in points))
    if kind == "fact" and rows and not payload["calculations"] and not any(_numeric_fact(row) for row in rows):
        kind = "qualitative"
    if isinstance(as_of_date, date):
        as_of_date = as_of_date.isoformat()
    profile_fields = (result.get("memory_applied") or {}).get("profile_fields_applied")
    return _clean_feedback({"run_id": run_id, "kb_version_id": kb_version, "as_of_date": as_of_date,
                            **({"profile_derived": True} if profile_fields else {}),
                            "finding_type": kind, "topic": topic, "payload": payload,
                            "company": companies, "metrics": metrics, "periods": periods,
                            "statement_scope": next(iter(scopes)) if len(scopes) == 1 else None,
                            "observation_ids": _labels([*rows, *evidence], "observation_id"),
                            "references": list({row["ref_id"]: row for row in evidence}.values()),
                            "verified_summary": list(dict.fromkeys(summary))})
