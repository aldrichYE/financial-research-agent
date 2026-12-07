"""Transactional mutation audit and independent 401/403/429 security audit logging."""
from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

from ..evaluation.feedback_loop import _clean_feedback


AUDIT_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS audit_events (
    event_id TEXT PRIMARY KEY NOT NULL,
    created_at TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('security', 'mutation')),
    action TEXT NOT NULL,
    status_code INTEGER NOT NULL,
    request_id TEXT,
    actor TEXT NOT NULL,
    method TEXT NOT NULL,
    path TEXT NOT NULL,
    resource_id TEXT,
    before_json TEXT,
    after_json TEXT,
    detail TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS audit_events_created ON audit_events(created_at DESC);
CREATE INDEX IF NOT EXISTS audit_events_category ON audit_events(category, created_at DESC);
CREATE INDEX IF NOT EXISTS audit_events_request ON audit_events(request_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _serialize_snapshot(value) -> str | None:
    if value is None:
        return None
    cleaned = _clean_feedback(value)
    return json.dumps(cleaned, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _clean_text(value: str | None, limit: int = 500) -> str:
    if not value:
        return ""
    text = str(_clean_feedback(str(value))).strip()
    return text[:limit]


class AuditWriter:
    """Persist security denials independently and business mutations transactionally."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or os.getenv("FINANCIAL_RAG_OPS_DB") or "work/governance/ops.sqlite").expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            self.ensure_table(db)

    @staticmethod
    def ensure_table(connection: sqlite3.Connection) -> None:
        # executescript commits an existing transaction before running the DDL.
        for statement in AUDIT_TABLE_SQL.split(";"):
            if statement.strip():
                connection.execute(statement)

    @contextmanager
    def _db(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    @classmethod
    def write_in_transaction(
        cls,
        connection: sqlite3.Connection,
        *,
        category: str,
        action: str,
        status_code: int,
        request_id: str | None,
        actor: str,
        method: str,
        path: str,
        resource_id: str | None = None,
        before=None,
        after=None,
        detail: str = "",
        ensure_schema: bool = True,
    ) -> dict:
        """Insert one audit row inside the caller's open SQLite transaction (Unit of Work)."""
        if category not in {"security", "mutation"}:
            raise ValueError("无效的审计类别")
        if ensure_schema:
            cls.ensure_table(connection)
        row = {
            "event_id": uuid4().hex,
            "created_at": _now(),
            "category": category,
            "action": _clean_text(action, 120),
            "status_code": int(status_code),
            "request_id": _clean_text(request_id, 80) or None,
            "actor": _clean_text(actor or "anonymous", 80),
            "method": _clean_text(method, 16).upper(),
            "path": _clean_text(path, 240),
            "resource_id": _clean_text(resource_id, 160) or None,
            "before_json": _serialize_snapshot(before),
            "after_json": _serialize_snapshot(after),
            "detail": _clean_text(detail, 500),
        }
        connection.execute(
            """
            INSERT INTO audit_events (
                event_id, created_at, category, action, status_code, request_id,
                actor, method, path, resource_id, before_json, after_json, detail
            ) VALUES (
                :event_id, :created_at, :category, :action, :status_code, :request_id,
                :actor, :method, :path, :resource_id, :before_json, :after_json, :detail
            )
            """,
            row,
        )
        return row

    def record_security_event(
        self,
        *,
        status_code: int,
        request_id: str | None,
        actor: str,
        method: str,
        path: str,
        action: str = "access_denied",
        detail: str = "",
    ) -> dict:
        """Persist 401/403/429 denials in an independent transaction."""
        with self._db() as db:
            return self.write_in_transaction(
                db,
                category="security",
                action=action,
                status_code=status_code,
                request_id=request_id,
                actor=actor,
                method=method,
                path=path,
                detail=detail,
                ensure_schema=False,
            )

    def record_mutation(
        self,
        *,
        action: str,
        status_code: int = 200,
        request_id: str | None = None,
        actor: str = "system",
        method: str = "POST",
        path: str = "",
        resource_id: str | None = None,
        before=None,
        after=None,
        detail: str = "",
    ) -> dict:
        """Persist a before/after mutation snapshot."""
        with self._db() as db:
            return self.write_in_transaction(
                db,
                category="mutation",
                action=action,
                status_code=status_code,
                request_id=request_id,
                actor=actor,
                method=method,
                path=path,
                resource_id=resource_id,
                before=before,
                after=after,
                detail=detail,
                ensure_schema=False,
            )

    def list_events(
        self,
        *,
        limit: int = 50,
        category: str | None = None,
        status_code: int | None = None,
        request_id: str | None = None,
    ) -> list[dict]:
        if limit < 1 or limit > 500:
            raise ValueError("limit 须在 1 到 500 之间")
        clauses, values = [], []
        if category is not None:
            if category not in {"security", "mutation"}:
                raise ValueError("无效的审计类别")
            clauses.append("category = ?")
            values.append(category)
        if status_code is not None:
            clauses.append("status_code = ?")
            values.append(int(status_code))
        if request_id is not None:
            clauses.append("request_id = ?")
            values.append(request_id)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM audit_events {where} ORDER BY created_at DESC, event_id DESC LIMIT ?"
        values.append(limit)
        with self._db() as db:
            rows = [dict(item) for item in db.execute(sql, values)]
        for row in rows:
            row["before"] = json.loads(row.pop("before_json")) if row["before_json"] is not None else None
            row["after"] = json.loads(row.pop("after_json")) if row["after_json"] is not None else None
        return rows
