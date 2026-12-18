"""Persistent conversation records. Questions and answers occupy different fields."""
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

from ..evaluation.feedback_loop import _clean_feedback
from .memory_store import _WORKING_SCHEMA, _require_session, _save_finding, _update_constraints, make_verified_finding


_NATIVE_FIELDS = ("qa_mode", "verified_table", "narrative", "verified_answer")
_ANSWER_FIELDS = ("execution_trace", "restatements", "facts", "calculations", "analysis", "missing", "pipeline_trace_summary",
                  "follow_up_suggestions", "display_amounts", "question_type")
_TURN_FIELDS = ("original_query", "standalone_query", "session_rewrite", "resolved_slots", "as_of_date",
                "kb_version_id", "run_id", "status", "answer", "references", "trace_path",
                "clarification", "follow_up") + _ANSWER_FIELDS


def _initial_title(query):
    # Redact before truncating, so a partial key cannot leak into the title.
    text = " ".join(_clean_feedback(query or "").split()).rstrip("？?。")
    return (text[:32] + ("…" if len(text) > 32 else "")) or "新会话"


class SessionConflict(ValueError):
    pass


class SessionStore:
    def __init__(self, path=None):
        self.path = Path(path or os.getenv("FINANCIAL_RAG_SESSION_DB") or "work/service/sessions.sqlite").expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS session_visitors (
                    session_id TEXT PRIMARY KEY REFERENCES sessions(session_id) ON DELETE CASCADE,
                    owner TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS turns (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT, turn_id TEXT NOT NULL UNIQUE,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL, record TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS session_turns ON turns(session_id, sequence);
                CREATE TABLE IF NOT EXISTS session_title_pins (
                    session_id TEXT PRIMARY KEY REFERENCES sessions(session_id) ON DELETE CASCADE
                );
            """ + _WORKING_SCHEMA)

    @contextmanager
    def _db(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            yield db

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat()

    def create_session(self, title="新会话", *, owner=None):
        row = {"session_id": str(uuid4()), "title": _clean_feedback(title.strip())[:160] or "新会话",
               "created_at": self._now()}
        with self._db() as db:
            db.execute("""INSERT INTO sessions(session_id, title, created_at)
                          VALUES (:session_id, :title, :created_at)""", row)
            if owner:
                db.execute("INSERT INTO session_visitors VALUES (?, ?)", (row["session_id"], owner))
        return {**row, "turns": []}

    def owns(self, session_id, owner):
        with self._db() as db:
            return db.execute("SELECT 1 FROM session_visitors WHERE session_id=? AND owner=?",
                              (session_id, owner)).fetchone() is not None

    def update_title(self, session_id, title=None):
        """Generate from the first persisted question unless the title was set manually."""
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            _require_session(db, session_id)
            if title is not None:
                db.execute("UPDATE sessions SET title=? WHERE session_id=?",
                           (_clean_feedback(title.strip()), session_id))
                db.execute("INSERT OR IGNORE INTO session_title_pins(session_id) VALUES (?)", (session_id,))
            else:
                first = db.execute("SELECT record FROM turns WHERE session_id=? ORDER BY sequence LIMIT 1",
                                   (session_id,)).fetchone()
                if first:
                    self._autotitle(db, session_id, json.loads(first["record"]).get("original_query"))
            return dict(db.execute("SELECT session_id, title FROM sessions WHERE session_id=?",
                                   (session_id,)).fetchone())

    @staticmethod
    def _autotitle(db, session_id, query):
        db.execute("""UPDATE sessions SET title=? WHERE session_id=? AND title='新会话'
                      AND NOT EXISTS (SELECT 1 FROM session_title_pins p WHERE p.session_id=sessions.session_id)""",
                   (_initial_title(query), session_id))

    def get_turn(self, session_id, turn_id):
        with self._db() as db:
            row = db.execute("SELECT record FROM turns WHERE session_id=? AND turn_id=?",
                             (session_id, turn_id)).fetchone()
        return json.loads(row["record"]) if row else None

    def list_sessions(self, *, owner=None):
        with self._db() as db:
            return [dict(row) for row in db.execute("""
                SELECT s.session_id, s.title, s.created_at, count(t.turn_id) AS turn_count FROM sessions s
                LEFT JOIN turns t USING (session_id)
                LEFT JOIN session_visitors v USING (session_id)
                WHERE v.owner IS ? GROUP BY s.session_id
                ORDER BY max(coalesce(t.created_at,s.created_at)) DESC, s.session_id
            """, (owner,))]

    def get_session(self, session_id, *, recent=None):
        with self._db() as db:
            db.execute("BEGIN")
            session = db.execute("SELECT session_id, title, created_at FROM sessions WHERE session_id=?",
                                 (session_id,)).fetchone()
            if session is None:
                return None
            turn_cols = "SELECT turn_id, created_at, record FROM turns WHERE session_id=?"
            if recent is None:
                rows = db.execute(turn_cols + " ORDER BY sequence", (session_id,)).fetchall()
            else:
                rows = db.execute(turn_cols + " ORDER BY sequence DESC LIMIT ?", (session_id, recent)).fetchall()[::-1]
            return {**dict(session), "turns": [{"turn_id": row["turn_id"], "created_at": row["created_at"], "clarification": None, "follow_up": None,
                                               **json.loads(row["record"])} for row in rows]}

    def append_turn(self, session_id, *, expected_latest=..., _finding=None, _constraint_updates=None, **record):
        fields = _TURN_FIELDS + (_NATIVE_FIELDS if record.get("qa_mode") == "llm_native" else ())
        serialized = _clean_feedback({key: record.get(key) for key in fields})
        turn = {"turn_id": str(uuid4()), "created_at": self._now(), **serialized}
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            _require_session(db, session_id)
            latest = db.execute("SELECT turn_id FROM turns WHERE session_id=? ORDER BY sequence DESC LIMIT 1",
                                (session_id,)).fetchone()
            if expected_latest is not ... and expected_latest != (latest["turn_id"] if latest else None):
                raise SessionConflict("session changed while answering")
            if latest is None:
                self._autotitle(db, session_id, serialized["original_query"])
            db.execute("INSERT INTO turns(turn_id,session_id,created_at,record) VALUES (?,?,?,?)",
                       (turn["turn_id"], session_id, turn["created_at"], json.dumps(serialized, ensure_ascii=False)))
            if _constraint_updates:
                _update_constraints(db, session_id, _constraint_updates)
            if _finding:
                _save_finding(db, session_id, turn, _finding)
        return turn

    def delete_session(self, session_id):
        with self._db() as db:
            return db.execute("DELETE FROM sessions WHERE session_id=?", (session_id,)).rowcount == 1


def persist_session_turn(store, session, rewrite, result, *, as_of_date, trace_path,
                         verified_result=None, record_memory=False):
    if session is None:
        return
    finding, constraint_updates = None, None
    if record_memory:
        trusted_result = result if verified_result is None else verified_result
        if all(trusted_result.get(key) == result.get(key) for key in ("run_id", "kb_version_id", "status")):
            as_of_date = trusted_result.get("effective_as_of_date", as_of_date)
            finding = make_verified_finding(trusted_result, as_of_date=as_of_date)
            constraint_updates = trusted_result.get("memory_constraint_updates")
    turns = session["turns"]
    return store.append_turn(session["session_id"], expected_latest=turns[-1]["turn_id"] if turns else None,
                             _finding=finding, _constraint_updates=constraint_updates,
                             original_query=rewrite["original_query"], standalone_query=rewrite["standalone_query"],
                             session_rewrite=rewrite, resolved_slots=rewrite["resolved_slots"], as_of_date=as_of_date,
                             kb_version_id=result.get("kb_version_id"), run_id=result["run_id"], status=result["status"],
                             answer=result["answer"], references=result["references"], trace_path=str(trace_path),
                             clarification=result.get("clarification"), follow_up=result.get("follow_up"),
                             **{key: result[key] for key in _NATIVE_FIELDS if key in result},
                             **{key: result.get(key) for key in _ANSWER_FIELDS})
