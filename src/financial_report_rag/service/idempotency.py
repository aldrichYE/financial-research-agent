"""Short SQLite transactions for claiming and replaying accepted HTTP writes."""
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sqlite3
from threading import Lock
from time import monotonic, sleep, time
from uuid import uuid4


_SCHEMA = """
CREATE TABLE IF NOT EXISTS idempotency (
    scope_key TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('in_progress', 'completed')),
    owner TEXT NOT NULL,
    status_code INTEGER,
    content_type TEXT,
    response_body BLOB,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    resource_id TEXT,
    PRIMARY KEY (scope_key, idempotency_key)
);
CREATE INDEX IF NOT EXISTS idempotency_expiry ON idempotency(expires_at);
"""

# Profile responses contain private text. Keep them in the profile database so
# even CLI forget/delete removes them in the same transaction and WAL checkpoint.
_PROFILE_SCHEMA = """
CREATE INDEX IF NOT EXISTS idempotency_resource ON idempotency(resource_id);
CREATE TRIGGER IF NOT EXISTS erase_bookmark_replays AFTER DELETE ON research_bookmarks
BEGIN DELETE FROM idempotency WHERE resource_id = OLD.bookmark_id; END;
CREATE TRIGGER IF NOT EXISTS erase_proposal_replays AFTER DELETE ON memory_proposals
BEGIN DELETE FROM idempotency WHERE resource_id = OLD.proposal_id; END;
CREATE TRIGGER IF NOT EXISTS erase_deleted_proposal_replays AFTER UPDATE OF status ON memory_proposals
WHEN NEW.status = 'deleted'
BEGIN DELETE FROM idempotency WHERE resource_id = OLD.proposal_id; END;
CREATE TRIGGER IF NOT EXISTS erase_memory_replays AFTER DELETE ON confirmed_memories
BEGIN DELETE FROM idempotency WHERE resource_id = OLD.memory_id; END;
"""


@dataclass(frozen=True)
class Claim:
    scope: str
    key: str
    owner: str


@dataclass(frozen=True)
class Replay:
    status_code: int
    content_type: str
    body: bytes


class IdempotencyConflict(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def fingerprint(value) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(canonical.encode()).hexdigest()


def _enable_wal(db):
    # Simultaneous journal-mode upgrades can return SQLITE_BUSY immediately,
    # bypassing sqlite3's busy timeout. Only retry this pre-write step.
    deadline = monotonic() + 5
    while True:
        try:
            if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                raise sqlite3.DatabaseError("WAL unavailable for idempotency storage")
            return
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY or monotonic() >= deadline:
                raise
            sleep(.01)


def _profile_resource(db, body):
    data = json.loads(body)
    resource = data.get("bookmark") or data.get("proposal") or data
    resource_id = resource.get("bookmark_id") or resource.get("proposal_id") or resource["memory_id"]
    # A concurrent forget may have committed before the response arrived.
    if not db.execute("""
        SELECT 1 FROM research_bookmarks WHERE bookmark_id=? UNION ALL
        SELECT 1 FROM memory_proposals WHERE proposal_id=? AND status!='deleted' UNION ALL
        SELECT 1 FROM confirmed_memories WHERE memory_id=?
    """, (resource_id,) * 3).fetchone():
        raise IdempotencyConflict("idempotency_conflict")
    return resource_id


class IdempotencyStore:
    """A claim outlives the transaction, never holding a DB lock during business I/O."""

    def __init__(self, path, ttl_seconds=86400, *, profiles=False):
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("idempotency TTL must be positive and finite")
        self.path = Path(path).expanduser().absolute()
        self.ttl_seconds = ttl_seconds
        self.profiles = profiles
        self._ready = False
        self._lock = Lock()

    def _initialize(self):
        with self._lock:
            if self._ready:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
            except FileExistsError:
                if self.path.is_symlink() or not self.path.is_file():
                    raise
                self.path.chmod(0o600)
            with self._db() as db:
                _enable_wal(db)
                db.executescript(_SCHEMA + (_PROFILE_SCHEMA if self.profiles else ""))
            self._ready = True

    @contextmanager
    def _db(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA secure_delete=ON")
            yield db

    def claim(self, scope: str, key: str, request_hash: str) -> Claim | Replay:
        self._initialize()
        # Never persist a caller-supplied header verbatim.
        key = sha256(key.encode()).hexdigest()
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            now = time()
            db.execute("DELETE FROM idempotency WHERE expires_at <= ?", (now,))
            row = db.execute("SELECT * FROM idempotency WHERE scope_key=? AND idempotency_key=?",
                             (scope, key)).fetchone()
            if row is not None:
                if row["request_hash"] != request_hash:
                    raise IdempotencyConflict("idempotency_conflict")
                if row["state"] == "in_progress":
                    raise IdempotencyConflict("idempotency_in_progress")
                return Replay(row["status_code"], row["content_type"], row["response_body"])

            # A short replay TTL must not allow a concurrent retry during a slow write.
            owner = uuid4().hex
            db.execute("""
                INSERT INTO idempotency
                    (scope_key, idempotency_key, request_hash, state, owner, created_at, expires_at)
                VALUES (?, ?, ?, 'in_progress', ?, ?, ?)
            """, (scope, key, request_hash, owner, now, now + 86400))
            return Claim(scope, key, owner)

    def release(self, claim: Claim):
        with self._db() as db:
            db.execute("""
                DELETE FROM idempotency WHERE scope_key=? AND idempotency_key=?
                    AND owner=? AND state='in_progress'
            """, (claim.scope, claim.key, claim.owner))

    def complete(self, claim: Claim, response: Replay):
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            resource_id = _profile_resource(db, response.body) if self.profiles else None
            updated = db.execute("""
                UPDATE idempotency SET state='completed', status_code=?, content_type=?,
                    response_body=?, expires_at=?, resource_id=?
                WHERE scope_key=? AND idempotency_key=? AND owner=? AND state='in_progress'
            """, (response.status_code, response.content_type, response.body, time() + self.ttl_seconds,
                  resource_id, claim.scope, claim.key, claim.owner))
            if updated.rowcount != 1:
                raise IdempotencyConflict("idempotency_conflict")
