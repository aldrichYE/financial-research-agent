"""Local BF16 Qwen embedding contract and resumable, content-addressed corpus encoding."""

from collections import Counter
from contextlib import closing, contextmanager
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import socket
import sqlite3
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from uuid import uuid4
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np

from financial_rag_v3.ingestion import canonical, digest

MODEL = "Qwen3-Embedding-0.6B"
DIM = 1024
QUERY_INSTRUCTION = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
WEIGHT_SHA = "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
ASSETS = ("model.safetensors", "config.json", "1_Pooling/config.json", "tokenizer.json",
          "tokenizer_config.json", "merges.txt", "vocab.json", "modules.json", "config_sentence_transformers.json")
DEFAULT_ENDPOINT = "http://127.0.0.1:8000"
DEFAULT_MODEL_DIR = Path.home() / ".omlx" / "models" / MODEL


class _LocalOnly(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("embedding service redirect refused")


class LocalQwen:
    def __init__(self, model_dir=DEFAULT_MODEL_DIR, endpoint=DEFAULT_ENDPOINT, *, timeout=180):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("positive finite request timeout required")
        self.timeout = timeout
        self.model_dir = Path(model_dir)
        url = urlsplit(endpoint)
        if (url.scheme != "http" or not ipaddress.ip_address(url.hostname).is_loopback or
                url.username or url.password or url.path not in ("", "/") or url.query or url.fragment):
            raise ValueError("local numeric loopback HTTP endpoint required")
        self.endpoint = endpoint.rstrip("/")
        self._http = build_opener(_LocalOnly())
        assets = {p: digest(self.model_dir / p) for p in ASSETS}
        if assets["model.safetensors"] != WEIGHT_SHA:
            raise ValueError("unrecognized Qwen BF16 model weights")
        models = self._request("/v1/models")["data"]
        entry = next(m for m in models if m["id"] == MODEL)
        info = self._request("/openapi.json")["info"]
        if info.get("title") != "oMLX API":
            raise ValueError("unrecognized embedding backend")
        self.identity = {"model": MODEL, "revision": REVISION, "assets_sha256": assets,
                         "backend": "oMLX", "backend_version": info["version"], "dimension": DIM,
                         "max_length": min(32768, entry["max_model_len"]), "pooling": "last_token",
                         "dtype": "bf16 model; float32 normalized vectors", "truncation": False,
                         "document_prefix": "", "query_prefix": QUERY_INSTRUCTION}
        self.key = hashlib.sha256(canonical(self.identity).encode()).hexdigest()
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.requests = 0

    def _request(self, path, payload=None):
        data = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
        req = Request(self.endpoint + path, data=data, headers={"Content-Type": "application/json"})
        with self._http.open(req, timeout=self.timeout) as response:
            return json.load(response)

    def encode(self, texts, *, query=False):
        texts = [(QUERY_INSTRUCTION + t if query else t) for t in texts]
        if not texts or any(not t.strip() for t in texts):
            raise ValueError("nonempty embedding inputs required")
        lengths = [len(tokens.ids) for tokens in self.tokenizer.encode_batch(texts)]
        # Reserve two special positions beyond the local encoding.
        if max(lengths) + 2 > self.identity["max_length"]:
            raise ValueError("embedding input exceeds model context")
        response = self._request("/v1/embeddings", {"model": MODEL, "input": texts, "truncation": False,
                                 "encoding_format": "float", "max_length": self.identity["max_length"]})
        self.requests += 1
        data = sorted(response["data"], key=lambda r: r["index"])
        if response["model"] != MODEL or [r["index"] for r in data] != list(range(len(texts))):
            raise ValueError("embedding response identity mismatch")
        vectors = np.array([r["embedding"] for r in data], dtype="<f4")
        if vectors.shape != (len(texts), DIM) or not np.isfinite(vectors).all():
            raise ValueError("invalid embedding dimensions or values")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms <= 0):
            raise ValueError("zero vector")
        return np.ascontiguousarray(vectors / norms)


class _EncodingProgress:
    """One persisted attempt. Its chunk counts include repeated original inputs."""
    def __init__(self, con, model_key, keys):
        self.start = time.monotonic()
        self.con = con
        self.run_id = uuid4().hex
        self.fields = {
            "run_id": self.run_id, "pid": os.getpid(), "host": socket.gethostname(), "model_key": model_key,
            "corpus_sha256": hashlib.sha256("".join(keys).encode("ascii")).hexdigest(),
            "chunks": len(keys), "unique_texts": len(set(keys)), "completed_chunks": 0,
            "completed_unique": 0, "reused_chunks": 0, "reused_unique": 0,
            "failed_chunks": 0, "batch_failures": 0, "batch": 0, "batches": 0,
            "batch_chunks": 0, "batch_unique": 0, "attempt": 0,
        }
        con.execute("CREATE TABLE IF NOT EXISTS embedding_runs (run_id TEXT PRIMARY KEY, progress TEXT NOT NULL)")

    def snapshot(self, status, event, **extra):
        elapsed = time.monotonic() - self.start
        f = {**self.fields, **extra}
        return {**f, "status": status, "event": event, "updated_unix": time.time(),
                "elapsed_seconds": round(elapsed, 3), "remaining_chunks": f["chunks"] - f["completed_chunks"],
                "chunks_per_second": round((f["completed_chunks"] - f["reused_chunks"]) / elapsed, 3) if elapsed else 0}

    def save(self, status, event, **extra):
        record = self.snapshot(status, event, **extra)
        self.con.execute("INSERT INTO embedding_runs VALUES (?,?) ON CONFLICT(run_id) "
                         "DO UPDATE SET progress=excluded.progress", (self.run_id, canonical(record)))
        return record

    def report(self, status, event, **extra):
        with self.con:
            record = self.save(status, event, **extra)
        print(canonical(record), flush=True)


@contextmanager
def _heartbeat(progress, interval):
    # A local embedding request can spend most of its timeout inside a single batch.
    stop = threading.Event()

    def beat():
        while not stop.wait(interval):
            print(canonical(progress.snapshot("running", "heartbeat")), flush=True)

    worker = threading.Thread(target=beat, daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()


def _cached_vector(checksum, blob):
    if len(blob) != DIM * 4 or hashlib.sha256(blob).hexdigest() != checksum:
        raise ValueError("corrupt cached embedding")
    return np.frombuffer(blob, dtype="<f4")


def _transient(exc):
    if isinstance(exc, HTTPError):
        return exc.code in (408, 429) or 500 <= exc.code < 600
    return isinstance(exc, (TimeoutError, ConnectionError, URLError))


def _encode_batch(model, texts, progress, retries, heartbeat_seconds):
    f = progress.fields
    for attempt in range(1, retries + 2):
        f.update(attempt=attempt, failed_chunks=0)
        progress.report("running", "batch_started")
        try:
            with _heartbeat(progress, heartbeat_seconds):
                matrix = np.asarray(model.encode(texts), dtype="<f4")
            if matrix.shape != (len(texts), DIM) or not np.isfinite(matrix).all():
                raise ValueError("invalid batch embedding dimensions or values")
            return matrix
        except Exception as exc:
            f.update(batch_failures=f["batch_failures"] + 1, failed_chunks=f["batch_chunks"])
            if attempt > retries or not _transient(exc):
                raise
            progress.report("retrying", "batch_retry", error_type=type(exc).__name__, error=str(exc))


def corpus_vectors(texts, model, cache, batch_size=24, *, heartbeat_seconds=15, retries=1):
    """Checkpoint vectors with per-attempt progress. Resume by validating exact model/text hits."""
    if batch_size < 1 or not texts or not math.isfinite(heartbeat_seconds) or heartbeat_seconds <= 0 or retries < 0:
        raise ValueError("nonempty corpus, positive batch/heartbeat and nonnegative retries required")
    cache = Path(cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    keys = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
    unique = dict(zip(keys, texts))
    counts = Counter(keys)
    values = {}
    con = sqlite3.connect(cache, timeout=30)
    progress = None
    pending_batch_chunks = 0
    try:
        con.execute("CREATE TABLE IF NOT EXISTS vec (model TEXT, text_sha TEXT, checksum TEXT, value BLOB, PRIMARY KEY(model,text_sha))")
        progress = _EncodingProgress(con, model.key, keys)
        f = progress.fields
        progress.report("running", "validating_cache")
        for key, checksum, blob in con.execute("SELECT text_sha,checksum,value FROM vec WHERE model=?", (model.key,)):
            if key in unique:
                values[key] = _cached_vector(checksum, blob)
        reused = len(values)
        reused_chunks = sum(counts[key] for key in values)
        missing = sorted((k for k in unique if k not in values), key=lambda k: len(unique[k]))
        f.update(reused_unique=reused, reused_chunks=reused_chunks, completed_unique=reused,
                 completed_chunks=reused_chunks, batches=(len(missing) + batch_size - 1) // batch_size)
        progress.report("running", "cache_validated")
        for offset in range(0, len(missing), batch_size):
            batch = missing[offset:offset + batch_size]
            batch_chunks = sum(counts[k] for k in batch)
            pending_batch_chunks = batch_chunks
            f.update(batch=offset // batch_size + 1, batch_unique=len(batch), batch_chunks=batch_chunks)
            matrix = _encode_batch(model, [unique[k] for k in batch], progress, retries, heartbeat_seconds)
            new_unique = f["completed_unique"] + len(batch)
            new_chunks = f["completed_chunks"] + batch_chunks
            with con:
                for key, vector in zip(batch, matrix):
                    blob = vector.tobytes()
                    inserted = con.execute("INSERT OR IGNORE INTO vec VALUES (?,?,?,?)",
                                           (model.key, key, hashlib.sha256(blob).hexdigest(), blob))
                    if not inserted.rowcount:
                        # Another encoder won this key. Return exactly the bytes it committed.
                        row = con.execute("SELECT checksum,value FROM vec WHERE model=? AND text_sha=?",
                                          (model.key, key)).fetchone()
                        vector = _cached_vector(*row)
                    values[key] = vector
                record = progress.save("running", "batch_committed", completed_unique=new_unique,
                                       completed_chunks=new_chunks)
            pending_batch_chunks = 0
            f.update(completed_unique=new_unique, completed_chunks=new_chunks)
            print(canonical(record), flush=True)
        result = np.stack([values[k] for k in keys])
        progress.report("complete", "vectors_ready")
        return result, {"chunks": len(texts), "unique_texts": len(unique),
                        "deduplicated_within_corpus": len(texts)-len(unique), "reused_cached_unique": reused,
                        "encoded_new_unique": len(missing), "requests": model.requests}
    except BaseException as exc:
        if progress is not None:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                status = "interrupted"
            elif (isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError)
                  or isinstance(exc, HTTPError) and exc.code in (408, 504)):
                status = "timed_out"
            else:
                status = "failed"
            # A signal may arrive just after the batch commits and before Python updates its counters.
            try:
                row = con.execute("SELECT progress FROM embedding_runs WHERE run_id=?", (progress.run_id,)).fetchone()
                if row:
                    durable = json.loads(row[0])
                    f.update(completed_chunks=durable["completed_chunks"], completed_unique=durable["completed_unique"])
                    if durable["event"] == "batch_committed":
                        pending_batch_chunks = 0
                if pending_batch_chunks and status != "interrupted" and not f["failed_chunks"]:
                    f["batch_failures"] += 1
                progress.report(status, "stopped", failed_chunks=0 if status == "interrupted" else pending_batch_chunks,
                                error_type=type(exc).__name__, error=str(exc))
            except (OSError, sqlite3.Error) as reporting_error:
                exc.add_note(f"Last checkpoint could not be updated: {reporting_error}")
        raise
    finally:
        con.close()


def latest_progress(cache):
    """Read a checkpoint without creating a cache or contacting the model service."""
    with closing(sqlite3.connect(Path(cache).resolve().as_uri() + "?mode=ro", uri=True)) as con:
        if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='embedding_runs'").fetchone():
            return None  # Older caches only record completed vectors.
        row = con.execute("SELECT progress FROM embedding_runs ORDER BY rowid DESC LIMIT 1").fetchone()
        if row is None:
            return None
        record = json.loads(row[0])
        if record["status"] in {"running", "retrying"} and record.get("host") == socket.gethostname():
            try:
                os.kill(record["pid"], 0)  # Existence check, no signal delivered.
            except ProcessLookupError:
                record["observed_status"] = "exited_without_terminal_record"
            except PermissionError:
                pass
        return record


if __name__ == "__main__":
    import argparse
    import sys
    from financial_rag_v3.inspection import check_snapshot, read_rows
    if sys.argv[1:2] == ["--status"]:
        p = argparse.ArgumentParser(description="Read the last recorded encoding attempt")
        p.add_argument("--status", type=Path, required=True, metavar="CACHE")
        print(json.dumps(latest_progress(p.parse_args().status), ensure_ascii=False, indent=2))
    else:
        p = argparse.ArgumentParser(description="Warm the exact local Qwen document-vector cache")
        p.add_argument("snapshot", type=Path)
        p.add_argument("receipt_sha256")
        p.add_argument("cache", type=Path)
        p.add_argument("--batch-size", type=int, default=24)
        p.add_argument("--heartbeat-seconds", type=float, default=15)
        p.add_argument("--request-timeout", type=float, default=180)
        p.add_argument("--retries", type=int, default=1)
        args = p.parse_args()
        if digest(args.snapshot / "receipt.json") != args.receipt_sha256:
            p.error("unexpected source snapshot receipt")
        check_snapshot(args.snapshot)
        texts = [r["indexed_text"] for r in read_rows(args.snapshot, "chunks")]
        _, info = corpus_vectors(texts, LocalQwen(timeout=args.request_timeout), args.cache, args.batch_size,
                                 heartbeat_seconds=args.heartbeat_seconds, retries=args.retries)
        print(json.dumps(info))
