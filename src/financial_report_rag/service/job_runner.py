"""Single-writer queue using the managed KB's durable job identifiers."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
from threading import Lock
from uuid import uuid4

from ..ingestion.kb_lifecycle import _fsync_dir, _read, _write

_JOB_ID = re.compile(r"[0-9a-f]{32}")
_TERMINAL = {"published", "noop_duplicate", "failed", "prepared"}


class UploadError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


class JobRunner:
    def __init__(self, kb, *, max_upload_bytes=50 * 1024 * 1024):
        if max_upload_bytes < 5:
            raise ValueError("upload size limit is invalid")
        self.kb = kb
        self.max_upload_bytes = max_upload_bytes
        self.directory = kb.root / "service_jobs"
        self._lock = Lock()
        self._active = set()
        self._workers = ThreadPoolExecutor(max_workers=1, thread_name_prefix="financial-kb-writer")

    def _receipt(self, job_id):
        if not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id):
            raise KeyError("job")
        return self.directory / job_id / "task.json"

    def _engine_job(self, job_id):
        engine = self.kb.root / "jobs" / f"{job_id}.json"
        return _read(engine) if engine.is_file() else None

    def _save_upload(self, destination, stream):
        signature = stream.read(5)
        if signature != b"%PDF-":
            raise UploadError("invalid_pdf")
        running = len(signature)
        partial = destination.with_name(".upload.part")
        try:
            with partial.open("xb") as output:
                output.write(signature)
                while data := stream.read(min(1024 * 1024, self.max_upload_bytes - running + 1)):
                    running += len(data)
                    if running > self.max_upload_bytes:
                        raise UploadError("upload_too_large")
                    output.write(data)
                output.flush()
                os.fsync(output.fileno())
            os.replace(partial, destination)
            _fsync_dir(destination.parent)
        finally:
            partial.unlink(missing_ok=True)

    def submit_upload(self, filename, stream, *, operation, **options):
        if operation not in {"add", "correct"}:
            raise ValueError("unsupported upload operation")
        if (not isinstance(filename, str) or len(filename.encode("utf-8")) > 220 or
                not filename.lower().endswith(".pdf") or filename.startswith(".") or
                any(part in filename for part in ("/", "\\", "\x00", ":")) or
                any(ord(c) < 32 for c in filename)):
            raise UploadError("invalid_filename")
        job_id = uuid4().hex
        receipt = self._receipt(job_id)
        receipt.parent.mkdir(parents=True, exist_ok=False)
        destination = receipt.parent / filename
        self._save_upload(destination, stream)
        return self._queue(job_id, operation, {"pdf": str(destination), **options})

    def submit(self, operation, **options):
        if operation not in {"deprecate", "rollback"}:
            raise ValueError("unsupported job operation")
        job_id = uuid4().hex
        self._receipt(job_id).parent.mkdir(parents=True, exist_ok=False)
        return self._queue(job_id, operation, options)

    def _queue(self, job_id, operation, options):
        if operation not in {"add", "correct", "deprecate", "rollback"}:
            raise ValueError("unsupported job operation")
        row = {"job_id": job_id, "operation": operation, "options": options, "status": "queued"}
        with self._lock:
            _write(self._receipt(job_id), row)
            self._schedule(row)
        return {"job_id": job_id, "status": "queued"}

    def _schedule(self, row):
        job_id = row["job_id"]
        self._active.add(job_id)
        try:
            self._workers.submit(self._execute, row)
        except RuntimeError:
            self._active.remove(job_id)
            raise

    def _execute(self, row):
        job_id, operation = row["job_id"], row["operation"]
        receipt = self._receipt(job_id)
        try:
            _write(receipt, {**row, "status": "pending"})
            if operation == "rollback":
                result = self.kb.rollback(**row["options"])
                result = {"status": "published", "kb_version_id": result["kb_version_id"]}
            elif self._engine_job(job_id):
                result = self.kb.resume(job_id)
            else:
                result = getattr(self.kb, operation)(**row["options"], job_id=job_id)
            _write(receipt, {**row, "status": result["status"], "kb_version_id": result.get("kb_version_id"),
                             "stats": result.get("stats"), "failed_phase": result.get("failed_phase"),
                             "doc_id": result.get("doc_id")})
        except Exception:
            _write(receipt, {**row, "status": "failed"})
        finally:
            with self._lock:
                self._active.discard(job_id)

    def status(self, job_id):
        receipt = self._receipt(job_id)
        if not receipt.is_file():
            engine = self._engine_job(job_id)
            if engine is None:
                raise KeyError("job")
            return self._public(engine)
        with self._lock:
            row = _read(receipt)
            active = job_id in self._active
        engine = self._engine_job(job_id) if row["status"] != "queued" else None
        if engine is not None and (active or engine["status"] in {"published", "noop_duplicate", "prepared"}):
            row = {**row, **engine}
        elif not active and row["status"] not in _TERMINAL:
            row["status"] = "failed"
        return self._public(row)

    @staticmethod
    def _public(row):
        return {key: row.get(key) for key in ("job_id", "operation", "status", "kb_version_id", "doc_id",
                                              "stats", "failed_phase")}

    def resume(self, job_id):
        receipt = self._receipt(job_id)
        if self.status(job_id)["status"] != "failed":
            raise ValueError("only failed jobs can resume")
        with self._lock:
            if job_id in self._active:
                raise ValueError("job is already scheduled")
            if receipt.is_file():
                row = _read(receipt)
            else:
                engine = self._engine_job(job_id)
                row = {key: engine[key] for key in ("job_id", "operation", "options")}
                receipt.parent.mkdir(parents=True, exist_ok=True)
            row["status"] = "queued"
            _write(receipt, row)
            self._schedule(row)
        return {"job_id": job_id, "status": "queued"}

    def shutdown(self):
        self._workers.shutdown(wait=True)
