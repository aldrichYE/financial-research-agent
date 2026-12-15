"""Single-writer queue using the managed KB's durable job identifiers."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
from typing import Literal
from uuid import uuid4

from ..ingestion.kb_lifecycle import KnowledgeBase, _fsync_dir, _read, _write
from .job_worker import SUCCESS, committed_version, engine_job, execute_job, receipt_path

_TERMINAL = SUCCESS | {"failed"}


class UploadError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


class JobRunner:
    def __init__(self, kb, *, execution_mode: Literal["subprocess", "thread"] | None = None,
                 max_upload_bytes=50 * 1024 * 1024):
        if max_upload_bytes < 5:
            raise ValueError("upload size limit is invalid")
        if execution_mode is None:
            execution_mode = "subprocess" if type(kb) is KnowledgeBase else "thread"
        if execution_mode not in {"subprocess", "thread"}:
            raise ValueError("execution_mode must be subprocess or thread")
        self.kb = kb
        self.execution_mode = execution_mode
        self.max_upload_bytes = max_upload_bytes
        self._lock = Lock()
        self._active = set()
        self._workers = ThreadPoolExecutor(max_workers=1, thread_name_prefix="financial-kb-writer")

    def _receipt(self, job_id):
        return receipt_path(self.kb.root, job_id)

    def _engine_job(self, job_id):
        return engine_job(self.kb.root, job_id)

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

    @staticmethod
    def _validate_filename(filename):
        if (not isinstance(filename, str) or len(filename.encode("utf-8")) > 220 or
                not filename.lower().endswith(".pdf") or filename.startswith(".") or
                any(part in filename for part in ("/", "\\", "\x00", ":")) or
                any(ord(c) < 32 for c in filename)):
            raise UploadError("invalid_filename")

    def submit_batch(self, files, **options):
        job_id = uuid4().hex
        folder = self._receipt(job_id).parent
        paths = []
        for index, file in enumerate(files):
            self._validate_filename(file.filename)
            destination = folder / str(index) / file.filename
            destination.parent.mkdir(parents=True, exist_ok=False)
            self._save_upload(destination, file.file)
            paths.append(str(destination))
        return self._queue(job_id, "add_batch", {"pdfs": paths, **options})

    def submit_upload(self, filename, stream, *, operation, **options):
        if operation not in {"add", "correct"}:
            raise ValueError("unsupported upload operation")
        self._validate_filename(filename)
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
        if operation not in {"add", "add_batch", "correct", "deprecate", "rollback"}:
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
        job_id = row["job_id"]
        receipt = self._receipt(job_id)
        try:
            if self.execution_mode == "subprocess":
                subprocess.run(self._subprocess_command(job_id), check=True, env=self._worker_environment(),
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               start_new_session=True)
                if _read(receipt)["status"] not in _TERMINAL:
                    raise RuntimeError("worker exited without a terminal receipt")
            else:
                execute_job(self.kb, job_id)
        except Exception:
            engine = self._engine_job(job_id)
            if engine is not None and engine["status"] in SUCCESS:
                _write(receipt, {**row, **engine})
            elif version := committed_version(self.kb.root, row):
                _write(receipt, {**row, "status": "published", "kb_version_id": version})
            else:
                _write(receipt, {**row, "status": "failed", "failed_phase": self.execution_mode})
        finally:
            with self._lock:
                self._active.discard(job_id)

    def _subprocess_command(self, job_id):
        return [sys.executable, "-B", "-P", "-m", "financial_report_rag.service.job_worker",
                "--kb-root", str(self.kb.root), "--job-id", job_id]

    @staticmethod
    def _worker_environment():
        env = os.environ.copy()
        source = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (source, env.get("PYTHONPATH"))))
        return env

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
        if engine is not None and (engine["status"] in SUCCESS or active and engine["status"] != "failed"):
            row = {**row, **engine}
        elif active and row["status"] == "failed":
            # A failed job can be resumed after its worker has been reaped.
            row["status"] = "pending"
        elif not active and row["status"] not in _TERMINAL:
            if version := committed_version(self.kb.root, row):
                row.update(status="published", kb_version_id=version)
            else:
                row["status"] = "failed"
        return self._public(row)

    @staticmethod
    def _public(row):
        public = {key: row.get(key) for key in ("job_id", "operation", "status", "kb_version_id", "doc_id",
                                              "stats", "failed_phase")}

        if row.get("results"):
            public["results"] = [{key: item[key] for key in ("status", "doc_id", "error") if key in item}
                                 for item in row["results"]]
        return public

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
