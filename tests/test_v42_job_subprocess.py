"""Exercise the durable KB write workflow in a genuine subprocess."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from threading import Event
import os
import sys
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from financial_report_rag.service.api import create_app
from financial_report_rag.service.job_runner import JobRunner
from test_stage13_service_and_sessions import QUERY, make_pdf

_WORKER_MODULE = "financial_report_rag.service.job_worker"
_TERMINAL = {"published", "noop_duplicate", "prepared", "failed"}
_PROBE = dedent("""
    import os
    from pathlib import Path
    import runpy
    import sys
    import time

    from financial_report_rag.ingestion import kb_lifecycle

    mode, marker_path, release_path, module, *args = sys.argv[1:]
    marker, release = Path(marker_path), Path(release_path)
    verify = kb_lifecycle.verify_snapshot_consistency

    def before_publish(path, *args, **kwargs):
        if mode in {"wait", "crash"} and "staging" in Path(path).parts:
            temporary_marker = marker.with_suffix(".pending")
            temporary_marker.write_text(str(os.getpid()))
            temporary_marker.replace(marker)
            if mode == "crash":
                os._exit(37)
            deadline = time.monotonic() + 20
            while not release.exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError("fixture did not release the writer")
                time.sleep(0.01)
        return verify(path, *args, **kwargs)

    kb_lifecycle.verify_snapshot_consistency = before_publish
    if mode == "crash_after_commit":
        job_id = args[args.index("--job-id") + 1]
        finalize = kb_lifecycle.KnowledgeBase._finalize

        def after_pointer(kb, pointer, snapshot):
            if pointer["job_id"] == job_id:
                marker.write_text(str(os.getpid()))
                os._exit(38)
            return finalize(kb, pointer, snapshot)

        kb_lifecycle.KnowledgeBase._finalize = after_pointer
    sys.argv = [module, *args]
    runpy.run_module(module, run_name="__main__")
""")


def probe_command(command, mode, marker, release):
    module_index = command.index(_WORKER_MODULE)
    return [command[0], "-B", "-c", _PROBE, mode, str(marker), str(release), *command[module_index:]]


class SubprocessJobTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.old_report = make_pdf(self.root / "byd_2024.pdf", year=2024)
        self.new_report = make_pdf(self.root / "byd_2023.pdf", year=2023, amount=95)
        self.next_report = make_pdf(self.root / "byd_2022.pdf", year=2022, amount=75)
        self.kb = KnowledgeBase(self.root / "kb")
        self.assertEqual(self.kb.init(vector_backend="faiss", embedding="deterministic")["status"], "published")
        old = self.kb.add(self.old_report, filing_date="2025-04-01")
        self.assertEqual(old["status"], "published", old)
        self.old_version = old["kb_version_id"]
        self.marker = self.root / "writer-pid"
        self.release = self.root / "release-writer"

    def client(self):
        app = create_app(index_dir=self.kb.root, api_token="", rate_limit_per_minute=0,
                         session_db=self.root / "sessions.sqlite", memory_db=self.root / "memory.sqlite",
                         ops_db=self.root / "ops.sqlite", feedback_dir=self.root / "feedback")
        return TestClient(app)

    def upload(self, client, path, filing_date):
        response = client.post("/v1/kb/documents", files={"file": (path.name, path.read_bytes())},
                               data={"filing_date": filing_date})
        self.assertEqual(response.status_code, 202, response.text)
        self.assertEqual(response.json()["status"], "queued")
        return response.json()["job_id"]

    def job(self, client, job_id):
        response = client.get(f"/v1/kb/jobs/{job_id}")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def wait(self, probe):
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            if result := probe():
                return result
            time.sleep(0.02)
        self.fail("timed out waiting for the subprocess fixture")

    def terminal(self, client, job_id, expected):
        def probe():
            job = self.job(client, job_id)
            return job if job["status"] in _TERMINAL else None

        job = self.wait(probe)
        self.assertEqual(job["status"], expected, job)
        return job

    def ask(self, client):
        return client.post("/v1/qa", json={"question": QUERY, "retrieval_mode": "hybrid", "dry_run": True})

    def test_default_subprocess_keeps_old_reads_live_and_queue_serial(self):
        actual_command = JobRunner._subprocess_command
        started = []

        def first_worker_waits(runner, job_id):
            command = actual_command(runner, job_id)
            started.append(job_id)
            return probe_command(command, "wait", self.marker, self.release) if len(started) == 1 else command

        with patch.object(JobRunner, "_subprocess_command", first_worker_waits), self.client() as client:
            try:
                first = self.upload(client, self.new_report, "2024-04-01")
                self.wait(self.marker.is_file)
                self.assertNotEqual(int(self.marker.read_text()), os.getpid())
                self.assertEqual(self.job(client, first)["status"], "verifying")
                second = self.upload(client, self.next_report, "2023-04-01")
                self.assertEqual(self.job(client, second)["status"], "queued")
                with ThreadPoolExecutor(max_workers=4) as readers:
                    responses = list(readers.map(self.ask, [client] * 4))
                for response in responses:
                    self.assertEqual(response.status_code, 200, response.text)
                    data = response.json()
                    self.assertEqual(data["kb_version_id"], self.old_version)
                    self.assertEqual(data["retrieval_mode_actual"], "hybrid")
                self.assertEqual(started, [first])
            finally:
                self.release.touch()
            added = self.terminal(client, first, "published")
            latest = self.terminal(client, second, "published")
            self.assertNotEqual(added["kb_version_id"], self.old_version)
            self.assertNotEqual(latest["kb_version_id"], added["kb_version_id"])
            self.assertEqual(started, [first, second])
            current = self.ask(client)
            self.assertEqual(current.status_code, 200, current.text)
            self.assertEqual(current.json()["kb_version_id"], latest["kb_version_id"])

    def test_nonzero_exit_before_publish_preserves_pointer_and_resume_reuses_job(self):
        pointer = self.kb.root / "current.json"
        before = pointer.read_bytes()
        actual_command = JobRunner._subprocess_command

        def fail_before_commit(runner, job_id):
            return probe_command(actual_command(runner, job_id), "crash", self.marker, self.release)

        with self.client() as client:
            with patch.object(JobRunner, "_subprocess_command", fail_before_commit):
                job_id = self.upload(client, self.new_report, "2024-04-01")
                self.terminal(client, job_id, "failed")
            self.assertNotEqual(int(self.marker.read_text()), os.getpid())
            self.assertEqual(pointer.read_bytes(), before)
            self.assertEqual(self.ask(client).json()["kb_version_id"], self.old_version)
            resume = client.post(f"/v1/kb/jobs/{job_id}/resume")
            self.assertEqual(resume.status_code, 202, resume.text)
            self.assertEqual(resume.json()["job_id"], job_id)
            recovered = self.terminal(client, job_id, "published")
            self.assertNotEqual(recovered["kb_version_id"], self.old_version)
            self.assertEqual(recovered["stats"]["parse_cache_hits"], 1)
            self.assertEqual(self.ask(client).json()["kb_version_id"], recovered["kb_version_id"])

    def test_shutdown_waits_for_subprocess_publication(self):
        runner = JobRunner(self.kb, execution_mode="subprocess")
        self.addCleanup(runner.shutdown)
        actual_command = runner._subprocess_command
        shutting_down = Event()

        def shutdown():
            shutting_down.set()
            runner.shutdown()

        def wait_before_commit(job_id):
            return probe_command(actual_command(job_id), "wait", self.marker, self.release)

        with patch.object(runner, "_subprocess_command", wait_before_commit), ThreadPoolExecutor(1) as supervisor:
            try:
                with self.new_report.open("rb") as stream:
                    job = runner.submit_upload(self.new_report.name, stream, operation="add", filing_date="2024-04-01")
                self.wait(self.marker.is_file)
                stopped = supervisor.submit(shutdown)
                self.assertTrue(shutting_down.wait(2))
                self.assertFalse(stopped.done())
            finally:
                self.release.touch()
            stopped.result(timeout=12)
        self.assertEqual(runner.status(job["job_id"])["status"], "published")

    def test_nonzero_after_atomic_publish_preserves_verified_commit(self):
        actual_command = JobRunner._subprocess_command

        def fail_after_commit(runner, job_id):
            return probe_command(actual_command(runner, job_id), "crash_after_commit", self.marker, self.release)

        with patch.object(JobRunner, "_subprocess_command", fail_after_commit), self.client() as client:
            job_id = self.upload(client, self.new_report, "2024-04-01")
            self.wait(self.marker.is_file)
            published = self.terminal(client, job_id, "published")
            self.assertNotEqual(published["kb_version_id"], self.old_version)
            self.assertEqual(self.ask(client).json()["kb_version_id"], published["kb_version_id"])

        # The next durable write recovers the catalog and engine log from current.json.
        recovered = self.kb.resume(job_id)
        self.assertEqual(recovered["status"], "published")
        self.assertEqual(recovered["kb_version_id"], published["kb_version_id"])

    def test_correct_deprecate_and_rollback_are_durable_subprocess_jobs(self):
        correction = make_pdf(self.root / "byd_2024_restatement.pdf", year=2024, amount=162)
        original = self.kb.status()["documents"][0]["doc_id"]
        with self.client() as client:
            corrected = client.post("/v1/kb/documents", files={"file": (correction.name, correction.read_bytes())},
                                    data={"operation": "correct", "supersedes_doc_id": original,
                                          "filing_date": "2025-08-01", "report_version": "restated"})
            self.assertEqual(corrected.status_code, 202, corrected.text)
            published = self.terminal(client, corrected.json()["job_id"], "published")
            self.assertNotEqual(published["doc_id"], original)
            removed = client.post("/v1/kb/deprecate", json={"doc_id": published["doc_id"], "reason": "fixture"})
            self.assertEqual(removed.status_code, 202, removed.text)
            self.terminal(client, removed.json()["job_id"], "published")
            rolled = client.post("/v1/kb/rollback", json={"kb_version_id": self.old_version})
            self.assertEqual(rolled.status_code, 202, rolled.text)
            job_id = rolled.json()["job_id"]
            self.assertEqual(self.terminal(client, job_id, "published")["kb_version_id"], self.old_version)
            pointer = json.loads((self.kb.root / "current.json").read_text())
            self.assertEqual((pointer["event"], pointer["event_id"]), ("rollback", job_id))

    def test_custom_knowledge_base_uses_thread_for_in_process_stubs(self):
        class RecordingKB(KnowledgeBase):
            def add(self, *args, **kwargs):
                self.write_pid = os.getpid()
                return super().add(*args, **kwargs)

        kb = RecordingKB(self.kb.root)
        runner = JobRunner(kb)
        self.addCleanup(runner.shutdown)
        with self.new_report.open("rb") as stream:
            job = runner.submit_upload(self.new_report.name, stream, operation="add", filing_date="2024-04-01")
        runner.shutdown()
        self.assertEqual(runner.status(job["job_id"])["status"], "published")
        self.assertEqual(kb.write_pid, os.getpid())


if __name__ == "__main__":
    unittest.main()
