"""Release checks, snapshot protection and a real, portable recovery drill."""
from contextlib import closing, redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from financial_report_rag.evaluation.feedback_loop import FeedbackStore
from financial_report_rag.governance.quality_gate import GateStore
from financial_report_rag.ingestion import kb_lifecycle
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase, verify_snapshot_consistency
from financial_report_rag.ingestion.kb_maintenance import backup_kb, gc_snapshots, restore_kb
from financial_report_rag.retrieval.index_identity import read_index_identity, read_kb_history
from financial_report_rag.retrieval.snapshot_leases import snapshot_lease
from financial_report_rag.service.api import create_app
from scripts.ci import check_runtime, run_release_checks
from test_stage12_kb_lifecycle import CHANGAN, ask, pdf, response


ROOT = Path(__file__).resolve().parents[1]


class DeliveryTests(unittest.TestCase):
    def test_runtime_secrets_are_presence_only_and_bad_index_is_nonzero(self):
        with TemporaryDirectory() as work, patch.dict(os.environ, {"DEEPSEEK_API_KEY": "never-print-test-secret"}):
            out = StringIO()
            args = ["--index-dir", str(Path(work) / "missing")]
            with redirect_stdout(out):
                result = check_runtime.main(args)
            self.assertNotEqual(result, 0)
            self.assertNotIn("never-print-test-secret", out.getvalue())
            self.assertIn("DEEPSEEK_API_KEY", out.getvalue())
            self.assertIsInstance(json.loads(out.getvalue()), dict)

    def test_offline_gate_emits_an_auditable_report_and_keeps_secrets_out(self):
        with TemporaryDirectory() as work:
            output = Path(work) / "gate.json"
            audit = Path(work) / "intentionally-blocked.log"
            result = subprocess.run([sys.executable, "-B", "-c",
                                     "import socket; socket.create_connection(('203.0.113.1', 443), .1)"],
                                    env={**os.environ, "PYTHONPATH": str(ROOT / "scripts/ci/_offline"),
                                         "FINANCIAL_RAG_OFFLINE_NETWORK_LOG": str(audit)},
                                    capture_output=True, text=True, timeout=5)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("offline", result.stderr.lower())
            self.assertIn("socket.", audit.read_text())
            offline_report = Path(work) / "offline.json"
            with patch.object(run_release_checks, "formal_tests", return_value={"status": "passed", "total": 1}), \
                    patch.object(run_release_checks, "frozen_index_path", return_value=None), \
                    patch("scripts.ci._offline.sitecustomize.install"), redirect_stdout(StringIO()):
                self.assertEqual(run_release_checks.main(["--mode", "offline", "--output", str(offline_report)]), 0)
            checked = json.loads(offline_report.read_text())
            self.assertEqual(checked["mode"], "offline")
            self.assertEqual(checked["cloud_requests"], 0)
            self.assertEqual(checked["checks"]["replays"]["passed"], 3)
            with patch.dict(os.environ, clear=True):
                completed = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/ci/run_release_checks.py"),
                                            "--mode", "live-smoke", "--output", str(output)],
                                           capture_output=True, text=True, timeout=30)
            self.assertNotEqual(completed.returncode, 0)
            report = json.loads(output.read_text())
            self.assertEqual(report["mode"], "live-smoke")
            self.assertEqual(report["cloud_requests"], 0)
            self.assertIn("git_commit", report)
            self.assertIn("requirements_sha256", report)


class MaintenanceTests(unittest.TestCase):
    def setUp(self):
        path = TemporaryDirectory(prefix="v31-reliability-")
        self.addCleanup(path.cleanup)
        self.path = Path(path.name).resolve()

    def _kb(self, backend="bm25", name="kb"):
        kb = KnowledgeBase(self.path / name)
        row = kb.init(vector_backend=backend, embedding="deterministic" if backend != "bm25" else None)
        self.assertEqual(row["status"], "published", row)
        return kb, row["kb_version_id"]

    def _add(self, kb, label, amount, *, candidate_only=False):
        path = pdf(self.path / f"{label}.pdf", amount=amount)
        row = kb.add(path, filing_date="2025-04-01", candidate_only=candidate_only)
        self.assertEqual(row["status"], "prepared" if candidate_only else "published", row)
        return row

    def _write_lease(self, root, version, pid, marker, deadline):
        leases = root / ".active_leases"
        leases.mkdir(exist_ok=True)
        path = leases / f"{pid}-{marker}.json"
        now = datetime.now(timezone.utc)
        path.write_text(json.dumps({"pid": pid, "kb_version_id": version,
                                    "acquired_at": now.isoformat(), "expires_at": deadline.isoformat()}))
        return path

    def test_gc_five_protections_cross_process_and_recoverable_staging(self):
        kb, old = self._kb()
        lease_version, gate_version, recent, current, canary = [
            self._add(kb, f"report-{i}", 100 + i, candidate_only=i == 5)["kb_version_id"]
            for i in range(1, 6)]
        (kb.root / "rollout.json").write_text(json.dumps(
            {"status": "active", "stable_version_id": current, "canary_version_id": canary}))
        gates = GateStore(kb.root / "gates")
        gates.save({"gate_id": "a" * 32, "kb_root": str(kb.root), "created_at": "2025-07-01",
                    "decision": "pass", "candidate_version_id": gate_version, "baseline_version_id": current})
        (kb.root / "sample_pool.jsonl").write_text(json.dumps({"kb_version_id": gate_version}) + "\n")
        book = kb.root / "feedback"
        book.mkdir()
        (book / "feedback_log.jsonl").write_text(json.dumps({"kb_version_id": recent, "status": "fixed"}) + "\n")
        failed_id = "b" * 32
        (kb.root / "jobs" / f"{failed_id}.json").write_text(
            json.dumps({"status": "failed", "base_version_id": current, "target_version_id": "not-built"}))
        failed = kb.root / "staging" / failed_id
        failed.mkdir()
        (failed / "checkpoint").write_text("可恢复")
        empty_orphan = kb.root / "staging" / ("c" * 32)
        empty_orphan.mkdir()
        (empty_orphan / "discard").write_text("orphan")
        now = datetime.now(timezone.utc)
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait(timeout=5)
        dead_file = self._write_lease(kb.root, old, dead.pid, "dead", now + timedelta(minutes=5))
        stale_file = self._write_lease(kb.root, old, os.getpid(), "stale", now - timedelta(minutes=5))

        code = (
            "import sys; from pathlib import Path; "
            "from financial_report_rag.retrieval.snapshot_leases import snapshot_lease\n"
            "root=Path(sys.argv[1]); version=sys.argv[2]\n"
            "with snapshot_lease(root/'snapshots'/version, root, version):\n"
            " print('ready', flush=True); sys.stdin.readline()\n")
        child = subprocess.Popen([sys.executable, "-B", "-c", code, str(kb.root), lease_version],
                                 env={**os.environ, "PYTHONPATH": os.pathsep.join((str(ROOT / "src"),
                                                                                  os.getenv("PYTHONPATH", "")))},
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            self.assertEqual(child.stdout.readline().strip(), "ready")
            options = {"retain_recent": 2, "orphan_after_seconds": 0, "gate_store": gates,
                       "feedback_store": FeedbackStore(book), "sample_pool": kb.root / "sample_pool.jsonl"}
            preview = gc_snapshots(kb.root, **options)
            self.assertEqual(preview["candidate_snapshots"], [old])
            self.assertIn(empty_orphan.name, preview["candidate_staging"])
            for version, key in ((current, "current"), (canary, "rollout"), (lease_version, "lease"),
                                 (recent, "recent"), (gate_version, "gate"), (gate_version, "sample_pool"),
                                 (recent, "feedback")):
                self.assertIn(key, preview["protected"][version])
            self.assertTrue((kb.root / "snapshots" / old).is_dir())
            self.assertTrue(dead_file.is_file() and stale_file.is_file())
            actual = gc_snapshots(kb.root, dry_run=False, **options)
            self.assertEqual(actual["candidate_snapshots"], [old])
            self.assertEqual(actual["estimated_bytes"], actual["reclaimed_bytes"])
            self.assertFalse((kb.root / "snapshots" / old).exists())
            self.assertTrue((failed / "checkpoint").is_file())
            self.assertFalse(empty_orphan.exists())
            self.assertFalse(dead_file.exists() or stale_file.exists())
            self.assertEqual(read_kb_history(kb.root)[-1]["event"], "gc")
            self.assertNotIn(old, {row["kb_version_id"] for row in kb.versions()})
        finally:
            _, err = child.communicate("\n", timeout=10)
            self.assertEqual(child.returncode, 0, err)

    def test_inflight_reader_uses_file_lock_even_if_clock_deadline_passes(self):
        kb, version = self._kb()
        directory = kb.root / "snapshots" / version
        with snapshot_lease(directory, kb.root, version):
            entries = list((kb.root / ".active_leases").glob("*.json"))
            self.assertEqual(len(entries), 1)
            record = json.loads(entries[0].read_text())
            self.assertEqual(record["kb_version_id"], version)
            record["expires_at"] = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
            entries[0].write_text(json.dumps(record))
            self.assertIn("lease", gc_snapshots(kb.root)["protected"][version])
        self.assertFalse(entries[0].exists())

    def test_restore_no_vectors_recomputed_and_historical_answer_and_job_resume(self):
        kb, _ = self._kb("qdrant")
        original = self._add(kb, "original", 120)
        amended = pdf(self.path / "amended.pdf", amount=180)
        revised = kb.correct(amended, supersedes_doc_id=original["doc_id"], filing_date="2025-08-15")
        self.assertEqual(revised["status"], "published", revised)
        interrupted = pdf(self.path / "interrupted.pdf", company=CHANGAN, amount=610)
        with patch.object(kb_lifecycle, "verify_snapshot_consistency", side_effect=ValueError("interrupt before commit")):
            pending = kb.add(interrupted, filing_date="2025-04-11")
        self.assertEqual(pending["status"], "failed")
        self.assertEqual(pending["failed_phase"], "verifying")
        session_db = self.path / "live-sessions.sqlite"
        with closing(sqlite3.connect(session_db)) as live:
            live.execute("PRAGMA journal_mode=WAL")
            live.execute("PRAGMA wal_autocheckpoint=0")
            live.execute("CREATE TABLE warm (value TEXT)")
            live.execute("INSERT INTO warm VALUES ('committed through WAL')")
            live.commit()
            self.assertTrue(session_db.with_name(session_db.name + "-wal").is_file())
            backup = self.path / "cold-backup"
            archived = backup_kb(kb.root, backup, include_ops={"sessions_db": session_db})
            self.assertIn("sessions_db", archived["ops"])
            pointer = backup / "current.json"
            data = pointer.read_bytes()
            pointer.write_bytes(data[:-1] + b" ")
            refused = self.path / "refused"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                restore_kb(backup, refused)
            self.assertFalse(refused.exists())
            pointer.write_bytes(data)
            target = self.path / "restored"
            with patch.object(KnowledgeBase, "_vectors", side_effect=AssertionError("restore must reuse vectors")):
                restored = restore_kb(backup, target)
            self.assertEqual(restored["kb_version_id"], revised["kb_version_id"])
        with closing(sqlite3.connect(target / "ops" / "sessions.sqlite")) as db:
            self.assertEqual(db.execute("SELECT value FROM warm").fetchall(), [("committed through WAL",)])
        for snapshot in (target / "snapshots").iterdir():
            self.assertEqual(verify_snapshot_consistency(snapshot)["vector_backend"], "qdrant")
        old_pointer = json.loads((target / "current.json").read_text())
        self.assertEqual(old_pointer["index_identity"], read_index_identity(target))
        restored_kb = KnowledgeBase(target)
        for date, amount in [(None, 180), ("2025-05-01", 120)]:
            client = Mock(config=SimpleNamespace(model="test-offline"))
            client.generate_response.return_value = response(amount)
            answer, _ = ask(restored_kb, client=client, date=date, mode="hybrid")
            self.assertEqual(answer["status"], "answered", answer)
            self.assertEqual(answer["facts"][0]["value"], str(amount))
            self.assertEqual(Path(answer["references"][0]["source"]).parent, target / "documents")
        interrupted.rename(self.path / "removed-original-path.pdf")
        resumed = restored_kb.resume(pending["job_id"])
        self.assertEqual(resumed["status"], "published", resumed)
        self.assertEqual(read_index_identity(target)["kb_version_id"], resumed["kb_version_id"])

    def test_http_gc_uses_ops_security_and_preview_is_safe(self):
        kb, old = self._kb()
        self._add(kb, "report", 200)
        token = "offline-ops-secret"
        with TestClient(create_app(index_dir=kb.root, api_token=token, rate_limit_per_minute=2,
                                   ops_db=self.path / "ops.sqlite", session_db=self.path / "sessions.sqlite",
                                   feedback_dir=self.path / "feedback")) as client:
            self.assertEqual(client.get("/v1/ops/gc/preview").status_code, 401)
            headers = {"Authorization": "Bearer " + token, "X-Request-ID": "gc-check"}
            preview = client.get("/v1/ops/gc/preview?retain_recent=0", headers=headers)
            self.assertEqual(preview.status_code, 200, preview.text)
            self.assertEqual(preview.headers["X-Request-ID"], "gc-check")
            self.assertEqual(preview.json()["candidate_snapshots"], [old])
            self.assertTrue((kb.root / "snapshots" / old).is_dir())
            result = client.post("/v1/ops/gc", json={"retain_recent": 0}, headers=headers)
            self.assertEqual(result.status_code, 200, result.text)
            self.assertFalse((kb.root / "snapshots" / old).exists())
            limited = client.get("/v1/ops/gc/preview", headers=headers)
            self.assertEqual(limited.status_code, 429)
            self.assertIn("Retry-After", limited.headers)
