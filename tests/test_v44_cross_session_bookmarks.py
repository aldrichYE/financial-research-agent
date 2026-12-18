"""Offline acceptance for cross-session bookmark storage and formal entrypoints."""
from contextlib import closing
from copy import deepcopy
from datetime import date
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from financial_report_rag.ingestion.kb_maintenance import backup_kb, restore_kb
from financial_report_rag.service import memory_store
from financial_report_rag.service.api import ROUTE_AUTH_POLICY, create_app, validate_route_auth_policy
from financial_report_rag.service.memory_store import ProfileMemoryStore, SessionWorkingMemory
from financial_report_rag.service.session_store import SessionStore
from scripts.ci.run_release_checks import FORMAL_MODULES
from test_v40_m1_fact_layer import BYD, report_pdf


ROOT = Path(__file__).resolve().parents[1]
TOKEN = "v44-bookmark-test-token"
QUERY = "比亚迪2024年营业收入是多少？"
CUT_OFF = "2025-06-10"
BOOKMARKS = "/v1/memory/profiles/profile_a/bookmarks"
DIGEST = "a" * 64
REFERENCE = {"doc_id": "original", "source": "/reports/original.pdf", "pages": [2], "source_sha256": DIGEST}


class BookmarkUnitTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = ProfileMemoryStore(self.root / "memory.sqlite")

    def create(self, **overrides):
        fields = {"title": "原始研究", "original_query": QUERY, "kb_version_id": "v1",
                  "evidence_refs": [REFERENCE], "verified_summary": ["营业收入90元"], **overrides}
        return self.store.create_bookmark("alice", **fields)

    def test_validation_normalizes_and_redacts(self):
        self.assertTrue(hasattr(self.store, "create_bookmark"))
        secret = "bookmark_secret_123456"
        bookmark = self.create(title="  原始研究  ", companies=["比亚迪", " 比亚迪 "],
                               periods=[2024, 2023, 2024], metrics=["revenue", "revenue"],
                               as_of_date=date(2025, 6, 10), user_notes=f"API_KEY={secret}",
                               research_context={"display_unit": "yuan", "nested": [f"API_KEY={secret}"]},
                               verified_summary=[f"API_KEY={secret}"])
        self.assertEqual(bookmark["title"], "原始研究")
        self.assertEqual(bookmark["standalone_query"], QUERY)
        self.assertEqual(bookmark["companies"], ["比亚迪"])
        self.assertEqual(bookmark["periods"], [2023, 2024])
        self.assertEqual(bookmark["metrics"], ["revenue"])
        self.assertEqual(bookmark["as_of_date"], CUT_OFF)
        self.assertEqual(bookmark["evidence_refs"], [REFERENCE])
        self.assertNotIn(secret, json.dumps(bookmark))
        self.assertEqual(stat.S_IMODE(self.store.path.stat().st_mode), 0o600)
        with self.store._db() as db:
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "wal")
            self.assertEqual(db.execute("PRAGMA secure_delete").fetchone()[0], 1)

    def test_invalid_structured_fields_and_references(self):
        self.assertTrue(hasattr(self.store, "create_bookmark"))
        for fields in (
            {"title": " "}, {"title": "字" * 161}, {"original_query": ""},
            {"original_query": "问" * 4001}, {"standalone_query": 1},
            {"kb_version_id": ""}, {"kb_version_id": "x" * 81}, {"statement_scope": "other"},
            {"as_of_date": "2025-02-30"}, {"progress_status": "done"}, {"user_notes": "字" * 2001},
            {"user_notes": None}, {"companies": "比亚迪"}, {"companies": [""]}, {"periods": [1999]},
            {"periods": [2100]}, {"periods": ["2024"]}, {"periods": [True]}, {"metrics": [7]},
            {"research_context": []}, {"research_context": {"number": float("nan")}},
            {"verified_summary": [9]}, {"evidence_refs": [{}]},
            {"evidence_refs": [dict(REFERENCE, source="https://example.test/original.pdf")]},
            {"evidence_refs": [dict(REFERENCE, source="/reports/report.txt")]},
            {"evidence_refs": [dict(REFERENCE, pages=[0])]},
            {"evidence_refs": [dict(REFERENCE, source_sha256="f" * 63)]},
        ):
            with self.subTest(fields=tuple(fields)), self.assertRaises(ValueError):
                self.create(**fields)
        self.assertEqual(self.store.list_bookmarks("alice"), [])

    def test_update_preserves_history_and_audit_contains_only_structure(self):
        self.assertTrue(hasattr(self.store, "create_bookmark"))
        private = "private-bookmark-note-213981"
        audit = {"actor": "test"}
        row = self.create(title=private, user_notes=private, audit_context=audit)
        bookmark_id = row["bookmark_id"]
        updated = self.store.update_bookmark("alice", bookmark_id, title="新标题", user_notes="",
                                             progress_status="completed", audit_context=audit)
        editable = {"title", "user_notes", "progress_status", "updated_at"}
        self.assertEqual({key: value for key, value in updated.items() if key not in editable},
                         {key: value for key, value in row.items() if key not in editable})
        self.assertEqual(self.store.list_bookmarks("alice", progress_status="open"), [])
        self.assertEqual(self.store.list_bookmarks("alice", progress_status="completed"), [updated])
        with self.store._db() as db:
            audits = [dict(item) for item in db.execute("SELECT * FROM audit_events ORDER BY created_at")]
        self.assertEqual([item["action"] for item in audits], ["bookmark.create", "bookmark.update"])
        self.assertEqual(set(json.loads(audits[0]["after_json"])),
                         {"bookmark_id", "kb_version_id", "progress_status", "evidence_count"})
        self.assertNotIn(private, json.dumps(audits))

    def test_freshness_reports_all_reasons_without_rewriting_history(self):
        self.assertTrue(hasattr(memory_store, "evaluate_bookmark"))
        row = self.create(as_of_date=CUT_OFF)
        before = deepcopy(row)
        active = {"doc_id": "original", "status": "active", "source_sha256": DIGEST}
        evaluation = memory_store.evaluate_bookmark
        valid = evaluation(row, current_kb_version_id="v1", current_as_of_date=date(2025, 6, 10),
                           current_catalog=[active])
        self.assertEqual(valid["freshness_status"], "valid")
        self.assertFalse(valid["requires_reverification"])
        self.assertEqual(valid["stale_reasons"], [])
        catalog = {"original": dict(active, status="deprecated", source_sha256="b" * 64),
                   "replacement": {"status": "active", "supersedes_doc_id": ["original"]}}
        stale = evaluation(row, current_kb_version_id="v2", current_as_of_date="2025-06-11",
                           current_catalog=catalog)
        self.assertEqual(stale["freshness_status"], "stale")
        self.assertTrue(stale["requires_reverification"])
        self.assertTrue(stale["historical_snapshot_only"])
        self.assertEqual(set(stale["stale_reasons"]),
                         {"kb_version_changed", "as_of_date_changed", "source_doc_missing_or_deprecated",
                          "source_doc_superseded", "source_sha256_changed"})
        self.assertEqual(stale["evidence_refs"], before["evidence_refs"])
        self.assertEqual(stale["verified_summary"], before["verified_summary"])
        self.assertEqual(row, before)
        for current in ({}, [dict(active, status="deprecated")]):
            self.assertEqual(evaluation(row, current_kb_version_id=None, current_as_of_date=CUT_OFF,
                                        current_catalog=current)["stale_reasons"],
                             ["kb_version_changed", "source_doc_missing_or_deprecated"])

    def test_dry_run_receipt_reports_no_drift_for_verified_bookmark(self):
        bookmark = self.create()
        receipt = memory_store.bookmark_verification_receipt(
            bookmark, {"status": "dry_run", "request_id": "dry-run"}, finding=None, catalog={})
        self.assertIs(receipt["changed_from_snapshot"], False)

    def test_not_found_receipt_reports_no_drift_for_empty_manual_bookmark(self):
        bookmark = self.create(verified_summary=[], evidence_refs=[])
        receipt = memory_store.bookmark_verification_receipt(
            bookmark, {"status": "not_found", "request_id": "no-evidence"}, finding=None, catalog={})
        self.assertIs(receipt["changed_from_snapshot"], False)

    def test_owner_scope_and_missing_session(self):
        self.assertTrue(hasattr(self.store, "create_bookmark"))
        bookmark_id = self.create()["bookmark_id"]
        for operation in (self.store.get_bookmark, self.store.update_bookmark, self.store.delete_bookmark):
            with self.subTest(operation=operation.__name__), self.assertRaisesRegex(KeyError, "not_found"):
                operation("bob", bookmark_id)
        self.assertEqual(self.store.list_bookmarks("bob"), [])
        with self.assertRaises(ValueError):
            self.store.list_bookmarks("../bob")
        board = SessionWorkingMemory(SessionStore(self.root / "sessions.sqlite"))
        for profile, message in (("bob", "bookmark"), ("alice", "session")):
            with self.assertRaisesRegex(KeyError, message):
                memory_store.restore_bookmark_to_session(self.store, board, profile_id=profile,
                                                         bookmark_id=bookmark_id, target_session_id="missing",
                                                         current_kb_version_id="v1")

    def test_audit_failure_rolls_back_and_storage_errors_propagate(self):
        self.assertTrue(hasattr(self.store, "create_bookmark"))
        for error in (sqlite3.OperationalError("audit failed"), OSError("disk write failed")):
            with self.subTest(error=type(error)), patch(
                    "financial_report_rag.service.memory_store.AuditWriter.write_in_transaction", side_effect=error):
                with self.assertRaises(type(error)):
                    self.create(audit_context={})
        self.assertEqual(self.store.list_bookmarks("alice"), [])
        with self.store._db() as db:
            db.execute("DROP TABLE research_bookmarks")
        with self.assertRaises(sqlite3.Error):
            self.store.list_bookmarks("alice")


class BookmarkFixture:
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.kb = KnowledgeBase(self.root / "kb")
        self.kb.init(vector_backend="bm25")
        original = report_pdf(self.root / "original.pdf", company=BYD, year=2024,
                              revenue="90", previous="80", net="30")
        self.original = self.kb.add(original, filing_date="2025-03-25")
        self.v1 = self.original["kb_version_id"]
        self.sessions_path = self.root / "sessions.sqlite"
        self.memory_path = self.root / "memory.sqlite"
        self.no_model = Mock(side_effect=AssertionError("offline bookmark acceptance opened a model client"))

    def service(self):
        return create_app(index_dir=self.kb.root, session_db=self.sessions_path, memory_db=self.memory_path,
                          ops_db=self.root / "ops.sqlite", feedback_dir=self.root / "feedback",
                          api_token=TOKEN, client_factory=self.no_model, rate_limit_per_minute=0)

    def client(self):
        return TestClient(self.service(), headers={"Authorization": f"Bearer {TOKEN}"})

    def session(self, client):
        return self.request(client, "POST", "/v1/sessions", status=201)["session_id"]

    def request(self, client, method, path, status=200, **kwargs):
        result = client.request(method, path, **kwargs)
        self.assertEqual(result.status_code, status, result.text)
        return result.json() if result.content else None

    def verified_bookmark(self, client):
        session_id = self.session(client)
        self.request(client, "PUT", f"/v1/sessions/{session_id}/constraints", json={"display_unit": "yuan"})
        qa = self.request(client, "POST", "/v1/qa", json={"question": QUERY, "session_id": session_id,
                           "as_of_date": CUT_OFF, "context_mode": "profile_memory", "profile_id": "profile_a"})
        self.assertEqual(qa["status"], "answered")
        self.assertEqual(qa["facts"][0]["value"], "90")
        bookmark = self.request(client, "POST", BOOKMARKS, status=201,
                                json={"title": "原始年报核验", "user_notes": "原件备注",
                                      "source_session_id": session_id, "source_run_id": qa["run_id"],
                                      "verified_summary": ["untrusted injected summary"], "evidence_refs": []})
        self.assertEqual(bookmark["source_session_id"], session_id)
        self.assertEqual(bookmark["source_run_id"], qa["run_id"])
        self.assertEqual(bookmark["original_query"], QUERY)
        self.assertEqual(bookmark["kb_version_id"], self.v1)
        self.assertEqual(bookmark["as_of_date"], CUT_OFF)
        self.assertNotIn("untrusted injected summary", bookmark["verified_summary"])
        self.assertIn("90元", bookmark["verified_summary"][0])
        ref = bookmark["evidence_refs"][0]
        self.assertEqual(ref["doc_id"], self.original["doc_id"])
        self.assertEqual(ref["source_sha256"], sha256(Path(ref["source"]).read_bytes()).hexdigest())
        self.assertTrue(all(page > 0 for page in ref["pages"]))
        self.assertTrue(bookmark["index_identity_id"])
        return bookmark

    def environment(self):
        return {"FINANCIAL_RAG_INDEX_DIR": str(self.kb.root),
                "FINANCIAL_RAG_MEMORY_DB": str(self.memory_path),
                "FINANCIAL_RAG_SESSION_DB": str(self.sessions_path),
                "FINANCIAL_RAG_OPS_DB": str(self.root / "ops.sqlite"),
                "FINANCIAL_RAG_QUERY_LOG_DIR": str(self.root / "queries"),
                "FINANCIAL_RAG_API_TOKEN": TOKEN}


class BookmarkPersistenceTests(BookmarkFixture, unittest.TestCase):
    def test_service_restart_lists_and_restores_into_another_session(self):
        with self.client() as client:
            bookmark = self.verified_bookmark(client)
        profile_store = ProfileMemoryStore(self.memory_path)
        board = SessionWorkingMemory(SessionStore(self.sessions_path))
        self.assertEqual(profile_store.get_bookmark("profile_a", bookmark["bookmark_id"]), bookmark)
        with self.client() as client:
            target = self.session(client)
            rows = self.request(client, "GET", BOOKMARKS, params={"as_of_date": CUT_OFF})
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["freshness_status"], "valid")
            path = f"{BOOKMARKS}/{bookmark['bookmark_id']}/restore"
            with patch("financial_report_rag.service.api.answer_question") as answer, patch(
                    "financial_report_rag.service.api.RetrieverPool.acquire") as acquire:
                restored = self.request(client, "POST", path, json={"target_session_id": target,
                                                                   "as_of_date": CUT_OFF})
            answer.assert_not_called()
            acquire.assert_not_called()
            self.no_model.assert_not_called()
            self.assertEqual(restored["action"], "restore_scene")
            self.assertFalse(restored["reverified"])
            self.assertTrue(restored["historical_snapshot_only"])
            self.assertEqual(restored["target_session_id"], target)
            self.assertEqual(restored["restored_constraints"], {"focus_companies": [BYD],
                             "statement_scope": "consolidated", "as_of_date": CUT_OFF, "display_unit": "yuan"})
            self.assertEqual(board.get_constraints(target), restored["restored_constraints"])
            self.assertEqual(board.get_findings(target), [])
            with closing(sqlite3.connect(self.root / "ops.sqlite")) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM audit_events WHERE action='bookmark.restore'")
                                 .fetchone()[0], 1)

    def test_forget_physically_erases_bookmark_text_and_preserves_other_owner(self):
        store = ProfileMemoryStore(self.memory_path)
        title, notes = "unique-forget-title-093813ccc", "unique-forget-notes-394155cc"
        fields = {"title": title, "user_notes": notes, "original_query": QUERY, "kb_version_id": self.v1}
        with closing(sqlite3.connect(self.memory_path)) as hold:
            hold.execute("SELECT count(*) FROM research_bookmarks").fetchone()
            store.create_bookmark("profile_a", **fields, audit_context={})
            other = store.create_bookmark("profile_b", **dict(fields, title="保留", user_notes="保留"))
            wal = self.memory_path.with_name("memory.sqlite-wal")
            hold.execute("PRAGMA wal_checkpoint(FULL)").fetchone()
            self.assertIn(title.encode(), self.memory_path.read_bytes())
            self.assertTrue(store.delete_profile("profile_a", audit_context={}))
            self.assertEqual(store.list_bookmarks("profile_a"), [])
            self.assertEqual(store.list_bookmarks("profile_b"), [other])
            self.assertEqual(wal.stat().st_size, 0)
            for path in (self.memory_path, wal, self.memory_path.with_name("memory.sqlite-shm")):
                if path.exists():
                    contents = path.read_bytes()
                    self.assertNotIn(title.encode(), contents)
                    self.assertNotIn(notes.encode(), contents)

    def test_delete_physically_erases_bookmark_text(self):
        store = ProfileMemoryStore(self.memory_path)
        private = "unique-delete-note-389652332"
        bookmark = store.create_bookmark("profile_a", title=private, user_notes=private,
                                         original_query=QUERY, kb_version_id=self.v1)
        self.assertIn(private.encode(), self.memory_path.read_bytes())
        self.assertTrue(store.delete_bookmark("profile_a", bookmark["bookmark_id"]))
        for suffix in ("", "-wal", "-shm"):
            path = self.memory_path.with_name(self.memory_path.name + suffix)
            if path.exists():
                self.assertNotIn(private.encode(), path.read_bytes())

    def test_backup_and_restore_preserve_historical_bookmark(self):
        with self.client() as client:
            bookmark = self.verified_bookmark(client)
        backup, restored = self.root / "backup", self.root / "restored"
        backup_kb(self.kb.root, backup, include_ops={"memory_db": self.memory_path,
                                                     "sessions_db": self.sessions_path})
        restore_kb(backup, restored)
        store = ProfileMemoryStore(restored / "ops/memory.sqlite")
        self.assertEqual(store.get_bookmark("profile_a", bookmark["bookmark_id"]), bookmark)
        self.assertEqual(stat.S_IMODE(store.path.stat().st_mode), 0o600)


class BookmarkAPIIntegrationTests(BookmarkFixture, unittest.TestCase):
    def test_strict_bearer_coverage_and_owner_isolation(self):
        self.assertIn("test_v44_cross_session_bookmarks", FORMAL_MODULES)
        with self.client() as client:
            self.assertEqual(validate_route_auth_policy(client.app)["checked_routes"], len(ROUTE_AUTH_POLICY))
            bookmark = self.verified_bookmark(client)
            target = self.session(client)
            for method, route in [(m, p) for m, p in ROUTE_AUTH_POLICY if "/bookmarks" in p]:
                self.assertEqual(ROUTE_AUTH_POLICY[method, route], "strict_bearer_required")
                path = route.format(profile_id="profile_a", bookmark_id=bookmark["bookmark_id"])
                self.request(client, method, path, status=401, headers={"Authorization": ""})
            other = BOOKMARKS.replace("profile_a", "profile_b")
            self.assertEqual(self.request(client, "GET", other), [])
            path = f"{other}/{bookmark['bookmark_id']}"
            for method, suffix, body in (
                ("GET", "", None), ("PUT", "", {"title": "foreign"}), ("DELETE", "", None),
                ("POST", "/restore", {"target_session_id": target}), ("POST", "/reverify", {}),
            ):
                with self.subTest(method=method, suffix=suffix):
                    self.request(client, method, path + suffix, status=404, json=body)

    def test_restatement_flags_stale_then_explicitly_reverifies_new_numbers(self):
        with self.client() as client:
            bookmark = self.verified_bookmark(client)
            path = f"{BOOKMARKS}/{bookmark['bookmark_id']}"
            restated = report_pdf(self.root / "restated.pdf", company=BYD, year=2024,
                                  revenue="95", previous="80", net="30")
            correction = self.kb.correct(restated, supersedes_doc_id=self.original["doc_id"],
                                         filing_date="2025-06-01")
            v2 = correction["kb_version_id"]
            stale = self.request(client, "GET", path, params={"as_of_date": CUT_OFF})
            self.assertEqual(stale["freshness_status"], "stale")
            self.assertIn("kb_version_changed", stale["stale_reasons"])
            self.assertIn("source_doc_superseded", stale["stale_reasons"])
            target = self.session(client)
            restored = self.request(client, "POST", path + "/restore",
                                    json={"target_session_id": target, "as_of_date": CUT_OFF})
            self.assertEqual(restored["bookmark"], stale)
            response = self.request(client, "POST", path + "/reverify",
                                    json={"target_session_id": target, "kb_version": v2})
            self.assertEqual(response["action"], "reverify_evidence")
            self.assertTrue(response["reverified"])
            self.assertTrue(response["changed_from_snapshot"])
            self.assertEqual(response["historical_bookmark"], stale)
            verified = response["verification_result"]
            self.assertEqual(verified["context_mode"], "profile_memory")
            self.assertEqual(verified["effective_as_of_date"], CUT_OFF)
            self.assertEqual(verified["kb_version_id"], v2)
            self.assertEqual(verified["facts"][0]["value"], "95")
            self.assertEqual(verified["references"][0]["doc_id"], correction["doc_id"])
            self.assertEqual(response["request_id"], verified["request_id"])
            saved = ProfileMemoryStore(self.memory_path).get_bookmark("profile_a", bookmark["bookmark_id"])
            self.assertEqual(saved, bookmark)
            self.no_model.assert_not_called()

    def test_deprecated_source_reverification_reports_lost_evidence_and_preserves_bookmark(self):
        with self.client() as client:
            bookmark = self.verified_bookmark(client)
            path = f"{BOOKMARKS}/{bookmark['bookmark_id']}"
            db = self.enterContext(closing(sqlite3.connect(self.memory_path)))
            db.text_factory = bytes
            select_bookmark = "SELECT * FROM research_bookmarks WHERE profile_id=? AND bookmark_id=?"
            bookmark_key = ("profile_a", bookmark["bookmark_id"])
            original_row = db.execute(select_bookmark, bookmark_key).fetchone()
            self.assertIsNotNone(original_row)

            deprecated = self.kb.deprecate(self.original["doc_id"], reason="Source report withdrawn")
            v2 = deprecated["kb_version_id"]
            self.assertNotEqual(v2, self.v1)
            stale = self.request(client, "GET", path, params={"as_of_date": CUT_OFF})
            self.assertEqual(stale["freshness_status"], "stale")
            self.assertIn("kb_version_changed", stale["stale_reasons"])
            self.assertIn("source_doc_missing_or_deprecated", stale["stale_reasons"])
            self.assertEqual(stale["verified_summary"], bookmark["verified_summary"])
            self.assertEqual(stale["evidence_refs"], bookmark["evidence_refs"])
            target = self.session(client)
            restored = self.request(client, "POST", path + "/restore",
                                    json={"target_session_id": target, "as_of_date": CUT_OFF})
            self.assertEqual(restored["bookmark"], stale)

            receipt = self.request(client, "POST", path + "/reverify",
                                   json={"target_session_id": target, "kb_version": v2, "dry_run": False})
            self.assertEqual(receipt["verification_result"]["status"], "not_found")
            self.assertEqual(receipt["verification_result"]["kb_version_id"], v2)
            self.assertIs(receipt["reverified"], True)
            self.assertEqual(receipt["historical_bookmark"], stale)
            self.assertEqual(db.execute(select_bookmark, bookmark_key).fetchone(), original_row)
            self.no_model.assert_not_called()
            self.assertIs(receipt["changed_from_snapshot"], True)

    def test_source_and_reverification_work_with_direct_snapshot_index(self):
        snapshot = self.kb.root / "snapshots" / self.v1
        app = create_app(index_dir=snapshot, session_db=self.sessions_path, memory_db=self.memory_path,
                         ops_db=self.root / "ops.sqlite", feedback_dir=self.root / "feedback",
                         api_token=TOKEN, client_factory=self.no_model, rate_limit_per_minute=0)
        with TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"}) as client:
            bookmark = self.verified_bookmark(client)
            path = f"{BOOKMARKS}/{bookmark['bookmark_id']}/reverify"
            receipt = self.request(client, "POST", path, json={})
            self.assertFalse(receipt["changed_from_snapshot"])
            self.assertEqual(receipt["verification_result"]["facts"][0]["value"], "90")
            self.no_model.assert_not_called()

    def test_structured_create_update_and_delete(self):
        with self.client() as client:
            bookmark = self.request(client, "POST", BOOKMARKS, status=201, json={
                "title": "manual-private-bookmark-title", "user_notes": "manual-private-bookmark-notes",
                "original_query": QUERY, "kb_version_id": self.v1, "companies": [BYD], "periods": [2024],
            })
            path = f"{BOOKMARKS}/{bookmark['bookmark_id']}"
            self.request(client, "PUT", path, status=422, json={"verified_summary": ["rewrite"]})
            updated = self.request(client, "PUT", path, json={"user_notes": "", "progress_status": "in_progress"})
            self.assertEqual(updated["user_notes"], "")
            self.assertEqual(self.request(client, "GET", BOOKMARKS, params={"progress_status": "open"}), [])
            self.assertEqual(self.request(client, "GET", path)["original_query"], QUERY)
            self.request(client, "DELETE", path, status=204)
            self.request(client, "GET", path, status=404)


class BookmarkCLIIntegrationTests(BookmarkFixture, unittest.TestCase):
    def test_cli_bookmark_commands(self):
        self.assertTrue(hasattr(ProfileMemoryStore, "create_bookmark"))
        sid = SessionStore(self.sessions_path).create_session()["session_id"]

        def cli(command, *args):
            process = subprocess.run(
                [sys.executable, "-B", str(ROOT / "scripts/service/manage_memory.py"), command, "profile_a",
                 "--session-db", str(self.sessions_path), "--memory-db", str(self.memory_path),
                 "--json", *map(str, args)], cwd=ROOT, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            return json.loads(process.stdout)

        created = cli("bookmark-create", "--data", json.dumps({
            "title": "CLI", "original_query": QUERY, "companies": [BYD], "kb_version_id": self.v1,
            "as_of_date": CUT_OFF,
        }))
        bookmark_id = created["bookmark_id"]
        target = ("--index-dir", self.kb.root, "--kb-version", self.v1, "--as-of-date", CUT_OFF)
        self.assertEqual(cli("bookmark-list", *target)[0]["freshness_status"], "valid")
        self.assertEqual(cli("bookmark-get", bookmark_id, *target)["bookmark_id"], bookmark_id)
        self.assertEqual(cli("bookmark-update", bookmark_id, "--progress-status", "completed")["progress_status"],
                         "completed")
        self.assertEqual(cli("bookmark-restore", bookmark_id, sid, *target)["restored_constraints"],
                         {"focus_companies": [BYD], "as_of_date": CUT_OFF})
        self.assertTrue(cli("bookmark-delete", bookmark_id)["deleted"])
        self.assertEqual(cli("bookmark-list", *target), [])


class BookmarkStreamlitIntegrationTests(BookmarkFixture, unittest.TestCase):
    def exercise_panel(self, ui, suffix):
        def button(label):
            return next(item for item in ui.button if item.label == label)

        ui.button(key="new_session").click().run()
        ui.selectbox(key=f"context_mode_{suffix}").select("profile_memory").run()
        ui.text_input(key=f"memory_profile_{suffix}").set_value("profile_a").run()
        next(item for item in ui.text_area if item.label == "问题").set_value(QUERY)
        ui.checkbox(key="retrieval_only").uncheck()
        ui.button(key="run_answer").click().run()
        self.assertTrue(any(item.value.endswith("跨会话研究书签") for item in ui.markdown))
        next(item for item in ui.text_input if item.label == "书签标题").set_value("页面书签")
        button("保存书签").click().run()
        store = ProfileMemoryStore(self.memory_path)
        bookmark = store.list_bookmarks("profile_a")[0]
        self.assertIn("90元", bookmark["verified_summary"][0])
        self.assertTrue(any(item.value == "valid" for item in ui.caption))

        ui.button(key="new_session").click().run()
        target = ui.selectbox(key=f"session_selector_{suffix}").value
        self.assertNotEqual(target, bookmark["source_session_id"])
        with patch("financial_report_rag.generation.answer_service.answer_question") as local_answer, patch(
                "financial_report_rag.service.api.answer_question") as api_answer:
            button("恢复研究现场").click().run()
        local_answer.assert_not_called()
        api_answer.assert_not_called()
        self.assertEqual(SessionWorkingMemory(SessionStore(self.sessions_path)).get_constraints(target),
                         {"focus_companies": [BYD], "statement_scope": "consolidated"})
        button("重新检索核验").click().run()
        self.assertTrue(any("本次核验结果" in item.value for item in ui.markdown))
        self.assertTrue(any("90" in item.value for item in ui.markdown))
        next(item for item in ui.text_area if item.label == "书签备注").set_value("页面更新")
        next(item for item in ui.selectbox if item.label == "书签进度").select("completed")
        button("更新书签").click().run()
        updated = store.get_bookmark("profile_a", bookmark["bookmark_id"])
        self.assertEqual(updated["progress_status"], "completed")
        self.assertEqual(updated["user_notes"], "页面更新")
        self.assertEqual(updated["evidence_refs"], bookmark["evidence_refs"])
        button("删除书签").click().run()
        self.assertEqual(store.list_bookmarks("profile_a"), [])
        next(item for item in ui.radio if item.label == "书签来源").set_value("手动填写").run()
        next(item for item in ui.text_input if item.label == "书签标题").set_value("手写研究现场")
        next(item for item in ui.text_input if item.label == "书签年份（逗号分隔）").set_value("2024,2023")
        next(item for item in ui.text_area if item.label == "书签研究问题").set_value(QUERY)
        button("保存书签").click().run()
        manual = store.list_bookmarks("profile_a")[0]
        self.assertEqual(manual["periods"], [2023, 2024])
        self.assertIsNone(manual["source_run_id"])
        button("遗忘此 Profile").click().run()
        self.assertEqual(store.list_bookmarks("profile_a"), [])
        self.assertFalse(ui.exception)

    def test_local_panel_saves_verified_qa_and_uses_distinct_actions(self):
        with patch.dict(os.environ, self.environment()), patch(
                "financial_report_rag.generation.llm_client.OpenAIChatClient.generate_response",
                side_effect=AssertionError("offline bookmark acceptance called a model")):
            ui = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=30).run()
            self.exercise_panel(ui, "local")

    def test_fastapi_panel_saves_verified_qa_and_calls_bookmark_actions(self):
        origin = "http://127.0.0.1:8999"
        requests = []
        with self.client() as server:
            class HTTPBridge:
                def __init__(self, **_):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *_):
                    pass

                def request(self, method, url, **options):
                    if not url.startswith(origin + "/"):
                        raise AssertionError("unexpected API destination")
                    path = url.removeprefix(origin)
                    requests.append((method, path))
                    return server.request(method, path, **options)

            with patch.dict(os.environ, {**self.environment(), "FINANCIAL_RAG_API_URL": origin}), patch(
                    "httpx.Client", HTTPBridge):
                ui = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=30).run()
                ui.selectbox(key="qa_transport").select("FastAPI 服务").run()
                self.exercise_panel(ui, sha256(origin.encode()).hexdigest()[:12])
        for ending in ("/restore", "/reverify"):
            self.assertEqual(sum(method == "POST" and path.endswith(ending) for method, path in requests), 1)
        self.no_model.assert_not_called()
