"""HTTP write retries against the real FastAPI routes and temporary persistent stores."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier, Event
import unittest
from unittest.mock import patch

from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from financial_report_rag.service.api import ROUTE_AUTH_POLICY, create_app, validate_route_auth_policy
from financial_report_rag.service.idempotency import Claim, IdempotencyConflict, IdempotencyStore, Replay
from financial_report_rag.service.job_runner import JobRunner
from financial_report_rag.service.memory_store import ProfileMemoryStore
from financial_report_rag.service.session_store import SessionStore
from scripts.ci.run_release_checks import FORMAL_MODULES
from test_stage13_service_and_sessions import QUERY, FixtureModel, make_pdf
from test_stage14_ops_governance import make_suite


TOKEN = "fixture-idempotency-secret"
KEY = "client.42:op_1-2026"
HEADERS = {"Idempotency-Key": KEY}
SESSIONS = "/v1/sessions"


class WriteIdempotencyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.kb = KnowledgeBase(self.root / "kb")
        self.memory = self.root / "memory.sqlite"

    def app(self, **options):
        return create_app(index_dir=self.kb.root, session_db=self.root / "sessions.sqlite",
                          ops_db=self.root / "ops.sqlite", memory_db=self.memory,
                          api_token=options.pop("api_token", TOKEN), feedback_dir=self.root / "feedback",
                          trace_dir=self.root / "traces", client_factory=FixtureModel, execution_mode="thread",
                          ops_eval_paths=[make_suite(self.root / "cases.jsonl")],
                          ops_thresholds={"min_samples": 2}, **options)

    def client(self, **options):
        token = options.get("api_token", TOKEN)
        return TestClient(self.app(**options), headers={"Authorization": f"Bearer {token}"} if token else {})

    def replay(self, client, path, status, **kwargs):
        first = client.post(path, headers={**HEADERS, "X-Request-ID": "write-1"}, **kwargs)
        self.assertEqual(first.status_code, status, first.text)
        self.assertNotIn("Idempotency-Replayed", first.headers)
        again = client.post(path, headers={**HEADERS, "X-Request-ID": "retry-2"}, **kwargs)
        self.assertEqual(again.status_code, status, again.text)
        self.assertEqual(again.content, first.content)
        self.assertEqual(again.headers["content-type"], first.headers["content-type"])
        self.assertEqual(again.headers["Idempotency-Key"], KEY)
        self.assertEqual(again.headers["Idempotency-Replayed"], "true")
        self.assertEqual(again.headers["X-Request-ID"], "retry-2")
        return first.json()

    def conflict(self, response, code="idempotency_conflict"):
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(response.json()["error_code"], code)
        self.assertEqual(response.json()["request_id"], response.headers["X-Request-ID"])

    def seed(self):
        self.kb.init(vector_backend="bm25")
        return self.kb.add(make_pdf(self.root / "byd_2024.pdf"))

    def test_session_restart_conflict_actor_and_no_header(self):
        with self.client() as client:
            item = self.replay(client, SESSIONS, 201, json={"title": "年报"})
            self.conflict(client.post(SESSIONS, headers=HEADERS, json={"title": "季报"}))
        with self.client() as restarted:
            retry = restarted.post(SESSIONS, headers={**HEADERS, "Content-Type": "application/json"},
                                   content='{ "title" : "年报" }')
            self.assertEqual(retry.json(), item)
            self.assertEqual(retry.headers["Idempotency-Replayed"], "true")
            self.assertEqual(len(restarted.get(SESSIONS).json()), 1)
            for _ in range(2):
                new = restarted.post(SESSIONS, json={"title": "年报"})
                self.assertNotIn("Idempotency-Key", new.headers)
                self.assertNotEqual(new.json()["session_id"], item["session_id"])
            self.assertEqual(len(restarted.get(SESSIONS).json()), 3)
        with self.client(api_token="rotated-token") as rotated:
            other = self.replay(rotated, SESSIONS, 201, json={"title": "年报"})
            self.assertNotEqual(item["session_id"], other["session_id"])

    def test_security_precedes_even_invalid_keys_and_cached_results(self):
        app = self.app(rate_limit_per_minute=1)
        self.assertIn("test_api_idempotency", FORMAL_MODULES)
        self.assertEqual(validate_route_auth_policy(app)["checked_routes"], len(ROUTE_AUTH_POLICY))
        auth = {"Authorization": f"Bearer {TOKEN}"}
        with TestClient(app) as client:
            self.assertEqual(client.post(SESSIONS, headers=HEADERS).status_code, 401)
            self.assertEqual(client.post(SESSIONS, headers={"Idempotency-Key": "!"}).status_code, 401)
            self.assertFalse(app.state.idempotency.path.exists())
            self.assertEqual(client.post(SESSIONS, headers={**auth, **HEADERS}).status_code, 201)
            with patch.object(app.state.idempotency, "claim") as claim:
                denied = client.post(SESSIONS, headers={**HEADERS, "Authorization": "Bearer wrong"})
                self.assertEqual(denied.status_code, 401)
                self.assertEqual(denied.headers["WWW-Authenticate"], "Bearer")
                blocked = client.post(SESSIONS, headers={**auth, **HEADERS})
                self.assertEqual(blocked.status_code, 429)
                self.assertIn("Retry-After", blocked.headers)
                claim.assert_not_called()
        with self.client(api_token="") as anonymous:
            self.assertEqual(anonymous.post("/v1/memory/profiles/a/bookmarks", headers=HEADERS).status_code, 401)
            self.assertFalse(self.memory.exists())

    def test_invalid_keys_and_query_routes_leave_storage_untouched(self):
        with self.client() as client:
            for key in ("", "a" * 129, "a\nb", "x\n", "a b", "bad!", TOKEN, "sk-1234567890abcdef"):
                with self.subTest(key=key):
                    result = client.post(SESSIONS, headers={"Idempotency-Key": key})
                    self.assertEqual(result.status_code, 400, result.text)
                    self.assertEqual(result.json()["error_code"], "invalid_idempotency_key")
                    self.assertNotIn("Idempotency-Key", result.headers)
            self.assertEqual(client.post(SESSIONS, headers=[("Idempotency-Key", "a"),
                                                            ("Idempotency-Key", "b")]).status_code, 400)
            self.assertEqual(client.get(SESSIONS).json(), [])
            sid = client.post(SESSIONS).json()["session_id"]
            for url in ("/v1/qa", "/v1/qa/stream", "/v1/kb/diff", f"/v1/sessions/{sid}/recap"):
                response = client.post(url, json={"unexpected": True}, headers={"Idempotency-Key": "bad!"})
                self.assertEqual(response.status_code, 422, url)
            self.assertFalse(client.app.state.idempotency.path.exists())

    def test_wal_permissions_and_credentials(self):
        path = self.root / "private" / "retries.db"
        secret = "fixture-upstream-key"
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": secret}), self.client(idempotency_db=path) as client:
            item = self.replay(client, SESSIONS, 201, json={"title": f"{TOKEN} Bearer abc123 {secret}"})
            for value in (TOKEN, "abc123", secret):
                self.assertNotIn(value, item["title"])
                self.assertNotIn(value.encode(), path.read_bytes())
            self.assertNotIn(KEY.encode(), path.read_bytes())
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            with client.app.state.idempotency._db() as db:
                self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "wal")
                self.assertEqual(db.execute("PRAGMA secure_delete").fetchone()[0], 1)
                row = db.execute("SELECT * FROM idempotency").fetchone()
                self.assertEqual((row["state"], len(row["request_hash"])), ("completed", 64))

    def test_header_values_cannot_remove_response_fields(self):
        with self.client() as client:
            client.headers["X-API-Key"] = "session_id"
            item = self.replay(client, SESSIONS, 201, json={"title": "年报"})
            self.assertEqual(item["session_id"], client.get(SESSIONS).json()[0]["session_id"])
            client.headers["X-API-Key"] = "fixture-private-api-value"
            result = client.post(SESSIONS, headers={"Idempotency-Key": "another",
                                                   "X-Request-ID": "fixture-private-api-value"},
                                 json={"title": "fixture-private-api-value"})
            self.assertEqual(result.status_code, 422)
            self.assertNotEqual(result.headers["X-Request-ID"], "fixture-private-api-value")
            self.assertNotIn("fixture-private-api-value", result.text)
            self.assertNotIn(b"fixture-private-api-value", client.app.state.idempotency.path.read_bytes())

    def test_in_flight_across_two_app_instances(self):
        entered, release = Event(), Event()
        original = SessionStore.create_session

        def slow_write(store, title):
            entered.set()
            if not release.wait(10):
                raise TimeoutError("blocked write was not released")
            return original(store, title)

        with self.client() as first, self.client() as second, ThreadPoolExecutor(2) as pool, \
             patch.object(SessionStore, "create_session", autospec=True, side_effect=slow_write) as write:
            pending = pool.submit(first.post, SESSIONS, headers=HEADERS)
            try:
                self.assertTrue(entered.wait(5))
                retry = pool.submit(second.post, SESSIONS, headers=HEADERS)
                self.conflict(retry.result(5), "idempotency_in_progress")
                self.conflict(second.post(SESSIONS, headers=HEADERS, json={"title": "different"}))
            finally:
                release.set()
            accepted = pending.result(5)
            self.assertEqual(accepted.status_code, 201)
            self.assertEqual(second.post(SESSIONS, headers=HEADERS).content, accepted.content)
            write.assert_called_once()
            self.assertEqual(len(first.get(SESSIONS).json()), 1)

    def test_cold_start_and_stale_owner_cannot_overwrite_or_release_successor(self):
        path = self.root / "cold.sqlite"
        barrier = Barrier(4)

        def compete(_):
            store = IdempotencyStore(path)
            barrier.wait(5)
            try:
                return store.claim("scope", "key", "hash")
            except IdempotencyConflict as exc:
                return exc.code

        with ThreadPoolExecutor(4) as pool:
            outcomes = list(pool.map(compete, range(4)))
        self.assertEqual(outcomes.count("idempotency_in_progress"), 3)
        owner, = [result for result in outcomes if isinstance(result, Claim)]
        store = IdempotencyStore(path)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("UPDATE idempotency SET expires_at = 0")
        successor = store.claim("scope", "key", "hash")
        store.release(owner)
        snapshot = Replay(201, "application/json", b"{}")
        with self.assertRaises(IdempotencyConflict):
            store.complete(owner, snapshot)
        store.complete(successor, snapshot)
        self.assertEqual(store.claim("scope", "key", "hash"), snapshot)

    def test_exception_explicit_5xx_and_validation_release_claim(self):
        with self.client() as client:
            with patch.object(SessionStore, "create_session", side_effect=RuntimeError("failure")):
                self.assertEqual(client.post(SESSIONS, headers=HEADERS).status_code, 500)
            with patch.object(SessionStore, "create_session", return_value=JSONResponse({}, status_code=503)):
                self.assertEqual(client.post(SESSIONS, headers=HEADERS).status_code, 503)
            self.assertEqual(client.post(SESSIONS, headers=HEADERS, json={"bad": 1}).status_code, 422)
            self.replay(client, SESSIONS, 201)
            self.assertEqual(len(client.get(SESSIONS).json()), 1)

    def test_ttl_starts_at_completion(self):
        with self.client(idempotency_ttl_seconds=10) as client, \
             patch("financial_report_rag.service.idempotency.time", side_effect=[90, 100, 109, 110, 111, 112]):
            initial = self.replay(client, SESSIONS, 201)
            next_item = self.replay(client, SESSIONS, 201)
            self.assertNotEqual(next_item["session_id"], initial["session_id"])
            self.assertEqual(len(client.get(SESSIONS).json()), 2)

    def test_feedback_promote_and_queries(self):
        self.seed()
        with self.client() as client:
            query = {"question": "比亚迪2029年营业收入是多少？", "dry_run": True}
            run = client.post("/v1/qa", headers=HEADERS, json=query).json()
            self.assertNotEqual(run["run_id"], client.post("/v1/qa", headers=HEADERS, json=query).json()["run_id"])
            data = {"run_id": run["run_id"], "rating": "negative", "category": "knowledge_gap"}
            item = self.replay(client, "/v1/feedback", 201, json=data)
            reordered = client.post("/v1/feedback", headers=HEADERS, json=dict(reversed(data.items())))
            self.assertEqual(reordered.headers["Idempotency-Replayed"], "true")
            self.conflict(client.post("/v1/feedback", headers=HEADERS, json={**data, "rating": "positive"}))
            self.assertEqual(len(client.app.state.ops.feedback.list()), 1)
            self.replay(client, "/v1/ops/feedback/promote", 200,
                        json={"feedback_id": item["feedback_id"], "expected_status": ["not_found"]})
            self.assertEqual(len(client.app.state.audit.list_events(category="mutation")), 1)

    def test_pdf_form_fingerprint_job_receipts_and_single_audit(self):
        stable = self.seed()
        pdf = make_pdf(self.root / "byd_2023.pdf", 2023, 95).read_bytes()
        runner = JobRunner(self.kb, execution_mode="thread")
        url = "/v1/kb/documents"
        fields = {"filing_date": "2024-03-31", "operation": "add"}
        files = {"file": ("byd_2023.pdf", pdf)}
        with self.client(job_runner=runner) as client:
            accepted = self.replay(client, url, 202, files=files, data=fields)
            self.conflict(client.post(url, headers=HEADERS, files=files, data={**fields, "candidate_only": "true"}))
            self.conflict(client.post(url, headers=HEADERS, files={"file": ("byd_2023.pdf", pdf + b"x")}, data=fields))
            self.replay(client, "/v1/kb/deprecate", 202, json={"doc_id": stable["doc_id"], "reason": "test"})
            self.replay(client, "/v1/kb/rollback", 202, json={"kb_version_id": stable["kb_version_id"]})
            self.assertEqual(len(list((self.kb.root / "service_jobs").glob("*/task.json"))), 3)
            self.assertCountEqual([e["action"] for e in client.app.state.audit.list_events()],
                                  ["kb.add", "kb.deprecate", "kb.rollback"])
            snapshot = client.app.state.idempotency.path.read_bytes()
            self.assertNotIn(b"%PDF-", snapshot)
            self.assertNotIn(b"byd_2023.pdf", snapshot)
        self.assertEqual(runner.status(accepted["job_id"])["status"], "published")

    def test_upload_limits_apply_before_claim_and_on_spooled_file(self):
        self.seed()
        with self.client(max_upload_bytes=1000) as client:
            for size in (75000, 1500):
                response = client.post("/v1/kb/documents", headers=HEADERS,
                                       files={"file": ("a.pdf", b"%PDF-" + b"x" * size)})
                self.assertEqual(response.status_code, 413, response.text)
            self.assertEqual(client.app.state.audit.list_events(), [])

    def test_resume_scoped_to_specific_job(self):
        self.seed()
        runner = JobRunner(self.kb, execution_mode="thread")
        with self.client(job_runner=runner) as client, patch.object(runner, "resume") as resume:
            for job_id in ("a" * 32, "b" * 32):
                resume.return_value = {"job_id": job_id, "status": "queued"}
                receipt = self.replay(client, f"/v1/kb/jobs/{job_id}/resume", 202)
                self.assertEqual(receipt["job_id"], job_id)
            self.assertEqual(resume.call_count, 2)

    def test_rollout_and_gc(self):
        self.seed()
        candidate = self.kb.add(make_pdf(self.root / "byd_2023.pdf", 2023, 95), candidate_only=True)
        version = candidate["kb_version_id"]
        with self.client() as client:
            gate = self.replay(client, "/v1/ops/gates/evaluate", 200, json={"candidate_version_id": version})
            self.assertEqual(gate["decision"], "pass", gate)
            start = {"candidate_version_id": version, "canary_percent": 100, "gate_id": gate["gate_id"]}
            self.replay(client, "/v1/ops/rollout/start", 200, json=start)
            for _ in range(2):
                review = client.post("/v1/ops/rollout/evaluate", headers=HEADERS, json={"auto_rollback": False})
                self.assertEqual(review.status_code, 200, review.text)
                self.assertNotIn("Idempotency-Key", review.headers)
            self.replay(client, "/v1/ops/rollout/rollback", 200, json={"reason": "exercise"})
            client.post("/v1/ops/rollout/start", json=start).raise_for_status()
            for _ in range(2):
                client.post("/v1/qa", json={"question": QUERY}).raise_for_status()
            self.replay(client, "/v1/ops/rollout/promote", 200, json={"reason": "healthy"})
            self.replay(client, "/v1/ops/gc", 200, json={"retain_recent": 10})
            self.assertCountEqual([e["action"] for e in client.app.state.audit.list_events()],
                                  ["rollout.start", "rollout.rollback", "rollout.start", "rollout.promote", "kb.gc"])

    def test_private_snapshots_follow_memory_erasure_and_profile_scopes(self):
        path = "/v1/memory/profiles/alice"
        proposal = {"memory_type": "explicit_notes", "value": "private-note-1131"}
        fields = {"title": "private-bookmark-1131", "original_query": QUERY, "kb_version_id": "v1"}
        with self.client() as client:
            item = self.replay(client, path + "/proposals", 201, json=proposal)
            other = self.replay(client, "/v1/memory/profiles/bob/proposals", 201,
                                json={**proposal, "value": "other"})
            self.assertNotEqual(item["proposal_id"], other["proposal_id"])
            bookmark = self.replay(client, path + "/bookmarks", 201, json=fields)
            confirmed = self.replay(client, f"{path}/proposals/{item['proposal_id']}/confirm", 200)
            store = ProfileMemoryStore(self.memory)
            self.assertEqual(len(store.list_bookmarks("alice")), 1)
            self.assertTrue(store.delete_memory("alice", confirmed["memory"]["memory_id"]))
            self.assertTrue(store.delete_bookmark("alice", bookmark["bookmark_id"]))
            self.assertNotIn(fields["title"].encode(), self.memory.read_bytes())
            self.assertNotIn(proposal["value"].encode(), self.memory.read_bytes())
            self.assertNotEqual(self.replay(client, path + "/bookmarks", 201, json=fields)["bookmark_id"],
                                bookmark["bookmark_id"])
            self.assertTrue(store.delete_profile("alice"))
            with closing(sqlite3.connect(self.memory)) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM idempotency").fetchone()[0], 1)


if __name__ == "__main__":
    unittest.main()
