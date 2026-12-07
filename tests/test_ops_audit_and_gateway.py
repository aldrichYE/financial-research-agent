"""Tests for LLM streaming/pooling, end-to-end X-Request-ID, typo correction, AuditWriter, route gate, and ops funnel."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import httpx
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from financial_report_rag.generation.answer_service import answer_question
from financial_report_rag.generation.llm_client import (
    OpenAIChatClient,
    OpenAIChatConfig,
    create_shared_http_client,
)
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from financial_report_rag.ingestion.bm25_corpus import build_corpus
from financial_report_rag.ingestion.hybrid_index import build_cloud_vector_index
from financial_report_rag.retrieval.embeddings import FlagEmbeddingModel
from financial_report_rag.retrieval.query_service import run_evidence_query
from financial_report_rag.retrieval.query_rewrite import _TYPO_MAP, correct_financial_typos
from financial_report_rag.retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig
from financial_report_rag.service.api import (
    ROUTE_AUTH_POLICY,
    create_app,
    validate_route_auth_policy,
)
from financial_report_rag.service.audit import AuditWriter
from financial_report_rag.service.memory_store import ProfileMemoryStore
from financial_report_rag.service.session_store import SessionStore
from test_stage12_kb_lifecycle import BYD
from test_stage13_service_and_sessions import QUERY, FixtureModel, make_pdf
from test_stage14_ops_governance import make_suite
from test_stage7_cloud_embedding import ENV, fake_response, write_report
from test_v40_m1_fact_layer import report_pdf


ROOT = Path(__file__).resolve().parents[1]


class GatewayStreamingAndRequestIdTests(unittest.TestCase):
    def test_shared_http_pool_request_id_header_and_streaming(self):
        pool = create_shared_http_client(timeout=30.0, max_connections=8, max_keepalive_connections=4)
        try:
            client = OpenAIChatClient(
                OpenAIChatConfig(api_key="test-key-1234", base_url="http://127.0.0.1:9/v1", model="deepseek-chat"),
                http_client=pool,
            )
            mock_create = MagicMock()
            mock_create.return_value = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
            )
            client.client = SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create)),
                close=MagicMock(),
            )

            # 1) request_id propagates as X-Request-ID extra_headers
            client.generate_response([{"role": "user", "content": "hi"}], request_id="req-hdr-001")
            _, kwargs = mock_create.call_args
            self.assertEqual(kwargs["extra_headers"], {"X-Request-ID": "req-hdr-001"})

            # 2) Omitting request_id leaves extra_headers unset (backward compatible)
            client.generate_response([{"role": "user", "content": "hi"}])
            _, kwargs_no_id = mock_create.call_args
            self.assertNotIn("extra_headers", kwargs_no_id)

            # 3) Streaming yields incremental chunks and final usage without buffering
            mock_create.return_value = iter([
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="你好"), finish_reason=None)], usage=None),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="，世界"), finish_reason="stop")],
                                usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3, total_tokens=8)),
            ])
            chunks = list(client.generate_stream([{"role": "user", "content": "hi"}], request_id="req-stream-001"))
            _, stream_kwargs = mock_create.call_args
            self.assertTrue(stream_kwargs["stream"])
            self.assertEqual(stream_kwargs["extra_headers"], {"X-Request-ID": "req-stream-001"})
            self.assertEqual("".join(item["delta"] for item in chunks), "你好，世界")
            self.assertEqual(chunks[-1]["finish_reason"], "stop")
            self.assertEqual(chunks[-1]["usage"]["total_tokens"], 8)

            # 4) Closing client with caller-owned pool does NOT close the shared pool
            client.close()
            client.client.close.assert_not_called()
            self.assertFalse(pool.is_closed)
        finally:
            pool.close()

    def test_http_ids_reach_both_retrieval_providers_and_the_shared_llm_pool(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "report.pdf"
            write_report(source)
            build_corpus([source], root / "bm25")
            with patch.dict(os.environ, ENV), patch.object(FlagEmbeddingModel, "_cloud_request", side_effect=fake_response):
                build_cloud_vector_index(root / "bm25", root / "hybrid")
            calls = []

            def send(request, timeout):
                payload = json.loads(request.data)
                embedding = request.full_url.endswith("/embeddings")
                headers = {key.lower(): value for key, value in request.header_items()}
                calls.append(("embedding" if embedding else "rerank", headers.get("x-request-id")))
                data = fake_response(payload) if embedding else {"output": {"results": [
                    {"index": i, "relevance_score": 1.0 - i * .01}
                    for i, _ in enumerate(payload["input"]["documents"])]}}
                return BytesIO(json.dumps(data).encode())

            def llm(request):
                calls.append(("llm", request.headers.get("x-request-id")))
                content = json.dumps({"status": "insufficient", "missing": ["fixture"],
                                      "facts": [], "calculations": [], "analysis": []})
                return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})

            pool = httpx.Client(transport=httpx.MockTransport(llm))
            self.addCleanup(pool.close)
            query = "经营活动现金净额"
            with patch.dict(os.environ, {**ENV, "DEEPSEEK_API_KEY": "fixture-key"}), \
                 patch("financial_report_rag.service.api.create_shared_http_client", return_value=pool), \
                 patch("financial_report_rag.retrieval.embeddings.build_opener", return_value=SimpleNamespace(open=send)), \
                 patch("financial_report_rag.retrieval.reranker.build_opener", return_value=SimpleNamespace(open=send)):
                index = root / "hybrid"
                app = create_app(index_dir=index, ops_db=root / "ops.sqlite", session_db=root / "sessions.sqlite",
                                 feedback_dir=root / "feedback", api_token="")
                with TestClient(app) as client, ThreadPoolExecutor(2) as workers:
                    def ask(rid):
                        reply = client.post("/v1/qa", headers={"X-Request-ID": rid}, json={
                            "question": query, "retrieval_mode": "hybrid", "rerank_mode": "cloud"})
                        self.assertEqual(reply.status_code, 200, reply.text)
                        body = reply.json()
                        self.assertIsNone(body["error"], body)
                        self.assertEqual(body["request_id"], rid)
                        self.assertEqual(body["pipeline_trace_summary"]["retrieval_calls"], 1)

                    ids = ("cloud-FIRST", "cloud-SECOND")
                    list(workers.map(ask, ids))
                    self.assertFalse(pool.is_closed)
                self.assertTrue(pool.is_closed)
                self.assertCountEqual(calls, [(kind, rid) for kind in ("embedding", "rerank", "llm") for rid in ids])
                calls.clear()
                router = RoutedRetriever(RoutedRetrieverConfig(
                    index_dir=str(index), retrieval_mode="hybrid", rerank_mode="cloud"))
                try:
                    run_evidence_query(router, query)
                finally:
                    router.close()
                self.assertCountEqual(calls, [("embedding", None), ("rerank", None)])

    def test_asgi_disconnect_cancels_remaining_work_and_releases_the_lease(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            kb = KnowledgeBase(root / "kb")
            kb.init(vector_backend="bm25")
            kb.add(make_pdf(root / "byd_2024.pdf"))
            db = SessionStore(root / "sessions.sqlite")
            sid = db.create_session()["session_id"]
            payload = json.dumps({"question": QUERY, "session_id": sid}).encode()

            for interrupted_stage in ("retrieval", "generation"):
                with self.subTest(stage=interrupted_stage):
                    entered, release = Event(), Event()
                    model = FixtureModel()
                    provider = Mock(wraps=model.generate_response)
                    original_retrieve = RoutedRetriever.retrieve

                    def pause():
                        entered.set()
                        if not release.wait(5):
                            raise TimeoutError("test did not release the blocked call")

                    def retrieve(router, *args, **kwargs):
                        if interrupted_stage == "retrieval":
                            pause()
                        return original_retrieve(router, *args, **kwargs)

                    def generate(*args, **kwargs):
                        if interrupted_stage == "generation":
                            pause()
                        return provider(*args, **kwargs)

                    app = create_app(index_dir=kb.root, ops_db=root / "ops.sqlite", session_db=db.path,
                                     feedback_dir=root / "feedback", trace_dir=root / "traces",
                                     api_token="", client_factory=lambda: SimpleNamespace(
                                         config=model.config, generate_response=generate))
                    async def scenario():
                        gone, http_start = asyncio.Event(), asyncio.Event()
                        incoming = asyncio.Queue()
                        incoming.put_nowait({"type": "http.request", "body": payload})
                        sent = []

                        async def receive():
                            if not incoming.empty():
                                return incoming.get_nowait()
                            await gone.wait()
                            return {"type": "http.disconnect"}

                        async def send(message):
                            sent.append(message)
                            if message["type"] == "http.response.start":
                                http_start.set()

                        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
                                 "http_version": "1.1", "method": "POST", "path": "/v1/qa/stream",
                                 "query_string": b"", "root_path": "", "scheme": "http", "server": ("app", 80),
                                 "client": ("127.0.0.1", 1000), "headers": [(b"content-type", b"application/json")]}
                        async with app.router.lifespan_context(app):
                            task = asyncio.create_task(app(scope, receive, send))
                            try:
                                await asyncio.wait_for(http_start.wait(), timeout=3)
                                self.assertTrue(await asyncio.to_thread(entered.wait, 3))
                                self.assertEqual(app.state.retriever_pool.stats()["active_leases"], 1)
                                gone.set()
                                await asyncio.wait_for(task, timeout=3)
                                self.assertTrue(next(iter(app.state.stream_tasks.values())).is_set())
                            finally:
                                gone.set()
                                release.set()
                            await asyncio.wait_for(asyncio.gather(*list(app.state.stream_tasks)), timeout=4)
                            self.assertFalse(app.state.stream_tasks)
                            self.assertEqual(app.state.retriever_pool.stats()["active_leases"], 0)
                            self.assertFalse(app.state.http_pool.is_closed)
                        self.assertTrue(app.state.http_pool.is_closed)
                        data = b"".join(message.get("body", b"") for message in sent)
                        for event in (b"event: final", b"event: delta", b"event: done"):
                            self.assertNotIn(event, data)

                    with patch.object(RoutedRetriever, "retrieve", retrieve):
                        asyncio.run(scenario())
                    self.assertEqual(provider.call_count, int(interrupted_stage == "generation"))
                    self.assertFalse(db.get_session(sid)["turns"])
                    self.assertFalse(list((root / "traces").glob("*.json")))


class FinancialTypoCorrectionTests(unittest.TestCase):
    def test_financial_typo_map_has_no_identity_mappings(self):
        self.assertEqual([wrong for wrong, right in _TYPO_MAP.items() if wrong == right], [])

    def test_correct_financial_typos_and_end_to_end_fact_lookup(self):
        fixed, edits = correct_financial_typos("比雅迪2024年合并营业收人和净利闰以及现今流是多少？")
        self.assertEqual(fixed, "比亚迪2024年合并营业收入和净利润以及现金流是多少？")
        self.assertEqual([e["from"] for e in edits], ["比雅迪", "营业收人", "净利闰", "现今流"])

        unchanged, no_edits = correct_financial_typos("比亚迪2024年营业收入是多少？")
        self.assertEqual(unchanged, "比亚迪2024年营业收入是多少？")
        self.assertEqual(no_edits, [])
        self.assertEqual(correct_financial_typos("比亚迪2024年总负债是多少？"), ("比亚迪2024年总负债是多少？", []))

        with TemporaryDirectory() as directory:
            tmp = Path(directory)
            kb = KnowledgeBase(tmp / "kb")
            kb.init(vector_backend="bm25")
            kb.add(report_pdf(tmp / "byd_2024.pdf", company=BYD, year=2024, revenue="90"), filing_date="2025-03-25")

            result, _ = answer_question(
                lambda cfg: RoutedRetriever(cfg),
                "比雅迪2024年合并营业收人是多少？",
                index_dir=kb.root,
                client_factory=lambda: Mock(),
                dry_run=True,
                request_id="req-typo-001",
            )
            self.assertEqual(result["status"], "answered")
            self.assertEqual(result["request_id"], "req-typo-001")
            self.assertEqual(result["pipeline_trace"]["request_id"], "req-typo-001")
            self.assertEqual(len(result["typo_corrections"]), 2)
            prepare_out = result["pipeline_trace"]["stages"][0]["output"]
            self.assertEqual(prepare_out["request_id"], "req-typo-001")
            self.assertEqual(len(prepare_out["typo_corrections"]), 2)
            self.assertIn("90", result["answer"])


class MutationCoverageTests(unittest.TestCase):
    token = "gateway-fixture-bearer-123"

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.kb = KnowledgeBase(self.root / "kb")
        self.assertEqual(self.kb.init(vector_backend="bm25")["status"], "published")
        self.stable = self.kb.add(make_pdf(self.root / "byd_2024.pdf"))
        self.assertEqual(self.stable["status"], "published")
        self.newer = make_pdf(self.root / "byd_2023.pdf", 2023, 95)

    def app(self, **settings):
        return create_app(index_dir=self.kb.root, session_db=self.root / "sessions.sqlite",
                          feedback_dir=self.root / "feedback", ops_db=self.root / "ops.sqlite",
                          api_token=self.token, client_factory=FixtureModel, execution_mode="thread",
                          ops_eval_paths=[make_suite(self.root / "suite.jsonl")],
                          ops_thresholds={"min_samples": 2}, **settings)

    def auth(self):
        return {"Authorization": f"Bearer {self.token}"}

    def mutation(self, client, method, path, request_id, action, status, **payload):
        response = client.request(method, path, headers={"X-Request-ID": request_id}, **payload)
        self.assertEqual(response.status_code, status, response.text)
        self.assertEqual(response.headers["x-request-id"], request_id)
        events = client.get("/v1/ops/audit", params={"request_id": request_id, "category": "mutation"}).json()
        self.assertEqual(len(events), 1, events)
        event = events[0]
        self.assertEqual((event["action"], event["status_code"], event["actor"], event["method"], event["path"]),
                         (action, status, "bearer", method, path))
        self.assertNotIn(self.token, json.dumps(event))
        return event, response.json() if response.content else None

    def wait_job(self, client, receipt):
        deadline = monotonic() + 10
        while monotonic() < deadline:
            state = client.get(f"/v1/kb/jobs/{receipt['job_id']}").json()
            if state["status"] in {"published", "failed"}:
                self.assertEqual(state["status"], "published", state)
                return state
            sleep(.02)
        self.fail("job not published")

    def test_kb_queue_gc_and_session_snapshots(self):
        stable = self.stable["kb_version_id"]
        with TestClient(self.app(rate_limit_per_minute=0), headers=self.auth()) as client:
            event, queued = self.mutation(
                client, "POST", "/v1/kb/documents", "audit-add", "kb.add", 202,
                files={"file": (f"{self.token}.pdf", self.newer.read_bytes())},
                data={"filing_date": "2024-04-03"})
            self.assertEqual(event["before"]["kb_version_id"], stable)
            self.assertEqual(event["after"], {**queued, "operation": "add", "candidate_only": False,
                                              "report_version": "original", "filing_date": "2024-04-03"})
            self.assertEqual(event["resource_id"], queued["job_id"])
            added = self.wait_job(client, queued)
            event, queued = self.mutation(client, "POST", "/v1/kb/deprecate", "audit-deprecate", "kb.deprecate", 202,
                                          json={"doc_id": added["doc_id"], "reason": self.token})
            self.assertEqual(event["before"]["kb_version_id"], added["kb_version_id"])
            self.assertEqual(event["after"]["doc_id"], added["doc_id"].replace(self.token, "[REDACTED]"))
            removed = self.wait_job(client, queued)
            event, queued = self.mutation(client, "POST", "/v1/kb/rollback", "audit-rollback", "kb.rollback", 202,
                                          json={"kb_version_id": stable})
            self.assertEqual(event["before"]["kb_version_id"], removed["kb_version_id"])
            self.assertEqual(event["after"]["target_version_id"], stable)
            self.wait_job(client, queued)
            event, collected = self.mutation(client, "POST", "/v1/ops/gc", "audit-gc", "kb.gc", 200,
                                             json={"retain_recent": 10})
            self.assertEqual(event["before"]["retain_recent"], 10)
            self.assertEqual(event["after"]["kb_version_id"], stable)
            self.assertEqual(event["after"]["reclaimed_bytes"], collected["reclaimed_bytes"])
            sid = client.post("/v1/sessions").json()["session_id"]
            path = f"/v1/sessions/{sid}"
            event, state = self.mutation(client, "PUT", path + "/constraints", "audit-policy-1",
                                         "session.constraints.update", 200, json={"display_unit": "yi_yuan"})
            self.assertEqual(event["before"], {})
            self.assertEqual(event["after"], state)
            event, state = self.mutation(client, "PUT", path + "/constraints", "audit-policy-2",
                                         "session.constraints.update", 200, json={"display_unit": "yuan"})
            self.assertEqual(event["before"], {"display_unit": "yi_yuan"})
            self.assertEqual(event["after"], state)
            event, _ = self.mutation(client, "DELETE", path, "audit-delete", "session.delete", 204)
            self.assertEqual(event["before"], {"exists": True})
            self.assertEqual(event["after"], {"exists": False})
            self.assertEqual(client.get(path).status_code, 404)

    def test_rollout_start_promote_and_rollback_snapshots(self):
        candidate = self.kb.add(self.newer, candidate_only=True)["kb_version_id"]
        with TestClient(self.app(rate_limit_per_minute=0), headers=self.auth()) as client:
            path = "/v1/ops/rollout"
            gate = client.post("/v1/ops/gates/evaluate", json={"candidate_version_id": candidate}).json()
            self.assertEqual(gate["decision"], "pass", gate)
            start = {"candidate_version_id": candidate, "canary_percent": 100, "gate_id": gate["gate_id"]}
            event, _ = self.mutation(client, "POST", path + "/start", "audit-start", "rollout.start", 200, json=start)
            self.assertEqual(event["before"]["status"], "idle")
            self.assertEqual(event["after"]["canary_version_id"], candidate)
            event, _ = self.mutation(client, "POST", path + "/rollback", "audit-stop", "rollout.rollback", 200,
                                      json={"reason": self.token})
            self.assertEqual(event["before"]["status"], "active")
            self.assertEqual(event["after"]["status"], "rolled_back")
            client.post(path + "/start", json=start).raise_for_status()
            for _ in range(2):
                qa = client.post("/v1/qa", json={"question": QUERY})
                self.assertEqual(qa.json()["rollout_bucket"], "canary")
            event, _ = self.mutation(client, "POST", path + "/promote", "audit-promote", "rollout.promote", 200,
                                      json={"reason": self.token})
            self.assertEqual(event["before"]["current_version_id"], self.stable["kb_version_id"])
            self.assertEqual(event["after"]["current_version_id"], candidate)
            self.assertEqual(event["after"]["status"], "promoted")

    def test_429_persists_an_independent_security_event(self):
        app = self.app(rate_limit_per_minute=1)
        with TestClient(app, headers=self.auth()) as client:
            client.get("/v1/kb/status").raise_for_status()
            denied = client.post("/v1/ops/gc", headers={"X-Request-ID": "audit-limit"}, json={"retain_recent": 0})
            self.assertEqual(denied.status_code, 429)
            self.assertEqual(denied.headers["x-request-id"], "audit-limit")
            self.assertGreater(int(denied.headers["retry-after"]), 0)
        events = app.state.audit.list_events(request_id="audit-limit")
        self.assertEqual(len(events), 1)
        row = events[0]
        self.assertEqual((row["category"], row["status_code"], row["action"], row["actor"], row["path"]),
                         ("security", 429, "rate_limited", "bearer", "/v1/ops/gc"))
        self.assertIsNone(row["before"])
        self.assertIsNone(row["after"])
        self.assertFalse(app.state.ops.telemetry.runs())


class AuditWriterRouteGateAndFunnelTests(unittest.TestCase):
    def test_unit_of_work_transactional_commit_and_rollback(self):
        with TemporaryDirectory() as directory:
            tmp = Path(directory)
            db_path = tmp / "memory.sqlite"
            store = ProfileMemoryStore(db_path)

            # 1) Atomic commit: upsert_profile + audit row commit together
            store.upsert_profile(
                "analyst-1",
                {"watchlist_companies": ["比亚迪"]},
                audit_context={"request_id": "req-uow-1", "actor": "bearer", "action": "profile.upsert"},
            )
            writer = AuditWriter(db_path)
            events = writer.list_events(category="mutation")
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["resource_id"], "analyst-1")
            self.assertIsNone(events[0]["before"])
            self.assertEqual(events[0]["after"]["watchlist_count"], 1)

            # 2) Atomic rollback: exception inside same transaction rolls back BOTH data and audit row
            with closing(sqlite3.connect(db_path)) as conn:
                conn.execute("CREATE TABLE mutation_fixture (value TEXT)")
                try:
                    with conn:
                        conn.execute("INSERT INTO mutation_fixture VALUES ('must roll back')")
                        AuditWriter.write_in_transaction(
                            conn,
                            category="mutation",
                            action="profile.rollback_test",
                            status_code=200,
                            request_id="req-uow-rollback",
                            actor="bearer",
                            method="PUT",
                            path="/v1/memory/profiles/analyst-1",
                            resource_id="analyst-1",
                        )
                        raise RuntimeError("simulated failure")
                except RuntimeError:
                    pass
                self.assertEqual(conn.execute("SELECT value FROM mutation_fixture").fetchall(), [])
            rolled = writer.list_events(request_id="req-uow-rollback")
            self.assertEqual(rolled, [])

    def test_ci_route_auth_gate_passes_and_catches_unregistered_route(self):
        with TemporaryDirectory() as directory:
            tmp = Path(directory)
            app = create_app(
                index_dir=tmp / "kb",
                session_db=tmp / "sessions.sqlite",
                memory_db=tmp / "memory.sqlite",
                feedback_dir=tmp / "feedback",
                ops_db=tmp / "ops.sqlite",
                execution_mode="thread",
            )
            summary = validate_route_auth_policy(app)
            self.assertEqual(summary["checked_routes"], len(ROUTE_AUTH_POLICY))
            self.assertGreaterEqual(summary["strict_bearer_routes"], 15)

            # Adding an unregistered route must fail the CI route auth gate
            @app.get("/v1/ops/rogue")
            def rogue():
                return {"ok": True}

            with self.assertRaisesRegex(ValueError, "未在 ROUTE_AUTH_POLICY 登记的新路由"):
                validate_route_auth_policy(app)

    def test_security_audit_funnel_top_refused_promote_and_ui_dashboard(self):
        with TemporaryDirectory() as directory:
            tmp = Path(directory)
            kb = KnowledgeBase(tmp / "kb")
            kb.init(vector_backend="bm25")
            kb.add(report_pdf(tmp / "byd_2024.pdf", company=BYD, year=2024, revenue="90"), filing_date="2025-03-25")

            token = "ops-audit-secret-token-999"
            captured_request_ids: list[str | None] = []

            class SpyClient:
                config = SimpleNamespace(model="spy-model")

                def generate_response(self, messages, *, response_format=None, extra_body=None, request_id=None):
                    captured_request_ids.append(request_id)
                    return SimpleNamespace(
                        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(
                            content=json.dumps({"status": "insufficient", "facts": [], "calculations": [],
                                                "analysis": [], "missing": ["证据不足"]}, ensure_ascii=False)
                        ))],
                    )

            app = create_app(
                index_dir=kb.root,
                session_db=tmp / "sessions.sqlite",
                memory_db=tmp / "memory.sqlite",
                feedback_dir=tmp / "feedback",
                ops_db=tmp / "ops.sqlite",
                api_token=token,
                rate_limit_per_minute=20,
                client_factory=SpyClient,
                execution_mode="thread",
            )
            headers = {"Authorization": f"Bearer {token}"}
            with TestClient(app) as client:
                self.assertFalse(app.state.http_pool.is_closed)

                # 1) Trigger 401 denial -> independently persisted in audit_events
                denied = client.get("/v1/ops/summary", headers={"X-Request-ID": "req-401-denied"})
                self.assertEqual(denied.status_code, 401)

                # 2) Run answered fact query (with typo!) + refused out-of-scope query + LLM query with X-Request-ID
                r_ok = client.post(
                    "/v1/qa",
                    headers={**headers, "X-Request-ID": "req-qa-ok-1"},
                    json={"question": "比雅迪2024年合并营业收人是多少？", "retrieval_mode": "bm25", "dry_run": False},
                )
                self.assertEqual(r_ok.status_code, 200, r_ok.text)
                ok_body = r_ok.json()
                self.assertEqual(ok_body["status"], "answered")

                r_refuse = client.post(
                    "/v1/qa",
                    headers={**headers, "X-Request-ID": "req-qa-refuse-1"},
                    json={"question": "比亚迪2029年营业收入是多少？", "retrieval_mode": "bm25", "dry_run": False},
                )
                self.assertEqual(r_refuse.status_code, 200)
                refuse_body = r_refuse.json()
                self.assertEqual(refuse_body["status"], "not_found")

                r_llm = client.post(
                    "/v1/qa",
                    headers={**headers, "X-Request-ID": "req-qa-llm-1"},
                    json={"question": "比亚迪2024年销售费用变动原因是什么？", "retrieval_mode": "bm25", "dry_run": False},
                )
                self.assertEqual(r_llm.status_code, 200)
                self.assertIn("req-qa-llm-1", captured_request_ids)

                # 3) Submit negative feedback and promote it one-click via POST /v1/ops/feedback/promote
                fb = client.post(
                    "/v1/feedback", headers=headers,
                    json={"run_id": refuse_body["run_id"], "rating": "negative",
                          "category": "knowledge_gap", "comment": "测试一键晋升回归集"},
                )
                self.assertEqual(fb.status_code, 201, fb.text)
                fb_id = fb.json()["feedback_id"]

                promoted = client.post(
                    "/v1/ops/feedback/promote", headers=headers,
                    json={"feedback_id": fb_id, "expected_status": ["not_found"], "summary": "越期拒答回归"},
                )
                self.assertEqual(promoted.status_code, 200, promoted.text)
                self.assertEqual(promoted.json()["question_id"], f"feedback_{fb_id}")

                # 4) Verify ops summary includes funnel, top_queries, top_refused_queries, and stage_latency_ms
                summary = client.get("/v1/ops/summary", headers=headers).json()
                self.assertEqual(summary["funnel"]["total_requests"], 3)
                self.assertGreaterEqual(summary["funnel"]["verified_answered"], 1)
                self.assertGreaterEqual(summary["funnel"]["refused_not_found"], 1)
                self.assertEqual(summary["funnel"]["negative_feedback"], 1)
                self.assertGreater(len(summary["top_queries"]), 0)
                self.assertGreater(len(summary["top_refused_queries"]), 0)
                self.assertIn("prepare", summary["stage_latency_ms"])

                # 5) Verify GET /v1/ops/audit recorded both 401 security denial and feedback.promote mutation
                audit_sec = client.get("/v1/ops/audit?category=security&status_code=401", headers=headers).json()
                self.assertTrue(any(row["request_id"] == "req-401-denied" for row in audit_sec))
                audit_mut = client.get("/v1/ops/audit?category=mutation", headers=headers).json()
                self.assertTrue(any(row["action"] == "feedback.promote" and row["resource_id"] == fb_id for row in audit_mut))

            # Pool is closed cleanly on lifespan shutdown
            self.assertTrue(app.state.http_pool.is_closed)

            # 6) Verify Streamlit UI renders upgraded governance tab cleanly
            prev_idx = os.environ.get("FINANCIAL_RAG_INDEX_DIR")
            prev_ops = os.environ.get("FINANCIAL_RAG_OPS_DB")
            os.environ["FINANCIAL_RAG_INDEX_DIR"] = str(kb.root)
            os.environ["FINANCIAL_RAG_OPS_DB"] = str(tmp / "ops.sqlite")
            try:
                at = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=30)
                at.run()
                self.assertFalse(at.exception, at.exception)
                subheaders = [item.value for item in at.subheader]
                self.assertIn("分阶段耗时（ms）", subheaders)
                self.assertIn("查询转化漏斗与高频排行", subheaders)
                self.assertIn("安全与变更审计日志", subheaders)
            finally:
                for key, old in (("FINANCIAL_RAG_INDEX_DIR", prev_idx), ("FINANCIAL_RAG_OPS_DB", prev_ops)):
                    if old is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = old


if __name__ == "__main__":
    unittest.main()
