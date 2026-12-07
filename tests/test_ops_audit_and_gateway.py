"""Tests for LLM streaming/pooling, end-to-end X-Request-ID, typo correction, AuditWriter, route gate, and ops funnel."""
from __future__ import annotations

from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from financial_report_rag.generation.answer_service import answer_question
from financial_report_rag.generation.llm_client import (
    OpenAIChatClient,
    OpenAIChatConfig,
    create_shared_http_client,
)
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from financial_report_rag.retrieval.query_rewrite import correct_financial_typos
from financial_report_rag.retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig
from financial_report_rag.service.api import (
    ROUTE_AUTH_POLICY,
    create_app,
    validate_route_auth_policy,
)
from financial_report_rag.service.audit import AuditWriter
from financial_report_rag.service.memory_store import ProfileMemoryStore
from test_stage12_kb_lifecycle import BYD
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


class FinancialTypoCorrectionTests(unittest.TestCase):
    def test_correct_financial_typos_and_end_to_end_fact_lookup(self):
        fixed, edits = correct_financial_typos("比雅迪2024年合并营业收人和净利闰以及现今流是多少？")
        self.assertEqual(fixed, "比亚迪2024年合并营业收入和净利润以及现金流是多少？")
        self.assertEqual([e["from"] for e in edits], ["比雅迪", "营业收人", "净利闰", "现今流"])

        unchanged, no_edits = correct_financial_typos("比亚迪2024年营业收入是多少？")
        self.assertEqual(unchanged, "比亚迪2024年营业收入是多少？")
        self.assertEqual(no_edits, [])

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
                try:
                    with conn:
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
