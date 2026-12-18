"""Validate governance against the formal engine and real local snapshot stores."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from financial_report_rag.governance.rollout import RolloutConflict
from financial_report_rag.governance.runtime import OpsRuntime
from financial_report_rag.governance.telemetry import evaluate_slo
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from financial_report_rag.retrieval.routed_retriever import EmbeddingUnavailableError, RoutedRetriever
from financial_report_rag.service.api import create_app
from test_stage13_service_and_sessions import COMPANY, QUERY, FixtureModel, make_pdf, read_events

ROOT = Path(__file__).resolve().parents[1]
KEY = "local-governance-token-fixture"
AUTH = {"Authorization": f"Bearer {KEY}", "X-Request-ID": "governance-test"}
POLICY = {"min_samples": 2, "max_error_rate": .1}
PRICES = {"llm_prompt_tokens": 2, "llm_completion_tokens": 3}


def make_suite(path):
    common = {"category": "lookup", "expected_values": [], "forbidden_values": [], "verification_note": "fixture",
              "question_type": "auto"}
    rows = [
        {**common, "question_id": "POS", "query": QUERY, "expected_status": ["answered"],
         "expected_retrieval_tokens": ["120"], "expect_zero_retrieval": False,
         "expected_sources": [{"filename": "byd_2024.pdf", "pages": [1], "tokens": ["120"]}]},
        {**common, "question_id": "OUT", "query": "比亚迪2026年营业收入是多少？", "expected_status": ["not_found"],
         "expected_retrieval_tokens": [], "expected_sources": [], "expect_zero_retrieval": True},
    ]
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return path


def prepare(kb, pdf, *, candidate=False, filing_date=None):
    receipt = kb.add(pdf, candidate_only=candidate, filing_date=filing_date)
    assert receipt["status"] == ("prepared" if candidate else "published"), receipt
    return receipt


class GovernanceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.pdf = make_pdf(self.path / "byd_2024.pdf")
        self.newer = make_pdf(self.path / "byd_2023.pdf", 2023, 95)
        self.second = make_pdf(self.path / "byd_2022.pdf", 2022, 90)
        self.suite = make_suite(self.path / "suite.jsonl")
        self.model = FixtureModel()
        self.ops_db = self.path / "ops.sqlite"

    def kb(self, backend="qdrant"):
        kb = KnowledgeBase(self.path / backend)
        self.assertEqual(kb.init(vector_backend=backend, embedding="deterministic")["status"], "published")
        stable = prepare(kb, self.pdf, filing_date="2025-04-01")
        return kb, stable

    def app(self, kb, **kwargs):
        return create_app(index_dir=kb.root, session_db=self.path / "sessions.sqlite",
                          feedback_dir=self.path / "feedback", trace_dir=self.path / "traces", api_token=KEY,
                          client_factory=lambda: self.model, ops_db=self.ops_db,
                          ops_eval_paths=[self.suite], ops_thresholds=POLICY, rate_card=PRICES, **kwargs)

    def client(self, app):
        return TestClient(app, headers=AUTH)

    @staticmethod
    def ask(client, **payload):
        response = client.post("/v1/qa", json={"question": QUERY, **payload})
        response.raise_for_status()
        return response.json()

    def test_sync_stream_telemetry_token_cost_and_safe_columns(self):
        kb, stable = self.kb()
        app = self.app(kb)
        with self.client(app) as client:
            sync = self.ask(client, retrieval_mode="dense", agent_mode="auto")
            stream = client.post("/v1/qa/stream", json={"question": QUERY, "retrieval_mode": "dense"})
            final = read_events(stream.text)[-2][1]
            summary = client.get("/v1/ops/summary").json()
        self.assertEqual(sync["rollout_bucket"], "default")
        self.assertEqual(sync["status"], "answered")
        self.assertEqual(final["kb_version_id"], stable["kb_version_id"])
        self.assertEqual(summary["requests"], 2)
        self.assertEqual(summary["slo"]["status"], "ok")
        self.assertEqual(summary["tokens"]["llm_total_tokens"], 36)
        self.assertAlmostEqual(summary["estimated_cost_cny"], .000084)
        self.assertEqual(summary["cost_basis"], "estimated_rate_card")
        self.assertEqual(summary["by_kb_version"][stable["kb_version_id"]]["requests"], 2)
        rows = app.state.ops.telemetry.runs()
        self.assertEqual({row["entrypoint"] for row in rows}, {"api", "api_stream"})
        self.assertTrue(all(row["total_latency_ms"] >= 0 and row["stage_elapsed_ms"]["prepare"] is not None for row in rows))
        self.assertNotIn(KEY, json.dumps(rows, ensure_ascii=False))
        self.assertNotIn("营业收入", json.dumps(rows, ensure_ascii=False))
        self.assertTrue(all(row["rollout_bucket"] == "default" for row in rows))
        self.assertEqual(json.loads(Path(rows[0]["trace_path"]).read_text())["metadata"]["rollout_bucket"], "default")

    def test_telemetry_fallback_agent_and_slo_alerts(self):
        kb, stable = self.kb()
        app = self.app(kb)
        with self.client(app) as client:
            with patch.object(RoutedRetriever, "vector_search", side_effect=EmbeddingUnavailableError("offline")):
                ans = self.ask(client, retrieval_mode="auto")
            self.assertEqual(ans["retrieval_mode_actual"], "bm25_fallback")
            self.assertEqual(client.get("/v1/ops/summary").json()["fallback_rate"], 1.0)
        ops = app.state.ops
        row, = ops.telemetry.runs()
        trace = json.loads(Path(row["trace_path"]).read_text())
        trace["run_id"] = "fixture-agent-error"
        nodes = {node["stage"]: node for node in trace["stages"]}
        nodes["route"]["output"]["retrieval_mode_actual"] = "hybrid"
        nodes["route"]["status"] = "executed"
        nodes["rerank"]["output"]["status"] = "fallback"
        trace["agent_loop"]["triggered"] = True
        trace["agent_loop"]["steps_executed"] = 1
        recorded = ops.telemetry.record_run({"pipeline_trace": trace, "status": "error"}, elapsed_ms=999,
                                            entrypoint="cli", request_id=KEY)
        self.assertTrue(recorded["fallback_occurred"])
        self.assertTrue(recorded["agent_triggered"])
        summary = ops.telemetry.summarize(kb_version_id=stable["kb_version_id"])
        self.assertEqual(summary["latency_ms"]["p95"], 999)
        alerts = evaluate_slo(summary, {"min_samples": 2, "max_p95_latency_ms": 100})
        self.assertEqual(alerts["status"], "breach")
        self.assertTrue({"error_rate", "p95_latency_ms", "fallback_rate"} <= {row["metric"] for row in alerts["alerts"]})

    def test_samples_are_deterministic_idempotent_and_linked_to_feedback(self):
        kb, _ = self.kb("faiss")
        app = self.app(kb)
        with self.client(app) as client:
            run = self.ask(client)
            feedback = client.post("/v1/feedback", json={"run_id": run["run_id"], "rating": "negative",
                                                        "category": "wrong_answer"}).json()
            client.get("/v1/ops/summary").raise_for_status()
            ops = app.state.ops
            row = ops.telemetry.runs()[0]
            scenarios = {"failure": {"status": "error"}, "fallback": {"fallback_occurred": True},
                         "slow": {"total_latency_ms": 1500}, "boundary": {"agent_triggered": True}, "normal": {}}
            for key, parts in scenarios.items():
                ops.telemetry._insert({**row, "run_id": key, **parts})
            args = {"normal_sample_rate": 1, "latency_threshold_ms": 1000}
            before = ops.samples(**args)
            self.assertEqual(before, ops.samples(**args))
            self.assertEqual(before[0]["feedback_id"], feedback["feedback_id"])
            self.assertEqual([row["priority"] for row in before],
                             ["negative_feedback", *["operational_anomaly"] * 3, "boundary_case", "normal"])
            export = client.post("/v1/ops/samples/export", json=args).json()
            self.assertEqual(export["exported"], 6)
            self.assertEqual(client.post("/v1/ops/samples/export", json=args).json()["exported"], 0)
            self.assertEqual(ops.feedback.get(feedback["feedback_id"])["run_id"], before[0]["run_id"])

    def test_gate_blocks_regression_damage_and_tampered_receipt(self):
        for backend in ("faiss", "qdrant"):
            with self.subTest(backend=backend):
                kb, stable = self.kb(backend)
                ops = OpsRuntime(kb.root, ops_db=self.path / backend / "ops.sqlite", eval_paths=[self.suite])
                candidate = prepare(kb, self.newer, candidate=True)
                allowed = ops.gate(candidate["kb_version_id"])
                self.assertEqual(allowed["decision"], "pass", allowed)
                self.assertEqual(len(allowed["candidate_manifest_sha256"]), 64)
                self.assertEqual(kb.status()["current"]["kb_version_id"], stable["kb_version_id"])
                regression = kb.deprecate(stable["doc_id"], reason="fixture", candidate_only=True)
                blocked = ops.gate(regression["kb_version_id"])
                self.assertEqual(blocked["decision"], "block")
                self.assertIn("offline_regression_failed", blocked["reasons"])
                with self.assertRaises(RolloutConflict):
                    ops.rollout.start_canary(regression["kb_version_id"], 50, blocked["gate_id"])
                receipt = ops.gates.directory / f"{allowed['gate_id']}.json"
                modified = json.loads(receipt.read_text())
                modified["checks"]["regression"]["candidate_hits"] = 99
                receipt.write_text(json.dumps(modified))
                with self.assertRaises(RolloutConflict):
                    ops.rollout.start_canary(candidate["kb_version_id"], 50, allowed["gate_id"])
                manifest = kb.root / "snapshots" / candidate["kb_version_id"] / "chunks_meta.jsonl"
                manifest.write_text("broken")
                damaged = ops.gate(candidate["kb_version_id"])
                self.assertEqual(damaged["decision"], "block")
                self.assertIn("candidate_consistency_failed", damaged["reasons"])

    def test_api_canary_sticky_buckets_auto_rollback_and_promotion(self):
        kb, stable = self.kb()
        candidate = prepare(kb, self.newer, candidate=True)
        good = prepare(kb, self.second, candidate=True)
        app = self.app(kb)
        with self.client(app) as client:
            start = {"candidate_version_id": candidate["kb_version_id"], "canary_percent": 50, "gate_id": "bad"}
            self.assertEqual(client.post("/v1/ops/rollout/start", json=start).status_code, 409)
            gate = client.post("/v1/ops/gates/evaluate", json={"candidate_version_id": candidate["kb_version_id"]}).json()
            self.assertEqual(gate["decision"], "pass", gate)
            state = client.post("/v1/ops/rollout/start", json={**start, "gate_id": gate["gate_id"]}).json()
            self.assertEqual(state["canary_percent"], 50)
            self.assertEqual(client.post("/v1/ops/rollout/promote", json={"reason": "too soon"}).status_code, 409)
            seen, example = set(), {}
            for _ in range(18):
                sid = client.post("/v1/sessions").json()["session_id"]
                first = self.ask(client, session_id=sid, retrieval_mode="dense")
                later = self.ask(client, session_id=sid, retrieval_mode="dense")
                bucket = first["rollout_bucket"]
                self.assertEqual((later["rollout_bucket"], later["kb_version_id"]), (bucket, first["kb_version_id"]))
                seen.add(bucket)
                example[bucket] = sid
            self.assertEqual(seen, {"stable", "canary"})
            self.assertGreaterEqual(app.state.retriever_pool.stats()["cached_handles"], 2)
            self.assertEqual(kb.status()["current"]["kb_version_id"], stable["kb_version_id"])
            client.get("/v1/ops/summary")
            row = next(row for row in app.state.ops.telemetry.runs() if row["rollout_bucket"] == "canary")
            for i in range(12):
                app.state.ops.telemetry._insert({**row, "run_id": f"injected-{i}", "status": "error"})
            review = client.post("/v1/ops/rollout/evaluate", json={"auto_rollback": True}).json()
            self.assertEqual(review["recommended_action"], "rollback", review)
            self.assertEqual(review["rollout"]["status"], "rolled_back")
            restored = self.ask(client, session_id=example["canary"])
            self.assertEqual(restored["kb_version_id"], stable["kb_version_id"])
            self.assertEqual(restored["rollout_bucket"], "default")
            blocked = client.post("/v1/ops/gates/evaluate", json={"candidate_version_id": candidate["kb_version_id"]}).json()
            self.assertIn("candidate_slo_breach", blocked["reasons"])
            second = client.post("/v1/ops/gates/evaluate", json={"candidate_version_id": good["kb_version_id"]}).json()
            client.post("/v1/ops/rollout/start", json={"candidate_version_id": good["kb_version_id"],
                        "gate_id": second["gate_id"], "canary_percent": 100}).raise_for_status()
            for _ in range(3):
                self.assertEqual(self.ask(client)["rollout_bucket"], "canary")
            promoted = client.post("/v1/ops/rollout/promote", json={"reason": "healthy"}).json()
            self.assertEqual(promoted["status"], "promoted", promoted)
            self.assertEqual(kb.status()["current"]["kb_version_id"], good["kb_version_id"])
            self.assertIn("canary_promoted", (kb.root / "history.jsonl").read_text())

    def test_admin_auth_rate_limit_and_request_id(self):
        kb, _ = self.kb()
        with self.client(self.app(kb, rate_limit_per_minute=1)) as client:
            self.assertEqual(client.get("/v1/ops/summary", headers={"Authorization": "Bearer invalid"}).status_code, 401)
            request = client.get("/v1/ops/summary")
            self.assertEqual(request.status_code, 200)
            self.assertEqual(request.headers["X-Request-ID"], "governance-test")
            blocked = client.get("/v1/ops/summary")
            self.assertEqual(blocked.status_code, 429)
            self.assertGreater(int(blocked.headers["Retry-After"]), 0)
        with TestClient(create_app(index_dir=kb.root, ops_db=self.ops_db, session_db=self.path / "bare.sqlite",
                                   api_token="")) as client:
            self.assertEqual(client.get("/v1/ops/summary").status_code, 401)

    def test_manage_ops_all_subcommands(self):
        kb, _ = self.kb("faiss")
        candidate = prepare(kb, self.newer, candidate=True)["kb_version_id"]
        environment = {**os.environ, "FINANCIAL_RAG_SLO_THRESHOLDS": json.dumps(POLICY)}
        ops = OpsRuntime(kb.root, ops_db=self.ops_db, eval_paths=[self.suite], thresholds=POLICY)
        prefix = [sys.executable, "-B", str(ROOT / "scripts/governance/manage_ops.py"), "--kb-root", str(kb.root),
                  "--ops-db", str(self.ops_db), "--feedback-dir", str(self.path / "feedback")]

        def cli(*args):
            result = subprocess.run([*prefix, *args, "--json"], capture_output=True, text=True, env=environment, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            return json.loads(result.stdout)

        self.assertEqual(cli("summary")["requests"], 0)
        self.assertEqual(cli("alerts")["slo"]["status"], "warning")
        self.assertEqual(cli("sample", "--export")["exported"], 0)
        self.assertEqual(cli("rollout-status")["status"], "idle")
        gate = cli("gate", candidate, "--eval", str(self.suite))
        start = ("rollout-start", candidate, "--gate-id", gate["gate_id"], "--canary-percent", "50")
        self.assertEqual(cli(*start)["status"], "active")
        self.assertEqual(cli("rollout-evaluate")["recommended_action"], "observe")
        self.assertEqual(cli("rollout-rollback", "--reason", "exercise")["status"], "rolled_back")
        state = cli(*start)
        for i in range(2):
            from financial_report_rag.governance.telemetry import timestamp

            ops.telemetry._insert({"run_id": f"cli-{i}", "created_at": timestamp(), "kb_version_id": candidate,
                                   "rollout_id": state["rollout_id"], "rollout_bucket": "canary", "status": "answered",
                                   "dry_run": False, "total_latency_ms": 15, "stage_elapsed_ms": {name: 1 for name in (
                                       "prepare", "retrieval", "rerank", "answer")}, "fallback_occurred": False,
                                   "agent_triggered": False, "estimated_cost_cny": 0,
                                   "cost_missing_rates": [], "cost_unknown_usage": [],
                                   **{key: 0 for key in ("embedding_tokens", "rerank_tokens", "llm_prompt_tokens",
                                                        "llm_completion_tokens", "llm_total_tokens")}})
        self.assertEqual(cli("rollout-promote", "--reason", "passed")["status"], "promoted")

    def test_streamlit_ops_tab_actions_and_qa_telemetry(self):
        kb, _ = self.kb("faiss")
        prepare(kb, self.newer, candidate=True)
        with patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": str(kb.root), "FINANCIAL_RAG_OPS_DB": str(self.ops_db),
                                     "FINANCIAL_RAG_OPS_EVAL_FILES": str(self.suite), "FINANCIAL_RAG_SESSION_DB": str(self.path / "ui.sqlite"),
                                     "FINANCIAL_RAG_QUERY_LOG_DIR": str(self.path / "ui-traces")}):
            ui = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=30).run()
            self.assertIn("运行治理", [tab.label for tab in ui.tabs])
            ui.button(key="ops_gate").click().run()
            ui.run()
            ui.button(key="ops_start").click().run()
            self.assertFalse(ui.exception, ui.exception)
            self.assertTrue(any("灰度状态 · active" in cap.value for cap in ui.caption))
            next(field for field in ui.text_area if field.label == "问题").set_value(QUERY)
            ui.button(key="run_answer").click().run()
            self.assertFalse(ui.exception, ui.exception)
            state = OpsRuntime(kb.root, ops_db=self.ops_db)
            self.assertTrue(any(row["entrypoint"] == "ui" for row in state.telemetry.runs()))


if __name__ == "__main__":
    unittest.main()
