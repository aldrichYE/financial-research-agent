"""Stage-8 observations and replay against small offline source fixtures."""

from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import UUID

from financial_report_rag.generation.answer_service import answer_question
from financial_report_rag.ingestion.bm25_corpus import build_corpus
from financial_report_rag.pipeline_trace import (
    PIPELINE_STAGES, PIPELINE_TRACE_SCHEMA, attach_judge_stage, current_trace_stages,
)
from financial_report_rag.retrieval.index_identity import read_index_identity
from financial_report_rag.retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig
from scripts.evaluation.replay_trace import load_trace, replay
from scripts.evaluation.run_benchmark import main as run_benchmark
from test_stage3b_bm25_corpus import COMPANY, fixture

ROOT = Path(__file__).resolve().parents[1]
QUERY = "经营活动现金净额"


class PipelineTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = Path(tmp.name)
        pdf = cls.path / "annual.pdf"
        fixture(pdf)
        cls.index = cls.path / "bm25"
        build_corpus([pdf], cls.index)
        cls.identity = read_index_identity(cls.index)
        cls.case = {"question_id": "test", "category": "single_fact", "query": QUERY,
                    "expected_status": ["answered"], "expected_values": [], "forbidden_values": [],
                    "expected_retrieval_tokens": ["经营活动现金净额"],
                    "expect_zero_retrieval": False, "expected_sources": [{"filename": "annual.pdf", "pages": [2]}],
                    "verification_note": "synthetic"}
        cls.dataset = cls.path / "dataset.jsonl"
        cls.dataset.write_text(json.dumps(cls.case, ensure_ascii=False) + "\n")

    def answer(self, query=QUERY, mode="bm25", client_factory=None, dry_run=True, identity=None):
        return answer_question(
            lambda: RoutedRetriever(RoutedRetrieverConfig(index_dir=str(self.index), retrieval_mode=mode)),
            query, index_identity=identity or self.identity, question_id="test",
            client_factory=client_factory or self.failure, dry_run=dry_run,
        )

    @staticmethod
    def failure():
        raise AssertionError("offline test attempted generation")

    def test_fixed_order_versions_and_dimensions(self):
        result, execution = self.answer()
        trace = result["pipeline_trace"]
        self.assertIs(trace, execution["record"]["pipeline_trace"])
        self.assertEqual(trace["schema"], PIPELINE_TRACE_SCHEMA)
        self.assertEqual(UUID(result["run_id"]).version, 4)
        self.assertNotEqual(trace["run_id"], self.answer()[0]["run_id"])
        self.assertEqual(tuple(node["stage"] for node in trace["stages"]), PIPELINE_STAGES)
        for node in trace["stages"]:
            self.assertTrue({"stage", "status", "version", "elapsed_ms", "input", "output",
                             "candidate_delta", "notes"} <= node.keys())
            self.assertTrue(node["version"])
        stages = current_trace_stages(trace)
        self.assertIsNotNone(stages["retrieval"]["elapsed_ms"])
        self.assertEqual(stages["rewrite"]["output"]["main_rewrite_status"], "not_configured")
        self.assertEqual(stages["prepare"]["output"]["index_identity"]["identity_id"], self.identity["identity_id"])
        self.assertEqual(stages["rerank"]["status"], "not_configured")
        route = stages["route"]["output"]
        self.assertEqual(set(route["algorithms"]), {"bm25", "dense", "fusion"})
        self.assertEqual(set(route["content_channels"]) - {"table_quotas"}, {"prose", "table", "narrative_table"})
        self.assertFalse(route["filter_policy"]["general"]["enabled"])
        obs = stages["retrieval"]["output"]
        self.assertEqual(obs["by_filter"]["general"], [])
        self.assertEqual(set(obs["by_algorithm"]), {"bm25", "dense", "fused"})
        self.assertTrue(obs["selected_child_results"])
        self.assertTrue(stages["truncation"]["output"]["final_contexts"])
        self.assertTrue(stages["boundary"]["output"]["eligible_candidates"])
        self.assertEqual(stages["judge"]["version"], "runtime_guard.v1")

    def test_coverage_skips_before_retrieval_and_fallback_is_explicit(self):
        with patch.object(RoutedRetriever, "retrieve", side_effect=AssertionError("outside coverage called retrieve")) as r:
            result, _ = self.answer(COMPANY + "2027年经营活动现金净额")
            r.assert_not_called()
        self.assertEqual(result["status"], "not_found")
        stages = current_trace_stages(result["pipeline_trace"])
        for name in ("rewrite", "retrieval", "rerank", "truncation", "answer"):
            self.assertEqual(stages[name]["status"], "skipped")
        self.assertEqual(stages["boundary"]["status"], "executed")
        self.assertEqual(stages["retrieval"]["output"]["embedding_usage"]["request_count"], 0)
        self.assertEqual(stages["answer"]["output"]["generation_requests"], 0)
        fallback, _ = self.answer(mode="auto")
        route = current_trace_stages(fallback["pipeline_trace"])["route"]
        self.assertEqual(route["status"], "fallback")
        self.assertEqual(route["output"]["retrieval_mode_actual"], "bm25_fallback")
        self.assertIn("no dense vectors", route["output"]["fallback_reason"])

    def test_credential_redaction_is_specific_to_the_trace(self):
        secret = "example-sensitive-token-value"
        identity = {**self.identity, "api_key": secret, "label": f"https://example.org?q=1&token={secret}"}
        with patch.dict(os.environ, {"DASHSCOPE_API_KEY": secret}):
            result, _ = self.answer(QUERY + " " + secret, identity=identity)
        body = json.dumps(result["pipeline_trace"], ensure_ascii=False)
        self.assertNotIn(secret, body)
        self.assertNotIn('"api_key"', body)
        self.assertIn("[REDACTED]", body)
        self.assertIn(secret, result["query"])

    def test_failed_retrieval_and_failed_generation_finish_the_trace(self):
        result, execution = self.answer(mode="hybrid")
        self.assertIsNone(execution)
        self.assertEqual(current_trace_stages(result["pipeline_trace"])["retrieval"]["status"], "error")

        def timeout():
            raise TimeoutError("a private network exception")

        result, execution = self.answer(client_factory=timeout, dry_run=False)
        self.assertIsNotNone(execution)
        stages = current_trace_stages(result["pipeline_trace"])
        self.assertEqual(stages["answer"]["status"], "error")
        self.assertTrue(stages["judge"]["output"]["has_error"])
        self.assertNotIn("private network", json.dumps(result["pipeline_trace"]))

    def test_saved_truncation_answer_and_judge_have_zero_upstream_calls(self):
        result, _ = self.answer()
        trace = result["pipeline_trace"]
        with patch.object(RoutedRetriever, "retrieve", side_effect=AssertionError("replay called retriever")), \
             patch("financial_report_rag.retrieval.embeddings.FlagEmbeddingModel.encode_queries",
                   side_effect=AssertionError("replay called embeddings")):
            same = replay(trace, "truncation")
            smaller = replay(trace, "truncation", overrides={"max_contexts": 1})
            answer = replay(trace, "answer", client_factory=self.failure)
            judge = replay(deepcopy(trace), "judge", dataset=self.dataset)
        self.assertTrue(same["final_contexts_match"] and same["skipped_match"])
        self.assertEqual(len(smaller["selected_ids"]), 1)
        self.assertTrue(answer["messages_match"])
        self.assertTrue(judge["strict_pass"])
        for r in (same, smaller, answer, judge):
            self.assertEqual((r["retrieval_calls"], r["embedding_requests"], r["generation_requests"]), (0, 0, 0))

    def test_benchmark_creates_judged_jsonl_and_can_replay_it(self):
        out = self.path / "evaluation-artifacts"
        with patch.object(sys, "argv", ["run_benchmark", "--eval", str(self.dataset), "--index-dir", str(self.index),
                                        "--dry-run", "--output-dir", str(out)]):
            run_benchmark()
        trace = load_trace(out / "traces.jsonl", "test")
        scores = json.loads((out / "evaluation.json").read_text())
        self.assertEqual(scores["cases"][0]["run_id"], trace["run_id"])
        self.assertEqual(current_trace_stages(trace)["judge"]["version"], "benchmark_judge.v1")
        self.assertTrue(replay(trace, "judge", dataset=self.dataset)["matches_original_score"])
        self.assertIn("十阶段错因汇总", (out / "report.md").read_text())

    def test_streamlit_shows_trace_and_keeps_json_receipt(self):
        from streamlit.testing.v1 import AppTest

        with patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": str(self.index),
                                     "FINANCIAL_RAG_QUERY_LOG_DIR": str(self.path / "ui-records")}):
            ui = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=30).run()
            ui.text_area[0].set_value(QUERY)
            next(b for b in ui.button if b.label == "开始问答").click().run()
        self.assertFalse(ui.exception)
        self.assertTrue(any("十阶段 Trace" in item.label for item in ui.expander))
        self.assertTrue(any("下载十阶段 Trace" in item.proto.label for item in ui.get("download_button")))
        record = ui.session_state["last_demo_result"]["run_record"]
        self.assertEqual(record["pipeline_trace"]["run_id"], record["run_id"])
        [path] = (self.path / "ui-records").glob("*.json")
        self.assertEqual(load_trace(path)["run_id"], record["run_id"])
