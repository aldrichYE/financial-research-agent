"""Test version governance and feedback through the same offline UI/CLI paths."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from financial_report_rag.evaluation.feedback_loop import FeedbackStore
from financial_report_rag.generation.answer_service import answer_question
from financial_report_rag.ingestion.bm25_corpus import build_corpus
from financial_report_rag.pipeline_trace import current_trace_stages
from financial_report_rag.retrieval.bm25_store import BM25Store
from financial_report_rag.retrieval.evidence import registered_documents
from financial_report_rag.retrieval.index_identity import read_index_identity
from financial_report_rag.retrieval.parent_document import ParentDocumentStore
from financial_report_rag.retrieval.query_service import persist_query_record
from financial_report_rag.retrieval.report_governance import ReportGovernanceError, resolve_document_versions
from financial_report_rag.retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig, RoutedRetrievalConfig
from scripts.evaluation import manage_feedback
from scripts.evaluation.replay_trace import replay
from test_stage3b_bm25_corpus import COMPANY, fixture

ROOT = Path(__file__).resolve().parents[1]
QUERY = f"{COMPANY}2024年营业收入"
REGISTRY = {"documents": {
    "original": {"report_version": "original", "filing_date": "2025-03-20", "status": "superseded"},
    "restated": {"report_version": "restated", "filing_date": "2025-05-10", "version_rank": 2,
                 "supersedes_doc_id": ["original"]},
    "error": {"status": "deprecated", "filing_date": "2025-03-01"},
}}


def chunk(name, years=(2024, 2024), company=COMPANY):
    return {"doc_id": name, "chunk_id": name, "pages": [1], "company": company, "source": f"{name}.pdf",
            "report_period": {"start": f"{years[0]}-01-01", "end": f"{years[1]}-12-31"},
            "text": f"{company}营业收入 {name}", "embedding_text": f"{company}营业收入 {name}"}


def synthetic_retriever(chunks):
    retriever = RoutedRetriever.__new__(RoutedRetriever)
    retriever.config = RoutedRetrieverConfig(index_dir="unused")
    retriever.route_config = RoutedRetrievalConfig()
    retriever.documents = registered_documents(chunks)
    retriever.metadata = chunks
    retriever.manifest = {}
    retriever.index_dir = Path("unused")
    retriever.bm25_store = BM25Store.from_chunks(chunks, tokenizer="fallback")
    retriever.parent_store = ParentDocumentStore(chunks)
    return retriever


class ReportGovernanceTests(unittest.TestCase):
    def test_current_and_point_in_time_versions_use_the_same_formal_retriever(self):
        retriever = synthetic_retriever([chunk("original"), chunk("restated"), chunk("error")])
        client = Mock(side_effect=AssertionError("no generation"))
        for cutoff, expected in ((None, "restated"), ("2025-04-01", "original")):
            with self.subTest(cutoff=cutoff):
                result, entry = answer_question(lambda: retriever, QUERY, index_identity={}, client_factory=client,
                                                dry_run=True, as_of_date=cutoff, version_registry=REGISTRY)
                stages = current_trace_stages(result["pipeline_trace"])
                governance = stages["prepare"]["output"]["governance"]
                self.assertEqual(governance, stages["boundary"]["output"]["governance"])
                self.assertEqual(governance["active_doc_ids"], [expected])
                self.assertEqual(governance["deprecated_doc_ids"], ["error"])
                self.assertEqual(governance["superseded_doc_ids"], ["original"] if not cutoff else [])
                self.assertEqual(governance["future_excluded_doc_ids"], ["restated"] if cutoff else [])
                self.assertEqual({ref["doc_id"] for ref in entry["record"]["references"]}, {expected})
                self.assertTrue(replay(result["pipeline_trace"], "truncation")["final_contexts_match"])
                self.assertTrue(replay(result["pipeline_trace"], "answer")["messages_match"])
        client.assert_not_called()

    def test_historical_gap_for_target_does_not_fall_through_to_other_issuers(self):
        retriever = synthetic_retriever([chunk("original"), chunk("restated"), chunk("error"),
                                         chunk("different", company="比亚迪股份有限公司")])
        registry = {"documents": {**REGISTRY["documents"], "different": {"filing_date": "2024-04-12"}}}
        client = Mock(side_effect=AssertionError("no generation"))
        with patch.object(retriever, "retrieve") as search:
            result, _ = answer_question(lambda: retriever, QUERY, index_identity={}, client_factory=client,
                                        as_of_date="2025-01-01", version_registry=registry)
        search.assert_not_called()
        client.assert_not_called()
        self.assertEqual(result["status"], "not_found")
        self.assertIn("截至 2025-01-01", result["answer"])
        stages = current_trace_stages(result["pipeline_trace"])
        self.assertEqual(stages["retrieval"]["output"]["retrieval_calls"], 0)
        self.assertTrue(all(stages[name]["status"] == "skipped" for name in ("retrieval", "rerank", "answer")))
        self.assertEqual(stages["boundary"]["output"]["governance"]["active_doc_ids"], ["different"])

    def test_manifest_and_registry_merge_and_unverified_publication_fails_closed(self):
        inventory = registered_documents([chunk("original"), chunk("restated"), chunk("undated", years=(2023, 2023))])
        base = {"original": {"filing_date": "2025-03-20"}, "restated": {"filing_date": "2025-05-10", "version_rank": 2}}
        result = resolve_document_versions(inventory, as_of_date="2025-04-01", version_metadata=base,
                                           version_registry={"original": {"restatement_note": "fixture"}})
        self.assertEqual(result["active_doc_ids"], ["original"])
        self.assertEqual(result["unknown_filing_date_doc_ids"], ["undated"])
        self.assertEqual(result["version_registry_source"], "external_mapping")
        with self.assertRaises(ReportGovernanceError):
            resolve_document_versions(inventory, as_of_date="20250401")
        with self.assertRaisesRegex(ReportGovernanceError, "循环"):
            resolve_document_versions(inventory, version_registry={
                "original": {"supersedes_doc_id": ["restated"]}, "restated": {"supersedes_doc_id": ["original"]}})

    def test_boundary_filters_excluded_candidate_even_with_nonstandard_retrieval(self):
        retriever = synthetic_retriever([chunk("original"), chunk("restated")])
        client = Mock()
        old = retriever.retrieve(QUERY)
        with patch.object(retriever, "retrieve", return_value=old):
            result, _ = answer_question(lambda: retriever, QUERY, index_identity={}, client_factory=client,
                                        dry_run=True, version_registry=REGISTRY)
        boundary = current_trace_stages(result["pipeline_trace"])["boundary"]["output"]
        self.assertIn("query_document_version_excluded", {r["code"] for r in boundary["rejections"]})
        self.assertTrue(all(r["chunk"]["doc_id"] == "restated" for r in boundary["eligible_candidates"]))
        client.assert_not_called()


class FeedbackLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        pdf = cls.root / "report.pdf"
        fixture(pdf)
        cls.index = cls.root / "index"
        build_corpus([pdf], cls.index, tokenizer="fallback")
        cls.identity = read_index_identity(cls.index)

    def test_cli_capture_triage_fix_promote_replay_and_dry_run(self):
        feedback_dir = self.root / "cli"
        query = f"{COMPANY}2028年营业收入"
        client = Mock(side_effect=AssertionError("no generated answer"))
        result, _ = answer_question(lambda: RoutedRetriever(RoutedRetrieverConfig(index_dir=str(self.index))),
                                    query, index_identity=self.identity, client_factory=client)
        path = persist_query_record({"pipeline_trace": result["pipeline_trace"]}, self.root / "records")

        def command(*args):
            return manage_feedback.execute(manage_feedback.parse_args(["--feedback-dir", str(feedback_dir), *args]))

        secret = "fixture-never-store-this"
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": secret}):
            item = command("submit", "--trace-path", str(path), "--run-id", result["run_id"],
                           "--rating", "negative", "--category", "knowledge_gap", "--comment", f"错误示例 {secret}")
        self.assertNotIn(secret, (feedback_dir / "feedback_log.jsonl").read_text())
        identifier = item["feedback_id"]
        self.assertEqual(item["run_id"], result["run_id"])
        self.assertEqual(len(command("show", identifier)["trace"]), 10)
        with self.assertRaises(ValueError):
            command("submit", "--trace-path", str(path), "--run-id", "mismatch",
                    "--rating", "negative", "--category", "invalid")
        command("triage", identifier, "--category", "knowledge_gap", "--stage", "prepare", "--summary", "资料时期不足")
        self.assertEqual(len(command("list", "--status", "triaged", "--category", "knowledge_gap", "--stage", "prepare")), 1)
        command("mark-fixed", identifier, "--commit-or-patch", "synthetic", "--change-summary", "保留已有时点防线")
        expectations = self.root / "case.json"
        expectations.write_text(json.dumps({"expected_status": ["not_found"], "expect_zero_retrieval": True,
                                           "guard": "out_of_period"}, ensure_ascii=False))
        case = command("promote", identifier, "--case-json", str(expectations))
        self.assertTrue(case["expect_zero_retrieval"])
        self.assertEqual(case, command("promote", identifier, "--case-json", str(expectations)))
        self.assertEqual(command("verify", identifier, "--mode", "replay")["status"], "verified_regression")
        rerun = command("verify", identifier, "--mode", "dry-run", "--index-dir", str(self.index))
        self.assertEqual(rerun["status"], "verified_regression")
        self.assertEqual(rerun["verification"]["verification_scope"], "retrieval")
        self.assertNotEqual(rerun["verification"]["verified_run_id"], result["run_id"])
        client.assert_not_called()

    def test_app_cutoff_and_feedback_binding_without_remote_calls(self):
        from streamlit.testing.v1 import AppTest

        retriever = RoutedRetriever(RoutedRetrieverConfig(index_dir=str(self.index)))
        doc = retriever.documents[0]["doc_id"]
        file = self.root / "registry.json"
        file.write_text(json.dumps({doc: {"filing_date": "2025-03-20"}}))
        feedback_dir = self.root / "app-feedback"
        with patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": str(self.index),
                                     "FINANCIAL_RAG_QUERY_LOG_DIR": str(self.root / "journals"),
                                     "FINANCIAL_RAG_FEEDBACK_DIR": str(feedback_dir)}), \
             patch("financial_report_rag.retrieval.routed_retriever.FlagEmbeddingModel",
                   side_effect=AssertionError("unexpected embedding")):
            app = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=20).run()
            app.text_area[0].set_value(f"{COMPANY}2024年经营活动现金净额")
            app.text_input(key="as_of_date").set_value("2025-01-01")
            app.text_input(key="version_registry").set_value(str(file))
            next(button for button in app.button if button.label == "开始问答").click().run()
            self.assertFalse(app.exception)
            result = app.session_state["last_demo_result"]
            self.assertEqual(result["status"], "not_found")
            self.assertEqual(result["coverage"]["governance"]["future_excluded_doc_ids"], [doc])
            next(button for button in app.button if button.label == "提交反馈").click().run()
            self.assertFalse(app.exception)
        item, = FeedbackStore(feedback_dir).list()
        self.assertEqual(item["run_id"], result["run_id"])
        self.assertEqual(Path(item["trace_path"]), Path(result["record_path"]))


if __name__ == "__main__":
    unittest.main()
