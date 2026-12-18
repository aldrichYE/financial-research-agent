"""Daily entry contracts. Fake index bytes and Mock retrieval are not model acceptance."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from financial_report_rag.retrieval.index_identity import read_index_identity
from financial_report_rag.retrieval.vector_store import SearchResult

ROOT = Path(__file__).resolve().parents[1]


def fixture_index(*, marker="one", native=False):
    directory = Path(tempfile.mkdtemp(prefix="financial_daily_entry_")).resolve()
    hashes = {}
    for name in ("faiss_flat.index", "chunks_meta.jsonl", "bm25.pkl"):
        content = ("MOCK CONTRACT BYTES " + marker + name).encode()
        (directory / name).write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    receipt = {"schema": "financial.mainline_index.v1", "status": "complete", "model": "mock-embedding",
               "backend": "ollama", "chunk_count": 2, "fact_chunk_count": int(native), "artifact_sha256": hashes,
               "embedding": {"model": "mock-embedding", "model_digest": "mock-digest", "dimension": 4}}
    if native:
        registry = directory / "evidence_manifest.json"
        registry.write_text("{}")
        receipt["evidence_manifest_sha256"] = hashlib.sha256(registry.read_bytes()).hexdigest()
    (directory / "index_manifest.json").write_text(json.dumps(receipt), encoding="utf-8")
    return directory, receipt


class IndexIdentityTests(unittest.TestCase):
    def test_selected_directory_controls_bm25_and_identity(self):
        first, _ = fixture_index()
        second, _ = fixture_index(marker="two")
        identity = read_index_identity(first)
        self.assertEqual(identity["bm25_path"], str(first / "bm25.pkl"))
        self.assertTrue(identity["recorded_artifacts_verified"])
        self.assertNotEqual(identity["identity_id"], read_index_identity(second)["identity_id"])

    def test_missing_index_does_not_search_for_alternative(self):
        good, _ = fixture_index()
        with self.assertRaisesRegex(ValueError, "缺少 index_manifest"):
            read_index_identity(good / "absent")

    def test_changed_file_and_foreign_bm25_fail(self):
        selected, _ = fixture_index()
        foreign, _ = fixture_index(marker="foreign")
        with self.assertRaisesRegex(ValueError, "哈希不一致"):
            read_index_identity(selected, bm25_path=foreign / "bm25.pkl")
        (selected / "faiss_flat.index").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "哈希不一致"):
            read_index_identity(selected)

    def test_missing_model_is_not_replaced_by_default(self):
        selected, receipt = fixture_index()
        receipt.pop("model")
        receipt["embedding"].pop("model")
        (selected / "index_manifest.json").write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "不能使用默认模型替代"):
            read_index_identity(selected)

    def test_incomplete_and_changed_evidence_registry_fail(self):
        selected, receipt = fixture_index(native=True)
        (selected / "evidence_manifest.json").write_text('{"changed": true}')
        with self.assertRaisesRegex(ValueError, "证据登记"):
            read_index_identity(selected)
        receipt["status"] = "building"
        (selected / "index_manifest.json").write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "尚未完成"):
            read_index_identity(selected)


class FakeRoutedRetriever:
    calls = []
    queries = []

    def __init__(self, config, route_config=None, base_dir=None):
        from financial_report_rag.retrieval.routed_retriever import RoutedRetrievalConfig
        self.config = config
        route_config = route_config or RoutedRetrievalConfig()
        self.index_dir = Path(config.index_dir)
        self.embedder = SimpleNamespace(requests=[{"kind": "old-cached-query", "prompt_eval_count": 999}], model_digest="mock-digest")
        self.calls.append((config, route_config, base_dir))

    def retrieve(self, query, question_type, **scope):
        self.queries.append((query, question_type))
        self.embedder.requests.append({"kind": "query", "texts": 1, "status": "completed", "prompt_eval_count": 17,
                                       "truncate": False, "elapsed_seconds": 0.001})
        chunk = {"chunk_id": "mock-daily-hit", "doc_id": "mock-report", "source": "mock.pdf", "pages": [31],
                 "text": "mock原文", "embedding_text": "来源公司：测试公司\n客户占比0.00%；供应商占比1.15%"}
        return SimpleNamespace(results=[SearchResult(score=0.8, rank=1, chunk=chunk)], question_type=question_type,
                               strategy="bm25_top6_parent_window0", hybrid_results=[], rerank_results=[])


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Streamlit is required for actual AppTest controls")
class DailyAppTests(unittest.TestCase):
    def app(self, index):
        from streamlit.testing.v1 import AppTest
        return AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=30)

    def test_uncovered_period_is_not_presented_as_answer_evidence(self):
        index, _ = fixture_index(marker="coverage-gap")
        class KnownScope(FakeRoutedRetriever):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.metadata = [{"doc_id": "example-2025", "company": "示例股份有限公司",
                                  "report_period": {"start": "2025-01-01", "end": "2025-12-31"}}]
        with patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": str(index)}), \
             patch("financial_report_rag.retrieval.routed_retriever.RoutedRetriever", KnownScope):
            app = self.app(index).run()
            app.text_area[0].set_value("示例2026 Q1 营收多少")
            app.button(key="run_answer").click().run()
            self.assertEqual(len(app.exception), 0)
            record = app.session_state["last_demo_result"]["run_record"]
            self.assertEqual(record["context"], "")
            self.assertFalse(record["coverage"]["allow_context"])
            self.assertEqual(record["retrieval_mode_actual"], "skipped")
            self.assertTrue(any("覆盖缺口" in item.value for item in app.warning))

    def test_explicit_index_auto_question_and_retrieval_only_defaults(self):
        index, _ = fixture_index()
        with patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": str(index)}), \
             patch("financial_report_rag.retrieval.routed_retriever.RoutedRetriever", FakeRoutedRetriever), \
             patch("financial_report_rag.generation.llm_client.OpenAIChatClient.generate", side_effect=AssertionError("Generation forbidden")) as generate:
            app = self.app(index).run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(app.text_input(key="index_directory").value, str(index))
            self.assertTrue(app.checkbox(key="retrieval_only").value)
            self.assertEqual(app.selectbox(key="retrieval_mode").value, "bm25")
            self.assertEqual(app.radio[0].value, "auto")
            self.assertTrue(any("DeepSeek 模型：deepseek-chat" in caption.value for caption in app.caption))
            app.button(key="run_answer").click().run()
            self.assertTrue(any("实际检索模式：bm25" in caption.value for caption in app.caption))
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.success), 1)
            self.assertEqual(FakeRoutedRetriever.queries[-1][1], "fact")
            selected, route, base = FakeRoutedRetriever.calls[-1]
            self.assertEqual(selected.index_dir, str(index))
            self.assertEqual(selected.bm25_path, str(index / "bm25.pkl"))
            self.assertEqual((selected.vector_weight, selected.bm25_weight), (0.6, 0.4))
            self.assertEqual((route.fact_top_k, route.compare_top_k, route.summary_candidate_top_k,
                              route.parent_window_pages), (6, 6, 50, 0))
            self.assertTrue(any(str(index) in caption.value for caption in app.caption))
            generate.assert_not_called()

    def test_switching_index_hides_previous_result_and_missing_index_disables_run(self):
        first, _ = fixture_index()
        second, _ = fixture_index(marker="second")
        with patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": str(first)}), \
             patch("financial_report_rag.retrieval.routed_retriever.RoutedRetriever", FakeRoutedRetriever):
            app = self.app(first).run()
            app.button(key="run_answer").click().run()
            self.assertEqual(len(app.success), 1)
            app.text_input(key="index_directory").set_value(str(second)).run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.success), 0)
            app.text_input(key="index_directory").set_value(str(second / "missing")).run()
            self.assertEqual(len(app.error), 1)
            self.assertTrue(app.button(key="run_answer").disabled)
            self.assertEqual(len(app.success), 0)

    def test_each_cached_query_records_only_its_own_embedding_usage(self):
        index, _ = fixture_index()
        with patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": str(index), "OPENAI_API_KEY": "secret-must-not-export"}),              patch("financial_report_rag.retrieval.routed_retriever.RoutedRetriever", FakeRoutedRetriever):
            app = self.app(index).run()
            records = []
            for _ in range(2):
                app.button(key="run_answer").click().run()
                self.assertEqual(len(app.exception), 0)
                records.append(app.session_state["last_demo_result"]["run_record"])
            for record in records:
                self.assertEqual(record["embedding_usage"]["request_count"], 1)
                self.assertEqual(record["embedding_usage"]["prompt_eval_count"], 17)
                self.assertEqual(record["embedding_usage"]["requests"][0]["kind"], "query")
                self.assertEqual(record["embedding_usage"]["model_digest"], "mock-digest")
                self.assertGreater(record["elapsed_seconds"], 0)
                self.assertIn("0.00%", record["context"])
                self.assertNotIn("secret-must-not-export", json.dumps(record))
                self.assertTrue({"index_identity", "query", "question_type", "context", "references", "token_count",
                                 "skipped", "embedding_usage", "elapsed_seconds", "retrieval_trace", "context_trace",
                                 "coverage", "runtime"} <= set(record))

    def test_all_question_types_reuse_the_cached_retriever(self):
        index, _ = fixture_index(marker="shared-router")
        with patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": str(index), "DEEPSEEK_MODEL": "fixture-model"}), \
             patch("financial_report_rag.retrieval.routed_retriever.RoutedRetriever", FakeRoutedRetriever):
            app = self.app(index).run()
            self.assertTrue(any("DeepSeek 模型：fixture-model" in caption.value for caption in app.caption))
            start = len(FakeRoutedRetriever.calls)
            for kind in ("fact", "compare", "summary"):
                app.radio[0].set_value(kind).run()
                app.button(key="run_answer").click().run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(FakeRoutedRetriever.queries[-1][1], kind)
            self.assertEqual(len(FakeRoutedRetriever.calls) - start, 1)

    def test_auto_uses_compare_slots_for_two_registered_issuers(self):
        index, _ = fixture_index(marker="auto-company-slots")

        class KnownCompanies(FakeRoutedRetriever):
            metadata = [{"doc_id": "byd", "company": "比亚迪股份有限公司"},
                        {"doc_id": "saic", "company": "上海汽车集团股份有限公司"}]

        with patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": str(index)}), \
             patch("financial_report_rag.retrieval.routed_retriever.RoutedRetriever", KnownCompanies):
            app = self.app(index).run()
            app.text_area[0].set_value("比亚迪 vs 上汽 2024年研发人员数量")
            app.button(key="run_answer").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(FakeRoutedRetriever.queries[-1][1], "compare")
            record = app.session_state["last_demo_result"]["run_record"]
            self.assertEqual(record["coverage"]["matched_company_doc_ids"],
                             {"比亚迪股份有限公司": ["byd"], "上海汽车集团股份有限公司": ["saic"]})

    def test_native_index_uses_token_budget_without_legacy_character_caps(self):
        index, _ = fixture_index(native=True)
        seen = []
        class Tokenizer:
            def encode(self, text, **kwargs):return list(text) + ["EOS"]
        def configure(index_dir, config):
            seen.append(config)
            config.tokenizer = Tokenizer()
            return config
        with patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": str(index)}), \
             patch("financial_report_rag.retrieval.routed_retriever.RoutedRetriever", FakeRoutedRetriever), \
             patch("financial_report_rag.retrieval.query_service.configure_context_for_index", configure):
            app = self.app(index).run()
            app.button(key="run_answer").click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.success), 1)
            self.assertEqual((seen[-1].token_budget, seen[-1].max_chars_per_context, seen[-1].max_total_chars), (4096, 0, 0))


if __name__ == "__main__":
    unittest.main()
