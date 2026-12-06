"""Stage 1 contracts through the shared retrieval and evidence APIs."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import URLError

from financial_report_rag.generation.answer_service import answer_question
from financial_report_rag.retrieval.bm25_store import BM25Store
from financial_report_rag.retrieval.query_service import run_evidence_query
from financial_report_rag.retrieval.routed_retriever import RoutedRetrievalConfig, RoutedRetriever, RoutedRetrieverConfig
from financial_report_rag.retrieval.vector_store import SearchResult


ROOT = Path(__file__).resolve().parents[1]
ROUTED = "financial_report_rag.retrieval.routed_retriever"


def report(doc_id, company, text, index=0):
    return {"chunk_id": f"{doc_id}-{index}", "doc_id": doc_id, "company": company,
            "report_period": {"start": "2024-01-01", "end": "2024-12-31"},
            "pages": [5], "text": text}


class Stage1RetrievalTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.target = report("byd", "比亚迪股份有限公司", "revenue target")
        self.other = report("saic", "上海汽车集团股份有限公司", "revenue revenue revenue")
        self.chunks = [self.target, self.other]
        (self.directory / "faiss_flat.index").touch()  # This fixture exercises a hybrid index.
        (self.directory / "index_manifest.json").write_text(
            '{"embedding":{"backend":"ollama","endpoint":"http://127.0.0.1:11434"}}')

    def retriever(self, mode=None, *, fact_top_k=1):
        settings = {"index_dir": str(self.directory)}
        if mode:
            settings["retrieval_mode"] = mode
        corpus = BM25Store.from_chunks(self.chunks, tokenizer="fallback")
        with patch(f"{ROUTED}.load_chunk_metadata", return_value=self.chunks), \
             patch(f"{ROUTED}.BM25Store.load", return_value=corpus):
            return RoutedRetriever(RoutedRetrieverConfig(**settings), RoutedRetrievalConfig(fact_top_k=fact_top_k))

    def test_default_bm25_does_not_initialize_dense_resources(self):
        with patch(f"{ROUTED}.FlagEmbeddingModel") as embed, patch(f"{ROUTED}.open_vector_store") as faiss:
            output = self.retriever().retrieve("revenue")
        embed.assert_not_called()
        faiss.assert_not_called()
        self.assertEqual(output.trace["retrieval_mode_actual"], "bm25")

    def test_auto_falls_back_if_ollama_is_unreachable(self):
        with patch(f"{ROUTED}.FlagEmbeddingModel", side_effect=URLError(ConnectionRefusedError(61, "Connection refused"))), \
             patch(f"{ROUTED}.open_vector_store") as faiss:
            retriever = self.retriever("auto")
            output = run_evidence_query(retriever, "revenue", index_identity={})
        faiss.assert_not_called()
        record = output["record"]
        self.assertEqual(record["retrieval_mode_requested"], "auto")
        self.assertEqual(record["retrieval_mode_actual"], "bm25_fallback")
        self.assertIn("127.0.0.1:11434", record["fallback_reason"])
        self.assertIn("refused", record["fallback_reason"].lower())
        self.assertTrue(output["routed"].results)

    def test_strict_hybrid_reports_endpoint_and_service_failure(self):
        with patch(f"{ROUTED}.FlagEmbeddingModel", side_effect=URLError(ConnectionRefusedError(61, "Connection refused"))):
            with self.assertRaisesRegex(RuntimeError, r"127\.0\.0\.1:11434.*refused"):
                self.retriever("hybrid").retrieve("revenue")

    def test_auto_falls_back_if_encoding_fails_after_initialization(self):
        embedder = Mock(requests=[])
        embedder.encode_queries.side_effect = URLError(ConnectionRefusedError(61, "Connection refused"))
        with patch(f"{ROUTED}.FlagEmbeddingModel", return_value=embedder):
            trace = self.retriever("auto").retrieve("revenue").trace
        self.assertEqual(trace["retrieval_mode_actual"], "bm25_fallback")
        self.assertEqual(trace["dense_candidates"], [])

    def test_scope_is_applied_before_top_k_even_beyond_default_candidate_pool(self):
        self.chunks = [self.target] + [report("saic", self.other["company"], "revenue revenue revenue", i)
                                        for i in range(60)]
        self.chunks += [report("neutral", "其他股份有限公司", "unrelated vocabulary", i) for i in range(70)]
        retriever = self.retriever()
        self.assertEqual(retriever.retrieve("revenue").results[0].chunk["doc_id"], "saic")
        scoped = retriever.retrieve("revenue", allowed_doc_ids={"byd"})
        self.assertEqual([hit.chunk["doc_id"] for hit in scoped.results], ["byd"])
        self.assertEqual([hit["chunk"]["doc_id"] for hit in scoped.trace["bm25_candidates"]], ["byd"])
        self.assertEqual(retriever.retrieve("revenue", allowed_doc_ids=set()).results, [])

    def test_old_table_rows_keep_a_slot_despite_lower_single_pool_bm25_rank(self):
        label = "经营活动产生的现金流量净额"
        table = {**self.other, "chunk_id": "table", "kind": "table_rows",
                 "bm25_text": f"| 主要会计数据 | 2024年 |\n| - | - |\n| {label} | 100.00 |"}
        self.chunks = [table, self.target] + [
            report("saic", self.other["company"], (label + " ") * 4 + "2024年 上汽", i)
            for i in range(60)
        ]
        self.chunks += [report("neutral", "其他股份有限公司", "unrelated vocabulary", i) for i in range(70)]
        retriever = self.retriever(fact_top_k=2)
        query = f"上汽{label}是多少？"
        self.assertNotEqual(retriever.bm25_search(query, 1)[0].chunk["chunk_id"], "table")
        execution = run_evidence_query(retriever, query, index_identity={})
        trace = execution["record"]["retrieval_trace"]
        self.assertIn("table", [hit["chunk_id"] for hit in trace["selected_child_results"]])
        self.assertEqual([hit["chunk_id"] for hit in trace["table_candidates"]], ["table"])

    def test_retrieval_error_detail_does_not_leak_credentials(self):
        endpoint = "http://account:secret-password@127.0.0.1:11434?token=secret-token"
        (self.directory / "index_manifest.json").write_text(
            '{"embedding":{"backend":"ollama","endpoint":"' + endpoint + '"}}')
        with patch(f"{ROUTED}.FlagEmbeddingModel", side_effect=URLError(ConnectionRefusedError(endpoint))):
            result, execution = answer_question(lambda: self.retriever("hybrid"), "revenue", index_identity={},
                                                client_factory=Mock(side_effect=AssertionError("generation forbidden")))
        self.assertIsNone(execution)
        self.assertEqual(result["error"]["stage"], "retrieval")
        detail = result["error"]["detail"]
        self.assertIn("127.0.0.1:11434", detail)
        self.assertIn("Connection refused", detail)
        self.assertNotIn("secret", detail)
        self.assertNotIn("account", detail)

    def test_company_slots_interleave_and_keep_both_issuers(self):
        self.chunks += [report("saic", self.other["company"], "revenue revenue", i) for i in range(1, 7)]
        with patch(f"{ROUTED}.CrossEncoderReranker", side_effect=AssertionError("reranker must stay unloaded")):
            execution = run_evidence_query(self.retriever(), "比亚迪 vs 上汽 2024年 revenue",
                                           "compare", index_identity={})
        selected = execution["record"]["retrieval_trace"]["selected_child_results"]
        self.assertEqual({hit["chunk"]["doc_id"] for hit in selected[:2]}, {"byd", "saic"})
        self.assertEqual(execution["coverage"]["matched_company_doc_ids"],
                         {"上海汽车集团股份有限公司": ["saic"], "比亚迪股份有限公司": ["byd"]})

    def test_common_query_without_separators_uses_company_scope(self):
        retriever = self.retriever()
        for query, expected in (
            ("上汽经营活动产生的现金流量净额是多少？", ["saic"]),
            ("比亞迪vs上汽研发人员数量对比", ["byd", "saic"]),
        ):
            with self.subTest(query=query):
                result = run_evidence_query(retriever, query, index_identity={})
                self.assertEqual(result["coverage"]["matched_doc_ids"], expected)

    def test_future_period_short_circuits_before_retrieval(self):
        retriever = self.retriever()
        with patch.object(retriever, "retrieve", wraps=retriever.retrieve) as retrieve:
            execution = run_evidence_query(retriever, "上汽2026 Q1营收多少", index_identity={})
        retrieve.assert_not_called()
        self.assertFalse(execution["coverage"]["allow_context"])
        self.assertEqual(execution["coverage"]["code"], "outside_registered_report_periods")
        self.assertEqual(execution["record"]["retrieval_mode_actual"], "skipped")
        self.assertEqual(execution["record"]["references"], [])

    def test_legacy_only_links_the_registered_pdf_when_its_digest_matches(self):
        import pymupdf
        source = self.directory / "registered.pdf"
        with pymupdf.open() as pdf:
            for _ in range(6):
                pdf.new_page(width=40, height=40)
            pdf.save(source)
        self.target["source"] = str(source)
        table = {**self.target, "chunk_id": "old-table", "kind": "table_rows", "pages": [6],
                 "context_pages": [5, 6], "source_sha256": sha256(source.read_bytes()).hexdigest()}
        del table["source"]
        retriever = self.retriever()
        retriever.retrieve = Mock(return_value=SimpleNamespace(results=[SearchResult(1, 1, table)],
                                                              question_type="fact", strategy="bm25"))
        for matching in (True, False):
            with self.subTest(matching=matching):
                if not matching:
                    table["source_sha256"] = "0" * 64
                receipt = run_evidence_query(retriever, "比亚迪2024年营收", index_identity={})["record"]
                self.assertEqual(receipt["references"][0]["source"], str(source) if matching else "byd")
                self.assertEqual(receipt["references"][0]["pages"], [5, 6] if matching else [6])
        self.assertNotIn("source", table)

    def test_formal_entrypoints_do_not_import_evaluation_scripts(self):
        for relative_path in ("demo/app.py", "scripts/generation/generate_answers.py"):
            with self.subTest(path=relative_path):
                source = (ROOT / relative_path).read_text()
                self.assertNotIn("evaluate_routed_retrieval", source)
                self.assertNotRegex(source, r'["\']evaluation["\']|scripts[./]evaluation')


if __name__ == "__main__":
    unittest.main()
