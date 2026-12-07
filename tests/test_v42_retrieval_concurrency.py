"""Concurrent retrieval through the real snapshot and request accounting paths."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

import numpy as np
from rank_bm25 import BM25Okapi

from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from financial_report_rag.retrieval.bm25_store import _ChannelBM25, _PostingBM25
from financial_report_rag.retrieval.deterministic_vectors import DeterministicVectors
from financial_report_rag.retrieval.embeddings import EmbeddingConfig, FlagEmbeddingModel
from financial_report_rag.retrieval.index_identity import read_index_identity
from financial_report_rag.retrieval.query_service import run_evidence_query
from financial_report_rag.retrieval import routed_retriever
from financial_report_rag.retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig
from test_stage12_kb_lifecycle import pdf


class ConcurrentRetrievalTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        directory = Path(temp.name).resolve()
        source = pdf(directory / "byd.pdf")
        self.kb = KnowledgeBase(directory / "kb")
        self.assertEqual(self.kb.init(vector_backend="faiss", embedding="deterministic")["status"], "published")
        self.assertEqual(self.kb.add(source, filing_date="2025-04-01")["status"], "published")
        self.identity = read_index_identity(self.kb.root)
        self.retriever = RoutedRetriever(RoutedRetrieverConfig(index_dir=str(self.kb.root), retrieval_mode="auto"))
        self.addCleanup(self.retriever.close)
        self.dimension = self.identity["dimension"]

    def run_parallel(self, *, fail_second):
        crossed = Barrier(2, timeout=5)
        fixture = DeterministicVectors(self.dimension)
        embedder = FlagEmbeddingModel.__new__(FlagEmbeddingModel)

        def embed(_endpoint, payload):
            query = payload["input"][0]
            crossed.wait()
            if fail_second and "乙" in query:
                raise TimeoutError("offline fixture")
            return {"embeddings": fixture.encode_queries([query]).tolist(),
                    "prompt_eval_count": 17 if "甲" in query else 23}

        def ask(marker):
            return run_evidence_query(self.retriever, f"比亚迪2024年营业收入是多少？{marker}",
                                      index_identity=self.identity)["record"]

        with patch.object(FlagEmbeddingModel, "_ollama_digest", return_value="test-digest"), \
             patch.object(FlagEmbeddingModel, "_http_json", side_effect=embed), \
             patch.object(self.retriever, "_load_embedder", return_value=embedder) as loaded, \
             patch.object(routed_retriever, "open_vector_store", wraps=routed_retriever.open_vector_store) as opened:
            FlagEmbeddingModel.__init__(embedder, EmbeddingConfig(backend="ollama", model_name="offline-fixture"))
            with ThreadPoolExecutor(2) as workers:
                first = workers.submit(ask, "甲")
                second = workers.submit(ask, "乙")
                answers = [first.result(timeout=10), second.result(timeout=10)]
            loaded.assert_called_once()
            opened.assert_called_once()
        self.assertEqual(embedder.requests, [])  # Request receipts never leak into the adapter's longer history.
        return answers

    def test_shared_retriever_overlaps_embedding_and_isolates_its_token_receipts(self):
        answers = self.run_parallel(fail_second=False)
        self.assertEqual([row["retrieval_mode_actual"] for row in answers], ["hybrid", "hybrid"])
        for row, count in zip(answers, [17, 23], strict=True):
            usage = row["embedding_usage"]
            self.assertEqual((usage["request_count"], usage["prompt_eval_count"], usage["model_digest"]),
                             (1, count, "test-digest"))
            self.assertEqual(usage["requests"][0]["status"], "completed")
            self.assertTrue(row["references"])

    def test_concurrent_fallback_retains_only_its_failed_attempt(self):
        good, fallback = self.run_parallel(fail_second=True)
        self.assertEqual(good["retrieval_mode_actual"], "hybrid")
        self.assertEqual(good["embedding_usage"]["prompt_eval_count"], 17)
        self.assertEqual(fallback["retrieval_mode_actual"], "bm25_fallback")
        self.assertEqual(fallback["embedding_usage"]["request_count"], 1)
        self.assertIsNone(fallback["embedding_usage"]["prompt_eval_count"])
        self.assertEqual(fallback["embedding_usage"]["requests"][0]["status"], "failed")


class PostingScoreTests(unittest.TestCase):
    def test_only_the_execution_changes_for_global_and_channel_scores(self):
        corpus = [["营收", "研发", "营收", "2024"], ["研发", "现金流", "2024"], [],
                  ["现金流", "营收", "营业成本", "研发", "2023"], ["营收", "研发", "2025"]]
        for scorer in (_PostingBM25(corpus), _ChannelBM25(corpus)):
            reference = BM25Okapi(corpus)
            reference.idf = scorer.idf
            for query in ([], ["未知项"], ["研发", "现金流"], ["现金流", "研发", "研发", "2024"]):
                with self.subTest(scorer=type(scorer).__name__, query=query):
                    np.testing.assert_array_equal(scorer.get_scores(query), reference.get_scores(query))


if __name__ == "__main__":
    unittest.main()
