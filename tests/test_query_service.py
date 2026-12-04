"""Mock retrieval contracts; these do not substitute for live model acceptance."""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from financial_report_rag.retrieval.vector_store import SearchResult


class FakeRetriever:
    index_dir = Path("mock-index")

    def __init__(self):
        self.calls = []
        self.metadata = [{"chunk_id": "old-report", "doc_id": "example-2025", "source": "example-2025.pdf",
                          "company": "示例股份有限公司", "pages": [2],
                          "report_period": {"start": "2025-01-01", "end": "2025-12-31"},
                          "text": "2025年营业收入为10元。", "embedding_text": "来源：示例2025年报\n2025年营业收入为10元。"}]
        self.embedder = SimpleNamespace(requests=[], model_digest="mock-digest")

    def retrieve(self, query, question_type, *, allowed_doc_ids=None):
        self.calls.append((query, question_type))
        self.embedder.requests.append({"kind": "query", "prompt_eval_count": 17, "status": "completed"})
        return SimpleNamespace(results=[SearchResult(0.8, 1, self.metadata[0])],
                               query=query, question_type=question_type, strategy="same-route",
                               trace={"candidate_top_k": 50, "constraints": {"applied": []},
                                      "selected_child_results": [{"chunk": self.metadata[0]}]})


class QueryServiceTests(unittest.TestCase):
    def module(self):
        name = "financial_report_rag.retrieval.query_service"
        self.assertIsNotNone(importlib.util.find_spec(name), "shared query path is missing")
        return importlib.import_module(name)

    def run_query(self, query, retriever=None, question_type="fact"):
        module = self.module()
        retriever = retriever or FakeRetriever()
        identity = {"index_dir": "mock-index", "identity_id": "mock", "fact_chunk_count": 0}
        with patch.object(module, "configure_context_for_index", side_effect=lambda directory, config: config):
            output = module.run_evidence_query(retriever, query, question_type, index_identity=identity)
        return retriever, output

    def test_uncovered_period_skips_retrieval_and_model_context(self):
        retriever, output = self.run_query("示例2026 Q1营收多少")
        self.assertEqual(retriever.calls, [])
        self.assertFalse(output["coverage"]["allow_context"])
        self.assertEqual(output["formatted"].text, "")
        self.assertEqual(output["formatted"].references, [])
        self.assertEqual(output["record"]["retrieval_trace"]["selected_child_results"], [])
        self.assertEqual(output["record"]["retrieval_trace"]["skipped_reason"], "outside_registered_report_periods")
        self.assertEqual(output["record"]["embedding_usage"]["request_count"], 0)

    def test_covered_query_preserves_source_prefix_and_only_current_usage(self):
        retriever = FakeRetriever()
        retriever.embedder.requests.append({"prompt_eval_count": 999})
        _, output = self.run_query("示例2025年营收", retriever)
        self.assertTrue(output["coverage"]["allow_context"])
        self.assertIn("来源：示例2025年报", output["formatted"].text)
        self.assertEqual(output["record"]["embedding_usage"]["prompt_eval_count"], 17)
        self.assertEqual(output["record"]["context"], output["formatted"].text)
        self.assertTrue(output["record"]["context_trace"])

    def test_legacy_table_reference_opens_registered_pdf_with_header_and_body_pages(self):
        retriever = FakeRetriever()
        hit = retriever.metadata[0]
        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "original.pdf"
            pdf.write_bytes(b"%PDF-1.4\nfixture")
            wrong = Path(directory) / "older.pdf"
            wrong.write_bytes(b"%PDF-1.4\nother edition")
            digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
            del hit["source"]
            hit.update(kind="table_rows", source_sha256=digest, pages=[3], context_pages=[2, 3],
                       source_refs=[{"page": 2, "quote": "单位：元"}, {"page": 3, "quote": "10"}])
            retriever.metadata.extend([
                {"doc_id": hit["doc_id"], "source": str(wrong)},
                {"doc_id": "other-report", "source": str(pdf)},
                {"doc_id": hit["doc_id"], "source": str(pdf)},
            ])
            for question_type in ("fact", "compare"):
                with self.subTest(question_type=question_type):
                    _, output = self.run_query("示例2025年营收", retriever, question_type)
                    ref = output["record"]["references"][0]
                    self.assertEqual(ref["source"], str(pdf))
                    self.assertEqual(ref["pages"], [2, 3])
                    self.assertEqual(ref["chunk_id"], hit["chunk_id"])
            self.assertNotIn("source", hit)
            self.assertEqual(hit["pages"], [3])

            retriever.metadata.pop()  # Only the other document still names the valid PDF.
            _, output = self.run_query("示例2025年营收", retriever)
            self.assertEqual(output["record"]["references"][0]["source"], hit["doc_id"])
            event = output["record"]["context_trace"]["candidates"][0]
            self.assertEqual(event["source_resolution"], "no_matching_registered_pdf")

    def test_eligibility_defensively_rejects_candidates_outside_the_requested_scope(self):
        retriever = FakeRetriever()
        other = {**retriever.metadata[0], "chunk_id": "other-hit", "doc_id": "other-2025",
                 "company": "其他股份有限公司", "source": "other.pdf", "text": "其他公司收入99元。",
                 "embedding_text": "来源：其他公司2025年报\n其他公司收入99元。"}
        retriever.metadata.append(other)
        original = retriever.retrieve
        def retrieve(query, question_type, *, allowed_doc_ids):
            self.assertEqual(allowed_doc_ids, {"example-2025"})
            routed = original(query, question_type, allowed_doc_ids=allowed_doc_ids)
            routed.results.append(SearchResult(0.7, 2, other))
            routed.trace["selected_child_results"].append({"chunk": other})
            return routed
        retriever.retrieve = retrieve
        _, output = self.run_query("示例2025年营收", retriever)
        self.assertNotIn("其他公司收入", output["formatted"].text)
        self.assertIn("示例2025年报", output["formatted"].text)
        self.assertEqual(len(output["record"]["retrieval_trace"]["selected_child_results"]), 2)
        self.assertEqual(output["record"]["skipped"][0]["code"], "query_company_mismatch")
        self.assertEqual(output["record"]["candidate_count_before_eligibility"], 2)

    def test_run_records_are_unique_and_never_overwrite(self):
        module = self.module()
        _, output = self.run_query("示例2025年营收")
        root = Path(tempfile.mkdtemp(prefix="query_evidence_records_"))
        first = module.persist_query_record(output["record"], root)
        second = module.persist_query_record(output["record"], root)
        self.assertNotEqual(first, second)
        self.assertEqual(json.loads(first.read_text())["query"], "示例2025年营收")
        self.assertEqual(json.loads(first.read_text()), json.loads(second.read_text()))

    def test_shared_retriever_concurrent_queries_keep_request_usage_separate(self):
        """Without a query lock the first receipt incorrectly includes both calls."""
        first_inside, second_inside = threading.Event(), threading.Event()

        class ConcurrentRetriever(FakeRetriever):
            def retrieve(self, query, question_type, *, allowed_doc_ids=None):
                self.calls.append((query, question_type))
                token_count = 17 if query.endswith("甲") else 23
                self.embedder.requests.append({"kind": "query", "prompt_eval_count": token_count,
                                               "status": "completed", "query": query})
                if query.endswith("甲"):
                    first_inside.set()
                    # No lock: second request enters before the first captures
                    # usage. With a lock: this bounded wait ends, then B runs.
                    second_inside.wait(timeout=0.15)
                else:
                    second_inside.set()
                return SimpleNamespace(results=[SearchResult(0.8, 1, self.metadata[0])],
                    query=query, question_type=question_type, strategy="same-route", trace={"query": query})

        module = self.module()
        retriever = ConcurrentRetriever()
        identity = {"index_dir": "mock-index", "identity_id": "mock", "fact_chunk_count": 0}
        with patch.object(module, "configure_context_for_index", side_effect=lambda directory, config: config):
            with ThreadPoolExecutor(max_workers=2) as workers:
                first = workers.submit(module.run_evidence_query, retriever, "示例2025年营收甲", index_identity=identity)
                self.assertTrue(first_inside.wait(timeout=2), "First query did not enter")
                second = workers.submit(module.run_evidence_query, retriever, "示例2025年营收乙", index_identity=identity)
                outputs = [first.result(timeout=3), second.result(timeout=3)]
        for output, expected_tokens in zip(outputs, (17, 23)):
            record = output["record"]
            self.assertEqual(record["embedding_usage"]["request_count"], 1)
            self.assertEqual(record["embedding_usage"]["prompt_eval_count"], expected_tokens)
            self.assertEqual(record["embedding_usage"]["requests"][0]["query"], record["query"])
            self.assertEqual(record["retrieval_trace"]["query"], record["query"])
        self.assertEqual(len(retriever.calls), 2)


if __name__ == "__main__":
    unittest.main()
