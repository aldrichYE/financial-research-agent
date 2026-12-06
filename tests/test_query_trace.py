"""Same-call trace contracts: synthetic inputs only, no model acceptance claim."""
from copy import deepcopy
from dataclasses import asdict
import json
import unittest
from unittest.mock import Mock, patch

from financial_report_rag.generation.context_formatter import ContextFormatConfig, format_contexts
from financial_report_rag.retrieval.hybrid_retriever import fuse_results
from financial_report_rag.retrieval.parent_document import ParentDocumentStore, expand_results_to_parents
from financial_report_rag.retrieval.routed_retriever import (
    RoutedRetrievalConfig, RoutedRetrieverConfig, RoutedRetriever, route_results,
)
from financial_report_rag.retrieval.vector_store import SearchResult


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=True, truncation=False):
        return list(text) + (["EOS"] if add_special_tokens else [])


def hit(identifier, rank=1, score=0.8, text="raw", **fields):
    return SearchResult(score, rank, {"chunk_id": identifier, "doc_id": "doc", "source": "report.pdf",
                                    "pages": [1], "text": text, **fields})


def config(**values):
    return ContextFormatConfig(max_chars_per_context=0, max_total_chars=0,
                               tokenizer=CharacterTokenizer(), token_budget=4096, **values)


class RoutedTraceTests(unittest.TestCase):
    def retriever(self):
        retriever = object.__new__(RoutedRetriever)
        retriever.config = RoutedRetrieverConfig(retrieval_mode="hybrid")
        retriever.route_config = RoutedRetrievalConfig(fact_top_k=2)
        retriever.metadata = []
        retriever.documents = []
        a = hit("a", embedding_text="来源公司：A\n2024年证据")
        b = hit("b", 2, 0.7, "second")
        retriever.parent_store = ParentDocumentStore([a.chunk, b.chunk])
        retriever.vector_search = Mock(return_value=[a, b])
        retriever.bm25_search = Mock(return_value=[hit("b", 1, 3, "second"), hit("a", 2, 1, **{
            "embedding_text": a.chunk["embedding_text"]})])
        return retriever

    def test_same_call_lanes_configs_and_parent_snapshots_preserve_order(self):
        retriever = self.retriever()
        dense, sparse = retriever.vector_search.return_value, retriever.bm25_search.return_value
        originals = deepcopy((dense, sparse))
        fused = fuse_results(dense, sparse, top_k=50, vector_weight=0.6, bm25_weight=0.4)
        expected = route_results("fact", fused, [], retriever.parent_store, retriever.route_config)
        output = retriever.retrieve("A公司2024年指标", "fact")
        self.assertEqual([asdict(x) for x in output.results], [asdict(x) for x in expected])
        self.assertEqual((dense, sparse), originals)
        self.assertEqual(output.trace["candidate_top_k"], 50)
        self.assertEqual(output.trace["constraints"]["applied"], [])
        self.assertEqual(output.trace["route_config"], asdict(retriever.route_config))
        self.assertEqual([x["chunk_id"] for x in output.trace["dense_candidates"]], ["a", "b"])
        self.assertEqual([x["score"] for x in output.trace["bm25_candidates"]], [3, 1])
        self.assertEqual(output.trace["dense_candidates"][0]["embedding_text"], dense[0].chunk["embedding_text"])
        self.assertEqual(output.trace["dense_candidates"][1]["embedding_text_origin"], "text_fallback")
        self.assertEqual([x["chunk_id"] for x in output.trace["selected_child_results"]], [x.chunk["chunk_id"] for x in fused[:2]])
        self.assertEqual([x["chunk_id"] for x in output.trace["parent_results"]], [x.chunk["chunk_id"] for x in output.results])
        self.assertIn("context_input_rank", output.trace["parent_results"][0])
        self.assertEqual(output.trace["parent_results"][0]["encoding_scope"], "runtime_parent_context")
        retriever.vector_search.assert_called_once_with("A公司2024年指标", top_k=50)
        retriever.bm25_search.assert_called_once_with("A公司2024年指标", top_k=50)
        dense[0].chunk["text"] = "mutated later"
        self.assertEqual(output.trace["dense_candidates"][0]["text"], "raw")
        json.dumps(output.trace, ensure_ascii=False)

    def test_fusion_snapshot_is_before_compare_expansion(self):
        retriever = self.retriever()
        extra = fuse_results([hit("supplement")], [], top_k=1)
        retriever.expand_compare_candidates = Mock(return_value=extra)
        retriever.compare_rerank = Mock(return_value=[])
        output = retriever.retrieve("A与B比较", "compare")
        self.assertEqual({x["chunk_id"] for x in output.trace["fused_before_compare"]}, {"a", "b"})
        self.assertEqual([x["chunk_id"] for x in output.trace["hybrid_results"]], ["supplement"])
        self.assertEqual(output.trace["selected_child_results"], [])


class FormatterTraceTests(unittest.TestCase):
    def test_budget_skip_and_selected_are_same_call_and_keep_complete_text(self):
        values = [hit("large", embedding_text="x" * 150), hit("small", 2, embedding_text="safe")]
        cfg = config();cfg.token_budget = 100
        formatted = format_contexts(values, cfg)
        self.assertEqual([c.chunk_id for c in formatted.contexts], ["small"])
        first, second = formatted.trace["candidates"]
        self.assertEqual(first["decision"], "skipped")
        self.assertEqual(first["code"], "joined_context_over_budget")
        self.assertEqual(first["before_text"], "x" * 150)
        self.assertEqual(first["after_text"], "x" * 150)
        self.assertGreater(first["tokens_if_included"], 100)
        self.assertEqual(second["decision"], "selected")
        self.assertEqual(second["budget_after"]["tokens"], formatted.token_count)
        self.assertEqual(formatted.trace["selected_ids"], ["small"])

    def test_primary_and_neighbor_provenance_keeps_original_embedding_text(self):
        first = hit("primary", embedding_text="prefix primary")
        neighbor = hit("neighbor", 2, embedding_text="prefix neighbor")
        expanded = expand_results_to_parents([first], ParentDocumentStore([first.chunk, neighbor.chunk]), mode="page")
        formatted = format_contexts(expanded, config())
        candidates = formatted.trace["candidates"]
        self.assertEqual([(x["chunk_id"], x["origin"]) for x in candidates], [("primary", "primary"), ("neighbor", "neighbor")])
        self.assertEqual(candidates[0]["embedding_text"], "prefix primary")
        self.assertEqual(candidates[0]["parent_chunk_id"], expanded[0].chunk["chunk_id"])

    def test_input_slice_and_early_break_explain_unconsidered_inputs(self):
        formatted = format_contexts([hit("one", embedding_text="1"), hit("two", 2, embedding_text="2")], config(max_contexts=1))
        self.assertEqual(formatted.trace["input_slice"]["excluded_ids"], ["two"])
        self.assertEqual(formatted.trace["input_slice"]["code"], "input_result_limit")
        cfg = ContextFormatConfig(max_contexts=3, max_chars_per_context=0, max_total_chars=3)
        formatted = format_contexts([hit("one", text="123"), hit("two", 2, text="456")], cfg, question_type="compare")
        self.assertEqual(formatted.trace["candidates"][1]["decision"], "not_considered")
        self.assertEqual(formatted.trace["candidates"][1]["code"], "total_char_budget_break")
        self.assertEqual(formatted.skipped, [])

    def test_ordinary_trim_is_explained_without_changing_old_text(self):
        cfg = ContextFormatConfig(max_contexts=2, max_chars_per_context=3, max_total_chars=0)
        formatted = format_contexts([hit("plain", text="abcdef")], cfg, question_type="compare")
        self.assertEqual(formatted.contexts[0].text, "abc")
        event = formatted.trace["candidates"][0]
        self.assertEqual((event["before_text"], event["after_text"]), ("abcdef", "abc"))
        self.assertEqual(event["trims"], [{"code": "per_context_char_limit", "before_chars": 6, "after_chars": 3}])

    def test_native_failure_and_duplicate_keep_exact_existing_skip_codes(self):
        native = hit("native", chunk_ref={"schema": "financial.native_table_source.v1"})
        values = [native, hit("same", embedding_text="ok"), hit("same", 2, embedding_text="ok")]
        with patch("financial_report_rag.generation.context_formatter.resolve_chunk_evidence", return_value={
                "ok": False, "failure": {"code": "source_changed", "detail": "native mismatch"}}) as resolve:
            formatted = format_contexts(values, config())
        resolve.assert_called_once()
        self.assertEqual([s["code"] for s in formatted.skipped], ["source_changed", "duplicate_evidence"])
        self.assertEqual(formatted.trace["candidates"][0]["resolution"]["failure"]["code"], "source_changed")
        self.assertEqual([c["code"] for c in formatted.trace["candidates"]], ["source_changed", "selected", "duplicate_evidence"])

    def test_trace_is_json_safe_and_does_not_serialize_resolver_or_tokenizer(self):
        class SecretResolver:
            secret = "DO_NOT_SERIALIZE"
        cfg = config(evidence_resolver=SecretResolver())
        formatted = format_contexts([hit("plain", embedding_text="safe")], cfg)
        payload = json.dumps(formatted.trace, ensure_ascii=False)
        self.assertNotIn("DO_NOT_SERIALIZE", payload)
        self.assertNotIn("evidence_resolver", formatted.trace["config"])
        self.assertNotIn("tokenizer", formatted.trace["config"])


if __name__ == "__main__":
    unittest.main()
