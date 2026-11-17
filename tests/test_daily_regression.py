"""Offline contracts for evaluating the actual daily entry, not a parallel search."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/evaluation/evaluate_table_integration.py"
spec = importlib.util.spec_from_file_location("daily_regression", SCRIPT)
regression = importlib.util.module_from_spec(spec)
spec.loader.exec_module(regression)


class DailyEntryRegressionContracts(unittest.TestCase):
    def test_cache_embedder_preserves_exact_query_and_never_records_service_usage(self):
        vector = np.array([[1.0, 0.0]], dtype=np.float32)
        cache = {"identity": "exact", "vector_sha256": "sha", "model_calls": 0}
        embedder = regression.CachedQueryEmbedder(Path("cache"), dict(regression.EXPECTED_PARAMS, dimension=2))
        with patch.object(regression, "load_query_vector", return_value=(vector, cache)) as loader:
            actual = embedder.encode_queries(["原问题 Q1"])
        loader.assert_called_once_with(Path("cache"), "原问题 Q1", embedder.params)
        self.assertTrue(np.array_equal(actual, vector))
        self.assertEqual(embedder.requests, [])
        self.assertEqual(embedder.cache_reads, [{"query": "原问题 Q1", **cache}])
        with patch.object(regression, "load_query_vector", side_effect=ValueError("identity/text/hash")):
            with self.assertRaisesRegex(ValueError, "identity/text/hash"):
                embedder.encode_queries(["近似问题"])

    def test_actual_fifty_candidates_are_scored_at_twenty_without_pool_filter(self):
        chunks = [{"chunk_id": str(i), "split": "development" if i % 2 else "company_holdout"} for i in range(60)]
        hits = [{"rank": i + 1, "score": 60 - i, "chunk": c} for i, c in enumerate(chunks[:50])]
        trace = {"candidate_top_k": 50, "dense_candidates": hits, "bm25_candidates": list(reversed(hits)),
                 "selected_child_results": hits[:5]}
        lanes = regression.daily_trace_lanes(trace, chunks)
        self.assertEqual(lanes["dense_candidates"], hits[:20])
        self.assertEqual(lanes["bm25_candidates"], list(reversed(hits))[:20])
        self.assertEqual(lanes["top5"], hits[:5])
        self.assertEqual(len(lanes["eligible_ids"]), 60)
        self.assertEqual(len(trace["dense_candidates"]), 50)
        with self.assertRaisesRegex(ValueError, "50"):
            regression.daily_trace_lanes({**trace, "candidate_top_k": 20}, chunks)

    def test_shared_runner_is_called_once_and_its_final_formatter_is_authoritative(self):
        formatted = SimpleNamespace(text="", contexts=[], references=[], skipped=[], token_count=0)
        output = {"routed": object(), "formatted": formatted,
                  "coverage": {"status": "missing"}, "record": {"retrieval_trace": {}, "context_trace": {}}}
        runner = Mock(return_value=output)
        retriever = object()
        actual = regression.run_daily_current(retriever, "原问题", {"identity_id": "selected"}, runner=runner)
        runner.assert_called_once_with(retriever, "原问题", question_type="fact", index_identity={"identity_id": "selected"})
        self.assertIs(actual["formatted"], formatted)
        self.assertEqual(actual["formatted"].text, "")

    def test_context_coverage_uses_actual_selected_blocks_and_keeps_neighbor_ids(self):
        chunks = [{"chunk_id": "hit"}, {"chunk_id": "neighbor", "source_chunk_id": "frozen_source"}]
        formatted = SimpleNamespace(text="完整事实", token_count=12, references=[{"chunk_id": "neighbor"}],
                                    skipped=[], contexts=[SimpleNamespace(chunk_id="neighbor"),
                                                          SimpleNamespace(chunk_id="parent-runtime-prose")])
        context = regression.daily_context_score_view(formatted, chunks)
        self.assertEqual(context["selected_ids"], ["neighbor", "parent-runtime-prose"])
        self.assertEqual(context["canonical_selected_ids"], ["frozen_source"])
        self.assertEqual(context["unmapped_runtime_ids"], ["parent-runtime-prose"])
        self.assertNotIn("hit", context["canonical_selected_ids"])

    def test_daily_scoring_does_not_turn_partial_gold_group_into_full(self):
        label = {"evidence_groups": json.dumps([["a", "b"]]), "index_state": "full"}
        hit = {"chunk": {"chunk_id": "a"}}
        lanes = {"eligible_ids": ["a", "b"], "dense_candidates": [hit], "bm25_candidates": [], "top5": [hit]}
        context = {"canonical_selected_ids": ["a"]}
        states = regression.daily_coverage_states(label, lanes, context)
        self.assertEqual(states["index"], "full")
        self.assertEqual(states["dense"], "partial")
        self.assertEqual(states["context4096"], "partial")

    def test_additive_candidate_cannot_claim_a_frozen_evidence_id(self):
        baseline_chunk = {"chunk_id": "existing", "doc_id": "doc", "source": "/reports/source.pdf"}
        native = {"chunk_id": "native-current", "doc_id": "doc", "source_chunk_id": "original-d2"}
        mineru = {"chunk_id": "mineru-page-30", "doc_id": "doc", "source": "/reports/source.pdf",
                  "metadata": {"parser": "mineru"}, "chunk_type": "table"}
        baseline = SimpleNamespace(chunks=[baseline_chunk, native], vectors=np.array([[1.0, 0.0], [0.0, 1.0]]))
        candidate = SimpleNamespace(chunks=[baseline_chunk, native, mineru],
                                    vectors=np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]))
        check = getattr(regression, "validate_daily_addition", None)
        self.assertIsNotNone(check, "A comparison must guard its additive-only corpus")
        self.assertEqual(check(baseline, candidate), {"mineru-page-30"})
        candidate.chunks[-1] = {**mineru, "source_chunk_id": "existing"}
        with self.assertRaisesRegex(ValueError, "frozen"):
            check(baseline, candidate)
        candidate.chunks[-1] = {**mineru, "chunk_id": "original-d2"}
        with self.assertRaisesRegex(ValueError, "frozen"):
            check(baseline, candidate)
        candidate.chunks[-1] = mineru
        candidate.vectors[0] = [0.0, 1.0]
        with self.assertRaisesRegex(ValueError, "vector"):
            check(baseline, candidate)

    def test_cited_amount_snippet_reports_partial_cross_page_provenance_as_unchecked(self):
        chunk = {"chunk_id": "mineru-page-30", "doc_id": "doc", "source": "/reports/source.pdf",
                 "pages": [30, 31], "table": {"unit": "元", "provenance": {"pages": [30, 31]}}}
        context = SimpleNamespace(chunk_id=chunk["chunk_id"], text="单位：元\n其他业务 | 13,179,877,000.00",
                                  pages=[31], source=chunk["source"], index=1, score=1.0)
        reference = {"chunk_id": chunk["chunk_id"], "pages": [31], "source": chunk["source"], "ref_id": "资料1"}
        audit = getattr(regression, "daily_context_audit", None)
        self.assertIsNotNone(audit, "The comparison must expose actual citation pages and unit-bearing text")
        result = audit(context, reference, chunk, {chunk["chunk_id"]})
        self.assertEqual(result["pdf_verification"], "unchecked")
        self.assertEqual(result["citation_pages"], [31])
        self.assertEqual(result["indexed_pages"], [30, 31])
        self.assertEqual(result["citation_page_status"], "mismatch")
        self.assertEqual(result["table"]["unit"], "元")
        self.assertIn("其他业务 | 13,179,877,000.00", result["numeric_lines"])

    def test_snapshot_loader_rejects_tampered_old_source(self):
        directory = Path(tempfile.mkdtemp(prefix="financial-daily-snapshot-"))
        relative = "src/financial_report_rag/retrieval/routed_retriever.py"
        source = directory / relative
        source.parent.mkdir(parents=True)
        source.write_text("# tampered snapshot\n")
        manifest = directory / "manifest.json"
        manifest.write_text(json.dumps({relative: "not-the-file-hash"}))
        with self.assertRaisesRegex(ValueError, "snapshot"):
            regression.load_daily_baseline(directory, manifest)


if __name__ == "__main__":
    unittest.main()
