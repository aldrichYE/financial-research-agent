"""Pure offline tests: these do not claim real-model acceptance."""
import importlib.util
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/evaluation/evaluate_table_integration.py"
spec = importlib.util.spec_from_file_location("table_regression", SCRIPT)
regression = importlib.util.module_from_spec(spec)
spec.loader.exec_module(regression)


class RegressionContractTests(unittest.TestCase):
    def test_complete_group_not_partial_member(self):
        groups = [["customer", "supplier"], ["alternative_complete_table"]]
        self.assertEqual(regression.stage(groups, {"customer"}), "partial")
        self.assertEqual(regression.stage(groups, {"customer", "supplier"}), "full")
        self.assertEqual(regression.stage(groups, {"alternative_complete_table"}), "full")
        self.assertEqual(regression.stage([], {"irrelevant"}), "absent")
        self.assertEqual(regression.stage([[]], {"irrelevant"}), "absent")

    def test_fact_alias_is_source_identity(self):
        self.assertEqual(regression.canonical_id({"chunk_id": "new", "source_chunk_id": "native"}), "native")
        self.assertEqual(regression.canonical_id({"chunk_id": "old_B"}), "old_B")

    def test_conflicting_split_rejected(self):
        with self.assertRaisesRegex(ValueError, "split"):
            regression.chunk_split({"split": "development", "metadata": {"split": "temporal_holdout"}})
        self.assertEqual(regression.pool_name("pilot_development"), "development")

    def test_query_cache_requires_exact_text_and_hash(self):
        # Retain test files: the user's workspace rule prohibits directory cleanup.
        directory = Path(tempfile.mkdtemp(prefix="financial-query-cache-"))
        params = dict(regression.EXPECTED_PARAMS, dimension=2)
        query = "原始问题"
        encoded = params["query_instruction"] + query
        key = regression.object_hash({"query_embedding_text": encoded, "model": params["model"], "digest": params["model_digest"]})
        base = directory / key
        base.mkdir()
        np.save(base / "vector.npy", np.array([[1, 0]], dtype=np.float32), allow_pickle=False)
        metadata = {"identity": key, "actual_query_embedding_text": encoded,
                    "sha256": regression.file_hash(base / "vector.npy")}
        (base / "metadata.json").write_text(json.dumps(metadata))
        vector, info = regression.load_query_vector(directory, query, params)
        self.assertEqual(vector.shape, (1, 2))
        self.assertEqual(info["model_calls"], 0)
        metadata["actual_query_embedding_text"] = "tampered"
        (base / "metadata.json").write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "identity/text/hash"):
            regression.load_query_vector(directory, query, params)

    def test_nonfinite_or_unnormalized_vectors_rejected(self):
        for vector in (np.array([[np.nan, 1]], dtype=np.float32), np.array([[2, 0]], dtype=np.float32)):
            with self.assertRaises(ValueError):
                regression.checked_vectors(vector, 1, 2)

    def test_baseline_score_drift_rejected(self):
        hit = {"rank": 1, "score": 0.5, "chunk": {"chunk_id": "a"}}
        old = {k: [hit] for k in ("dense_candidates", "bm25_candidates", "fused_candidates", "top5")}
        changed = {**old, "top5": [{**hit, "score": 0.6}]}
        with self.assertRaisesRegex(ValueError, "top5"):
            regression.validate_replay(changed, old)

    def test_persisted_bm25_accepts_historical_proxies_and_current_chunks(self):
        chunks = [{"chunk_id": "a", "text": "raw", "bm25_text": "exact source text"}]
        proxy = [{"chunk_id": "a", "text": "exact source text", "metadata": {"title": ""}}]
        with patch.object(regression, "tokenize_for_search", side_effect=lambda text, tokenizer: text.split()):
            for stored in (proxy, chunks):
                store = SimpleNamespace(tokenizer="jieba", include_source=False, chunks=stored,
                                        tokenized_corpus=[["exact", "source", "text"]])
                regression.validate_sparse_artifact(store, chunks, {"tokenizer": "jieba"})

    def test_mineru_daily_candidate_uses_production_bm25_text_only_when_enabled(self):
        chunk = {"chunk_id": "mineru-1", "text": "销售金额 800",
                 "metadata": {"parser": "mineru", "title": "比亚迪2025年年度报告"}}
        chunks = [chunk]
        params = {"tokenizer": "fallback"}
        store = regression.BM25Store.from_chunks(chunks, tokenizer="fallback")
        with self.assertRaises(KeyError):
            regression.validate_sparse_artifact(store, chunks, params)

        regression.validate_sparse_artifact(store, chunks, params, allow_mineru_fallback=True)
        changed = [{**chunk, "text": "销售金额 900"}]
        with self.assertRaisesRegex(ValueError, "search texts"):
            regression.validate_sparse_artifact(store, changed, params, allow_mineru_fallback=True)
        with self.assertRaises(KeyError):
            regression.validate_sparse_artifact(
                store, [{**chunk, "metadata": {"parser": "other"}}], params, allow_mineru_fallback=True)

    def test_persisted_bm25_rejects_wrong_tokenizer_or_source_option(self):
        chunks = [{"chunk_id": "a", "bm25_text": "exact"}]
        for tokenizer, include_source in (("fallback", False), ("jieba", True)):
            store = SimpleNamespace(tokenizer=tokenizer, include_source=include_source,
                                    chunks=chunks, tokenized_corpus=[["exact"]])
            with self.assertRaisesRegex(ValueError, "tokenizer/include_source"):
                regression.validate_sparse_artifact(store, chunks, {"tokenizer": "jieba"})

    def test_persisted_bm25_rejects_row_text_and_token_corruption(self):
        chunks = [{"chunk_id": "a", "text": "raw", "bm25_text": "exact"}]
        cases = [([{**chunks[0], "chunk_id": "wrong"}], [["exact"]], "IDs/order"),
                 ([{**chunks[0], "bm25_text": "changed"}], [["exact"]], "search texts"),
                 (chunks, [["corrupt"]], "tokenized corpus")]
        with patch.object(regression, "tokenize_for_search", side_effect=lambda text, tokenizer: text.split()):
            for stored, tokens, message in cases:
                store = SimpleNamespace(tokenizer="jieba", include_source=False, chunks=stored,
                                        tokenized_corpus=tokens)
                with self.assertRaisesRegex(ValueError, message):
                    regression.validate_sparse_artifact(store, chunks, {"tokenizer": "jieba"})

    def test_only_completed_builds_are_accepted(self):
        regression.validate_build_state({"status": "complete"})
        regression.validate_build_state({"status": "partial", "build_state": "complete"}, historical=True)
        for manifest in ({"status": "failed"}, {"status": "building"}, {"status": "partial", "build_state": "complete"}):
            with self.assertRaisesRegex(ValueError, "completed index"):
                regression.validate_build_state(manifest)

    def test_native_source_alias_requires_exact_frozen_table_and_rows(self):
        source = {"doc_id": "doc", "object_ref": "#/tables/21", "pdf_sha256": "pdf",
                  "parse_json_sha256": "parse", "table_sha256": "table", "row_indices": [0, 1, 2]}
        baseline = [{"chunk_id": "frozen", "chunk_ref": source}]
        current = {"chunk_id": "fact", "source_chunk_id": "frozen", "source_chunk_ref": source}
        regression.validate_source_aliases([current], baseline)
        for field, value in (("object_ref", "#/tables/23"), ("row_indices", [0]), ("pdf_sha256", "other")):
            with self.assertRaisesRegex(ValueError, "table/row identity"):
                regression.validate_source_aliases([{**current, "source_chunk_ref": {**source, field: value}}], baseline)
        with self.assertRaisesRegex(ValueError, "frozen native table"):
            regression.validate_source_aliases([{**current, "source_chunk_id": "unknown"}], baseline)

    def test_context_adapter_checks_index_bound_manifest_before_readback(self):
        with patch("financial_report_rag.retrieval.evidence.load_index_evidence_resolver",
                   side_effect=ValueError("Index evidence registry differs")) as loader:
            with self.assertRaisesRegex(ValueError, "registry differs"):
                regression.make_context_packer(Path("index"), Path("manifest"), Path("tokenizer"))
        loader.assert_called_once_with(Path("index"), Path("manifest"))


class SourceEquivalenceTests(unittest.TestCase):
    """Representation matching cannot turn a year/value/title near-match into gold."""

    def setUp(self):
        self.directory = Path(tempfile.mkdtemp(prefix="financial-source-equivalence-"))
        def save(name, value):
            path = self.directory / name
            path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
            return path
        def binding(path):
            return {"path": str(path), "sha256": regression.file_hash(path)}
        original = save("original.json", {"company": "比亚迪股份有限公司", "label": "研发人员数量（人） ",
                                          "period": "2024 年 ", "value": "121,598 "})
        refs = [{**binding(original), "pointer": "/" + key, "quote": value, "matches_source": True}
                for key, value in regression.read(original).items()]
        native_cells = [{"text": text, "start_row_offset_idx": row, "start_col_offset_idx": col}
                        for text, row, col in (("2024年", 0, 1), ("研发人员数量（人）", 1, 0), ("121,598", 1, 1))]
        table = {"data": {"table_cells": native_cells}, "prov": [{"page_no": 33}]}
        company_header = "比亚迪股份有限公司2024年年度报告全文"
        document = save("native.json", {"tables": [table], "texts": [{"text": company_header}]})
        pdf = self.directory / "source.pdf"
        pdf.write_bytes(b"synthetic test fixture, not real-model acceptance")
        cells = {role: {"cell_index": i, "cell_sha256": regression.object_hash(cell),
                        "raw_cell_sha256": regression.object_hash(cell), "row": cell["start_row_offset_idx"],
                        "column": cell["start_col_offset_idx"], "text": cell["text"]}
                 for i, (role, cell) in enumerate(zip(("header_cell", "label_cell", "value_cell"), native_cells))}
        self.question = {"id": "dev_07", "query": "冻结问题"}
        native = {"json_path": str(document), "parse_json_sha256": regression.file_hash(document),
                  "pdf_path": str(pdf), "pdf_sha256": regression.file_hash(pdf), "doc_id": "doc",
                  "table_ref": "#/tables/0", "table_sha256": regression.object_hash(table),
                  "raw_table_sha256": regression.object_hash(table), "physical_pages": [33],
                  "company_header_ref": "#/texts/0", "company_header_text": company_header, "cells": cells}
        conditions = {"company": "比亚迪股份有限公司", "metric_period": "2024年", "metric_label_raw": "研发人员数量（人）",
                      "value_raw": "121,598", "value_decimal": "121598", "unit_raw": "人", "unit_dimension": "person_count",
                      "unit_scale": "1", "value_status": "valid", "semantic_status": "complete", "row_index": 1, "column_index": 1}
        self.target = {"question_id": "dev_07", "question_sha256": regression.object_hash(self.question),
                       "source_audit_case_pointer": "/cases/0", "source_requirements": refs,
                       "native_source": native, "fact_conditions": conditions}
        audit = save("audit.json", {"cases": [{"question_id": "dev_07", "doc_id": "doc", "original_source_state": "full",
                                               "source_reference_verification": refs}]})
        self.labels = save("labels.json", {"evidence_groups": []})
        manifest = save("index_manifest.json", {"fixture": True})
        report = save("report.json", {"fixture": True})
        self.overlay = {"schema": "financial.source_equivalence.v1", "source_audit": binding(audit),
                        "frozen_labels": binding(self.labels), "comparison_report": binding(report),
                        "comparison_index": {"manifest_sha256": regression.file_hash(manifest)}, "targets": [self.target]}
        self.path = save("overlay.json", self.overlay)
        source = {key: native[key] for key in ("doc_id", "pdf_sha256", "parse_json_sha256", "table_ref", "table_sha256", "physical_pages")}
        source.update(row_index=1, column_index=1)
        for role, cell in cells.items():
            source[role] = {key: native[key] for key in ("doc_id", "pdf_sha256", "parse_json_sha256")}
            source[role].update(object_ref=native["table_ref"], object_sha256=native["table_sha256"],
                                **{key: cell[key] for key in ("cell_index", "cell_sha256", "text")})
        fact = {key: value for key, value in conditions.items() if key not in ("row_index", "column_index")}
        fact.update(fact_id="fact-1", source=source, missing_fields=[],
                    company_proof={"source": {"object_ref": native["company_header_ref"], "text": company_header,
                                                "parse_json_sha256": native["parse_json_sha256"]}},
                    metric_period_proof={"source": copy.deepcopy(source["header_cell"])})
        self.chunk = {"chunk_id": "native-new", "facts": [fact], "fact_ids": ["fact-1"]}

    def load(self, digest=None):
        return regression.load_source_equivalence(self.path, digest or regression.file_hash(self.path),
                                                  [self.question], self.labels, self.directory)

    def test_overlay_verifies_original_quotes_and_native_cells(self):
        self.assertEqual(self.load()["targets"][0], self.target)
        self.assertEqual(regression.matching_source_facts(self.chunk, self.target), ["fact-1"])

    def test_overlay_hash_and_original_source_tampering_rejected(self):
        with self.assertRaisesRegex(ValueError, "overlay hash"):
            self.load("wrong")
        Path(self.target["source_requirements"][0]["path"]).write_text("{}")
        with self.assertRaisesRegex(ValueError, "original source file changed"):
            self.load()

    def test_overlay_cannot_change_requirement_or_native_cell(self):
        for section, key, value, message in (("fact_conditions", "metric_period", "2023年", "frozen source requirements"),
                                             ("native_source", "raw_table_sha256", "wrong", "native table changed")):
            changed = copy.deepcopy(self.overlay)
            changed["targets"][0][section][key] = value
            self.path.write_text(json.dumps(changed, ensure_ascii=False))
            with self.assertRaisesRegex(ValueError, message):
                self.load()

    def test_annual_fact_wrong_period_unit_value_or_identity_does_not_match(self):
        for key, value in (("metric_period", "2023年"), ("value_raw", "102,844"), ("unit_raw", "万人"),
                           ("value_decimal", "1215980"), ("semantic_status", "needs_review")):
            changed = copy.deepcopy(self.chunk)
            changed["facts"][0][key] = value
            self.assertEqual(regression.matching_source_facts(changed, self.target), [])
        for role in ("header_cell", "label_cell", "value_cell"):
            changed = copy.deepcopy(self.chunk)
            changed["facts"][0]["source"][role]["cell_index"] = 99
            self.assertEqual(regression.matching_source_facts(changed, self.target), [])

    def test_old_alias_and_unreferenced_fact_cannot_satisfy_equivalence(self):
        for changed in ({**self.chunk, "source_chunk_id": "fake-old-id"}, {**self.chunk, "fact_ids": []}):
            self.assertEqual(regression.equivalence_stage([changed], self.target), "absent")
        self.assertEqual(regression.equivalence_stage([{"chunk_id": "title", "text": "121,598"}], self.target), "absent")

    def test_new_native_mapping_preserves_real_source_identity_without_gold_alias(self):
        native = self.target["native_source"]
        source = {key: native[key] for key in ("doc_id", "pdf_sha256", "parse_json_sha256", "table_sha256")}
        source.update(schema="financial.native_table_source.annual.v1", object_ref=native["table_ref"], row_indices=[1])
        chunk = {**self.chunk, "source_chunk_ref": source, "source_chunk_id": "native_table_" + regression.object_hash(source)}
        regression.validate_source_aliases([chunk], [])
        self.assertEqual(regression.equivalence_stage([chunk], self.target), "full")
        wrong = {**source, "row_indices": [2]}
        chunk.update(source_chunk_ref=wrong, source_chunk_id="native_table_" + regression.object_hash(wrong))
        self.assertEqual(regression.equivalence_stage([chunk], self.target), "absent")

    def test_context_requires_selected_fact_reference_and_complete_text(self):
        context = {"selected_ids": ["native-new"], "references": [{"chunk_id": "native-new", "fact_ids": ["fact-1"]}],
                   "context_text": "比亚迪股份有限公司2024年研发人员数量（人）121,598人"}
        self.assertEqual(regression.equivalence_stage([self.chunk], self.target, context), "full")
        for key, value in (("selected_ids", []), ("references", []), ("context_text", "比亚迪研发人员121,598")):
            self.assertEqual(regression.equivalence_stage([self.chunk], self.target, {**context, key: value}), "absent")

    def test_legacy_empty_groups_remain_empty_under_source_equivalence(self):
        self.assertEqual(regression.stage([], {"native-new"}), "absent")
        self.assertEqual(regression.equivalence_stage([self.chunk], self.target), "full")

    def test_same_version_summary_separates_comparison_and_mainline(self):
        old = {"id": "dev_07", "set": "development", "variant": "comparison", **{k: "absent" for k in regression.STAGES}}
        new = {**old, "variant": "mainline", "index": "full"}
        summary, changes = regression.summarize([old, new], ("comparison", "mainline"), ("comparison",))
        self.assertEqual(summary[0]["index"], 0)
        self.assertEqual(summary[1]["index"], 1)
        self.assertEqual(changes["comparison"]["index"]["improved"], ["dev_07"])
        self.assertNotIn("B", changes)


if __name__ == "__main__":
    unittest.main()
