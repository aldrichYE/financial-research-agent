"""Read-only acceptance checks over an actually built annual-table index.

These tests never create embeddings. They require the real build receipts and
stored vectors; synthetic adapter tests are kept in their own test module.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import unittest

import numpy as np

from financial_report_rag.retrieval.evidence import (
    load_index_evidence_resolver, resolve_chunk_evidence,
)
from financial_report_rag.retrieval.vector_store import load_faiss_index
from financial_report_rag.retrieval.index_identity import read_index_identity


class AnnualMainlineAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        current = os.environ.get("FINANCIAL_RAG_ANNUAL_INDEX")
        previous = os.environ.get("FINANCIAL_RAG_PREVIOUS_INDEX")
        if not current or not previous:
            raise unittest.SkipTest("Set both actual current and previous index directories")
        cls.current = Path(current)
        cls.previous = Path(previous)
        cls.current_identity = read_index_identity(cls.current)
        cls.previous_identity = read_index_identity(cls.previous)
        cls.receipt = json.loads((cls.current / "index_manifest.json").read_text())
        cls.old_receipt = json.loads((cls.previous / "index_manifest.json").read_text())
        cls.chunks = [json.loads(line) for line in (cls.current / "chunks_meta.jsonl").read_text().splitlines()]
        cls.old_chunks = [json.loads(line) for line in (cls.previous / "chunks_meta.jsonl").read_text().splitlines()]
        cls.old_ids = {chunk["chunk_id"] for chunk in cls.old_chunks}
        cls.added = [chunk for chunk in cls.chunks if chunk["chunk_id"] not in cls.old_ids]

    def test_old_corpus_metadata_and_vectors_are_unchanged(self):
        self.assertEqual(self.chunks[:len(self.old_chunks)], self.old_chunks)
        old = np.load(self.previous / "embeddings.npy", allow_pickle=False)
        current = np.load(self.current / "embeddings.npy", allow_pickle=False)
        self.assertTrue(np.array_equal(current[:len(old)], old))
        self.assertEqual(self.receipt["reuse"]["vectors"], len(self.old_chunks))
        self.assertEqual(self.receipt["embedding"], self.old_receipt["embedding"])

    def test_only_new_native_texts_were_actually_embedded(self):
        usage = self.receipt["usage"]
        self.assertGreater(len(self.added), 0)
        self.assertEqual(usage["new_embedding_texts"], len(self.added))
        self.assertGreater(usage["embedding_requests"], 0)
        self.assertGreater(usage["embedding_prompt_tokens"], 0)
        self.assertEqual(sum(request["texts"] for request in usage["requests"]), len(self.added))
        self.assertTrue(all(request["status"] == "completed" and request["truncate"] is False
                            for request in usage["requests"]))
        for chunk in self.added:
            self.assertEqual(chunk["chunk_type"], "table_fact")
            for fact in chunk["facts"]:
                self.assertIn(fact["value_raw"], chunk["embedding_text"])
                self.assertIn(fact["metric_label_raw"], chunk["embedding_text"])

    def test_both_real_native_segments_have_all_disclosed_numeric_cells(self):
        facts = [fact for chunk in self.added for fact in chunk["facts"]]
        self.assertEqual(len(facts), len({fact["fact_id"] for fact in facts}))
        grouped = {}
        for fact in facts:
            grouped.setdefault((fact["source"]["doc_id"], fact["source"]["table_ref"]), []).append(fact)
        self.assertEqual(sorted(map(len, grouped.values())), [3, 30])
        self.assertEqual(set(grouped), {("byd_2024_e9c2d7fdd088", "#/tables/32"),
                                        ("byd_2025_710d8b2e08e3", "#/tables/36")})
        # Fixture assertions belong in acceptance tests, never business rules.
        main = next(values for values in grouped.values() if len(values) == 3)
        self.assertEqual({fact["value_raw"] for fact in main}, {"121,598", "102,844", "18.24%"})
        self.assertEqual({fact["metric_period"] for fact in main if fact["fact_role"] == "annual_value"},
                         {"2024年", "2023年"})
        for values in grouped.values():
            cells = {(fact["source"]["row_index"], fact["source"]["column_index"]) for fact in values}
            self.assertEqual(len(cells), len(values))
            for fact in values:
                self.assertEqual(fact["value_raw"], fact["source"]["value_cell"]["text"])
                self.assertEqual(fact["semantic_status"], "complete")
                self.assertEqual(fact["missing_fields"], [])

    def test_index_vectors_and_fact_reference_order_match(self):
        matrix = np.load(self.current / "embeddings.npy", allow_pickle=False)
        index = load_faiss_index(self.current / "faiss_flat.index")
        self.assertEqual(index.ntotal, len(self.chunks))
        self.assertTrue(np.array_equal(index.reconstruct_n(0, len(self.chunks)), matrix))
        for chunk in self.added:
            self.assertEqual(chunk["fact_ids"], [fact["fact_id"] for fact in chunk["facts"]])
            self.assertEqual(chunk["chunk_ref"]["fact_ids"], chunk["fact_ids"])

    def test_native_readback_covers_every_indexed_row_group(self):
        resolver = load_index_evidence_resolver(self.current)
        seen = set()
        for chunk in self.added:
            ref = chunk["source_chunk_ref"]
            record = resolver.records[ref["doc_id"]]
            scope = {"doc_ids": [record["doc_id"]], "split": record["split"],
                     "allowed_pages": record["allowed_pages"], "mode": "rows"}
            result = resolve_chunk_evidence(chunk, resolver, scope, 512)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["evidence"]["fact_ids"], chunk["fact_ids"])
            self.assertEqual(result["evidence"]["text"], chunk["embedding_text"])
            seen.update(result["evidence"]["fact_ids"])
        self.assertEqual(len(seen), 33)

    def test_default_mixed_registry_readback_uses_verified_hit_document(self):
        resolver = load_index_evidence_resolver(self.current)
        main = next(chunk for chunk in self.added
                    if any(fact["value_raw"] == "121,598" for fact in chunk["facts"]))
        result = resolve_chunk_evidence(main, resolver, None, 4096)
        self.assertTrue(result["ok"], result)
        self.assertEqual(set(result["evidence"]["fact_ids"]), set(main["fact_ids"]))
        self.assertIn("2024年", result["evidence"]["text"])
        self.assertIn("2023年", result["evidence"]["text"])

    def test_one_transfer_hit_recovers_all_thirty_cash_flow_facts(self):
        resolver = load_index_evidence_resolver(self.current)
        transfer = [chunk for chunk in self.added if chunk["source_chunk_ref"]["object_ref"] == "#/tables/36"]
        expected = {fact_id for chunk in transfer for fact_id in chunk["fact_ids"]}
        self.assertEqual(len(expected), 30)
        result = resolve_chunk_evidence(transfer[0], resolver, None, 4096)
        self.assertTrue(result["ok"], result)
        self.assertEqual(set(result["evidence"]["fact_ids"]), expected)
        self.assertLessEqual(result["evidence"]["tokens"], 4096)


if __name__ == "__main__":
    unittest.main()
