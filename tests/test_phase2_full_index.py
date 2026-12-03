"""Index isolation, byte-exact encoding reuse and full-snapshot retrieval contracts."""
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from financial_rag_v3.ingestion import digest
from financial_rag_v3.phase2.embedding import DIM, LocalQwen, corpus_vectors
from financial_rag_v3.phase2.retrieval import SearchIndex, _rank


class FakeEncoder:
    def __init__(self, key="contract-A"):
        self.key = key
        self.requests = 0

    def encode(self, texts):
        self.requests += 1
        data = np.zeros((len(texts), DIM), dtype="<f4")
        for i, text in enumerate(texts):
            data[i, sum(text.encode()) % DIM] = 1.
        return data


class StorageContracts(unittest.TestCase):
    def test_cache_identity_and_exact_distinct_row_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache.db"
            a, first = corpus_vectors(["行一", "行二", "行一"], FakeEncoder(), cache, 1)
            b, second = corpus_vectors(["行二", "行一"], FakeEncoder(), cache, 1)
            self.assertEqual(first["encoded_new_unique"], 2)
            self.assertEqual(second["requests"], 0)
            np.testing.assert_array_equal(b[[1, 0, 1]], a)
            _, third = corpus_vectors(["行一"], FakeEncoder("contract-B"), cache)
            self.assertEqual(third["encoded_new_unique"], 1)
            with sqlite3.connect(cache) as cx:
                cx.execute("UPDATE vec SET checksum='corrupt' WHERE model='contract-A'")
            with self.assertRaisesRegex(ValueError, "corrupt"):
                corpus_vectors(["行一"], FakeEncoder(), cache)

    def test_reject_remote_endpoint_without_sending_input(self):
        for endpoint in ("http://8.8.8.8:8000", "https://127.0.0.1:8000", "http://127.0.0.1:8000/proxy"):
            with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                LocalQwen(endpoint=endpoint)

    def test_ties_preserve_distinct_equal_texts_and_quarantine(self):
        rows = [{"id":"b","quality":"quarantined"}, {"id":"a","quality":"raw_text_only"}]
        hits = _rank(rows, [(0, .7), (1, .7)], 2)
        self.assertEqual([h["chunk_id"] for h in hits], ["a", "b"])
        self.assertEqual(hits[1]["quality"], "quarantined")
        self.assertTrue(all(not h["amount_delivery"] for h in hits))


INDEX = Path(os.environ.get("V3_SEARCH_INDEX", "work/v3-phase2/index-byd"))
SOURCE = os.environ.get("V3_SEARCH_SOURCE")
RECEIPT = INDEX / "receipt.json"


@unittest.skipUnless(RECEIPT.is_file(), "requires isolated full index")
class ActualIndex(unittest.TestCase):
    def test_trusted_identity_and_corrupt_member_rejection(self):
        with self.assertRaisesRegex(ValueError,"untrusted"):
            SearchIndex(INDEX, "wrong")
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            (dest / "receipt.json").write_bytes(RECEIPT.read_bytes())
            (dest / "dense.faiss").write_bytes(b"wrong bytes")
            with self.assertRaisesRegex(ValueError, "changed search artifact"):
                SearchIndex(dest, digest(RECEIPT))

    def test_full_document_dataset_and_offline_bm25(self):
        idx = SearchIndex(INDEX, digest(RECEIPT), source_directory=SOURCE)
        self.assertEqual(idx._flat.ntotal, 5061)
        self.assertEqual(sum(r["quality"] == "quarantined" for r in idx.rows), 10)
        with patch.object(idx, "verify_model", side_effect=AssertionError("called dense backend")):
            result = idx.search("研发费用", top_k=5, mode="bm25")
        self.assertEqual(len(result["bm25"]), 5)
        self.assertTrue(all(h["chunk_id"] in idx._by_id and not h["amount_delivery"] for h in result["bm25"]))
        self.assertNotIn("hybrid", result)

    def test_changed_served_vector_space_rejected(self):
        idx = SearchIndex(INDEX, digest(RECEIPT), source_directory=SOURCE)
        fake = FakeEncoder()
        fake.identity = idx.receipt["model"]
        with patch("financial_rag_v3.phase2.retrieval.LocalQwen", return_value=fake):
            with self.assertRaisesRegex(ValueError, "incompatible"):
                idx.verify_model()


if __name__ == "__main__":
    unittest.main()
