"""Stage-3A slot protection, index compatibility and same-page routing."""
from pathlib import Path
from tempfile import TemporaryDirectory
import pickle
import sys
import unittest
from unittest.mock import Mock, patch

from financial_report_rag.generation.context_formatter import format_contexts
from financial_report_rag.retrieval.bm25_store import BM25Store
from financial_report_rag.retrieval.routed_retriever import RoutedRetrievalConfig, RoutedRetriever, RoutedRetrieverConfig
from financial_report_rag.retrieval.vector_store import SearchResult


ROUTED = "financial_report_rag.retrieval.routed_retriever"
CASH = "operating cash"
TABLE_SHAPES = (
    {"kind": "table_rows"}, {"chunk_type": "table"}, {"has_table": True},
    {"chunk_type": "table_fact"}, {"schema": "financial.native_table_evidence.v1"},
)


def chunk(identifier, text, *, doc="a", page=3, **fields):
    return {"chunk_id": identifier, "doc_id": doc, "source": f"{doc}.pdf",
            "pages": [page], "text": text, "embedding_text": text, **fields}


class DualChannelTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)

    def retriever(self, chunks, *, mode="bm25", **route):
        store = BM25Store.from_chunks(chunks, tokenizer="fallback")
        with patch(f"{ROUTED}.load_chunk_metadata", return_value=chunks), \
             patch(f"{ROUTED}.BM25Store.load", return_value=store):
            return RoutedRetriever(RoutedRetrieverConfig(index_dir=str(self.directory), retrieval_mode=mode),
                                   RoutedRetrievalConfig(**route))

    def test_table_shapes_survive_sixty_higher_scoring_prose_hits(self):
        from financial_report_rag.retrieval.bm25_store import is_table_chunk

        prose = [chunk(f"p{i}", CASH * 5, page=i + 20) for i in range(60)]
        filler = [chunk(f"f{i}", "unrelated vocabulary", doc="other") for i in range(70)]
        for shape in TABLE_SHAPES:
            with self.subTest(shape=shape):
                table = chunk("table", "operating cash " + "rows " * 25, **shape)
                retriever = self.retriever([*prose, *filler, table], fact_top_k=2)
                self.assertTrue(is_table_chunk(table))
                self.assertNotIn("table", [hit.chunk["chunk_id"] for hit in retriever.bm25_search(CASH, 2)])
                output = retriever.retrieve(CASH, allowed_doc_ids={"a"})
                self.assertTrue(output.trace["dual_channel_enabled"])
                selected = output.trace["selected_child_results"]
                self.assertFalse(is_table_chunk(selected[0]["chunk"]))
                self.assertEqual(selected[1]["chunk_id"], "table")

    def test_unqualified_and_multiyear_queries_keep_both_channels(self):
        rows = [chunk("explanation", "cash changed with lending"),
                chunk("table", "cash 2024 2023 paired values", kind="table")]
        retriever = self.retriever(rows, fact_top_k=2)
        for query in ("why did cash change", "compare cash 2024 and 2023"):
            with self.subTest(query=query):
                trace = retriever.retrieve(query, allowed_doc_ids={"a"}).trace
                self.assertEqual([hit["chunk_id"] for hit in trace["selected_child_results"]], ["explanation", "table"])
                self.assertEqual([hit["chunk_id"] for hit in trace["prose_candidates"]], ["explanation"])
                self.assertEqual([hit["chunk_id"] for hit in trace["table_candidates"]], ["table"])
                self.assertEqual([hit["chunk_id"] for hit in trace["bm25_candidates"]], ["explanation", "table"])

    def test_compare_interleaves_issuers_and_preserves_each_channel(self):
        rows = [chunk("a-p", CASH), chunk("a-t", CASH, has_table=True),
                chunk("b-p", CASH, doc="b"), chunk("b-t", CASH, doc="b", kind="table_rows"),
                chunk("outside", CASH, doc="c", chunk_type="table")]
        output = self.retriever(rows, compare_top_k=4).retrieve(
            CASH, "compare", company_doc_ids={"Issuer A": {"a"}, "Issuer B": {"b"}}, allowed_doc_ids={"a", "b"})
        self.assertEqual([hit["chunk_id"] for hit in output.trace["selected_child_results"]],
                         ["a-p", "b-p", "a-t", "b-t"])
        self.assertEqual([hit["chunk_id"] for hit in output.trace["table_candidates"]], ["a-t", "b-t"])

    def test_default_six_slots_keep_two_tables_for_facts_and_balance_compare(self):
        from scripts.generation import generate_answers

        with patch.object(sys, "argv", ["generate_answers.py", "--query", CASH, "--dry-run"]):
            args = generate_answers.parse_args()
        self.assertEqual((args.fact_top_k, args.compare_top_k), (6, 6))

        rows = [chunk(f"{doc}-p{i}", CASH, doc=doc, page=10 + i) for doc in ("a", "b") for i in range(4)]
        rows += [chunk(f"{doc}-t{i}", CASH, doc=doc, page=20 + i, kind="table")
                 for doc in ("a", "b") for i in range(2)]
        retriever = self.retriever(rows)
        self.assertEqual((retriever.route_config.fact_top_k, retriever.route_config.compare_top_k), (6, 6))

        fact = retriever.retrieve(CASH, allowed_doc_ids={"a"}).trace["selected_child_results"]
        self.assertEqual(len(fact), 6)
        self.assertEqual(sum(hit["chunk"].get("kind") == "table" for hit in fact), 2)

        compare = retriever.retrieve(CASH, "compare",
                                     company_doc_ids={"Issuer A": {"a"}, "Issuer B": {"b"}})
        selected = compare.trace["selected_child_results"]
        self.assertEqual([hit["chunk"]["doc_id"] for hit in selected], ["a", "b"] * 3)
        for slot in (selected[::2], selected[1::2]):
            self.assertEqual([hit["chunk"].get("kind") == "table" for hit in slot], [False, True, False])

    def test_missing_zero_and_foreign_tables_leave_slots_to_prose(self):
        prose = [chunk(f"p{i}", CASH, page=i + 3) for i in range(4)]
        for extra in ([], [chunk("unrelated", "other vocabulary", kind="table")],
                      [chunk("foreign", CASH, doc="b", kind="table")]):
            with self.subTest(extra=extra):
                output = self.retriever(prose + extra, fact_top_k=4).retrieve(CASH, allowed_doc_ids={"a"})
                self.assertEqual(output.trace["table_candidates"], [])
                self.assertEqual({hit["chunk_id"] for hit in output.trace["selected_child_results"]},
                                 {row["chunk_id"] for row in prose})

    def test_table_only_corpus_fills_available_slots(self):
        rows = [chunk(f"table{i}", CASH, kind="table") for i in range(3)]
        trace = self.retriever(rows, fact_top_k=3).retrieve(CASH).trace
        self.assertEqual(trace["prose_candidates"], [])
        self.assertEqual({hit["chunk_id"] for hit in trace["selected_child_results"]},
                         {row["chunk_id"] for row in rows})

    def test_duplicate_table_chunks_do_not_consume_two_protected_slots(self):
        rows = [chunk(f"p{i}", CASH, page=i + 3) for i in range(6)]
        rows.extend([chunk("table1", "operating cash cash", kind="table"),
                     chunk("table1", "operating cash cash", kind="table"),
                     chunk("table2", CASH + " rows" * 18, kind="table")])
        trace = self.retriever(rows, fact_top_k=4).retrieve(CASH).trace
        self.assertEqual([hit["chunk_id"] for hit in trace["table_candidates"]], ["table1", "table2"])
        self.assertEqual([hit["chunk_id"] for hit in trace["selected_child_results"]][1::2], ["table1", "table2"])

    def test_disabling_table_channel_preserves_single_pool(self):
        rows = [chunk("p", CASH), chunk("t", CASH, kind="table")]
        trace = self.retriever(rows, table_channel_top_k=0).retrieve(CASH).trace
        self.assertFalse(trace["dual_channel_enabled"])
        self.assertEqual(trace["table_candidates"], [])
        self.assertEqual(trace["prose_candidates"], [])

    def test_default_parent_does_not_import_adjacent_pages(self):
        rows = [chunk("prev", "previous page", page=2), chunk("hit", CASH),
                chunk("same", "same page context"), chunk("next", "following page", page=4)]
        for window, expected in ((None, [3]), (1, [2, 3, 4])):
            with self.subTest(window=window):
                settings = {} if window is None else {"parent_window_pages": window}
                output = self.retriever(rows, fact_top_k=1, **settings).retrieve(CASH)
                self.assertEqual(output.results[0].chunk["pages"], expected)
                sources = format_contexts(output.results).references
                if window is None:
                    self.assertEqual({page for ref in sources for page in ref["pages"]}, {3})
                    self.assertTrue(output.results[0].chunk["parent_id"].startswith("parent-page-"))
                else:
                    self.assertTrue(output.results[0].chunk["parent_id"].startswith("parent-window-"))

    def test_old_pickle_payload_and_search_are_unchanged(self):
        rows = [chunk("p", CASH), chunk("t", CASH, kind="table")]
        payload = {"chunks": rows, "tokenized_corpus": [["operating", "cash"], ["operating", "cash"]],
                   "tokenizer": "fallback", "include_source": False}
        path = self.directory / "bm25.pkl"
        path.write_bytes(pickle.dumps(payload))
        original = path.read_bytes()
        store = BM25Store.load(path)
        old_results = store.search(CASH)
        self.assertEqual([hit.chunk["chunk_id"] for hit in store.search_prose(CASH)], ["p"])
        self.assertEqual([hit.chunk["chunk_id"] for hit in store.search_tables(CASH)], ["t"])
        self.assertEqual(store.search(CASH), old_results)
        self.assertEqual(path.read_bytes(), original)
        copy = self.directory / "same-format.pkl"
        store.save(copy)
        self.assertEqual(pickle.loads(copy.read_bytes()), payload)

    def test_hybrid_fusion_cannot_evict_the_positive_table_slot(self):
        prose = [chunk(f"p{i}", CASH * 9, page=i + 1) for i in range(5)]
        table = chunk("table", CASH, kind="table_rows")
        retriever = self.retriever([*prose, table], mode="hybrid", fact_top_k=2)
        retriever.vector_search = Mock(return_value=[
            SearchResult(10 - i, i + 1, row) for i, row in enumerate(prose)
        ])
        trace = retriever.retrieve(CASH, allowed_doc_ids={"a"}).trace
        self.assertEqual(len(trace["dense_candidates"]), 5)
        self.assertIn("table", {hit["chunk_id"] for hit in trace["selected_child_results"]})
        self.assertIn("table", {hit["chunk_id"] for hit in trace["bm25_candidates"]})


if __name__ == "__main__":
    unittest.main()
