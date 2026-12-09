"""Offline CRAG and confidence-threshold contracts through the daily pipeline."""

from dataclasses import replace
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from financial_report_rag.generation.context_formatter import ContextFormatConfig, format_contexts
from financial_report_rag.pipeline_trace import PIPELINE_STAGES, current_trace_stages
from financial_report_rag.retrieval import routed_retriever
from financial_report_rag.retrieval.evidence import assess_query_coverage
from financial_report_rag.retrieval.hybrid_retriever import result_key
from financial_report_rag.retrieval.vector_store import SearchResult
from financial_report_rag.service.api import create_app
from financial_report_rag.service.mcp_server import FinancialRagMCPServer
from tests.test_readonly_mcp_server import make_plain_index
from tests.test_stage11_bounded_agent import (
    BASE_FACT, CAUSE, ISSUER, REVENUE, ScheduledRetriever, chunk, draft, model, official,
)

REVENUE_TABLE = {**REVENUE, "text": "| 营业收入 | 120 |", "embedding_text": "| 营业收入 | 120 |",
                 "table_kind": "data", "effective_statement_scope": "consolidated"}
REASON_QUERY = "比亚迪2024年营业收入变动的原因是什么？"
OUTSIDE_QUERY = "特斯拉2024年营业收入是多少？"
SAIC = "上海汽车集团股份有限公司"


def hits(*rows):
    return [SearchResult(score, rank, row) for rank, (row, score) in enumerate(rows, 1)]


def formatted(*rows):
    return format_contexts(hits(*[(row, 1.0) for row in rows]),
                           ContextFormatConfig(), query="", question_type="compare",
                           document_sources={row["doc_id"]: [row["source"]] for row in rows})


class ThresholdTests(unittest.TestCase):
    def test_auto_preserves_all_anchor_keys_and_reports_dropped_tail(self):
        self.assertTrue(hasattr(routed_retriever, "apply_dynamic_threshold"))
        ranked = hits((REVENUE, 10), (CAUSE, 5), (chunk("noise", "噪声"), 0.01),
                      (chunk("table", "主表"), 0.01), (chunk("broad", "经营概览"), 0),
                      (chunk("graph", "图谱附注"), -1))
        protected = {result_key(hit.chunk) for hit in ranked[3:]}
        kept, receipt = routed_retriever.apply_dynamic_threshold(ranked, protected_keys=protected)
        self.assertEqual(kept, ranked[:2] + ranked[3:])
        self.assertEqual(receipt, {"mode": "auto", "applied": True, "score_threshold": None,
                                  "relative_drop_threshold": None, "before_count": 6, "after_count": 5,
                                  "dropped_count": 1, "dropped_chunk_ids": ["noise"], "protected_count": 5})

    def test_overrides_and_score_scales(self):
        ranked = hits((REVENUE, .8), (CAUSE, .7), (chunk("border", "甲"), .16),
                      (chunk("low", "乙"), .14), (chunk("floor", "丙"), 0))
        apply = routed_retriever.apply_dynamic_threshold
        for options, expected in (
            ({"score_threshold": .16}, ["low", "floor"]),
            ({"relative_drop_threshold": .5}, ["border", "low", "floor"]),
            ({"score_kind": "cloud_rerank"}, ["low", "floor"]),
            ({"score_kind": "rrf"}, []),
            ({"score_kind": "rrf", "score_threshold": .16}, ["low", "floor"]),
            ({"mode": "off", "score_threshold": 9}, []),
        ):
            with self.subTest(options=options):
                _, receipt = apply(ranked, **options)
                self.assertEqual(receipt["dropped_chunk_ids"], expected)
        _, receipt = apply(ranked, score_getter=lambda hit: None if hit is ranked[-1] else hit.score)
        self.assertNotIn("floor", receipt["dropped_chunk_ids"])

    def test_comparison_slot_heads_and_request_override(self):
        with TemporaryDirectory() as folder:
            index = make_plain_index(Path(folder) / "index")
            retriever = routed_retriever.RoutedRetriever(routed_retriever.RoutedRetrieverConfig(
                index_dir=str(index), score_threshold=1e6))
            self.addCleanup(retriever.close)
            query = "比亚迪和上汽2024年营业收入分别是多少？"
            search_prose = retriever.bm25_store.search_prose

            def add_tail(*args, **kwargs):
                found = search_prose(*args, **kwargs)
                doc, = kwargs["allowed_doc_ids"]
                return [*found, SearchResult(.001, len(found) + 1, chunk(f"{doc}-tail", "噪声", doc=doc))]

            with patch.object(retriever.bm25_store, "search_prose", side_effect=add_tail):
                on = retriever.retrieve(query, "compare")
                with retriever.routing_options(retrieval_mode="bm25", dynamic_threshold_mode="off"):
                    off = retriever.retrieve(query, "compare")
            receipt = on.trace["dynamic_threshold"]
            self.assertTrue(receipt["applied"])
            self.assertEqual(off.trace["dynamic_threshold"]["dropped_count"], 0)
            self.assertEqual(receipt["before_count"], len(off.hybrid_results))
            self.assertEqual(receipt["after_count"], len(on.hybrid_results))
            for doc in ("0-2024", "1-2024"):
                first_two = [item.chunk["chunk_id"] for item in off.hybrid_results if item.chunk["doc_id"] == doc][:2]
                self.assertEqual(len(first_two), 2)
                self.assertTrue(set(first_two).issubset({item.chunk["chunk_id"] for item in on.hybrid_results}))

    def test_real_dense_and_hybrid_routes_use_their_score_scale(self):
        with TemporaryDirectory() as folder:
            index = make_plain_index(Path(folder) / "index")
            retriever = routed_retriever.RoutedRetriever(routed_retriever.RoutedRetrieverConfig(index_dir=str(index)))
            self.addCleanup(retriever.close)
            doc = "0-2024"
            rows = hits(*[(chunk(f"hit-{rank}", f"证据 {rank}", doc=doc, page=rank), score)
                          for rank, score in enumerate((1, .7, .4, .01), 1)])
            query = "比亚迪2024年营业收入是多少？"
            with (
                patch.object(retriever, "vector_search", return_value=rows),
                patch.object(retriever.bm25_store, "search_prose", return_value=[]),
                patch.object(retriever.bm25_store, "search_tables", return_value=[]),
            ):
                for mode, fusion, dropped in (("dense", "weighted", ["hit-4"]),
                                               ("hybrid", "weighted", ["hit-4"]),
                                               ("hybrid", "rrf", [])):
                    with self.subTest(mode=mode, fusion=fusion):
                        retriever.config = replace(retriever.config, retrieval_mode=mode, fusion=fusion)
                        result = retriever.retrieve(query)
                        self.assertEqual(result.trace["dynamic_threshold"]["dropped_chunk_ids"], dropped)

    def test_cloud_rerank_uses_raw_scores_and_keeps_the_primary_table(self):
        with TemporaryDirectory() as folder:
            index = make_plain_index(Path(folder) / "index")
            retriever = routed_retriever.RoutedRetriever(routed_retriever.RoutedRetrieverConfig(
                index_dir=str(index), retrieval_mode="dense", rerank_mode="cloud"))
            self.addCleanup(retriever.close)
            doc = "0-2024"
            table = {**chunk("primary", "| 营业收入 | 120 |", doc=doc, page=4),
                     "table_kind": "data", "statement_name": "利润表"}
            rows = hits((chunk("head", "主体证据", doc=doc), .9),
                        (chunk("second", "另一条证据", doc=doc, page=2), .8),
                        (chunk("tail", "噪声", doc=doc, page=3), .7),
                        (table, .6))
            with (
                patch.object(retriever, "_is_cloud_index", return_value=True),
                patch.object(retriever, "vector_search", return_value=rows),
                patch.object(routed_retriever.CloudReranker, "score", return_value=([.8, .7, .09, .02], {})),
            ):
                result = retriever.retrieve("比亚迪2024年营业收入是多少？")
            self.assertEqual(result.trace["cloud_rerank"]["status"], "completed")
            self.assertEqual(result.trace["dynamic_threshold"]["dropped_chunk_ids"], ["tail"])
            self.assertIn("primary", {row["chunk_id"] for row in result.trace["selected_child_results"]})


class EvaluatorTests(unittest.TestCase):
    def evaluate(self, query, rows, *, corpus=None, **coverage_updates):
        from financial_report_rag.retrieval.evidence_evaluator import evaluate_retrieved_evidence

        coverage = assess_query_coverage(query, rows if corpus is None else corpus)
        coverage.update(coverage_updates)
        return evaluate_retrieved_evidence(query, coverage, formatted(*rows))

    def test_caption_and_registered_report_year_satisfy_evidence(self):
        receipt = self.evaluate("比亚迪2024年营收多少？", [REVENUE_TABLE])
        self.assertEqual((receipt["grade"], receipt["action"]), ("sufficient", "proceed"))
        self.assertEqual(receipt["confidence"], 1.0)
        self.assertEqual(receipt["signals"]["period_coverage"], 1.0)

    def test_search_expansions_do_not_count_related_rows_as_metric_coverage(self):
        receipt = self.evaluate("比亚迪2024年营业收入是多少？",
                                [chunk("cost", "营业成本为100元。")])
        self.assertEqual(receipt["missing_signals"], ["missing_metric:营业收入"])

    def test_missing_company_period_metric_explanation_and_broad_prose(self):
        saic = chunk("saic", "营业收入：42元。", doc="saic", company=SAIC, year=2025)
        query = "比亚迪和上汽2024年、2025年及2028年归母净利润变动的原因是什么？"
        receipt = self.evaluate(query, [REVENUE_TABLE], corpus=[REVENUE_TABLE, saic],
                                broad_query={"mode": "broad_overview", "expanded_subqueries": []})
        self.assertEqual(receipt["grade"], "ambiguous")
        self.assertEqual(receipt["action"], "corrective_retrieve")
        self.assertEqual(set(receipt["missing_signals"]), {
            f"missing_company:{SAIC}", "missing_year:2025", "missing_metric:归属于上市公司股东的净利润",
            "missing_explanation_context", "missing_broad_dimension:prose",
        })
        self.assertEqual(receipt["signals"]["company_coverage"], .5)
        self.assertEqual(receipt["signals"]["period_coverage"], .5)
        queries = receipt["corrective_queries"]
        self.assertTrue(1 <= len(queries) <= 2)
        self.assertEqual(len(queries), len(set(queries)))
        for followup in queries:
            self.assertIn("比亚迪", followup)
            self.assertIn("上汽", followup)
            self.assertNotIn("2028", followup)

    def test_external_detection_preserves_text_mentions_and_policy_corpus(self):
        receipt = self.evaluate(OUTSIDE_QUERY, [REVENUE_TABLE])
        self.assertEqual(receipt["missing_signals"], ["unregistered_entity:特斯拉"])
        self.assertEqual(receipt["action"], "short_circuit_insufficient")
        for query, evidence in (
            (OUTSIDE_QUERY, chunk("supplier", "特斯拉是本公司的重要客户。")),
            (OUTSIDE_QUERY, chunk("supplier-spaces", "特 斯 拉是本公司的重要客户。")),
            ("理想汽车2024年营业收入是多少？", chunk("customer", "理想汽车为主要客户之一。")),
            ("2024年营业收入的确认口径是什么？", REVENUE_TABLE),
            (OUTSIDE_QUERY, {"chunk_id": "policy", "doc_id": "policy", "source": "policy.pdf",
                             "pages": [1], "text": "新能源汽车产业政策及营业收入申报口径。"}),
        ):
            with self.subTest(query=query):
                self.assertEqual(self.evaluate(query, [evidence])["action"], "proceed")

    def test_existing_guards_and_empty_evidence(self):
        for allowed, expected in ((False, "skip"), (True, "short_circuit_insufficient")):
            self.assertEqual(self.evaluate(OUTSIDE_QUERY, [], allow_context=allowed)["action"], expected)


class PreGenerationTests(unittest.TestCase):
    def test_external_entity_short_circuits_before_client_factory(self):
        from financial_report_rag.generation.answer_service import answer_question

        retriever = ScheduledRetriever([REVENUE], [[REVENUE]])
        factory = Mock(side_effect=AssertionError("unexpected generation"))
        result, _ = answer_question(lambda: retriever, OUTSIDE_QUERY, client_factory=factory, agent_mode="auto")
        factory.assert_not_called()
        self.assertEqual((result["status"], result["generation_requests"], result["references"]), ("not_found", 0, []))
        pre = result["pre_generation_eval"]
        self.assertEqual(result["missing"], [pre["reason"]])
        trace = result["pipeline_trace"]
        self.assertEqual(pre, trace["pre_generation_eval"])
        self.assertEqual(tuple(current_trace_stages(trace)), PIPELINE_STAGES)
        self.assertEqual(current_trace_stages(trace)["answer"]["status"], "skipped")
        self.assertEqual(trace["agent_loop"]["steps_executed"], 0)

    def test_correction_runs_once_before_generation_and_respects_snapshot(self):
        other = chunk("saic", "原因为其他公司收入变动。", doc="saic", company=SAIC)
        future = chunk("future", "原因为未来财报。", doc="future")
        deprecated = chunk("deprecated", "原因为废弃财报。", doc="deprecated")
        old = chunk("old", "原因为较旧财报。", doc="old", year=2023)
        wrong_scope = {**chunk("parent-note", "营业收入原因来自母公司报表。", page=11),
                       "effective_statement_scope": "parent"}
        dates = {"original": {"filing_date": "2025-03-20"}, "saic": {"filing_date": "2025-03-02"},
                 "future": {"filing_date": "2025-05-12"}, "old": {"filing_date": "2024-03-15"},
                 "deprecated": {"filing_date": "2025-03-15", "status": "deprecated"}}
        note = CAUSE
        retriever = ScheduledRetriever([REVENUE_TABLE, note, other, future, deprecated, old, wrong_scope],
                                       [[REVENUE_TABLE], [other, future, deprecated, old, wrong_scope, note]],
                                       version_metadata=dates)
        client = model(draft("answered", [], [{**BASE_FACT, "quote": REVENUE_TABLE["text"]}],
                             [{"kind": "source_fact", "point": "销售收入变动主要由海外订单增长所致",
                               "citations": [{"ref": 2, "quote": note["text"]}]}]))
        reply = client.generate_response.side_effect

        def generate(*args, **kwargs):
            self.assertEqual(len(retriever.calls), 2)
            return next(reply)

        client.generate_response.side_effect = generate
        result, execution = official(retriever, client, query=REASON_QUERY, max_agent_steps=1,
                                     as_of_date="2025-04-01")
        self.assertEqual((result["status"], result["generation_requests"]), ("answered", 1), result)
        self.assertEqual(client.generate_response.call_count, 1)
        self.assertEqual([ctx.chunk_id for ctx in execution["formatted"].contexts], ["revenue", "note"])
        self.assertEqual(result["pre_generation_eval"]["added_chunk_ids"], ["note"])
        self.assertEqual(result["pre_generation_eval"]["after_grade"], "sufficient")
        trace = result["pipeline_trace"]
        self.assertEqual(trace["agent_loop"]["max_steps"], 0)
        self.assertEqual(trace["agent_loop"]["pre_generation_steps"], 1)
        self.assertEqual(current_trace_stages(trace)["retrieval"]["output"]["retrieval_calls"], 2)
        self.assertTrue(all(allowed == {"original"} for _, allowed, _ in retriever.calls))

    def test_failed_correction_consumes_step_and_preserves_initial_evidence(self):
        for followup in ([REVENUE_TABLE], ConnectionError("untrusted internals")):
            with self.subTest(followup=type(followup)):
                retriever = ScheduledRetriever([REVENUE_TABLE], [[REVENUE_TABLE], followup])
                client = model(draft("partial", ["缺少变动原因"],
                                     [{**BASE_FACT, "quote": REVENUE_TABLE["text"]}]))
                result, execution = official(retriever, client, query=REASON_QUERY, max_agent_steps=1)
                receipt = result["pre_generation_eval"]
                self.assertTrue(receipt["corrective_attempted"])
                self.assertFalse(receipt["corrective_improved"])
                self.assertEqual(receipt["added_chunk_ids"], [])
                self.assertEqual(result["pipeline_trace"]["agent_loop"]["steps_executed"], 0)
                self.assertEqual([ctx.chunk_id for ctx in execution["formatted"].contexts], ["revenue"])
                self.assertEqual(client.generate_response.call_count, 1)

    def test_no_correction_during_dry_run_or_after_initial_fallback(self):
        class FallbackRetriever(ScheduledRetriever):
            def _retrieve(self, *args, **kwargs):
                routed = super()._retrieve(*args, **kwargs)
                routed.trace["cloud_rerank"] = {"status": "fallback", "attempts": 1}
                return routed

        for dry_run, engine, steps in ((True, ScheduledRetriever, 2), (False, FallbackRetriever, 2),
                                       (False, ScheduledRetriever, 0)):
            with self.subTest(dry_run=dry_run, engine=engine, steps=steps):
                retriever = engine([REVENUE_TABLE], [[REVENUE_TABLE]])
                client = model(draft("partial", ["缺少变动原因"],
                                     [{**BASE_FACT, "quote": REVENUE_TABLE["text"]}]))
                result, _ = official(retriever, client, query=REASON_QUERY, dry_run=dry_run, max_agent_steps=steps)
                self.assertEqual(result["pre_generation_eval"]["grade"], "ambiguous")
                self.assertFalse(result["pre_generation_eval"]["corrective_attempted"])
                self.assertEqual(len(retriever.calls), 1)
                self.assertEqual(client.generate_response.call_count, int(not dry_run))


class EntryPointTests(unittest.TestCase):
    def test_api_and_both_mcp_tools_publish_compact_receipts(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            index = make_plain_index(root / "index")
            app = create_app(index_dir=index, session_db=root / "session.sqlite", memory_db=root / "memory.sqlite",
                             feedback_dir=root / "feedback", trace_dir=root / "traces",
                             ops_db=root / "ops.sqlite")
            request = {"question": "比亚迪2024年营业收入是多少？", "dry_run": True}
            with TestClient(app) as client:
                response = client.post("/v1/qa", json={**request, "retrieval_mode": "bm25"})
                self.assertEqual(response.status_code, 200, response.text)
                payload = response.json()
                self.assertEqual(payload["pre_generation_eval"]["grade"], "sufficient")
                self.assertIn("dynamic_threshold", payload["pipeline_trace_summary"])
                self.assertEqual(tuple(payload["pipeline_trace_summary"]["stages"]), PIPELINE_STAGES)
            server = FinancialRagMCPServer(index_dir=index, offline_only=True)
            self.addCleanup(server.close)
            for tool in ("get_report_evidence", "query_financial_report"):
                with self.subTest(tool=tool):
                    reply = server._handle_request({"jsonrpc": "2.0", "method": "tools/call", "id": 1,
                                                    "params": {"name": tool, "arguments": {
                                                        "question": request["question"]}}})
                    receipt = reply["result"]["structuredContent"]["pre_generation_eval"]
                    self.assertEqual(receipt["grade"], "sufficient")
                    self.assertNotIn("corrective_queries", receipt)

    def test_streamlit_caption_handles_local_and_api_receipts(self):
        path = Path(__file__).resolve().parents[1] / "demo/app.py"
        spec = importlib.util.spec_from_file_location("crag_demo", path)
        demo = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: demo}):
            spec.loader.exec_module(demo)
        receipt = {"grade": "ambiguous", "corrective_attempted": True, "corrective_improved": True,
                   "after_grade": "sufficient"}
        for field in ("pipeline_trace", "pipeline_trace_summary"):
            with self.subTest(field=field), patch.object(demo.st, "caption") as caption:
                demo.render_pre_generation_eval({"pre_generation_eval": receipt,
                                                 field: {"dynamic_threshold": {"dropped_count": 3}}})
                output = caption.call_args.args[0]
                self.assertIn("已补充", output)
                self.assertIn("3", output)
