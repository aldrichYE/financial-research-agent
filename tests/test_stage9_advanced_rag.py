"""Exercise Stage-9 through the official entry points without paid services."""

import builtins
import io
import json
import os
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import pymupdf

from financial_report_rag.generation.answer_service import _apply_grounded_answer, _base_result, answer_question
from financial_report_rag.generation.calculator import parse_decimal
from financial_report_rag.generation.citation_verifier import CitationVerifier
from financial_report_rag.ingestion.bm25_corpus import _restore_numeric_rows
from financial_report_rag.generation.context_formatter import ContextFormatConfig, format_contexts
from financial_report_rag.generation.prompt_builder import GROUNDED_SYSTEM_PROMPT
from financial_report_rag.pipeline_trace import current_trace_stages
from financial_report_rag.retrieval.bm25_store import BM25Store
from financial_report_rag.retrieval.embeddings import FlagEmbeddingModel
from financial_report_rag.retrieval.evidence import registered_documents
from financial_report_rag.retrieval.parent_document import ParentDocumentStore, expand_results_to_parents, structure_rejection
from financial_report_rag.retrieval.query_rewrite import plan_query
from financial_report_rag.retrieval.reranker import CloudRerankError, CloudReranker
from financial_report_rag.retrieval.routed_retriever import (
    RoutedRetrievalConfig, RoutedRetriever, RoutedRetrieverConfig,
)
from financial_report_rag.retrieval.vector_store import SearchResult
from scripts.evaluation.replay_trace import replay
from test_stage7_cloud_embedding import ENV, ROOT, build_cloud_vector_index, build_corpus, fake_response, write_report


def chunk(identifier, text, page, *, company="比亚迪股份有限公司", issuer="byd", table=True, scope="unspecified"):
    return {"chunk_id": identifier, "doc_id": issuer, "pages": [page], "source": issuer + ".pdf",
            "company": company, "report_period": {"start": "2024-01-01", "end": "2024-12-31"},
            "has_table": table, "table_kind": "data" if table else None, "statement_scope": scope,
            "text": text, "embedding_text": text}


def response(payload):
    count = len(payload["input"]["documents"])
    return {"output": {"results": [{"index": i, "relevance_score": (i + 1) / count}
                                  for i in range(count - 1, -1, -1)]},
            "usage": {"total_tokens": 99}}


class RewriteAndStructureTests(unittest.TestCase):
    def test_mixed_year_account_and_compound_rewrite(self):
        plan = plan_query("某公司2024年与2026 Q1营收为何变化？", {"uncovered_years": [2026]}, "fact")
        self.assertIn("2024", plan.main_rewrite)
        self.assertNotIn("2026", plan.main_rewrite)
        self.assertNotIn("Q1", plan.bm25_query)
        self.assertIn("营业收入", plan.main_rewrite)
        self.assertIn("营业总收入", plan.synonym_expansions)
        self.assertEqual([sub.purpose for sub in plan.subqueries], ["metric", "explanation"])
        self.assertIn("研发人员数量", plan_query("研发人员数量", {"uncovered_years": []}, "fact").main_rewrite)

    def test_comparison_subqueries_are_issuer_specific(self):
        documents = [{"companies": ["重庆长安汽车股份有限公司"], "aliases": ["长安汽车"]},
                     {"companies": ["比亚迪股份有限公司"], "aliases": ["比亚迪"]}]
        companies = [doc["companies"][0] for doc in documents]
        plan = plan_query("比亚迪 vs 长安汽车 2024年营收", {
            "uncovered_years": [], "matched_companies": companies, "documents": documents}, "compare")
        self.assertEqual([sub.company for sub in plan.subqueries], companies)
        self.assertNotIn("比亚迪", plan.subqueries[0].query)
        self.assertNotIn("长安汽车", plan.subqueries[1].query)

    def test_scope_inheritance_requires_same_statement_family_and_local_page(self):
        head = chunk("heading", "8、公司现金流量表\n单位：千元", 155, table=False)
        cash = chunk("continued", "| 2024年 | 2023年 |\n| --- | --- |\n| 三 、| 筹资活动产生的现金流量 |", 156)
        wrong = chunk("liability", "| 非流动负债 | 3,000 |", 156)
        far = {**cash, "chunk_id": "far", "pages": [159]}
        notes = chunk("notes", "财务报表附注", 157, table=False)
        subsequent = {**cash, "chunk_id": "note-cash", "pages": [157]}
        store = ParentDocumentStore([head, cash, wrong, far, notes, subsequent], structured=True)
        corrected = store.annotate(cash)
        self.assertEqual(corrected["effective_statement_scope"], "parent")
        self.assertEqual(corrected["inherited_from_page"], 155)
        self.assertEqual(corrected["statement_name"], "公司现金流量表")
        self.assertEqual(cash["statement_scope"], "unspecified")
        self.assertEqual(structure_rejection(corrected, "consolidated_default", "筹资现金流"), "inherited_parent_scope")
        self.assertIsNone(structure_rejection(corrected, "parent_explicit", "母公司筹资现金流"))
        for row in (wrong, far, subsequent):
            self.assertEqual(store.annotate(row)["effective_statement_scope"], "unspecified")

    def test_same_page_siblings_and_entity_detail_boundary(self):
        heading = chunk("prose", "合并资产负债表", 81, table=False)
        first = chunk("first", "合并资产负债表\n| 流动负债合计 | 11 |", 81, scope="consolidated")
        second = chunk("second", "| 负债合计 | 13 |", 81, scope="consolidated")
        other = chunk("other", "公司资产负债表\n| 负债合计 | 3 |", 81, scope="parent")
        note_prose = chunk("note-prose", "长期股权投资情况\n被投资单位\n某联营公司", 146, table=False)
        split = {**chunk("detail", "长期股权投资情况\n| 期末余额 |\n| --- |\n| 2,420 |", 146),
                 "table_context": "长期股权投资情况"}
        store = ParentDocumentStore([heading, first, second, other, note_prose, split], structured=True)
        parent = store.make_parent_chunk(store.annotate(first))
        self.assertEqual([item["chunk_id"] for item in parent["parent_evidence"]], ["first", "second", "prose"])
        detail = store.annotate(split)
        self.assertEqual(detail["table_granularity"], "entity_detail")
        self.assertEqual(structure_rejection(detail, "consolidated_default", "长期股权投资为何增加"),
                         "entity_detail_for_issuer_cause")
        self.assertIsNone(structure_rejection(detail, "consolidated_default", "长期股权投资变动明细"))

    def test_budget_keeps_headers_units_and_complete_matched_rows(self):
        opening = "合并资产负债表\n单位：元\n口径：合并\n| 项目 | 2024年 |\n| --- | --- |"
        proof = "| 流动负债合计 | 87,670 |\n| 负债合计 | 100,000 |"
        body = opening + "\n| 无关科目 | " + "9" * 80 + " |\n" + proof
        raw = chunk("table", body, 81, scope="consolidated")
        hit = SearchResult(1.0, 1, ParentDocumentStore([raw], structured=True).annotate(raw))
        config = ContextFormatConfig(max_chars_per_context=0, max_total_chars=len(opening) + len(proof) + 1)
        formatted = format_contexts([hit], config, query="流动负债合计占负债合计的百分比")
        self.assertEqual(formatted.contexts[0].text, opening + "\n" + proof)
        self.assertIn("pages=81 score=1.0000 scope=合并", formatted.text)
        self.assertEqual(formatted.trace["candidates"][0]["trims"][0]["code"], "retained_complete_financial_rows")


class CloudRerankTests(unittest.TestCase):
    @patch.dict(os.environ, {"DASHSCOPE_API_KEY": "unprinted-secret",
                            "DASHSCOPE_BASE_URL": "https://dashscope.example/compatible-mode/v1"},
                clear=True)
    def test_http_contract_usage_order_and_retry(self):
        def fake_error(code):
            return HTTPError("https://dashscope.example", code, "remote-body", {}, None)
        with patch("financial_report_rag.retrieval.reranker.build_opener") as opener, \
             patch("financial_report_rag.retrieval.reranker.time.sleep") as pause:
            opener.return_value.open.side_effect = [
                fake_error(429), io.BytesIO(json.dumps(response({"input": {"documents": ["甲", "乙"]}})).encode())
            ]
            scores, usage = CloudReranker().score("财务指标", ["甲", "乙"])
            call = opener.return_value.open.call_args.args[0]
            self.assertEqual(call.full_url, "https://dashscope.example/api/v1/services/rerank/text-rerank/text-rerank")
            self.assertEqual(json.loads(call.data), {"model": "qwen3-rerank",
                "input": {"query": "财务指标", "documents": ["甲", "乙"]},
                "parameters": {"top_n": 2, "return_documents": False}})
            self.assertEqual((scores, usage["total_tokens"], usage["attempts"]), ([.5, 1.0], 99, 2))
            pause.assert_called_once()
        with patch.object(CloudReranker, "_request", side_effect=fake_error(401)) as request:
            with self.assertRaisesRegex(CloudRerankError, "HTTP 401") as failure:
                CloudReranker().score("问句", ["原文"])
            request.assert_called_once()
            self.assertNotIn("remote-body", str(failure.exception))
            self.assertEqual(failure.exception.receipt["attempts"], 1)

    def make_router(self, mode):
        data = []
        for issuer, company in (("a", "比亚迪股份有限公司"), ("b", "重庆长安汽车股份有限公司"),
                                ("excluded", "上海汽车集团股份有限公司")):
            for n in range(6):
                tabular = n in (0, 1, 2)
                body = f"| 营业收入 | {n + 100} |" if tabular else "营业收入增长情况说明"
                data.append(chunk(f"{issuer}-{n}", body, n + 1, issuer=issuer, company=company,
                                  table=tabular, scope="consolidated" if tabular else "unspecified"))
        retriever = RoutedRetriever.__new__(RoutedRetriever)
        retriever.config = RoutedRetrieverConfig(retrieval_mode="hybrid", rerank_mode=mode)
        retriever.route_config = RoutedRetrievalConfig()
        retriever.index_dir = Path(".")
        retriever.manifest = {"embedding": {"backend": "openai-compatible"}}
        retriever.metadata = data
        retriever.documents = registered_documents(data)
        retriever.parent_store = ParentDocumentStore(data, structured=True)
        retriever.bm25_store = BM25Store.from_chunks(data, tokenizer="fallback")
        return retriever, [SearchResult(10 - rank / 10, rank, item) for rank, item in enumerate(reversed(data), 1)]

    @patch.dict(os.environ, ENV, clear=True)
    def test_dual_lane_company_boundary_and_cloud_slot_guards(self):
        retriever, dense = self.make_router("auto")
        imports = builtins.__import__
        def guarded_import(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "FlagEmbedding", "transformers"}:
                raise AssertionError(f"unexpected local model import {name}")
            return imports(name, *args, **kwargs)
        with patch.object(retriever, "vector_search", return_value=dense) as vector, \
             patch.object(CloudReranker, "_request", side_effect=lambda _, __, payload: response(payload)), \
             patch("builtins.__import__", side_effect=guarded_import):
            result, _ = answer_question(lambda: retriever, "比亚迪和长安汽车2024年营业收入对比",
                                        index_identity={}, client_factory=None, dry_run=True)
        vector.assert_called_once()
        trace = current_trace_stages(result["pipeline_trace"])
        self.assertTrue(trace["route"]["output"]["filter_policy"]["general"]["enabled"])
        lanes = trace["retrieval"]["output"]["by_filter"]
        for lane in ("targeted", "general"):
            self.assertTrue(lanes[lane])
            self.assertEqual({candidate["doc_id"] for candidate in lanes[lane]}, {"a", "b"})
        selected = trace["retrieval"]["output"]["selected_child_results"]
        for issuer in ("a", "b"):
            kinds = [candidate["table_kind"] for candidate in selected if candidate["doc_id"] == issuer]
            self.assertEqual((len(kinds), kinds.count("data")), (3, 2))
        self.assertEqual(trace["rerank"]["output"]["total_tokens"], 99)

    def test_explicit_fallback_and_error_trace_are_safe(self):
        with patch.dict(os.environ, ENV, clear=True):
            del os.environ["DASHSCOPE_API_KEY"]
            for mode, expected in (("auto", "fallback"), ("cloud", "error")):
                retriever, dense = self.make_router(mode)
                with patch.object(retriever, "vector_search", return_value=dense):
                    result, execution = answer_question(lambda: retriever, "比亚迪2024年营业收入",
                                                        index_identity={}, client_factory=None, dry_run=True)
                node = current_trace_stages(result["pipeline_trace"])["rerank"]
                self.assertEqual(node["status"], expected)
                self.assertIn("DASHSCOPE_API_KEY", node["output"]["reason"])
                self.assertEqual(node["output"]["attempts"], 0)
                if mode == "cloud":
                    self.assertIsNone(execution)
                    self.assertIn("DASHSCOPE_API_KEY", result["error"]["detail"])
                else:
                    self.assertIsNotNone(execution)

    @patch.dict(os.environ, ENV, clear=True)
    def test_app_and_offline_replay(self):
        from streamlit.testing.v1 import AppTest

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            report, bm25, hybrid = root / "report.pdf", root / "bm25", root / "hybrid"
            write_report(report)
            build_corpus([report], bm25)
            with patch.object(FlagEmbeddingModel, "_cloud_request", side_effect=fake_response):
                build_cloud_vector_index(bm25, hybrid)
                with patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": str(hybrid),
                                              "FINANCIAL_RAG_QUERY_LOG_DIR": str(root / "journal")}), \
                     patch.object(CloudReranker, "_request", side_effect=lambda _, __, payload: response(payload)):
                    app = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=30).run()
                    self.assertEqual(app.selectbox(key="rerank_hybrid").value, "auto")
                    app.text_area[0].set_value("经营活动现金净额").run()
                    next(button for button in app.button if button.label == "开始问答").click().run()
                    self.assertFalse(app.exception)
                    self.assertTrue(any("定向 + 通用" in caption.value for caption in app.caption))
                    self.assertTrue(any("语义精排：qwen3-rerank" in caption.value for caption in app.caption))
                    trace = app.session_state["last_demo_result"]["pipeline_trace"]
            with patch.object(CloudReranker, "_request") as rerank, patch.object(FlagEmbeddingModel, "_cloud_request") as embed:
                budget = replay(trace, "truncation")
                answer = replay(trace, "answer")
                rerank.assert_not_called()
                embed.assert_not_called()
            self.assertEqual(budget["rerank_requests"], 0)
            self.assertTrue(budget["final_contexts_match"])
            self.assertTrue(answer["messages_match"])


class AccountingEvidenceTests(unittest.TestCase):
    def test_decimal_supports_accounting_style_without_rounding(self):
        for text, expected in (("(10,267,547)", "-10267547"), ("（1,234.56）", "-1234.56"),
                               ("(123456789012345678901234567890123.456)", "-123456789012345678901234567890123.456"),
                               ("-5", "-5"), ("+5", "5")):
            with self.subTest(text=text):
                self.assertEqual(parse_decimal(text), Decimal(expected))
        for text in ("(-5)", "(+5)", "(10,267 547)", "(1 234)", "(1,234", "((5))"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_decimal(text)

    @staticmethod
    def verifier(text):
        return CitationVerifier({1: text}, [{"ref_id": "资料1", "source": "example.pdf", "pages": [150]}])

    def test_bound_values_accept_only_valid_accounting_or_displaced_notation(self):
        for original, value in (
            ("| （1,234.56） | 98 |", "-1234.56"),
            ("| (10,267,547) | 12,817,127 |", "(10,267,547)"),
            ("| (10 267 547 , , | ) | 12,817,127 |", "-10,267,547"),
            ("| (10 267 547 , , | ) | 12,817,127 |", "12,817,127"),
            ("| 10 267 547.25 , , |", "10267547.25"),
            ("| (9 210.50 , ) |", "-9210.50"),
        ):
            with self.subTest(original=original, value=value):
                self.assertEqual(self.verifier(original).anchor(1, original, value), original)

    def test_anchor_is_strict_about_original_bytes_signs_groups_and_cells(self):
        cases = [
            ("| (10 267 547 , , | ) |", "| (10,267,547) |", "-10267547"),
            ("| (10,267,547) |", "10,267,547", "+10267547"),
            ("| (10,267,547) |", "| (10,267,547) |", "+10267547"),
            ("| (10 267 547 , , | ) |", "10 267 547 , ,", "+10267547"),
            ("| (10 267 547 , , | ) |", "| (10 267 547 , , | ) |", "+10267547"),
            ("| (10 267 547 , , | ) |", "| (10 267 547 , , | ) |", "-10267548"),
            ("| 266,890 |", "66,890", "66890"),
            ("| (10 267 547 , , , | ) |", "| (10 267 547 , , , | ) |", "-10267547"),
            ("| (10 267 547 , | ) |", "| (10 267 547 , | ) |", "-10267547"),
            ("| 10 | 267 |", "| 10 | 267 |", "10267"),
            ("| 10 267 |", "| 10 267 |", "10267"),
            ("| (10 267 547 , , | 不同值) |", "| (10 267 547 , , | 不同值) |", "+10267547"),
            ("| (-5) |", "| (-5) |", "-5"),
            ("| (+5) |", "| (+5) |", "5"),
        ]
        for original, quote, value in cases:
            with self.subTest(original=original, quote=quote, value=value), self.assertRaises(ValueError):
                self.verifier(original).anchor(1, quote, value)

    def test_glyph_readback_merges_only_an_isolated_closing_bracket(self):
        row = ["现金流", "(10 267 547 , ,", ")", "12,817,127"]
        rects = [(0, 0, 40, 20), (40, 0, 120, 20), (120, 0, 135, 20), (135, 0, 200, 20)]
        union = pymupdf.Rect(40, 0, 135, 20)

        def readback(page, bounds, original):
            return "(10,267,547)" if pymupdf.Rect(bounds) == union else original

        with patch("financial_report_rag.ingestion.bm25_corpus._read_numeric_cell", side_effect=readback):
            self.assertEqual(_restore_numeric_rows(object(), [row], [rects]),
                             [["现金流", "(10,267,547)", "", "12,817,127"]])
            self.assertEqual(_restore_numeric_rows(object(), [row], [[*rects[:2], None, rects[3]]]), [row])
            other = ["现金流", "(10 267 547 , ,", ") 9", "12,817,127"]
            self.assertEqual(_restore_numeric_rows(object(), [other], [rects]), [other])
        with patch("financial_report_rag.ingestion.bm25_corpus._read_numeric_cell", side_effect=lambda page, rect, value: value):
            self.assertEqual(_restore_numeric_rows(object(), [row], [rects]), [row])


class InferenceBoundaryPromptTests(unittest.TestCase):
    def test_inference_limits_are_complete_and_blank_child_remains_partial(self):
        self.assertIn(
            '若问题询问“能否据此断言/推出某结论”，在 analysis 中明确说明不能据此断言及推断边界即属回答完整，'
            '应返回 answered 且 missing 留空，不要把推断边界重复写入 missing。',
            GROUNDED_SYSTEM_PROMPT,
        )
        self.assertIn(
            '所问表格行项或“其中：...”子行金额格为空白时，facts 不提交空 value，也不输出未问的父行或相邻行金额。'
            '仅在 analysis 用 source_fact 逐字引用所问空白行并说明留空，在 missing 单列该子行缺口。',
            GROUNDED_SYSTEM_PROMPT,
        )
        self.assertIn('已引用原文确认金额格留空时，用 partial 并保留上述分析和缺口。', GROUNDED_SYSTEM_PROMPT)


class FinalAnswerAndReportingScopeTests(unittest.TestCase):
    def test_explicit_refusal_publishes_no_citations_but_preserves_partial_evidence(self):
        source = "| 其中：示例资源 |  |\n| 营业收入 | 700 |"
        references = [{"ref_id": "资料1", "source": "sample.pdf", "pages": [8]}]
        explanation = {"kind": "source_fact", "point": "报告对应子行留空",
                       "citations": [{"ref": 1, "quote": "| 其中：示例资源 |  |"}]}
        fact = {"label": "营业收入", "value": "700", "unit": "元", "ref": 1, "quote": "| 营业收入 | 700 |"}
        for status, facts, expected in (("insufficient", [], "not_found"), ("partial", [], "partial"),
                                        ("partial", [fact], "partial"), ("insufficient", [fact], "partial")):
            with self.subTest(status=status, count=len(facts)):
                output = _base_result("示例问句", "fact", {})
                raw = {"status": status, "facts": facts, "calculations": [], "analysis": [explanation],
                       "missing": ["未披露所问子行金额"]}
                _apply_grounded_answer(output, raw, "示例问句", {1: source}, references)
                self.assertEqual(output["status"], expected)
                self.assertEqual(output["missing"], raw["missing"])
                self.assertEqual(len(output["facts"]), len(facts))
                if expected == "not_found":
                    self.assertFalse(output["analysis"])
                    self.assertFalse(output["references"])
                    self.assertNotIn("[资料1]", output["answer"])
                else:
                    self.assertTrue(output["analysis"])
                    self.assertEqual(output["references"], references)

    def test_numbered_summary_continuation_propagates_title_after_ranking(self):
        opening = chunk("heading", "六、主要会计数据和财务指标\n| 项目 | 本年与上年 |  |\n"
                        "| --- | --- | --- |\n| 营业收入（元） | 98 | 90 |", 6, scope="consolidated")
        continuation = chunk("next", "| 归属于上市公司股东的净利 | 20 | 11 |\n| --- | --- | --- |\n"
                             "| 润（元） |  |  |", 7)
        generic = chunk("generic", "| 总资产（元） | 200 | 100 |", 8)
        unrelated = chunk("unrelated", "七、另一类指标\n| 营业收入（元） | 33 | 24 |", 7)
        store = ParentDocumentStore([opening, continuation, generic, unrelated], structured=True)
        self.assertEqual(store.annotate_evidence_scope(generic)["inherited_from_page"], 6)
        self.assertNotIn("effective_statement_scope", store.annotate_evidence_scope(unrelated))
        ranked_hit = SearchResult(0.9, 1, store.annotate(continuation))
        self.assertEqual(ranked_hit.chunk["effective_statement_scope"], "unspecified")
        fmt = format_contexts(expand_results_to_parents([ranked_hit], store, mode="page"))
        evidence = fmt.contexts[0]
        self.assertEqual(evidence.pages, [7])
        self.assertEqual(evidence.effective_statement_scope, "consolidated")
        self.assertEqual(evidence.inherited_from_page, 6)
        self.assertIn("scope=合并", fmt.text)
        self.assertIn("statement=主要会计数据和财务指标 inherited_from_page=6", fmt.text)

    def test_exclusive_numeric_caption_respects_parent_and_ignores_heading_free_prose(self):
        group = chunk("group", "| 归属于母公司所有者的净利润 | 13 |", 31)
        parent = chunk("parent", "母公司利润表\n| 少数股东损益 | 6 |", 32, scope="parent")
        unknown = chunk("unknown", "本页文字解释少数股东损益\n| 营业收入 | 17 |", 37)
        store = ParentDocumentStore([group, parent, unknown], structured=True)
        hits = [SearchResult(0.9, rank, store.annotate(row)) for rank, row in enumerate([group, parent, unknown], 1)]
        fmt = format_contexts(expand_results_to_parents(hits, store, mode="page"), query="披露情况")
        self.assertEqual([c.effective_statement_scope for c in fmt.contexts], ["consolidated", "parent", "unspecified"])
        headers = [line for line in fmt.text.splitlines() if line.startswith("[资料")]
        self.assertIn("scope=合并", headers[0])
        self.assertIn("scope=母公司", headers[1])
        self.assertNotIn("scope=", headers[2])
        self.assertIn("granularity=", headers[2])


if __name__ == "__main__":
    unittest.main()
