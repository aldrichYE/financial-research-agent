"""Stage-5A financial report routing, evidence and rendering contracts."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pymupdf

from financial_report_rag.generation.answer_service import _render_grounded
from financial_report_rag.generation.prompt_builder import build_grounded_answer_messages
from financial_report_rag.ingestion.bm25_corpus import _printed_statement_scope, _report_chunks
from financial_report_rag.retrieval.bm25_store import (
    BM25Store, chunk_search_text, classify_table_rows, expand_bm25_query, is_table_chunk, tokenize_for_search,
)
from financial_report_rag.retrieval.evidence import assess_query_coverage, registered_documents
from financial_report_rag.retrieval.parent_document import ParentDocumentStore
from financial_report_rag.retrieval.routed_retriever import RoutedRetrievalConfig, RoutedRetriever, RoutedRetrieverConfig


class Stage5AIngestionTests(unittest.TestCase):
    def test_scope_requires_an_independent_printed_title(self):
        notes = [
            "下表列示本集团持有的未合并结构化主体中的权益在合并资产负债表中的账面价值。",
            "的未合并结构化主体中的权益在合并资产负债表中的账面价值信息及对应风险敞口",
            "母公司利润表项目说明", "主要会计数据差异原因说明", "合并利润表。",
            "第二节 公司简介和主要财务指标",
        ]
        for note in notes:
            with self.subTest(note=note):
                self.assertEqual(_printed_statement_scope([note]), "unspecified")
        headings = [("3、合并现金流量表（续）", "consolidated"),
                    ("六、 近三年主要会计数据和财务指标", "consolidated"),
                    ("八、截至报告期末公司近两年的主要会计数据和财务指标", "consolidated"),
                    ("（一）主要会计数据", "consolidated"),
                    ("8、公司现金流量表", "parent"),
                    ("母公司资产负债表（续表）", "parent")]
        for heading, scope in headings:
            with self.subTest(heading=heading):
                self.assertEqual(_printed_statement_scope([heading, "单位：元"]), scope)

    def test_generated_grid_keeps_empty_cells_and_current_comparative_counts(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "source.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((60, 105), "人员结构", fontname="china-s")
                rows = [("项目", "2024年", "2023年"), ("技术人员数量", "12,510", "9,453"),
                        ("其中：见习人员", "", "")]
                xs = (60, 285, 402, 515)
                for index, row in enumerate(rows):
                    y = 126 + index * 28
                    page.draw_line((xs[0], y), (xs[-1], y))
                    for x, cell in zip(xs, row):
                        if cell:
                            page.insert_text((x + 4, y + 19), cell, fontname="china-s")
                end = 126 + len(rows) * 28
                page.draw_line((xs[0], end), (xs[-1], end))
                for x in xs:
                    page.draw_line((x, 126), (x, end))
                pdf.save(path)
            report, chunks = _report_chunks(path, [1], "示例装备有限公司", 800, 1200)
        tables = [chunk for chunk in chunks if chunk.get("table_kind") == "data"]
        self.assertEqual(len(tables), 1)
        self.assertEqual(report["table_chunk_count"], 1)
        table = tables[0]
        self.assertTrue(is_table_chunk(table))
        self.assertEqual(table["pages"], [1])
        self.assertIn("| 技术人员数量 | 12,510 | 9,453 |", table["evidence_text"])
        self.assertIn("| 其中：见习人员 |  |  |", table["evidence_text"])
        self.assertEqual(table["bm25_text"], table["evidence_text"])
        self.assertNotIn("|", chunk_search_text(table))


class Stage5aRoutingTests(unittest.TestCase):
    @staticmethod
    def row(doc_id, key, text, year=2024, company="春山股份有限公司", **extra):
        return {"doc_id": doc_id, "chunk_id": f"{doc_id}-{key}", "source": f"{doc_id}.pdf",
                "text": text, "company": company, "pages": [1],
                "report_period": {"start": f"{year}-01-01", "end": f"{year}-12-31"}, **extra}

    @staticmethod
    def retriever(rows, **route):
        retriever = object.__new__(RoutedRetriever)
        retriever.config = RoutedRetrieverConfig()
        retriever.route_config = RoutedRetrievalConfig(**route)
        retriever.metadata = rows
        retriever.documents = registered_documents(rows)
        retriever.bm25_store = BM25Store.from_chunks(rows, tokenizer="fallback")
        retriever.parent_store = ParentDocumentStore(rows)
        return retriever

    def test_both_table_scopes_survive_an_unbalanced_pool(self):
        # The weaker scope ranks below the candidate cutoff before slot protection.
        rows = [self.row("one", str(i), "balance", chunk_type="table", statement_scope="parent") for i in range(55)]
        rows.append(self.row("one", "low", "balance " + "unrelated " * 30,
                             chunk_type="table", statement_scope="consolidated"))
        retriever = self.retriever(rows, fact_top_k=4)
        trace = retriever.retrieve("春山2024年 合并与母公司 balance").trace
        self.assertEqual(trace["table_quotas"], [2])
        first_two = trace["table_candidates"][:2]
        self.assertEqual({h["chunk"]["statement_scope"] for h in first_two}, {"consolidated", "parent"})
        self.assertTrue({h["chunk_id"] for h in first_two} <= {h["chunk_id"] for h in trace["selected_child_results"]})

    def test_grouped_compare_final_six_slots_keep_two_tables_per_issuer(self):
        rows = []
        for doc, name in (("east", "春山股份有限公司"), ("west", "夏海股份有限公司")):
            rows += [self.row(doc, i, "balance", company=name) for i in range(5)]
            rows += [self.row(doc, i+10, "balance", company=name, chunk_type="table") for i in range(3)]
        trace = self.retriever(rows).retrieve("春山和夏海2024年 balance 对比", "compare").trace
        selected = trace["selected_child_results"]
        self.assertEqual(len(selected), 6)
        self.assertEqual(trace["table_quotas"], [2, 2])
        for doc in ("east", "west"):
            company = [hit for hit in selected if hit["chunk"]["doc_id"] == doc]
            self.assertEqual(len(company), 3)
            self.assertEqual(sum(hit["chunk"].get("chunk_type") == "table" for hit in company), 2)

    def test_mixed_future_query_removes_only_report_period_from_sparse_search(self):
        rows = [self.row("doc-" + str(y), 1, "营业收入 2026年", year=y) for y in (2023, 2024, 2025)]
        retriever = self.retriever(rows)
        query = "春山2024和2026年营收分别是多少？"
        with patch.object(retriever.bm25_store, "search_prose", wraps=retriever.bm25_store.search_prose) as prose, \
             patch.object(retriever.bm25_store, "search_tables", wraps=retriever.bm25_store.search_tables) as tables:
            output = retriever.retrieve(query)
        trace = output.trace
        self.assertEqual(trace["covered_years"], [2024])
        self.assertEqual(trace["uncovered_years"], [2026])
        self.assertEqual(trace["report_year_weights"], {"doc-2024": 1.20})
        self.assertEqual(trace["excluded_older_doc_ids"], ["doc-2023"])
        self.assertEqual((output.query, trace["query"]), (query, query))
        sparse = trace["expanded_bm25_query"]
        self.assertNotIn("2026", sparse)
        self.assertIn("2024", sparse)
        self.assertIn("营业收入", sparse)
        self.assertEqual([call.call_args.args[0] for call in (prose, tables)], [sparse, sparse])
        unrelated = retriever.retrieve(query + "另核对这项是否有2026人。").trace["expanded_bm25_query"]
        self.assertIn("2026人", unrelated)
        self.assertEqual(unrelated.count("2026"), 1)

    def test_multiple_issuers_partially_covered_periods_and_pure_future(self):
        rows = [self.row("a", 1, "sales"), self.row("b", 1, "sales", year=2025, company="夏海股份有限公司")]
        mixed = assess_query_coverage("春山和夏海2024年、2025年、2026年营收", rows)
        self.assertTrue(mixed["allow_context"])
        self.assertEqual(mixed["covered_years"], [2024, 2025])
        self.assertEqual(mixed["uncovered_years"], [2026])
        self.assertEqual(mixed["report_year_weights"], {"a": 1.20, "b": 1.20})
        pure = assess_query_coverage("春山和夏海2026年和2027年营收", rows)
        self.assertFalse(pure["allow_context"])
        self.assertEqual(pure["covered_years"], [])
        self.assertEqual(pure["uncovered_years"], [2026, 2027])
        retriever = self.retriever(rows)
        with patch.object(retriever.bm25_store, "search_tables") as tables:
            skipped = retriever.retrieve("春山2026年营收").trace
        tables.assert_not_called()
        self.assertEqual(skipped["retrieval_mode_actual"], "skipped")
        self.assertIsNone(skipped["expanded_bm25_query"])


class Stage5AGenerationTests(unittest.TestCase):
    def test_reported_unit_is_rendered_once(self):
        for value, unit, rendered in (
            (" 4.95% ", "% ", "4.95%"),
            ("7.3亿元", "亿元", "7.3亿元"),
            ("7.3", "亿元", "7.3亿元"),
            ("未披露", "", "未披露"),
        ):
            with self.subTest(value=value, unit=unit):
                fact = {"label": "指标", "company": "", "period": "", "scope": "",
                        "value": value, "unit": unit, "ref": 1}
                result = {"facts": [fact], "calculations": [], "analysis": [], "missing": []}
                self.assertEqual(_render_grounded(result), f"### 原文事实\n\n- 指标 {rendered} [资料1]")

    def test_grounded_prompt_limits_gaps_to_requested_items(self):
        system = build_grounded_answer_messages("报告给出的原因是什么？", "资料")[0]["content"]
        for term in ("问题本身明确要求", "不要把问题未要求的额外金额拆解或延伸细节写入", "空白子行", "未覆盖年份", "口径不符"):
            self.assertIn(term, system)


class Stage5ASparseStoreTests(unittest.TestCase):
    def test_narrative_grid_is_prose_in_new_and_legacy_indexes(self):
        paragraph = "管理层持续监测信用风险及供应商交付情况，并结合客户访问和逐笔复核调整相关计划。"
        rows = [["事项", "应对措施"], ["信用风险", paragraph], ["交付风险", paragraph]]
        self.assertEqual(classify_table_rows(rows), "narrative")
        markdown = "\n".join("| " + " | ".join(row) + " |" for row in rows)
        new = {"chunk_id": "new", "chunk_type": "table", "table_kind": "narrative", "text": markdown}
        old = {k: v for k, v in new.items() if k != "table_kind"}
        old["chunk_id"] = "old"
        real = {"chunk_id": "data", "chunk_type": "table", "text": "| 账龄 | 金额 |\n| 信用风险 | 28,900 |"}
        store = BM25Store.from_chunks([new, old, real], tokenizer="fallback")
        self.assertEqual({h.chunk["chunk_id"] for h in store.search_prose("信用风险")}, {"old", "new"})
        self.assertEqual([h.chunk["chunk_id"] for h in store.search_tables("信用风险")], ["data"])
        self.assertTrue(is_table_chunk({"kind": "table_rows", "text": "旧格式，不带 Markdown"}))

    def test_sparse_financial_tables_remain_data(self):
        for rows in ([["项目", "本年", "上年"], ["存货", "18,707", "15,601"], ["其中：细项", "", ""]],
                     [["职工人数", "22"], ["技术人数", "6"]],
                     [["每股派息", "0.38元"]]):
            self.assertEqual(classify_table_rows(rows), "data")

    def test_account_terms_expand_once_and_leave_the_query_prefix_intact(self):
        original = "研发人数与研发人员的变化如何？"
        expanded = expand_bm25_query(original)
        self.assertTrue(expanded.startswith(original))
        self.assertEqual(expanded.count("研发人员数量"), 1)
        self.assertEqual(expand_bm25_query(expanded), expanded)
        self.assertIn("购建固定资产", expand_bm25_query("资本开支"))
        self.assertEqual(expand_bm25_query("车辆出口量"), "车辆出口量")

    def test_policy_prose_is_discounted_only_when_policy_is_unrequested(self):
        policy = {"chunk_id": "policy", "text": "五、重要会计政策及会计估计（续）\n长期借款账面价值变化"}
        same_length = {"chunk_id": "discussion", "text": "五、长期借款业务情况及变化（续）\n长期借款账面价值变化"}
        store = BM25Store.from_chunks([policy, same_length], tokenizer="jieba")
        for query, weight in (("长期借款", .55), ("长期借款的计量", 1.0)):
            actual = {r.chunk["chunk_id"]: r.score for r in store.search_prose(query)}
            self.assertIn("policy", actual)
            raw = store._channels[False][1].get_scores(list(dict.fromkeys(tokenize_for_search(query))))
            self.assertAlmostEqual(actual["policy"], raw[0] * weight, places=5)
            self.assertAlmostEqual(actual["discussion"], raw[1], places=5)


class Stage5aPrintedSectionsTests(unittest.TestCase):
    def test_policy_span_stops_at_tax_and_never_crosses_documents(self):
        rows = [
            ("a", 10, "三、重要会计政策及会计估计"),
            ("a", 11, "权益法核算的长期股权投资"),
            ("a", 12, "四、税项"),
            ("a", 13, "长期股权投资变化"),
            ("b", 11, "长期股权投资"),
            ("partial", 13, "重要会计政策及会计估计"),
            ("partial", 14, "长期股权投资变化"),
            ("partial", 15, "金融工具的确认依据和计量方法\n长期股权投资"),
        ]
        chunks = [{"doc_id": doc, "chunk_id": str(i), "pages": [page], "text": text}
                  for i, (doc, page, text) in enumerate(rows)]
        store = BM25Store.from_chunks(chunks, tokenizer="fallback")
        for query, weight in [("长期股权投资", .55), ("长期股权投资的核算方法", 1.0)]:
            results = store.search_prose(query, len(chunks))
            self.assertEqual(set(store._policy_rows), {0, 1, 5, 7})
            raw = store._channels[False][1].get_scores(list(dict.fromkeys(tokenize_for_search(query, "fallback"))))
            self.assertGreater(raw[1], 0)
            for hit in results:
                i = int(hit.chunk["chunk_id"])
                self.assertAlmostEqual(hit.score, raw[i] * (weight if i in (0, 1, 5, 7) else 1), places=5)

    def test_profit_beneficiary_is_distinct_from_statement_scope(self):
        for query, scope in [
            ("归属于母公司股东的净利润是多少", "consolidated_default"),
            ("合并报表中归属于母公司所有者的净利润是多少", "consolidated_default"),
            ("母公司与合并报表净利润比较", "both"),
            ("母公司年度经营现金流是多少", "parent_explicit"),
        ]:
            self.assertEqual(assess_query_coverage(query, [])["query_statement_scope"], scope)


class FinancialRowRankingTests(unittest.TestCase):
    def test_same_term_in_a_numeric_row_outranks_a_header_or_preamble(self):
        def rows(label, amount):
            return f"| 项目 | 本年度 |\n| --- | --- |\n| {label} | {amount} |"
        caption = rows("预计负债", "1,200")
        mention = "预计负债\n" + rows("负债率", "18%")
        data = [{"chunk_id": str(i), "text": text, "chunk_type": "table", "table_kind": "data"}
                for i, text in enumerate((caption, mention))]
        store = BM25Store.from_chunks(data, tokenizer="jieba")
        q = "预计负债"
        hits = {r.chunk["chunk_id"]: r.score for r in store.search_tables(q)}
        raw = store._channels[True][1].get_scores(list(dict.fromkeys(tokenize_for_search(q))))
        self.assertAlmostEqual(hits["0"], raw[0] * 1.5, places=5)
        self.assertAlmostEqual(hits["1"], raw[1], places=5)
