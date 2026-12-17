"""Physical evidence for statement alignment. The grid and PDF words are independent inputs."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from financial_report_rag.facts.fact_extractor import align_statement_rows, extract_observations
from financial_report_rag.ingestion.bm25_corpus import (
    Table, TextLine, _continue_table, _markdown_row, _reading_order, _table_fragments,
)

PERIOD = {"start": "2024-01-01", "end": "2024-12-31"}


class StatementGeometryTests(unittest.TestCase):
    def test_reading_order_uses_first_y_without_chaining(self):
        lines = [TextLine((x, y, x + 20, y + 10), name) for x, y, name in (
            (300, 15, "年末"), (120, 15.24, "年初"), (220, 15.45, "变动"), (60, 15.7, "下一行"))]
        self.assertEqual([item.text for item in _reading_order(lines)], ["年初", "变动", "年末", "下一行"])

    def setUp(self):
        self.pdf = pymupdf.open()
        self.addCleanup(self.pdf.close)
        self.page = self.pdf.new_page()
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def statement(self, title, body):
        rows = [["项目", "附注", "", "2024年", "", "2023年"]]
        cells = [[(50, 60, 200, 80), (200, 60, 240, 80), None, (240, 60, 390, 80),
                  None, (390, 60, 540, 80)]]
        for i, (name, current, prior) in enumerate(body):
            y = 80 + 20 * i
            rows.append([name, "2", current, "", prior, ""])
            cells.append([(50, y, 200, y + 20), (200, y, 240, y + 20), (240, y, 390, y + 20),
                          None, (390, y, 540, y + 20), None])
        for values, boxes in zip(rows, cells, strict=True):
            for value, box in zip(values, boxes, strict=True):
                if value:
                    self.page.insert_text((box[0] + 5, box[1] + 14), value, fontname="china-s", fontsize=9)
        return Table((50, 60, 540, 80 + 20 * len(body)), rows, cells, 1, 1, (title, "单位：千元"))

    def facts(self, table):
        result, rejected = align_statement_rows(table, self.page, PERIOD)
        text, = _table_fragments(result, "", 1200, "doc")
        path = Path(self.temp.name) / "report.pdf"
        self.pdf.save(path)
        chunk = dict(chunk_id="doc:1", doc_id="doc", text=text, pages=[1],
                     unverified_statement_rows=[_markdown_row(table.rows[i]) for i in rejected])
        catalog = {"doc": dict(company="示例股份有限公司", source=str(path), report_period=PERIOD)}
        return {(f["metric_label_raw"], f["period_end"][:4]): f
                for f in extract_observations(kb_version_id="candidate", chunks=[chunk], catalog=catalog)}

    def test_separate_cost_from_total_and_preserve_one_sided_blank(self):
        table = self.statement("合并利润表", [("营业总成本", "850", "700"), ("其中：营业成本", "640", "500"),
                                          ("营业收入", "1000", ""), ("管理费用", "", "60")])
        facts = self.facts(table)
        self.assertEqual(facts["营业总成本", "2024"]["raw_value"], "850")
        self.assertEqual(facts["营业成本", "2024"]["normalized_value_yuan"], "640000")
        self.assertEqual(facts["营业成本", "2023"]["raw_value"], "500")
        for key in [("营业收入", "2023"), ("管理费用", "2024")]:
            self.assertEqual(facts[key]["verification_status"], "blank_cell")
            self.assertIsNone(facts[key]["raw_value"])
        self.assertEqual(facts["管理费用", "2023"]["raw_value"], "60")

    def test_wrong_word_or_missing_amount_rejects_both_years(self):
        table = self.statement("母公司现金流量表", [("经营活动产生的现金流量净额", "45", "21")])
        table.rows[1][4] = ""
        facts = self.facts(table)
        self.assertEqual(len(facts), 2)
        self.assertTrue(all(f["verification_status"] == "rejected_ambiguous" for f in facts.values()))

    def test_ambiguous_span_and_unrelated_note(self):
        table = self.statement("母公司利润表", [("营业收入", "340", "290")])
        table.cells[1][2] = (240, 80, 520, 100)
        self.assertEqual(align_statement_rows(table, self.page, PERIOD)[1], [1])
        note = replace(table, context=("附注：利润表项目说明",))
        self.assertIs(align_statement_rows(note, self.page, PERIOD)[0], note)

    def test_balance_conflict_is_quarantined_only_for_affected_period(self):
        table = self.statement("合并资产负债表", [("资产总计", "500", "400"), ("负债合计", "210", "200"),
                                              ("所有者权益合计", "290", "199")])
        facts = self.facts(table)
        self.assertEqual(len(facts), 6)
        for (_, year), fact in facts.items():
            self.assertEqual(fact["verification_status"], "verified" if year == "2024" else "rejected_ambiguous")
            if year == "2023":
                self.assertIsNone(fact["normalized_value_yuan"])

    def test_blank_top_continuation_requires_matching_columns(self):
        table = self.statement("合并现金流量表", [("项目", "", "")] * 3 + [("小计", "50", "21")])
        prev = replace(table, box=(50, 60, 540, 790))
        body = replace(table, number=2, header_page=2, context=(), cells=table.cells[1:],
                       rows=[[r[0], "", *r[2:]] for r in table.rows[1:]])
        self.assertEqual(_continue_table(prev, body, 800, 800, PERIOD).rows[0][2], "2024年")
        body.cells[-1][2] = (150, 140, 295, 160)
        self.assertIs(_continue_table(prev, body, 800, 800, PERIOD), body)
