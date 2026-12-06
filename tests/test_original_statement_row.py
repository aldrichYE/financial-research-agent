"""Exercise the daily answer service on a ruled annual statement and its blank child."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pymupdf

from financial_report_rag.generation.answer_service import answer_from_evidence
from financial_report_rag.generation.context_formatter import FormattedContext, FormattedContexts
from financial_report_rag.generation.statement_row import printed_statement_answer


class PrintedCashflowTests(unittest.TestCase):
    company = "测试汽车股份有限公司"
    short = "测试汽车"
    parent = "分配股利、利润或偿付利息支付的现金"
    child = "子公司支付给少数股东的股利、利润"

    @classmethod
    def setUpClass(cls):
        cls.location = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.location.cleanup)
        cls.path = Path(cls.location.name) / "annual.pdf"
        with pymupdf.open() as pdf:
            def line(page, x, y, text):
                page.insert_text((x, y), text, fontname="china-s", fontsize=10)
            cover = pdf.new_page()
            line(cover, 24, 34, cls.company + "2025年年度报告")
            info = pdf.new_page()
            for i, text in enumerate(("公司的中文名称", cls.company, "公司的中文简称", cls.short)):
                line(info, 24, 34 + i * 14, text)
            statement = pdf.new_page()
            for i, text in enumerate((cls.company, "合并现金流量表", "2025年度", "（除特别注明外，金额单位均为人民币元）")):
                line(statement, 24, 34 + i * 14, text)
            xs, ys = (24, 270, 360, 480), (100, 130, 160, 190)
            for x in xs:
                statement.draw_line((x, ys[0]), (x, ys[-1]))
            for y in ys:
                statement.draw_line((xs[0], y), (xs[-1], y))
            for i, row in enumerate((("项目", "本期金额", "上期金额"), (cls.parent, "123", "110"),
                                     ("其中：" + cls.child, "", ""))):
                for j, value in enumerate(row):
                    if value:
                        line(statement, xs[j] + 3, ys[i] + 17, value)
            note = pdf.new_page()
            for i, text in enumerate((cls.company, "2025年度", "自公历1月1日起至12月31日止为一个会计年度。")):
                line(note, 24, 34 + i * 14, text)
            pdf.save(cls.path)

    def query(self, label, *, company=None, title="合并现金流量表", year=2024):
        return f"{company or self.short}2025年年度报告{title}中，{year}年{label}是多少？"

    def execution(self, *, digest=None, allowed=None):
        source = str(self.path)
        ctx = FormattedContext(index=1, source=source, pages=[3], chunk_id="statement-title",
                               score=0.9, text="合并现金流量表 2025年度")
        ref = {"ref_id": "资料1", "source": source, "pages": [3], "chunk_id": ctx.chunk_id, "score": ctx.score}
        scope = None if allowed is None else {"doc_ids": ["car"], "allowed_pages": {"car": allowed}}
        trace = {"config": {"evidence_scope": scope}, "candidates": [{"chunk": {
            "chunk_id": ctx.chunk_id, "doc_id": "car", "source": source,
            "source_sha256": digest or hashlib.sha256(self.path.read_bytes()).hexdigest(),
        }}]}
        fmt = FormattedContexts(ctx.text, [ref], [ctx], trace=trace)
        return {"formatted": fmt, "record": {"index_identity": {}}, "coverage": {"documents": [
            {"doc_id": "car", "companies": [self.company], "sources": [source]}]}}

    # The specialized PDF row reader now belongs to the legacy answer engine.
    @patch.dict("os.environ", {"FINANCIAL_RAG_ANSWER_ENGINE": "legacy"})
    def test_parent_and_blank_child_remain_separate_in_daily_service(self):
        for label, year, status, value in (
            (self.parent, 2024, "answered", "110"), (self.parent, 2025, "answered", "123"),
            (self.child, 2024, "not_found", ""),
        ):
            with self.subTest(label=label, year=year):
                result = answer_from_evidence(self.query(label, year=year), "fact", self.execution(),
                                              client_factory=lambda: self.fail("Unexpected generation"))
                self.assertEqual(result["status"], status)
                row = result["references"][0]["original_row"]
                self.assertEqual((row["physical_page"], row["value"]), (3, value))
                self.assertEqual(result["references"][0]["support_pages"], [1, 2, 4])
                self.assertEqual([f["value"] for f in result["facts"]], [value] if value else [])
                self.assertEqual(result["generation_requests"], 0)

    def test_wrong_scope_digest_year_and_missing_evidence_cannot_produce_amount(self):
        for query, kwargs in (
            (self.query(self.parent, title="母公司现金流量表"), {}),
            (self.query(self.parent, company="测试汽车子公司"), {}),
            (self.query(self.parent, year=2023), {}),
            (self.query(self.parent), {"digest": "0" * 64}),
            (self.query(self.parent), {"allowed": [1, 2, 3]}),
            (self.query(self.parent), {"allowed": [1, 3, 4]}),
            (self.query(self.parent), {"allowed": [1, 2, 4]}),
        ):
            with self.subTest(query=query, kwargs=kwargs):
                execution = self.execution(**kwargs)
                self.assertIsNone(printed_statement_answer(query, execution["formatted"], execution["coverage"]))
