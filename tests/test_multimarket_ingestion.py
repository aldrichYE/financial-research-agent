import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pymupdf

from financial_report_rag.data.company_identity import CompanyDirectory
from financial_report_rag.ingestion.bm25_corpus import _identify_report
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from financial_report_rag.retrieval.evidence import registered_documents


def report(path, text, *, english=False, page=1):
    with pymupdf.open() as pdf:
        for _ in range(page):
            cover = pdf.new_page()
        cover.insert_text((48, 80), text, fontname="helv" if english else "china-s", fontsize=11)
        pdf.save(path)
    return path


class MarketReports(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.kb = KnowledgeBase(self.root / "kb")
        self.kb.init(vector_backend="bm25")

    def test_disclosure_wrapper_and_report_period(self):
        with pymupdf.open() as pdf:
            for page in ("公告服务有限公司\n對本公告內容概不負責\n2021年年度报告\n另一机构有限公司",
                         "云岭制造股份有限公司\n2025年年度报告", "云岭制造股份有限公司2025年年度报告全文"):
                pdf.new_page().insert_text((40, 80), page, fontname="china-s")
            company, period, _, _ = _identify_report(pdf)
            self.assertEqual(company, "云岭制造股份有限公司")
            self.assertEqual(period["end"], "2025-12-31")

    def test_disclaimer_alone_and_conflicting_titles_need_confirmation(self):
        for pages in (["服务平台有限公司对本公告不承担责任\n2024年年度报告"],
                      ["River Limited takes no responsibility for the contents\nAnnual Report 2025"],
                      ["山海有限公司2025年年度报告", "原野有限公司2025年年度报告"]):
            with self.subTest(pages=pages), pymupdf.open() as pdf:
                for page in pages:
                    pdf.new_page().insert_text((40, 80), page, fontname="china-s" if not page.isascii() else "helv")
                with self.assertRaisesRegex(ValueError, "company_override"):
                    _identify_report(pdf)
                self.assertEqual(_identify_report(pdf, company_override="星云有限公司")[0], "星云有限公司")

    def test_named_issuer_and_repeated_title_beat_incidental_names(self):
        for pages in (["托管服务有限公司\n2024年报资料说明", "公司中文名称：高山有限公司"],
                      ["南方有限公司2024年年度报告", "高山有限公司2025年年度报告", "高山有限公司2025年年度报告全文"]):
            with self.subTest(pages=pages), pymupdf.open() as pdf:
                for page in pages:
                    pdf.new_page().insert_text((40, 80), page, fontname="china-s")
                self.assertEqual(_identify_report(pdf)[0], "高山有限公司")

    def test_profile_beyond_cover_needs_exact_issuer_and_unique_short_name(self):
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((40, 80), "星河动力股份有限公司2024年年度报告\n股票代码：001111",
                                       fontname="china-s")
            for _ in range(11):
                pdf.new_page()
            def profile(issuer, alias):
                pdf.new_page().insert_text((40, 80), f"公司的中文名称：{issuer}\n公司的中文简称：{alias}",
                                           fontname="china-s")
            profile("星河动力子公司有限公司", "不相关")
            self.assertEqual(_identify_report(pdf)[3], ["001111"])
            profile("星河动力股份有限公司", "星河动力")
            self.assertEqual(_identify_report(pdf)[3], ["001111", "星河动力"])
            self.assertEqual(_identify_report(pdf, aliases_override=["显式"])[3], ["显式"])
            profile("星河动力股份有限公司", "不同简称")
            self.assertEqual(_identify_report(pdf)[3], ["001111"])

    def test_market_aliases_and_collision(self):
        paths = [
            report(self.root / "a.pdf", "星河股份有限公司\n2025年年度报告\n证券简称：星河汽车\n证券代码：600012"),
            report(self.root / "hk.pdf", "銀河控股有限公司\n二零二五年年報\n股份簡稱：銀河\n股份代號：01234", page=10),
            report(self.root / "us.pdf", "FORM 10-K\nFor the fiscal year ended September 30, 2025\n"
                   "North Star Inc.\nTrading Symbol: NST", english=True),
            report(self.root / "en.pdf", "Ocean Holdings Limited\nAnnual Report 2024\nStock Code: 01234", english=True),
            report(self.root / "q.pdf", "FORM 10-Q\nFor the quarterly period ended June 30, 2025\n"
                   "Example Corporation\nTicker: EXM", english=True),
            report(self.root / "hk2.pdf", "遠洋有限公司\n截至2025年12月31日止年度\n股份代號：06666"),
        ]
        job = self.kb.add_batch(paths)
        self.assertEqual(job["status"], "published", job)
        snapshot = self.kb.root / "snapshots" / job["kb_version_id"]
        catalog = json.loads((snapshot / "catalog.json").read_text())
        chunks = [json.loads(line) for line in (snapshot / "chunks_meta.jsonl").read_text().splitlines()]
        directory = CompanyDirectory(registered_documents(chunks))
        for row in chunks:
            self.assertEqual(row["aliases"], catalog[row["doc_id"]]["aliases"])
            self.assertNotIn("未识别", row["text"])
        for key, company in [("600012", "星河股份有限公司"), ("星河汽车", "星河股份有限公司"),
                             ("銀河", "銀河控股有限公司"), ("NST", "North Star Inc."), ("06666", "遠洋有限公司")]:
            self.assertEqual(directory.match_query(key+"的业务范围").companies, (company,))
        self.assertEqual(directory.resolve("01234").status, "ambiguous")
        periods = {row["source_filename"]: row["report_period"] for row in catalog.values()}
        self.assertEqual(periods["us.pdf"], {"start": "2024-10-01", "end": "2025-09-30"})
        self.assertEqual(periods["q.pdf"], {"start": "2025-04-01", "end": "2025-06-30"})
        self.assertEqual(periods["hk.pdf"], periods["hk2.pdf"])

    def test_cover_names_and_not_a_share_class(self):
        path = report(self.root / "code.pdf", "星河股份有限公司2025年年度报告\n公司代码：600012 公司简称：星河汽车\n"
                      "股票简称 股票代码 变更前股票简称\nA股 上海证券交易所 星河汽车 600012 星河制造")
        job = self.kb.add(path)
        self.assertEqual(job["status"], "published")
        self.assertEqual(set(self.kb.status()["documents"][0]["aliases"]), {"600012", "星河汽车"})

    def test_fail_closed_and_override(self):
        path = report(self.root / "bad.pdf", "财务资料仅供参考")
        for options in ({}, {"company_override": "星河有限公司"}, {"report_period_override": "2024"},
                        {"company_override": "未识别", "report_period_override": "2024"}):
            self.assertEqual(self.kb.add(path, **options)["status"], "failed")
        self.assertFalse(self.kb.status()["documents"])
        job = self.kb.add(path, company_override="星河有限公司", report_period_override="2024",
                          aliases_override=["星河", "01234"])
        self.assertEqual(job["status"], "published", job)
        self.assertEqual(self.kb.status()["documents"][0]["aliases"], ["星河", "01234"])
