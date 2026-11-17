"""Coverage decisions concern registered evidence, never model knowledge."""
from __future__ import annotations

from copy import deepcopy
import unittest

from financial_report_rag.retrieval import evidence


def report(company="示例股份有限公司", year=2025, **metadata):
    return {"chunk_id": f"{company}-{year}-1", "doc_id": f"{company}-{year}",
            "company": company, "source": f"{company}-{year}.pdf", "pages": [2],
            "report_period": {"start": f"{year}-01-01", "end": f"{year}-12-31"},
            "metadata": {"company": company, "company_key": "example",
                         "publication_date": f"{year + 1}-03-28", **metadata},
            "text": "营业收入和预测文字不能代替其他期间的实际收入。"}


class QueryCoverageTests(unittest.TestCase):
    def assess(self, query, chunks):
        function = getattr(evidence, "assess_query_coverage", None)
        self.assertTrue(callable(function), "same-query coverage assessment is missing")
        return function(query, chunks)

    def test_future_quarter_does_not_use_publication_year_as_report_period(self):
        result = self.assess("示例2026 Q1 营收多少", [report()])
        self.assertFalse(result["allow_context"])
        self.assertEqual(result["code"], "outside_registered_report_periods")
        self.assertEqual(result["requested_period"]["start"], "2026-01-01")
        self.assertIn("2025-12-31", result["message"])
        self.assertNotIn("未披露", result["message"])

    def test_quarter_variants_are_engineering_cases(self):
        for phrase in ("2026年第一季度", "2026年一季度", "2026年一季报", "2026 q1", "2026Q1"):
            with self.subTest(phrase=phrase):
                result = self.assess(f"示例{phrase}收入是多少", [report()])
                self.assertFalse(result["allow_context"])
                self.assertEqual(result["requested_period"]["quarter"], 1)

    def test_other_company_newer_report_cannot_authorize_requested_company(self):
        chunks = [report(), report("另一家股份有限公司", 2026, company_key="another")]
        self.assertFalse(self.assess("示例2026 Q1营收", chunks)["allow_context"])

    def test_registered_annual_report_can_contain_its_quarters_and_prior_year_comparatives(self):
        for query in ("示例2025年第一季度收入", "示例2024年收入", "示例2025和2024年收入比较"):
            with self.subTest(query=query):
                self.assertTrue(self.assess(query, [report()])["allow_context"])

    def test_unknown_identity_or_missing_period_is_not_claimed_absent(self):
        missing = report()
        missing.pop("report_period")
        for query, chunks in (("未识别公司2026Q1收入", [report()]), ("示例2026 Q1收入", [missing])):
            with self.subTest(query=query):
                result = self.assess(query, chunks)
                self.assertTrue(result["allow_context"])
                self.assertNotEqual(result["code"], "outside_registered_report_periods")

    def test_unscoped_question_does_not_change_metadata(self):
        chunks = [report()]
        before = deepcopy(chunks)
        self.assertTrue(self.assess("营业收入是多少", chunks)["allow_context"])
        self.assertEqual(chunks, before)

    def test_conflicting_periods_do_not_prove_absence(self):
        a, b = report(), report(year=2026)
        b["doc_id"] = a["doc_id"]
        self.assertTrue(self.assess("示例2027 Q1收入", [a, b])["allow_context"])

    def test_publication_year_numeric_value_and_forecast_are_not_actual_report_period(self):
        for query in ("示例2026年发布的年报主要内容是什么", "示例研发人员数量是2026人吗",
                      "示例2026年的预计营业收入目标是什么"):
            with self.subTest(query=query):
                result = self.assess(query, [report()])
                self.assertTrue(result["allow_context"])
                self.assertNotEqual(result["code"], "outside_registered_report_periods")

    def test_company_prefix_is_not_a_subsidiary_identity(self):
        for query in ("示例电子2026 Q1营收", "示例科技2026年营业收入"):
            with self.subTest(query=query):
                self.assertTrue(self.assess(query, [report()])["allow_context"])


if __name__ == "__main__":
    unittest.main()
