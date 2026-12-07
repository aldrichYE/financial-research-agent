"""Historical eligibility of the registered mainland annual report editions."""
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from financial_report_rag.facts.fact_executor import execute_plan
from financial_report_rag.facts.query_plan import build_query_plan
from financial_report_rag.retrieval.evidence import assess_query_coverage, registered_documents
from financial_report_rag.retrieval.report_governance import official_filing_registry_digest, resolve_document_versions


REGISTRY_PATH = (Path(__file__).resolve().parents[1] / "src" / "financial_report_rag" /
                 "data" / "report_filing_dates.json")


class OfficialFilingDateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.content = REGISTRY_PATH.read_bytes()
        cls.entries = json.loads(cls.content)["documents"]

    def report(self, doc_id):
        entry = self.entries[doc_id]
        return {"doc_id": doc_id, "source": f"{doc_id}.pdf", "company": entry["company"],
                "report_period": entry["report_period"], "source_sha256": entry["source_sha256"]}

    def test_all_nine_dates_have_a_pinned_source_and_inclusive_day_boundary(self):
        self.assertEqual(len(self.entries), 9)
        self.assertEqual(official_filing_registry_digest(), hashlib.sha256(self.content).hexdigest())
        for doc_id, entry in self.entries.items():
            with self.subTest(doc_id=doc_id):
                filing_day = entry["filing_date"]
                self.assertTrue(entry["source_url"].startswith(f"https://static.cninfo.com.cn/finalpage/{filing_day}/"))
                previous = (date.fromisoformat(filing_day) - timedelta(days=1)).isoformat()
                report = self.report(doc_id)
                before = resolve_document_versions([report], as_of_date=previous)
                today = resolve_document_versions([report], as_of_date=filing_day)
                self.assertEqual(before["active_doc_ids"], [])
                self.assertEqual(before["future_excluded_doc_ids"], [doc_id])
                self.assertEqual(today["active_doc_ids"], [doc_id])
                self.assertEqual(today["unknown_filing_date_doc_ids"], [])
                self.assertEqual(today["official_filing_date_sources"][doc_id],
                                 {"filing_date": filing_day, "source_url": entry["source_url"]})

    def test_hash_conflicts_and_wrong_period_cannot_inherit_a_date(self):
        doc_id = next(iter(self.entries))
        report = self.report(doc_id)
        for unknown in ({"source_sha256": "0" * 64}, {"source_sha256": None},
                        {"report_period": {"start": "2025-01-01", "end": "2025-12-31"}}):
            with self.subTest(unknown=unknown):
                result = resolve_document_versions([{**report, **unknown}], as_of_date="2026-12-31")
                self.assertEqual(result["unknown_filing_date_doc_ids"], [doc_id])
                self.assertNotIn("official_filing_date_sources", result)
        inventory = registered_documents([report, {**report, "source_sha256": "0" * 64}])
        self.assertEqual(resolve_document_versions(inventory, as_of_date="2026-12-31")[
                         "unknown_filing_date_doc_ids"], [doc_id])

    def test_explicit_version_registry_retains_precedence(self):
        doc_id = next(iter(self.entries))
        report = self.report(doc_id)
        for explicit, excluded in (("2026-12-31", "future_excluded_doc_ids"),
                                   (None, "unknown_filing_date_doc_ids")):
            with self.subTest(explicit=explicit):
                result = resolve_document_versions(
                    [report], as_of_date="2026-12-30",
                    version_registry={"documents": {doc_id: {"filing_date": explicit}}})
                self.assertEqual(result[excluded], [doc_id])
                self.assertNotIn("official_filing_date_sources", result)
        filing_day = self.entries[doc_id]["filing_date"]
        limit = (date.fromisoformat(filing_day) - timedelta(days=1)).isoformat()
        default = resolve_document_versions(
            [report], as_of_date=limit,
            version_registry={"default_filing_date": "2023-01-01", "documents": {}})
        self.assertEqual(default["future_excluded_doc_ids"], [doc_id])

    def test_standalone_coverage_gates_before_disclosure_and_default_receipt_is_unchanged(self):
        doc_id = next(key for key in self.entries if key.startswith("byd_2024"))
        report = self.report(doc_id)
        question = "比亚迪2024年营业收入是多少？"
        default = assess_query_coverage(question, [report])
        self.assertEqual(default, assess_query_coverage(question, [{**report, "source_sha256": None}]))
        self.assertNotIn("governance", default)
        before = assess_query_coverage(question, [report], as_of_date="2025-03-24")
        self.assertFalse(before["allow_context"])
        self.assertEqual(before["code"], "no_effective_report_version")
        same_day = assess_query_coverage(question, [report], as_of_date="2025-03-25")
        self.assertTrue(same_day["allow_context"])
        self.assertEqual(same_day["governance"]["active_doc_ids"], [doc_id])
        self.assertEqual(same_day["matched_doc_ids"], [doc_id])

    def test_sql_eligibility_and_observation_receipt_share_the_official_date(self):
        doc_id = next(key for key in self.entries if key.startswith("saic_2024"))
        document = self.report(doc_id)
        plan = build_query_plan("上汽集团2024年合并经营活动产生的现金流量净额是多少？", documents=[document])
        label = "经营活动产生的现金流量净额"
        observation = {
            "doc_id": doc_id, "company": document["company"], "statement_scope": "consolidated",
            "source_role": "primary_period", "filing_date": None, "report_version": "original",
            "period_type": "annual", "period_start": "2024-01-01", "period_end": "2024-12-31",
            "metric_code": "operating_cash_flow", "metric_label_raw": label, "currency": "CNY",
            "verification_status": "verified", "normalized_value_yuan": "12", "raw_value": "12",
            "table_title": "合并现金流量表", "row_label": label, "raw_row_quote": f"| {label} | 12 |",
            "col_index": 1, "col_header": "2024年度", "physical_page": 1,
            "chunk_id": "fixture:1", "observation_id": "fixture-observation",
        }
        with patch("financial_report_rag.facts.fact_executor._observations", return_value=[observation]):
            before = execute_plan("unused", plan, kb_version_id="fixture", documents=[document],
                                  as_of_date="2025-04-29")
            on_day = execute_plan("unused", plan, kb_version_id="fixture", documents=[document],
                                  as_of_date="2025-04-30")
            no_cutoff = execute_plan("unused", plan, kb_version_id="fixture", documents=[document])
        self.assertEqual(before["status"], "not_found")
        self.assertEqual(before["coverage_gaps"][0]["code"], "filing_cutoff")
        self.assertEqual(on_day["status"], "answered")
        self.assertEqual(on_day["observations_used"][0]["filing_date"], "2025-04-30")
        self.assertIn(doc_id, on_day["governance"]["official_filing_date_sources"])
        self.assertIsNone(no_cutoff["observations_used"][0]["filing_date"])
        self.assertNotIn("governance", no_cutoff)
