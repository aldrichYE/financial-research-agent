from collections import Counter
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from financial_report_rag.evaluation.benchmark import BADCASES, render_report, score_case, summarize
from scripts.evaluation.run_benchmark import create_run_directory, load_cases

DATA = Path(__file__).resolve().parents[1] / "data/eval/auto_financial_benchmark_v1.jsonl"


class BenchmarkContractTests(unittest.TestCase):
    def test_gold_contract(self):
        cases = load_cases(DATA)
        categories = {"single_fact", "calculation", "compare", "analysis",
                      "scope_and_counterexample", "refusal_and_boundary"}
        self.assertEqual(Counter(case["category"] for case in cases), dict.fromkeys(categories, 4))
        self.assertEqual(len({case["question_id"] for case in cases}), 24)
        self.assertEqual(sum(case["expect_zero_retrieval"] for case in cases), 2)
        sources = set()
        for case in cases:
            with self.subTest(question=case["question_id"]):
                self.assertEqual(case["question_type"], "auto")
                self.assertTrue(case["query"] and case["verification_note"])
                self.assertTrue(case["expected_status"])
                self.assertLessEqual(set(case["expected_status"]), {"answered", "partial", "not_found"})
                for key in ("expected_status", "expected_values", "forbidden_values",
                            "expected_retrieval_tokens", "expected_sources"):
                    self.assertIsInstance(case[key], list)
                for value in case["expected_values"]:
                    self.assertTrue(value["scope"] and value["unit"])
                    self.assertTrue(Decimal(value["value"]).is_finite())
                    self.assertGreaterEqual(Decimal(value["tolerance"]), 0)
                for entry in case["expected_sources"]:
                    self.assertTrue(entry["filename"].endswith(".pdf"))
                    self.assertTrue(entry["pages"] and all(type(p) is int and p > 0 for p in entry["pages"]))
                    sources.add(entry["filename"])
        self.assertEqual(len(sources), 9)
        self.assertEqual({v["op"] for c in cases if c["category"] == "calculation"
                          for v in c["expected_values"]}, {"yoy_growth", "subtract", "ratio_percent", "pp_diff"})

    def test_output_directories_are_exclusive(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = create_run_directory(None, "run", root=root)
            (first / "predictions.jsonl").write_text("historical result")
            second = create_run_directory(None, "run", root=root)
            self.assertNotEqual(first, second)
            with self.assertRaises(FileExistsError):
                create_run_directory(first, "run")
            self.assertEqual((first / "predictions.jsonl").read_text(), "historical result")


class BenchmarkScoringTests(unittest.TestCase):
    def setUp(self):
        self.pages = {"/original/a.pdf": 3, "/original/b.pdf": 2}
        self.gold = {"question_id": "T", "query": "年末合并金额？", "category": "single_fact",
                     "expected_status": ["answered"], "expected_retrieval_tokens": ["120"],
                     "expected_sources": [{"filename": "a.pdf", "pages": [2], "tokens": ["120"]}],
                     "expected_values": [{"value": "120", "unit": "元", "scope": "consolidated",
                                          "period": "2024年", "tolerance": "0.01"}],
                     "forbidden_values": [], "expect_zero_retrieval": False}
        ref = {"ref_id": "资料1", "source": "/original/a.pdf", "pages": [2]}
        self.pred = {"status": "answered", "answer": "合并金额为 120 元。", "generation_requests": 1,
                     "retrieval_calls": 1, "embedding_usage": {"request_count": 0},
                     "facts": [{"value": "120.00", "unit": "元", "scope": "合并", "period": "2024年",
                                "label": "合并金额", "ref": 1}],
                     "references": [ref], "context_references": [ref], "calculations": [],
                     "context_evidence": [{**ref, "statement_scope": "consolidated", "text": "合计 120 元"}]}

    def score(self, dry=False):
        return score_case(self.gold, self.pred, dry_run=dry, pdf_pages=self.pages)

    def test_deterministic_decimal_scale_and_tolerance(self):
        self.pred["facts"][0].update(value="0.120009", unit="千元")
        self.assertTrue(self.score()["passed"])
        self.assertEqual(self.score(), self.score())
        self.pred["facts"][0]["value"] = "0.120011"
        self.assertEqual(self.score()["badcase"], "value_or_calc_mismatch")

    def test_gold_page_and_number_must_agree_in_the_exposed_context(self):
        block = self.pred["context_evidence"][0]
        block["text"] = "合计 1200 元"
        self.pred["context_evidence"].append({**block, "source": "/original/b.pdf", "text": "合计 120 元"})
        self.assertEqual(self.score(dry=True)["badcase"], "retrieval_miss_synonym_or_lexical")
        block["text"] = "合计 120 115"
        self.assertTrue(self.score(dry=True)["retrieval_hit"])

    def test_alternative_source_must_keep_its_original_unit_and_page(self):
        source = self.gold["expected_sources"][0]
        source["alternatives"] = [{"pages": [3], "tokens": ["0.12"], "unit": "千元"}]
        block = self.pred["context_evidence"][0]
        block.update(pages=[3], text="年末 0.12 千元")
        self.assertTrue(self.score(dry=True)["retrieval_hit"])
        block["pages"] = [2]
        self.assertFalse(self.score(dry=True)["retrieval_hit"])

    def test_verified_calculation_requires_correct_operation_and_unit(self):
        self.gold["expected_values"][0]["op"] = "subtract"
        fact = self.pred["facts"][0]
        self.pred["calculations"] = [{"status": "verified", "op": "subtract", "computed_value": "120",
                                     "result_unit": "元", "operands": [fact, {**fact, "period": "2023年"}]}]
        self.assertTrue(self.score()["values_ok"])
        self.pred["calculations"][0]["op"] = "add"
        self.assertFalse(self.score()["values_ok"])

    def test_partial_must_not_attribute_a_value_to_an_absent_year(self):
        self.gold.update(guard="mixed_boundary", missing_target="2026", expected_status=["partial", "not_found"])
        self.pred.update(status="partial", missing=["没有2026年的年报。"])
        self.assertTrue(self.score()["passed"])
        self.pred["facts"].append({**self.pred["facts"][0], "period": "2026年"})
        self.assertEqual(self.score()["badcase"], "negative_guard_violation")

    def test_top_five_diagnostic_is_independent_of_the_final_score(self):
        block = self.pred["context_evidence"][0]
        self.pred["selected_child_results"] = [{**block, "text": "另一项指标"}] * 5 + [block]
        scored = self.score(dry=True)
        self.assertTrue(scored["retrieval_hit"])
        self.assertFalse(scored["top5_retrieval_hit"])
        self.assertTrue(scored["passed"])

    def test_plain_text_claim_keeps_amount_and_year_together(self):
        self.pred.update(facts=[], answer="2024年合并金额为120元。")
        self.assertTrue(self.score()["values_ok"])
        self.pred["answer"] = "2024年合并金额为80元，2025年合并金额为120元。"
        self.assertFalse(self.score()["values_ok"])

    def test_wrong_year_or_scope(self):
        for key, replacement in (("period", "2025年"), ("scope", "母公司")):
            with self.subTest(key=key):
                orig = self.pred["facts"][0]
                self.pred["facts"][0] = {**orig, key: replacement}
                self.assertEqual(self.score()["badcase"], "scope_or_period_mismatch")
                self.pred["facts"][0] = orig

    def test_citation_must_be_exposed_and_within_physical_bounds(self):
        for source, pages in (("/original/a.pdf", [4]), ("/original/b.pdf", [2]), ("missing.pdf", [2])):
            with self.subTest(source=source, pages=pages):
                self.pred["references"] = [{"ref_id": "资料1", "source": source, "pages": pages}]
                self.assertEqual(self.score()["badcase"], "citation_or_protocol_error")

    def test_forbidden_value_in_answer(self):
        self.gold["forbidden_values"] = ["64000.50"]
        self.pred["answer"] += " 子项为 64,000.50 元。"
        self.assertEqual(self.score()["badcase"], "negative_guard_violation")

    def test_partial_only(self):
        self.pred["status"] = "partial"
        self.assertEqual(self.score()["badcase"], "unexpected_status_only")
        self.gold["expected_status"].append("partial")
        self.assertTrue(self.score()["passed"])

    def test_refusal_requires_measured_zero(self):
        self.gold.update(expected_sources=[], expected_values=[], expected_retrieval_tokens=[],
                         expect_zero_retrieval=True, guard="out_of_period", expected_status=["not_found"])
        self.pred.update(status="not_found", facts=[], references=[], context_evidence=[], context_references=[],
                         retrieval_calls=0, generation_requests=0, answer="库中无此期间。")
        self.assertTrue(self.score()["passed"])
        self.assertIsNone(self.score()["retrieval_hit"])
        for key in ("retrieval_calls", "generation_requests"):
            self.pred[key] = 1
            self.assertEqual(self.score()["badcase"], "negative_guard_violation")
            self.pred[key] = 0
        self.pred["embedding_usage"] = {}
        self.assertFalse(self.score(dry=True)["zero_embedding_ok"])

    def test_analysis_requires_anchored_fact_and_inference(self):
        self.gold.update(category="analysis", expected_values=[], expected_analysis_tokens=["销量"])
        block = self.pred["context_evidence"][0]
        block["text"] += "，销量上升"
        item = {"kind": "source_fact", "point": "销量上升", "refs": [1], "quotes": ["销量上升"]}
        self.pred["analysis"] = [item]
        self.assertFalse(self.score()["analysis_separated"])
        self.pred["analysis"].append({**item, "kind": "inference"})
        self.assertTrue(self.score()["analysis_separated"])
        self.pred["analysis"][1]["quotes"] = ["不存在的解释"]
        self.assertFalse(self.score()["analysis_separated"])

    def test_report_uses_failures_as_its_denominator(self):
        success = self.score()
        failures = [dict(success, passed=False, badcase=cause) for cause in BADCASES]
        evaluation = summarize([success, *failures], dry_run=False)
        self.assertEqual(evaluation["retrieval_miss_share_of_failures"], 1 / 6)
        self.assertEqual(sum(evaluation["badcases"].values()), 6)
        self.assertIn("20%", render_report(evaluation))
