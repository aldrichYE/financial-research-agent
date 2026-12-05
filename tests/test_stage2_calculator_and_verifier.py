"""Stage 2 contracts over deterministic arithmetic and the exact model evidence."""
from __future__ import annotations

import os
import unittest
from unittest.mock import Mock, patch

from financial_report_rag.generation import answer_service
from financial_report_rag.generation.context_formatter import render_context_text
from test_answer_service import BODY, QUERY, execution, prediction, receipt


def operand(value, unit="", scope="", **extra):
    return {"value": value, "unit": unit, "scope": scope, **extra}


def payload(status="answered", **fields):
    return {"status": status, "facts": [], "calculations": [], "analysis": [], "missing": [], **fields}


def fact(value, quote, **extra):
    return {"label": "营业收入", "company": "示例公司", "period": "2025年", "scope": "合并",
            "value": value, "unit": "万元", "ref": 3, "quote": quote, **extra}


def generated(data, body=BODY, question_type="fact", query=QUERY, engine=""):
    client = Mock()
    client.generate_response.return_value = receipt(data)
    with patch.dict(os.environ, {"FINANCIAL_RAG_ANSWER_ENGINE": engine}):
        return answer_service.answer_from_evidence(query, question_type, execution(body), client_factory=lambda: client)


class CalculatorTests(unittest.TestCase):
    def calculate(self, op, a, b, **options):
        from financial_report_rag.generation.calculator import calculate
        return calculate(op, [a, b], **options)

    def test_arithmetic_percent_yoy_and_percentage_points(self):
        cases = [
            ("add", operand("1.25"), operand("2.75"), "4", ""),
            ("subtract", operand("121,598", "人"), operand("102,844", "人"), "18754", "人"),
            ("multiply", operand("1.25"), operand("2"), "2.5", ""),
            ("multiply", operand("2", "万元"), operand("50", "%"), "1", "万元"),
            ("divide", operand("12"), operand("3"), "4", ""),
            ("ratio_percent", operand("1"), operand("8"), "12.50", "%"),
            ("ratio_percent", operand("1"), operand("32"), "3.13", "%"),
            ("yoy_growth", operand("83,003,467", "人"), operand("54,751,497", "人"), "51.60", "%"),
            ("pp_diff", operand("16.11", "%"), operand("12.29", "％"), "3.82", "个百分点"),
            ("add", operand("1.2", "亿元"), operand("3,000", "万元"), "1.5", "亿元"),
            ("add", operand("1000", "人民币元"), operand("1", "千元"), "2000", "人民币元"),
            ("add", operand("1", "港元"), operand("2", "港元"), "3", "港元"),
        ]
        for op, a, b, value, unit in cases:
            with self.subTest(op=op, a=a, b=b):
                result = self.calculate(op, a, b)
                self.assertEqual((result["status"], result["computed_value"], result["result_unit"]),
                                 ("verified", value, unit), result)
                self.assertIn(value, result["formula"])

    def test_scale_conversion_is_explained(self):
        result = self.calculate("add", operand("1.2", "亿元"), operand("3,000", "万元"))
        self.assertIn("0.3亿元", result["formula"])
        self.assertIn("3,000万元", result["formula"])

    def test_rejects_conflicting_units_scopes_malformed_values_and_zero(self):
        cases = [
            ("add", operand("1", "人民币元"), operand("1", "港元"), "币种"),
            ("add", operand("1", "元"), operand("1", "%"), "量纲"),
            ("add", operand("1", "元"), operand("1", "人"), "量纲"),
            ("add", operand("1", "元", "合并"), operand("2", "元", "母公司"), "口径"),
            ("yoy_growth", operand("10"), operand("-1"), "基数"),
            ("yoy_growth", operand("10"), operand("0"), "基数"),
            ("divide", operand("10"), operand("0"), "分母"),
            ("pp_diff", operand("10", "人"), operand("2", "人"), "百分比"),
            ("add", operand("NaN"), operand("2"), "数值"),
        ]
        for op, a, b, reason in cases:
            with self.subTest(op=op, a=a, b=b):
                result = self.calculate(op, a, b)
                self.assertEqual(result["status"], "rejected")
                self.assertIn(reason, result["reason"])
                self.assertIsNone(result["computed_value"])

    def test_scope_comparison_must_be_explicit(self):
        a, b = operand("12", "元", "合并"), operand("5", "元", "母公司")
        result = self.calculate("subtract", a, b, allow_scope_comparison=True)
        self.assertEqual(result["computed_value"], "7")


class VerifierTests(unittest.TestCase):
    def verifier(self, body):
        from financial_report_rag.generation.citation_verifier import CitationVerifier

        return CitationVerifier({3: body}, [{"ref_id": "资料3", "source": "report.pdf", "pages": [5, 6]}])

    def test_markdown_table_and_source_slice_from_nfkc_normalization(self):
        raw = "| 经营活动产生的现金流量净额 | ６９，２６７，７８９，５６１．２４ | 元 |"
        quote = "|经营活动产生的现金流量净额|69,267,789,561.24|元|"
        self.assertEqual(self.verifier("表格\n" + raw).anchor(3, quote, "069267789561.240"), raw)

    def test_native_sentence_and_minus(self):
        text = "研发人员数量（人）为121,598。调整金额为−1.20元。"
        verifier = self.verifier(text)
        self.assertEqual(verifier.anchor(3, "研发人员数量(人)为121,598。", "121598"), text.split("。")[0] + "。")
        self.assertEqual(verifier.anchor(3, "调整金额为−1.20元。", "-01.200"), "调整金额为−1.20元。")

    def test_english_punctuation_and_combining_accents(self):
        verifier = self.verifier("Cafe\u0301 labor count is 100.")
        self.assertEqual(verifier.anchor(3, "Café labor count is 100.", "100"), "Cafe\u0301 labor count is 100.")

    def test_rejects_forged_quote_numeric_substring_and_unexposed_ref(self):
        verifier = self.verifier("出口总量 1,120 万吨。期末 2.100 吨。")
        for ref, quote, value in ((3, "出口总量 1,121 万吨。", "1121"),
                                  (3, "出口总量 1,120 万吨。", "120"),
                                  (3, "期末 2.100 吨。", "100"),
                                  (4, "期末 2.100 吨。", "2.1"),
                                  (True, "期末 2.100 吨。", "2.1")):
            with self.subTest(ref=ref, quote=quote):
                with self.assertRaises(ValueError):
                    verifier.anchor(ref, quote, value)


class GroundedAnswerTests(unittest.TestCase):
    def test_insufficient_is_not_found_with_specific_notes(self):
        result = generated(payload("insufficient", missing=["未找到合并口径归母净利润"]))
        self.assertEqual(result["status"], "not_found")
        self.assertEqual(result["error"], None)
        self.assertIn("未找到合并口径归母净利润", result["answer"])
        self.assertEqual(result["references"], [])

    def test_partial_keeps_verified_facts_and_records_invalid_operand(self):
        numeric = fact("120", "营业收入：120万元")
        terms = [operand("120", "万元", ref=3, quote="营业收入：120万元", role="left"),
                 operand("14", "万元", ref=3, quote="营业收入：120万元", role="right")]
        result = generated(payload(facts=[numeric], calculations=[{"label": "增量", "op": "subtract", "operands": terms}]))
        self.assertEqual(result["status"], "partial", result["answer"])
        self.assertEqual(result["facts"], [numeric])
        self.assertEqual(result["calculations"], [])
        self.assertIn("增量", " ".join(result["missing"]))
        self.assertIn("### 证据缺口", result["answer"])
        self.assertEqual([ref["ref_id"] for ref in result["references"]], ["资料3"])

    def test_calculation_ignores_supplied_result_and_uses_roles(self):
        body = "2024年研发人员121,598人。\n2023年研发人员102,844人。"
        terms = [
            operand("102,844", "人", ref=3, role="prior", quote="2023年研发人员102,844人。"),
            operand("121,598", "人", ref=3, role="current", quote="2024年研发人员121,598人。"),
        ]
        data = payload(calculations=[{"label": "同比", "op": "yoy_growth", "operands": terms,
                                      "computed_value": "99.99", "formula": "invented"}])
        result = generated(data, body)
        calc = result["calculations"][0]
        self.assertEqual(result["status"], "answered")
        self.assertEqual(calc["computed_value"], "18.24")
        self.assertEqual(calc["result_unit"], "%")
        self.assertIn("121,598", calc["formula"])
        self.assertNotIn("99.99", result["answer"])
        self.assertIn("### 计算结果", result["answer"])

    def test_cross_sentence_analysis_keeps_inference_kind_on_compare_and_summary(self):
        body = "Exports increased in the first quarter. Shipments fell at the end of the year.\n产量保持稳定。"
        quotes = ["Exports increased in the first quarter.", "Shipments fell at the end of the year."]
        analysis = {"point": "年初增长可能没有延续到年末。", "kind": "inference", "refs": [3, 3], "quotes": quotes}
        for kind in ("compare", "summary"):
            with self.subTest(kind=kind):
                result = generated(payload(analysis=[analysis]), body, question_type=kind)
                self.assertEqual(result["status"], "answered", result["answer"])
                self.assertEqual(result["analysis"], [analysis])
                self.assertIn("【基于原文推断】", result["answer"])
                self.assertEqual(len(result["references"]), 1)

    def test_model_reference_strings_are_normalized_without_weakening_citation_checks(self):
        ex = execution()
        formatted = ex["formatted"]
        formatted.contexts[0].index = 1
        formatted.references[0]["ref_id"] = "资料1"
        formatted.text = render_context_text(formatted.contexts)
        quote = "营业收入：120万元"
        client = Mock()
        examples = ((1, True), ("1", True), ("资料1", True), (True, False), (False, False),
                    (2, False), ("2", False), ("资料2", False), (1.0, False), ("01", False), ("[资料1]", False))
        for ref, accepted in examples:
            with self.subTest(ref=ref, ref_type=type(ref)):
                data = payload(
                    facts=[fact("120", quote, ref=ref)],
                    calculations=[{"label": "合计", "op": "add", "operands": [
                        operand("120", "万元", ref=ref, quote=quote, role=role) for role in ("left", "right")
                    ]}],
                    analysis=[{"point": "列示营业收入", "kind": "source_fact", "refs": [ref], "quotes": [quote]}],
                )
                client.generate_response.return_value = receipt(data)
                with patch.dict(os.environ, {"FINANCIAL_RAG_ANSWER_ENGINE": ""}):
                    result = answer_service.answer_from_evidence(QUERY, "fact", ex, client_factory=lambda: client)
                if accepted:
                    self.assertEqual(result["status"], "answered")
                    self.assertIs(type(result["facts"][0]["ref"]), int)
                    self.assertTrue(all(type(term["ref"]) is int for term in result["calculations"][0]["operands"]))
                    self.assertEqual(result["analysis"][0]["refs"], [1])
                    self.assertIs(type(result["analysis"][0]["refs"][0]), int)
                    self.assertEqual([item["ref_id"] for item in result["references"]], ["资料1"])
                else:
                    self.assertEqual(result["status"], "not_found")
                    self.assertEqual(result["references"], [])
                    self.assertEqual(len(result["missing"]), 3)

    def test_legacy_switch_accepts_the_previous_protocol(self):
        result = generated(prediction(), engine="legacy")
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["facts"][0]["target"], "营业收入")
        self.assertIn("120万元[资料3]", result["answer"])

    def test_invalid_json_remains_a_protocol_error(self):
        result = generated("not json")
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error"]["stage"], "validation")


if __name__ == "__main__":
    unittest.main()
