"""Contract tests with constructed responses. No external service is used."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from financial_report_rag.generation.answer_service import answer_from_evidence, answer_question
from financial_report_rag.generation.context_formatter import (
    FormattedContext, FormattedContexts, context_reference, render_context_text,
)

ROOT = Path(__file__).resolve().parents[1]
BODY = "来源公司：示例公司\n指标期间：2025年度\n营业收入：120万元"
QUERY = "示例公司2025年营业收入是多少？"


def execution(body=BODY, skipped=()):
    contexts = [FormattedContext(3, "report.pdf", [12], "c", 0.9, body)] if body else []
    formatted = FormattedContexts(render_context_text(contexts), [context_reference(c) for c in contexts],
                                  contexts, skipped=list(skipped))
    return {"record": {"index_identity": {"index_dir": "/fixed"}}, "formatted": formatted,
            "coverage": {"allow_context": True}}


def prediction(value="120", unit="万元", target="营业收入", period="2025年度"):
    return {"facts": [{"target": target, "period": period, "value": value, "unit": unit,
                       "evidence": [{"ref": "【来源3】", "quote": BODY}]}], "missing": []}


def receipt(payload):
    content = json.dumps(payload, ensure_ascii=False) if isinstance(payload, dict) else payload
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
                           usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10, total_tokens=30))


def answer(payload, *, query=QUERY, body=BODY):
    client = Mock()
    client.generate_response.return_value = receipt(payload)
    return answer_from_evidence(query, "fact", execution(body), client_factory=lambda: client)


class ProseFactTests(unittest.TestCase):
    def answer(self, source, label, value, *, neighbor=None, query="比亚迪2025年业务范围和经营展望", **fields):
        evidence = execution(source)
        if neighbor:
            current = evidence["formatted"].contexts[0]
            current.doc_id = "byd"
            contexts = [current, neighbor]
            evidence["formatted"] = FormattedContexts(render_context_text(contexts),
                                                       [context_reference(c) for c in contexts], contexts)
        evidence["coverage"].update(scope_bound=True, documents=[
            {"doc_id": "byd", "sources": ["report.pdf"], "companies": ["比亚迪股份有限公司"],
             "aliases": ["比亚迪"], "periods": [("2025-01-01", "2025-12-31")]}])
        item = {"label": label, "value": value, "unit": "", "quote": source, "ref": 3,
                "company": "比亚迪", "period": "2025年", "scope": "未注明", **fields}
        response = receipt({"status": "answered", "facts": [item]})
        return answer_from_evidence(query, "fact", evidence,
                                    client_factory=lambda: SimpleNamespace(generate_response=lambda *a, **k: response))

    def test_descriptive_label_is_not_a_claim_and_quote_keeps_negation(self):
        for label, quote, value in [
            ("技术路线展望", "以技术为根、以出海为引擎，奋力向高生长。", "以技术为根、以出海为引擎"),
            ("已进入海外市场", "公司尚未进入海外市场。", "进入海外市场"),
        ]:
            with self.subTest(label=label):
                result = self.answer(quote, label, value)
                self.assertEqual(result["status"], "answered", result["missing"])
                self.assertIn(quote, result["answer"])
                self.assertNotIn(label, result["answer"])
                self.assertEqual(result["references"][0]["pages"], [12])

    def test_dates_identifiers_and_quoted_strategy_names_are_not_amounts(self):
        scope = "2017 年5 月18 日公司经营范围变更为：3D 眼镜、关键零件的研发、自有物业租赁（宝荷路3001 号）。"
        strategy = "本集团将通过“7+4”全市场战略推动新能源汽车的全方位拓展"
        for text, period in [(scope, "2017年5月18日"), (strategy, "2025年度")]:
            with self.subTest(period=period):
                result = self.answer(text, "业务说明", text, period=period)
                self.assertEqual(result["status"], "answered", result["missing"])
                self.assertEqual(result["facts"][0]["value"], text)
        repeated = self.answer(strategy, strategy, strategy)
        self.assertEqual(repeated["answer"].count(strategy), 1)
        for text in (scope + "全年实现销售额5亿元。", strategy + "，计划增长20%。"):
            self.assertEqual(self.answer(text, "业务说明", text)["status"], "not_found")
        self.assertEqual(self.answer(scope, "业务说明", "3001")["status"], "not_found")

    def test_outlook_year_is_not_a_new_financial_period(self):
        quote = "我们将充分利用两个市场、两种资源，携手全球产业链伙伴。"
        prefix = "二零二六年，是规划开局之年。"
        def ask(page=12, doc="byd", intro=prefix, **fields):
            neighbor = FormattedContext(4, "report.pdf", [page], "d", 0.8, intro, doc_id=doc)
            return self.answer(quote, "全球化计划", quote, period="2026年度", neighbor=neighbor, **fields)

        result = ask()
        self.assertEqual(result["status"], "answered", result["missing"])
        self.assertEqual(result["facts"][0]["period"], "2025年报")
        self.assertIn("展望原文", result["answer"])
        self.assertNotIn("2026年度", result["answer"])
        for changes in ({"page": 13}, {"doc": "other"}, {"intro": "二零二七年"},
                        {"query": "比亚迪2025年主要业务"}, {"unit": "亿元"}, {"scope": "母公司", "company": "上汽"}):
            with self.subTest(changes=changes):
                self.assertEqual(ask(**changes)["status"], "not_found")

    def test_descriptive_facts_still_require_matching_evidence(self):
        text = "公司主要从事汽车制造。"
        wrong_topic = self.answer(text, "业务概况", "汽车制造", query="比亚迪2025年营业收入是多少？")
        self.assertEqual(wrong_topic["status"], "not_found")
        for changes in ({"company": "上汽集团"}, {"period": "2024年"}, {"unit": "亿元"},
                        {"ref": 2}, {"quote": "公司只从事汽车制造。"}, {"value": "航空制造"},
                        {"scope": "母公司", "quote": text}):
            with self.subTest(changes=changes):
                source = "合并利润表\n" + text if "scope" in changes else text
                fact = {"label": "业务概况", "value": "汽车制造", **changes}
                result = self.answer(source, **fact)
                self.assertEqual(result["status"], "not_found", result["answer"])
                self.assertFalse(result["references"])

    def test_numeric_phrases_and_rows_cannot_bypass_metric_checks(self):
        source = "全年公司实现合并营业总收入6562.4 亿元，同比增长4.6%。"
        for text, label, value in [
            (source, "主营业务收入", "6562.4 亿元"),
            (source, "归母净利润增速", "4.6%"),
            (source, "归母净利润", "6562.4"),
            ("营业收入达到十亿元。", "归母净利润", "十亿元"),
            ("公司未披露产能。", "营业收入", "未披露"),
            ("| 主要业务 | 汽车制造 |", "注册范围", "汽车制造"),
        ]:
            with self.subTest(value=value):
                result = self.answer(text, label, value)
                self.assertEqual(result["status"], "not_found", result["answer"])
                self.assertFalse(result["facts"])

    def test_only_prose_requests_get_excerpt_guidance(self):
        evidence = execution("公司主营汽车业务。")
        evidence["coverage"]["scope_bound"] = True
        for query, expected in (("比亚迪2025年报告期内主要业务是什么？", True),
                                ("比亚迪2025年报告披露的未来发展计划与经营展望是什么？", True),
                                ("比亚迪2025年工商注册经营范围是什么？", True),
                                ("比亚迪2025年主要业务及营业收入是多少？", False)):
            with self.subTest(query=query):
                result = answer_from_evidence(query, "fact", evidence, dry_run=True,
                                              client_factory=lambda: self.fail("unexpected generation"))
                self.assertEqual("叙事问题" in result["messages"][0]["content"], expected)


class AnswerServiceTests(unittest.TestCase):
    def setUp(self):
        # The original target/evidence fixtures still exercise the fallback engine.
        engine = patch.dict(os.environ, {"FINANCIAL_RAG_ANSWER_ENGINE": "legacy"})
        engine.start()
        self.addCleanup(engine.stop)

    def test_report_label_may_include_the_explicit_headcount_unit(self):
        line = '2024年指标“研发人员数量（人）”的披露值为121,598（单位：人）。'
        question = "比亚迪 2024 年研发人员数量是多少？"
        body = f"来源公司：比亚迪\n指标期间：2024年\n{line}"
        fact = {"target": "研发人员数量（人）", "period": "2024年", "value": "121,598", "unit": "人",
                "evidence": [{"ref": 3, "quote": line}]}
        actual = answer({"facts": [fact], "missing": []}, query=question, body=body)
        self.assertEqual(actual["status"], "answered", actual["answer"])
        self.assertIn("121,598人", actual["answer"])
        self.assertEqual(actual["facts"][0]["period"], "2024年")
        for conflict in ({"unit": "户"}, {"target": "研发人员数量（母公司）"}):
            with self.subTest(conflict=conflict):
                actual = answer({"facts": [{**fact, **conflict}], "missing": []}, query=question, body=body)
                self.assertEqual(actual["status"], "error")

    def test_value_reference_and_receipt(self):
        result = answer(prediction())
        self.assertEqual(result["status"], "answered")
        self.assertEqual([r["ref_id"] for r in result["references"]], ["资料3"])
        self.assertIn("120万元[资料3]", result["answer"])
        self.assertEqual(result["generation_requests"], 1)
        self.assertEqual(result["usage"]["total_tokens"], 30)

    def test_annual_headcount_subtraction_uses_ordered_values_from_one_read_back_table(self):
        query = "比亚迪2024年研发人员数量比2023年增加多少人？"
        label = "研发人员数量（人）"
        recent = f'2024年指标“{label}”的披露值为121,598（单位：人）。'
        prior = f'2023年指标“{label}”的披露值为102,844（单位：人）。'
        ex = execution("来源公司：比亚迪\n" + recent + "\n" + prior)
        ex["formatted"].references[0]["native_evidence_ref"] = {"doc_id": "byd", "object_ref": "#/tables/32"}
        operands = [
            {"target": label, "period": year, "value": value, "unit": "人", "evidence": [{"ref": 3, "quote": quote}]}
            for year, value, quote in (("2024年", "121,598", recent), ("2023年", "102,844", prior))
        ]

        def result_for(cells, value):
            fact = {"target": "研发人员数量增加人数", "period": "2024年比2023年", "value": value, "unit": "人",
                    "evidence": [{"ref": 3, "quote": recent}, {"ref": 3, "quote": prior}],
                    "calculation": {"op": "subtract", "operands": cells}}
            client = Mock()
            client.generate_response.return_value = receipt({"facts": [fact], "missing": []})
            return answer_from_evidence(query, "fact", ex, client_factory=lambda: client)

        result = result_for(operands, "18,754")
        self.assertEqual(result["status"], "answered", result["answer"])
        self.assertIn("121,598人 − 102,844人", result["answer"])
        self.assertEqual(result_for(operands[::-1], "-18,754")["status"], "error")
        self.assertEqual(result_for(operands, "18,755")["status"], "error")
        ex["formatted"].references[0].pop("native_evidence_ref")
        self.assertEqual(result_for(operands, "18,754")["status"], "error")

    def test_omitted_second_question_gets_gap_and_keeps_known_value(self):
        for q in (QUERY + "净利润是多少？", "示例公司2025年营业收入和净利润分别是多少？"):
            with self.subTest(q=q):
                result = answer(prediction(), query=q)
                self.assertEqual(result["status"], "partial")
                self.assertIn("净利润", "".join(result["missing"]))
                self.assertIn("120万元", result["answer"])

    def test_empty_and_readback_failure_never_generate(self):
        factory = Mock(side_effect=AssertionError("unexpected generation"))
        for skipped, expected in (([], "not_found"),
                                  ([{"code": "native_worker_failure", "action": "skip_whole_evidence"}], "error")):
            result = answer_from_evidence(QUERY, "fact", execution("", skipped), client_factory=factory)
            self.assertEqual(result["status"], expected)
            if expected == "not_found":
                self.assertIn("/fixed", result["answer"])
        factory.assert_not_called()

    def test_model_refusal_parse_failure_and_scope(self):
        client = Mock()
        client.generate_response.return_value = receipt({"status": "insufficient", "missing": ["没有同期口径资料"]})
        with patch.dict(os.environ, {"FINANCIAL_RAG_ANSWER_ENGINE": ""}):
            result = answer_from_evidence(QUERY, "fact", execution(), client_factory=lambda: client)
        self.assertEqual((result["status"], result["error"]), ("not_found", None))
        self.assertIn("没有同期口径资料", result["answer"])
        for payload in ("broken response", prediction("999"),
                        prediction(unit="元"), prediction(period="2024年度"), prediction(unit="美元")):
            self.assertEqual(answer(payload)["status"], "error")
        bad = prediction()
        bad["facts"][0]["evidence"][0]["ref"] = "资料1"
        self.assertEqual(answer(bad)["status"], "error")
        self.assertEqual(answer(prediction(), query="示例公司2025年第一季度营业收入是多少？")["status"], "error")
        for query in ("另一公司2025年营业收入多少？", "示例公司2024年营业收入多少？"):
            result = answer(prediction(), query=query)
            self.assertEqual((result["status"], result["generation_requests"]), ("not_found", 0))

    def test_retrieval_and_model_failures_are_reported(self):
        failed_factory = Mock(side_effect=RuntimeError("secret"))
        result, trace = answer_question(failed_factory, QUERY, index_identity={}, client_factory=Mock())
        self.assertIsNone(trace)
        self.assertEqual((result["status"], result["error"]["stage"]), ("error", "retrieval"))
        result = answer_from_evidence(QUERY, "fact", execution(), client_factory=failed_factory)
        self.assertEqual((result["status"], result["generation_requests"]), ("error", 0))
        self.assertNotIn("secret", str(result))
        client = Mock()
        client.generate_response.side_effect = TimeoutError()
        result = answer_from_evidence(QUERY, "fact", execution(), client_factory=lambda: client)
        self.assertEqual((result["status"], result["generation_requests"]), ("error", 1))

    def test_metric_year_needs_more_than_report_date(self):
        body = "报告期：2025年年报\n营业收入：120万元"
        data = prediction()
        data["facts"][0]["evidence"][0]["quote"] = body
        self.assertEqual(answer(data, body=body)["status"], "error")

    def test_header_scale_and_qualified_metric(self):
        for body, query, target, unit in (
            ("单位：万元\n营业收入: 120\n资产单位：元", "营业收入是多少？", "营业收入", "元"),
            ("归属于上市公司股东的净利润: 120万元", "净利润是多少？", "净利润", "万元"),
        ):
            data = prediction(target=target, unit=unit, period="")
            data["facts"][0]["evidence"][0]["quote"] = body
            self.assertEqual(answer(data, query=query, body=body)["status"], "error")

    def test_same_row_different_metric_is_rejected(self):
        body = "单位：元\n境外; 营业收入: 110; 营业成本: 70"
        data = prediction("70", "元", "境外营业收入", "")
        data["facts"][0]["evidence"] = [{"ref": 3, "quote": body}]
        self.assertEqual(answer(data, query="境外营业收入是多少？", body=body)["status"], "error")

    def test_prose_amounts_remain_with_their_metric(self):
        body = "营业收入120万元，营业成本70万元。"
        data = prediction("70", "万元", "营业收入", "")
        data["facts"][0]["evidence"] = [{"ref": 3, "quote": body}]
        self.assertEqual(answer(data, query="营业收入是多少？", body=body)["status"], "error")

    def test_comparative_report_requires_each_requested_year_per_column(self):
        row = "项目: 成本; 2025年 - 金额: 80; 2025年 - 占比: 8%; 2024年 - 金额: 70; 2024年 - 占比: 7%"
        body = "单位：元\n" + row
        facts = []
        for year, target, value, unit in (("2025年", "成本", "80", "元"), ("2025年", "占比", "8", "%"),
                                          ("2024年", "占比", "7", "%")):
            f = prediction(value, unit, target, year)["facts"][0]
            f["evidence"] = [{"ref": 3, "quote": body}]
            facts.append(f)
        result = answer({"facts": facts, "missing": []}, query="2025年和2024年成本、占比分别是多少？", body=body)
        self.assertEqual(result["status"], "partial")
        self.assertIn("2024年成本", result["missing"])

    def test_equivalent_units_and_conflicting_scales(self):
        for embedded, unit, source, expected in (
            ("15.31%", "%", "15.31%", "answered"),
            ("15.31％", "", "15.31%", "answered"),
            ("15.31百分点", "个百分点", "15.31百分点", "answered"),
            ("15.31%", "百分点", "15.31%", "error"),
            ("120千元", "元", "120千元", "error"),
            ("120百万元", "千元", "120百万元", "error"),
            ("120百万元", "百万元", "120百万元", "answered"),
        ):
            with self.subTest(embedded=embedded, unit=unit):
                body = "披露指标：" + source
                data = prediction(embedded, unit, "披露指标", "")
                data["facts"][0]["evidence"] = [{"ref": 3, "quote": body}]
                result = answer(data, query="披露指标是多少？", body=body)
                self.assertEqual(result["status"], expected)
                if expected == "answered":
                    self.assertNotIn("%%", result["answer"])

    def test_verified_fact_survives_bad_sibling(self):
        for wrong in ({"target": "净利润", "value": "", "period": "", "unit": "", "evidence": []},
                      {"target": "净利润", "value": "777", "period": "2025年度", "unit": "元",
                       "evidence": [{"ref": 3, "quote": "不存在的事实"}]}):
            data = prediction()
            data["facts"].append(wrong)
            result = answer(data, query=QUERY + "净利润是多少？")
            self.assertEqual(result["status"], "partial")
            self.assertEqual([f["value"] for f in result["facts"]], ["120"])
            self.assertNotIn("777", result["answer"])

    def test_independent_tables_cannot_supply_a_unit_or_year(self):
        def result_for(body, period="", quoted="乙; 营业收入: 120"):
            ex = execution(body)
            ex["formatted"].references[0]["chunk_id"] = "report:p020:t05"
            data = prediction("120", "元", "乙营业收入", period)
            data["facts"][0]["evidence"] = [{"ref": 3, "quote": quoted}]
            client = Mock()
            client.generate_response.return_value = receipt(data)
            return answer_from_evidence("乙营业收入是多少？", "fact", ex, client_factory=lambda: client)
        first = "单位：元\n地区 | 营业收入\n甲; 营业收入: 10"
        second = "单位：百万元\n地区 | 营业收入\n乙; 营业收入: 120"
        self.assertEqual(result_for(first + "\n" + second)["status"], "error")
        self.assertEqual(result_for("单位：元\n地区 | 营业收入\n乙; 营业收入: 120")["status"], "answered")
        uncertain = "单位：元\n地区 | 营业收入\n乙; 营业收入: 120\n报告期：2025年度"
        self.assertEqual(result_for(uncertain, "2025年度")["status"], "error")
        mismatched_header = "单位：元\n地区 | 利润总额\n乙; 营业收入: 120"
        self.assertEqual(result_for(mismatched_header)["status"], "error")

    def test_only_available_product_is_not_the_requested_product(self):
        row = "产品: 其他; 项目: 其他业务成本; 2025年 - 金额: 20"
        body = "单位：元\n产品 | 项目 | 2025年\n金额 | 占比\n" + row
        ex = execution(body)
        ex["formatted"].references[0]["chunk_id"] = "report:p020:t05"
        data = prediction("20", "元", "其他业务成本", "2025年")
        data["facts"][0]["evidence"] = [{"ref": 3, "quote": row}]
        client = Mock()
        client.generate_response.return_value = receipt(data)
        result = answer_from_evidence("“甲产品”的其他业务成本在2025年是多少元？", "fact", ex,
                                      client_factory=lambda: client)
        self.assertEqual(result["status"], "error")

    def test_native_percentage_calculation_reconciles_only_identical_operands(self):
        from copy import deepcopy

        query = "示例公司2025年供应商合计采购额占比与其中关联方采购额占比相差多少个百分点？另请给营业收入。"
        names = ["供应商合计采购金额占年度采购总额比例", "供应商采购额中关联方采购额占年度采购总额比例"]
        amounts = ["15.31", "1.15"]
        original_lines = [f"指标“{name}”的披露值为{value}%（单位：%），分母为年度采购总额。"
                          for name, value in zip(names, amounts)]
        targets = ["供应商合计采购额占比", "其中关联方采购额占比"]
        operands = [{"target": target, "period": "2025年度", "value": value, "unit": "%",
                     "evidence": [{"ref": 3, "quote": line}]}
                    for target, value, line in zip(targets, amounts, original_lines)]
        total = {"target": "供应商合计采购额占比与其中关联方采购额占比相差", "period": "2025年度",
                 "value": "14.16", "unit": "百分点", "evidence": [op["evidence"][0] for op in operands],
                 "calculation": {"op": "subtract", "operands": operands}}
        unrelated = prediction()["facts"][0]
        unrelated["evidence"][0]["ref"] = 4

        for error in ("", "wrong_period", "wrong_metric", "different_denominator",
                      "wrong_result", "wrong_operand", "wrong_quote", "wrong_duplicate_period",
                      "wrong_duplicate_unit"):
            with self.subTest(error=error):
                total_fact = deepcopy(total)
                independent = deepcopy(operands)
                lines = list(original_lines)
                left, right = total_fact["calculation"]["operands"]
                if error == "wrong_period":
                    right["period"] = "2024年度"
                elif error == "wrong_metric":
                    right["target"] = "客户销售额占比"
                elif error == "different_denominator":
                    lines[1] = lines[1].replace("分母为年度采购总额", "分母为年度销售总额")
                    for e in (right["evidence"][0], total_fact["evidence"][1], independent[1]["evidence"][0]):
                        e["quote"] = lines[1]
                elif error == "wrong_result":
                    total_fact["value"] = "13.16"
                elif error == "wrong_operand":
                    right["value"] = "15.31"
                    right["evidence"][0]["quote"] = lines[0]
                    total_fact["value"] = "0"
                elif error == "wrong_quote":
                    right["evidence"][0]["ref"] = 4
                elif error == "wrong_duplicate_period":
                    independent[0]["period"] = "2024年度"
                elif error == "wrong_duplicate_unit":
                    independent[0]["unit"] = "个百分点"

                ex = execution("指标期间：2025年度\n" + "\n".join(lines))
                fmt = ex["formatted"]
                native = {"doc_id": "report", "object_ref": "#/tables/0",
                          "association_ids": ["#/tables/0:metric_period"],
                          "cells": [{"cells": [{"text": name}, {"text": value + "%"}]}
                                    for name, value in zip(names, amounts)]}
                fmt.references[0]["native_evidence_ref"] = native
                other = FormattedContext(4, "report.pdf", [13], "revenue", 0.9, BODY)
                fmt.references.append(context_reference(other))
                fmt.contexts.append(other)
                fmt.text = render_context_text(fmt.contexts)
                client = Mock()
                client.generate_response.return_value = receipt(
                    {"facts": [*independent, total_fact, unrelated], "missing": []}
                )
                result = answer_from_evidence(query, "fact", ex, client_factory=lambda: client)
                self.assertIn("120万元", result["answer"])
                if not error:
                    self.assertEqual(result["status"], "answered")
                    self.assertIn("14.16个百分点", result["answer"])
                    self.assertEqual(len(result["facts"]), 2)
                else:
                    self.assertEqual(result["status"], "partial")
                    if error.startswith("wrong_duplicate"):
                        self.assertIn("14.16个百分点", result["answer"])
                        self.assertIn(targets[0], "".join(result["missing"]))
                    else:
                        self.assertFalse(any("formula" in f for f in result["facts"]))

    def test_calculation_binds_each_operand_to_its_own_table_column(self):
        query = "汽车业务的营业收入2025年较2024年相差多少万元？"
        row = "产品: 汽车业务; 项目: 营业收入; 2025年 - 金额: 120; 2024年 - 金额: 100"
        body = "单位：万元\n产品 | 项目 | 2025年 | 2024年\n金额 | 金额\n" + row
        ex = execution(body)
        ex["formatted"].references[0]["chunk_id"] = "report:p020:t05"
        client = Mock()
        for amounts, units, expected in (
            (("120", "100"), ("万元", "万元"), "answered"),
            (("100", "120"), ("万元", "万元"), "error"),
            (("120", "100"), ("元", "元"), "error"),
        ):
            with self.subTest(amounts=amounts, units=units):
                data = prediction("20", units[0], "营业收入", "2025年较2024年")
                fact = data["facts"][0]
                fact["evidence"] = [{"ref": 3, "quote": row}]
                fact["calculation"] = {"op": "subtract", "operands": [
                    {"target": "营业收入", "period": year, "value": amount, "unit": unit,
                     "evidence": [{"ref": 3, "quote": row}]}
                    for year, amount, unit in zip(("2025年", "2024年"), amounts, units)
                ]}
                client.generate_response.return_value = receipt(data)
                result = answer_from_evidence(query, "fact", ex, client_factory=lambda: client)
                self.assertEqual(result["status"], expected)
                if expected == "answered":
                    self.assertIn("120万元 − 100万元", result["answer"])

    def test_absolute_and_relative_changes_are_distinct(self):
        body = "甲指标：15%\n乙指标：10%"
        operands = [{"value": v, "unit": "%", "evidence": [{"ref": 3, "quote": q}]}
                    for v, q in zip(("15", "10"), body.splitlines())]
        for op, value, unit, query, expected in (
            ("subtract", "5", "百分点", "甲指标和乙指标相差多少个百分点？", "answered"),
            ("subtract", "5", "%", "甲指标和乙指标相差多少个百分点？", "error"),
            ("ratio_percent", "150", "%", "计算甲指标与乙指标的相对变化率是多少？", "error"),
        ):
            data = prediction(value, unit, query.rstrip("？"), "")
            data["facts"][0].update(calculation={"op": op, "operands": operands},
                                    evidence=[o["evidence"][0] for o in operands])
            self.assertEqual(answer(data, query=query, body=body)["status"], expected)

    def test_unverified_prose_is_rejected_and_verified_company_fact_is_retained(self):
        from financial_report_rag.generation.summary_evidence import SummaryEvidenceConfig

        for kind in ("compare", "summary"):
            client = Mock()
            client.generate_response.return_value = receipt("乙公司营业收入300万元。[资料3]")
            result = answer_from_evidence(QUERY, kind, execution(), client_factory=lambda: client,
                                          summary_config=SummaryEvidenceConfig())
            self.assertEqual(result["status"], "error")
            self.assertFalse(result["references"])

        body = "来源公司：甲公司\n指标期间：2025年度\n营业收入：120万元"
        known = prediction()["facts"][0]
        known.update(company="甲公司", evidence=[{"ref": 3, "quote": "营业收入：120万元"}])
        wrong = {**known, "company": "乙公司", "value": "300"}
        client.generate_response.return_value = receipt({"facts": [known, wrong], "missing": []})
        result = answer_from_evidence("比较甲公司和乙公司2025年营业收入", "compare", execution(body),
                                      client_factory=lambda: client)
        self.assertEqual(result["status"], "partial")
        self.assertEqual([f["company"] for f in result["facts"]], ["甲公司"])
        self.assertIn("120万元", result["answer"])
        self.assertNotIn("300", result["answer"])

    def test_unrelated_costs_cannot_be_used_as_revenue_and_profit(self):
        question = "营业收入与净利润相差多少万元？"
        source_rows = ["营业成本：120万元", "管理费用：100万元"]
        for rows, expected in ((source_rows, "error"),
                               (["营业收入：120万元", "净利润：100万元"], "answered")):
            fact = prediction("20", "万元", "营业收入与净利润相差", "")["facts"][0]
            fact["evidence"] = [{"ref": 3, "quote": line} for line in rows]
            fact["calculation"] = {"op": "subtract", "operands": [
                {"target": target, "value": value, "unit": "万元", "evidence": [citation]}
                for target, value, citation in zip(("营业收入", "净利润"), ("120", "100"), fact["evidence"])
            ]}
            result = answer({"facts": [fact], "missing": []}, query=question, body="\n".join(rows))
            self.assertEqual(result["status"], expected)

    def test_empty_context_due_to_budget_is_validation_failure(self):
        factory = Mock(side_effect=AssertionError("empty context must not create client"))
        ex = execution("", [{"code": "whole_evidence_char_budget"}])
        result = answer_from_evidence(QUERY, "fact", ex, client_factory=factory)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error"]["stage"], "context")
        factory.assert_not_called()

    def test_report_prefix_and_possessive_keep_explicit_company(self):
        for query in ("根据另一汽车2025年年报，营业收入是多少？", "另一汽车的营业收入是多少？",
                      "根据另一汽车2025年报，和示例公司相比营业收入是多少？"):
            with self.subTest(query=query):
                factory = Mock(side_effect=AssertionError("out-of-scope provider call"))
                ex = execution()
                ex["coverage"]["matched_companies"] = ["示例公司"] if "相比" in query else []
                result = answer_from_evidence(query, "fact", ex, client_factory=factory)
                self.assertEqual(result["status"], "not_found")
                factory.assert_not_called()

        client = Mock()
        client.generate_response.return_value = receipt(prediction())
        for query in ("根据示例公司2025年年报，营业收入是多少？", "示例公司的营业收入是多少？",
                      "营业收入是多少？"):
            with self.subTest(query=query):
                result = answer_from_evidence(query, "fact", execution(), client_factory=lambda: client)
                self.assertEqual(result["status"], "answered")

    def test_undated_company_short_names_and_registered_aliases(self):
        ex = execution()
        ex["coverage"].update(matched_companies=[], documents=[{
            "doc_id": "example", "companies": ["示例公司"], "aliases": ["示例", "示例公司", "XS"],
            "sources": ["report.pdf"],
        }])
        for name in ("青禾", "远景", "示例电子"):
            with self.subTest(company=name):
                factory = Mock()
                result = answer_from_evidence(f"{name}的营业收入是多少？", "fact", ex, client_factory=factory)
                self.assertEqual(result["status"], "not_found")
                self.assertFalse(result["references"])
                factory.assert_not_called()

        client = Mock()
        client.generate_response.return_value = receipt(prediction())
        for query in ("XS的营业收入是多少？", "示例的营业收入是多少？", "营业收入是多少？",
                      "营业收入的金额是多少？"):
            with self.subTest(query=query):
                result = answer_from_evidence(query, "fact", ex, client_factory=lambda: client)
                self.assertEqual(result["status"], "answered")
                self.assertIn("120万元", result["answer"])

        child = execution(BODY.replace("示例公司", "示例电子有限公司"))
        factory = Mock()
        result = answer_from_evidence("示例的营业收入是多少？", "fact", child, client_factory=factory)
        self.assertEqual(result["status"], "not_found")
        factory.assert_not_called()

        no_owner = execution("营业收入：120万元")
        result = answer_from_evidence("青禾的营业收入是多少？", "fact", no_owner, client_factory=factory)
        self.assertEqual(result["status"], "not_found")
        factory.assert_not_called()

    def test_possessive_financial_scope_does_not_become_company(self):
        source = "来源公司：示例公司\n前五名供应商合计采购金额：120万元"
        payload = prediction(target="前五名供应商合计采购金额", period="")
        payload["facts"][0]["evidence"] = [{"ref": 3, "quote": source.splitlines()[1]}]
        result = answer(payload, query="前五名供应商的合计采购金额是多少？", body=source)
        self.assertEqual(result["status"], "answered")
        self.assertIn("120万元", result["answer"])

    def test_plain_possessive_metric_uses_a_disclosed_label(self):
        for target, value, unit in (("应收账款", "120", "万元"), ("毛利率", "12", "%")):
            with self.subTest(metric=target):
                line = f"2025年{target}为{value}{unit}"
                source = "来源公司：示例公司\n指标期间：2025年度\n" + line
                payload = prediction(value, unit, target, "2025年度")
                payload["facts"][0]["evidence"] = [{"ref": 3, "quote": line}]
                for query in (f"{target}是多少？", f"{target}的数值是多少？"):
                    result = answer(payload, query=query, body=source)
                    self.assertEqual(result["status"], "answered")
                    self.assertIn(value + unit, result["answer"])

    def test_prose_period_and_metric_belong_to_the_cited_value(self):
        for query, body, target, year, value, unit, expected in (
            ("示例公司2025年营业收入是多少？", "2025年营业收入为120万元，2024年营业收入为85万元。",
             "营业收入", "2025年", "85", "万元", "error"),
            ("示例公司2024年营业收入是多少？", "2025年营业收入为120万元较2024年85万元。",
             "营业收入", "2024年", "120", "万元", "error"),
            ("示例公司2025年营业收入是多少？", "2025年营业收入为120万元，2024年营业收入为85万元。",
             "营业收入", "2025年", "120", "万元", "answered"),
            ("示例公司2025年营业收入是多少？", "2025年营业收入为120万元的说法不实。",
             "营业收入", "2025年", "120", "万元", "error"),
            ("示例公司2025年净利润是多少？", "2025年扣除非经常性损益后的净利润为85万元。",
             "净利润", "2025年", "85", "万元", "error"),
            ("示例公司2025年营业收入是多少？", "来源公司：示例电子有限公司\n2025年营业收入为85万元。",
             "营业收入", "2025年", "85", "万元", "not_found"),
            ("欧洲总部在哪个国家？", "本集团欧洲总部落户匈牙利，东南亚总部位于泰国。",
             "欧洲总部", "", "泰国", "", "error"),
        ):
            with self.subTest(body=body, value=value):
                data = prediction(value, unit, target, year)
                data["facts"][0]["evidence"] = [{"ref": 3, "quote": body}]
                actual = answer(data, query=query, body=body)
                self.assertEqual(actual["status"], expected)

    @unittest.skipUnless(importlib.util.find_spec("streamlit"), "Streamlit AppTest required")
    def test_page_and_generation_cli_agree_on_actual_answer(self):
        from streamlit.testing.v1 import AppTest
        from test_daily_entry import fixture_index, FakeRoutedRetriever
        from financial_report_rag.retrieval.index_identity import read_index_identity

        identity = read_index_identity(fixture_index(marker="answer-parity")[0])
        query = "供应商占比是多少？"
        payload = {"status": "answered", "facts": [{"label": "供应商占比", "period": "", "value": "1.15",
                                                       "unit": "%", "ref": 1, "quote": "供应商占比1.15%"}],
                   "calculations": [], "analysis": [], "missing": []}
        with patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": identity["index_dir"],
                                     "DEEPSEEK_API_KEY": "unused-fixture", "FINANCIAL_RAG_ANSWER_ENGINE": "",
                                     "FINANCIAL_RAG_QUERY_LOG_DIR": identity["index_dir"] + "/receipts"}), \
             patch("financial_report_rag.retrieval.routed_retriever.RoutedRetriever", FakeRoutedRetriever), \
             patch("financial_report_rag.generation.llm_client.OpenAIChatClient.generate_response",
                   return_value=receipt(payload)) as provider:
            page = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=30).run()
            page.text_area[0].set_value(query)
            page.checkbox(key="retrieval_only").uncheck()
            page.button(key="run_answer").click().run()
            self.assertFalse(page.exception)
            ui = page.session_state["last_demo_result"]
            from scripts.generation import generate_answers as cli
            out = Path(identity["index_dir"]) / "cli.jsonl"
            with patch.object(sys, "argv", ["generate_answers.py", "--query", query, "--output", str(out),
                                            "--max-requests", "1"]):
                cli.main()
            row = json.loads(out.read_text())
            self.assertEqual(row["status"], "answered")
            self.assertIn("### 原文事实", row["answer"])
            for field in ("status", "answer", "facts", "calculations", "analysis", "missing",
                          "scope", "references", "messages", "usage"):
                self.assertEqual(ui[field], row[field], field)
            self.assertEqual(provider.call_count, 2)
