"""Offline compatibility and single-operation boundaries for annual facts."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import unittest

from financial_report_rag.facts import answer_path, fact_executor, fact_extractor, metric_registry as registry
from financial_report_rag.facts import query_plan
from financial_report_rag.facts.query_plan import ALL_COVERED, FinancialQueryPlan, FormulaSpec, build_query_plan
from financial_report_rag.graph import schema
from financial_report_rag.retrieval import query_rewrite


ROOT = Path(__file__).resolve().parents[1]
BYD = "比亚迪股份有限公司"
SAIC = "上海汽车集团股份有限公司"
CHANGAN = "重庆长安汽车股份有限公司"
DOCUMENTS = [{"company": company} for company in (BYD, SAIC, CHANGAN)]


class RegistryTests(unittest.TestCase):
    def test_import_without_retrieval_preload(self):
        result = subprocess.run(
            [sys.executable, "-B", "-c", "import financial_report_rag.facts.query_plan"],
            cwd=ROOT / "src", capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_registry_coverage_and_exports(self):
        codes = registry.METRIC_CODES
        flow, stock = registry.FLOW_METRIC_CODES, registry.STOCK_METRIC_CODES
        self.assertEqual((len(codes), len(flow), len(stock)), (28, 13, 15))
        self.assertEqual(flow | stock, codes)
        self.assertTrue(flow.isdisjoint(stock))
        self.assertEqual(stock, registry.STATEMENT_FAMILY_METRICS["资产负债表"])
        self.assertEqual(set(fact_extractor.METRIC_LABELS.values()), codes)
        self.assertEqual(set(answer_path._METRIC_ALIAS), codes)
        for code, spec in registry.METRIC_SPECS.items():
            self.assertIn(code, fact_extractor._FAMILY[spec.statement_family])
            self.assertEqual(query_plan._ALIASES[spec.canonical_label], code)
            self.assertIn(spec.canonical_label, answer_path._METRIC_ALIAS[code])
        for operands in registry.KNOWN_RATIOS.values():
            self.assertTrue(set(operands) <= codes)
        self.assertIs(fact_extractor.METRIC_LABELS, registry.EXTRACTOR_METRIC_LABELS)
        self.assertIs(fact_extractor.METRIC_CODES, codes)
        self.assertIs(fact_extractor._FAMILY, registry.STATEMENT_FAMILY_METRICS)
        self.assertIs(fact_executor._ANNUAL_STOCKS, stock)
        self.assertIs(answer_path._METRIC_ALIAS, registry.EXPLANATION_METRIC_ALIASES)
        self.assertIs(query_plan._ALIASES, registry.QUERY_METRIC_ALIASES)
        self.assertIs(query_plan._EXACT_LABELS, registry.EXACT_METRIC_LABELS)
        for consumer in (query_plan, query_rewrite):
            self.assertIs(consumer.METRIC_LABELS, registry.METRIC_LABELS)
            self.assertIs(consumer._KNOWN_RATIOS, registry.KNOWN_RATIOS)
            self.assertIs(consumer._MARKET, registry.MARKET_SCOPE_RE)
            self.assertIs(consumer._RANK, registry.RANK_INTENT_RE)
            self.assertIs(consumer._AMOUNT, registry.AMOUNT_FILTER_RE)

    def test_graph_schema_v1_frozen_values_and_order(self):
        self.assertIs(schema.CANONICAL_METRIC_LINEAGE, registry.GRAPH_CANONICAL_METRIC_LINEAGE)
        self.assertIs(schema.ACCOUNT_ALIASES, registry.GRAPH_ACCOUNT_ALIASES)
        # Ordered JSON of the two original dictionaries at develop@5cd28c89.
        for mapping, digest in (
            (schema.CANONICAL_METRIC_LINEAGE, "544316dcab838d66d03f02bd19127243cffe3e17ded9dbdd1937fc987d8066e4"),
            (schema.ACCOUNT_ALIASES, "9c5b7293bad1fa4ca99ea1ba5266fbb14e490299d024bf061eaeaf6af2066939"),
        ):
            self.assertEqual(sha256(json.dumps(mapping, ensure_ascii=False).encode()).hexdigest(), digest)
        self.assertTrue(all(isinstance(pair, tuple) for pair in schema.CANONICAL_METRIC_LINEAGE.values()))

    def test_explanations_bind_alias_to_its_own_metric(self):
        cases = (
            ("selling_expense", "销售费用增加主要系推广投入增加所致。", "admin_expense"),
            ("total_equity", "股东权益增加主要系本期盈利所致。", "equity_attributable"),
            ("investing_cash_flow", "投资活动现金流下降主要系设备投入增加所致。", "financing_cash_flow"),
            ("non_current_assets", "非流动资产增加主要系扩建所致。", "current_assets"),
            ("equity_attributable", "归母股东权益增加主要系本期盈利所致。", "total_equity"),
        )
        for metric, sentence, unrelated in cases:
            with self.subTest(metric=metric):
                target = {"allowed_doc_ids": ["doc"], "metrics": [metric], "metric_labels": []}
                proof = {"kind": "source_fact", "point": sentence, "refs": [1], "quotes": [sentence]}
                narrative = {"references": [{"ref_id": "资料1", "doc_id": "doc"}], "analysis": [proof]}
                self.assertEqual(answer_path._proven_explanations(target, narrative), [proof])
                target["metrics"] = [unrelated]
                self.assertEqual(answer_path._proven_explanations(target, narrative), [])


class PlanAuditTests(unittest.TestCase):
    def test_unsupported_questions_defer_in_full(self):
        for query in (
            "比亚迪2024年研发费用率同比增长多少？",
            "比亚迪2024年研发费用率相比2023年增长多少？",
            "比亚迪2024年研发费用率同比变化了多少个百分点？",
            "比亚迪2024年研发费用率相比2023年变化了多少个百分点？",
            "比亚迪2024年净利率同比增长多少？",
            "2024年库内车企研发费用率最高的是哪家？",
            "比亚迪2024年合并和母公司营业收入分别是多少？",
            "对比比亚迪和上汽2024年研发费用率和净利率。",
            "比亚迪2023至2025年研发费用率CAGR是多少？",
            "比亚迪2023至2024年净利率相差多少？",
            "比亚迪和上汽2024年净利率差异多少？",
            "比亚迪2024年净利润除以营业收入同比增长多少？",
            "比亚迪2023至2025年营业收入复合增长率和差额是多少？",
            "库内2023至2025年营业收入CAGR排名",
            "比亚迪2023至2025年营业收入同比和CAGR是多少？",
            "比亚迪2024年营业收入同比增长和差额是多少？",
            "库内2024年营业收入同比增长最高的是哪家？",
            "库内2023至2024年营业收入差额排名",
            "库内2024年净利率从高到低",
            "库内2024年营业收入大于100元和小于200元的公司",
        ):
            with self.subTest(query=query):
                self.assertIsNone(build_query_plan(query, documents=DOCUMENTS))

    def test_operation_guard_is_independent_of_unknown_word_rejection(self):
        for suffix in ("变化多少PP", "变化多少个百分点", "同比增长", "差额", "CAGR", "排名"):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                query_plan._operation("研发费用率" + suffix, ("rd_expense", "revenue"), {2023, 2024},
                                      FormulaSpec(numerator="rd_expense"))

    def test_single_step_plans(self):
        revenue = FormulaSpec(numerator="revenue", metric_labels={"revenue": "营业收入"})
        ratio = FormulaSpec(numerator="rd_expense", denominator="revenue")
        cases = [
            ("比亚迪2024年母公司营业收入是多少？",
             FinancialQueryPlan("lookup", (BYD,), ("revenue",), (2024,), "parent", formula_spec=revenue)),
            ("比亚迪2024年研发费用率是多少？",
             FinancialQueryPlan("trend_calc", (BYD,), ("rd_expense", "revenue"), (2024,),
                                operation="ratio", formula_spec=ratio)),
            ("上汽集团2024年营业收入同比增长多少？",
             FinancialQueryPlan("trend_calc", (SAIC,), ("revenue",), (2023, 2024),
                                operation="yoy", formula_spec=revenue)),
            ("比亚迪2023至2025年营业收入复合增长率是多少？",
             FinancialQueryPlan("trend_calc", (BYD,), ("revenue",), (2023, 2024, 2025), operation="cagr",
                                formula_spec=replace(revenue, start_period=2023, end_period=2025, n=2))),
            ("比亚迪2023至2024年营业收入相差多少？",
             FinancialQueryPlan("trend_calc", (BYD,), ("revenue",), (2023, 2024), operation="diff",
                                formula_spec=replace(revenue, absolute=True))),
            ("2024年库内车企营业收入从高到低排名",
             FinancialQueryPlan("screen_rank", (ALL_COVERED,), ("revenue",), (2024,),
                                operation="rank", formula_spec=revenue)),
            ("筛选库内2024年营业收入大于100元的公司",
             FinancialQueryPlan("screen_rank", (ALL_COVERED,), ("revenue",), (2024,), operation="filter",
                                formula_spec=replace(revenue, threshold="100", comparator="gt"))),
            ("比亚迪2024年研发费用率是多少？并结合年报原文说明研发费用变动原因。",
             FinancialQueryPlan("hybrid_explain", (BYD,), ("rd_expense", "revenue"), (2024,),
                                operation="ratio", formula_spec=ratio, needs_narrative_explanation=True)),
        ]
        for word, selection in (("最弱", "lowest"), ("最高", "highest")):
            cases.append((
                f"比较比亚迪和长安汽车2023至2024年营业收入增长，并解释表现{word}的一家营业收入变动原因。",
                FinancialQueryPlan("hybrid_explain", (BYD, CHANGAN), ("revenue",), (2023, 2024), operation="yoy",
                                   formula_spec=replace(revenue, narrative_selection=selection),
                                   needs_narrative_explanation=True),
            ))
        for query, expected in cases:
            with self.subTest(query=query):
                self.assertEqual(build_query_plan(query, documents=DOCUMENTS), expected)

    def test_frozen_group_b_planning_contract(self):
        dataset = ROOT / "data/eval/financial_dag_multistep_v1.jsonl"
        rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 22)
        self.assertEqual(len({row["question_id"] for row in rows}), len(rows))
        self.assertEqual(sum(row["category"] == "single_step_control" for row in rows), 3)
        for row in rows:
            with self.subTest(question_id=row["question_id"]):
                plan = build_query_plan(row["question"], documents=DOCUMENTS, as_of_date=row.get("as_of_date"))
                if row["category"] == "single_step_control":
                    self.assertIsNotNone(plan)
                    self.assertEqual(plan.operation, row["expected_behavior"])
                else:
                    self.assertEqual(row["expected_behavior"], "reject" if row["adversarial"] else "defer")
                    self.assertIsNone(plan)


if __name__ == "__main__":
    unittest.main()
