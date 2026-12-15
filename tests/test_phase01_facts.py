"""Offline extraction, issuer binding, disclosure and financial type contracts."""
from collections import defaultdict
from datetime import date
from decimal import Decimal
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from financial_report_rag.facts import fact_executor
from financial_report_rag.facts.derived_formulas import build_derived_plan

from financial_report_rag.data.company_identity import CompanyDirectory
from financial_report_rag.facts import fact_extractor as extract
from financial_report_rag.facts.dag_executor import _check_values
from financial_report_rag.facts.dag_ir import DAGNode
from financial_report_rag.facts.derived_formulas import FormulaBuilder, add_formula
from financial_report_rag.facts.fact_executor import _pick_observation, _time_context
from financial_report_rag.facts.query_plan import build_query_plan
from financial_report_rag.facts.type_checker import validate_dag_plan
from financial_report_rag.retrieval.evidence_evaluator import _external_subject, extract_broad_slots
from test_stage2_financial_dag import BYD, SAIC, fixture, graph, lookup


class PhaseTests(unittest.TestCase):
    def test_subject_and_units(self):
        docs = [dict(companies=[BYD], aliases=["比亚迪"])]
        self.assertEqual(CompanyDirectory(docs).match_query("比亚迪最近三年营业收入").companies, (BYD,))
        self.assertEqual(build_query_plan("比亚迪2023年营业收入是多少元？", documents=docs).metrics, ("revenue",))
        for issuer in ("比亚迪", "宁德时代", "特斯拉", "长城汽车"):
            for query in (f"假设今天是2025年4月1日，{issuer}2023年营业收入是多少？",
                          f"假设今天是2025年4月1日，{issuer}2024年营收是多少",
                          f"假如当前是2025年4月1日，{issuer}2024年营收是多少",
                          f"请分析{issuer}近三年营业收入",
                          f"若目前为2025-04-01，请帮我核查{issuer}过去3年营业收入",
                          f"帮我检查{issuer}最近三年营业收入"):
                token = _external_subject(*extract_broad_slots(query), {"company_match_status": "unknown"},
                                          docs, [], None)
                self.assertEqual(token, None if issuer == "比亚迪" else issuer)

    def test_continuation_and_split_negative(self):
        header = []
        table = extract._Table("consolidated", "合并现金流量表", "现金流量表")
        def rows(text):
            return list(extract._rows(dict(text=text, pages=[1]), None, {}, table, date(2024, 1, 1),
                                      date(2024, 12, 31), None, header))
        rows("| 项目 | 2024年 | | 2023年 |")
        for caption in ("筹资活动(使用)/产生的现金流量净额", "投资活动使用的现金流量净额"):
            row, = rows(f"| {caption} | (129 082 282 , , | ) | 32 |")
            self.assertEqual(list(map(extract._number, row[4])), [-129082282, 32])
        for prefix in ("", "归属于母公司"):
            self.assertIsNotNone(extract.canonical_metric_label(prefix + "所有者权益（或股东权益）合计"))
        self.assertEqual(extract._column_period("上年年末余额", date(2023, 1, 1), date(2023, 12, 31),
                                                True)[1], date(2022, 12, 31))

    def test_disclosure_and_absence(self):
        docs = [dict(company=SAIC, doc_id=str(y), source="a.pdf", filing_date=f"{y+1}-04-30",
                     report_period=dict(start=f"{y}-01-01", end=f"{y}-12-31")) for y in (2023, 2024)]
        data = defaultdict(list)
        def pick(day):
            return _pick_observation(data, *_time_context(docs, day, None), SAIC, 2023, "operating_cost",
                                     "consolidated", "营业成本")
        self.assertEqual(pick(None)[1]["code"], "missing_observation")
        rows = data[SAIC, 2023, "operating_cost"]
        for i, role in enumerate(("primary_period", "comparative_period")):
            rows.append(dict(doc_id=str(2023+i), period_start="2023-01-01", period_end="2023-12-31",
                             period_type="annual", metric_code="operating_cost", metric_label_raw="营业成本",
                             statement_scope="consolidated", source_role=role, report_version="original",
                             filing_date=docs[i]["filing_date"], verification_status="verified", col_header="2023年",
                             table_title="利润表", normalized_value_yuan=str(90+i), currency="CNY", physical_page=1,
                             col_index=i, observation_id=str(i), chunk_id="t", row_label="营业成本", raw_row_quote="x"))
        for day, expected in (("2025-03-01", "90"), ("2025-04-01", "90"), ("2025-05-01", "91")):
            item, gap = pick(day)
            self.assertIsNone(gap)
            self.assertEqual(item["normalized_value_yuan"], expected)
            self.assertEqual(item.get("differs_from_original", False), expected == "91")
        for status in ("not_listed_on_statement", "blank_cell"):
            rows[0].update(verification_status=status, normalized_value_yuan=None)
            self.assertEqual(pick("2025-03-01")[1]["code"], status)

    def test_stock_change(self):
        end = lookup("e", "inventory")
        change = DAGNode("c", "STOCK_CHANGE", ("e", "s"))
        def check(start):
            return validate_dag_plan(graph(end, start, change))
        t = check(lookup("s", "inventory", 2023)).types["c"]
        self.assertEqual((t.temporal_kind, t.period_start, t.period_end), ("flow", "2024-01-01", "2024-12-31"))
        for kwargs in (dict(company=SAIC), dict(scope="parent"), dict(accounting_standard="IFRS"),
                       dict(knowledge_as_of="2024-01-01"), dict(basis_spec="other")):
            self.assertFalse(check(lookup("s", "inventory", 2023, **kwargs)).valid)
        for code, year in (("inventory", 2022), ("inventory", 2025), ("accounts_payable", 2023)):
            self.assertFalse(check(lookup("s", code, year)).valid)

    def test_days_and_cash_guards(self):
        b = FormulaBuilder()
        for name in ("ocf_to_net_profit", "ocf_to_revenue", "gross_profit", "net_margin", "dso", "wc_cash_impact"):
            b.outputs.append(add_formula(b, BYD, 2024, "consolidated", name, unlisted=("notes_receivable",)))
        report = validate_dag_plan(b.finish("trend_calc", None))
        self.assertTrue(report.valid, report.error_code)
        basis = report.types[b.outputs[-1]].basis_spec
        self.assertNotIn("notes_receivable", basis.split("；")[0])
        self.assertIn("不含未列示辅助项:notes_receivable", basis)
        self.assertEqual(report.types[b.outputs[-2]].dimension, "days")
        days = DAGNode("d", "DAYS_FROM_TURNOVER", ("r",))
        self.assertFalse(validate_dag_plan(graph(lookup("r"), days)).valid)
        for v in (Decimal(-1), Decimal(0)):
            with self.assertRaisesRegex(ValueError, "non_positive_denominator"):
                _check_values(days, v)
            with self.assertRaisesRegex(ValueError, "non_positive_denominator"):
                _check_values(b.nodes[2], Decimal(1), v)
        _check_values(DAGNode("d", "DIVIDE"), Decimal(1), Decimal(-1))

    def test_unlisted_requires_complete_physical_statement(self):
        class Page:
            def __init__(self, text):
                self.text = text

            def get_text(self):
                return self.text

        group = {m: dict(verification_status="verified", observation_id=m, physical_page=1)
                 for m in extract._FAMILY["资产负债表"] if m != "notes_receivable"}
        pdf = [Page("流动资产 应收账款")]
        row, = extract._unlisted(group, pdf)
        self.assertEqual(row["verification_status"], "not_listed_on_statement")
        self.assertIsNone(row["normalized_value_yuan"])
        self.assertFalse(list(extract._unlisted(group, [Page("流动资产 应收票据")])))
        group.pop("total_equity")
        self.assertFalse(list(extract._unlisted(group, pdf)))

    def test_hybrid_profit_ratio_is_not_turnover(self):
        avg = DAGNode("a", "AVG_BALANCE", ("s", "e"))
        ratio = DAGNode("r", "DIVIDE", ("n", "a"), {"basis_spec": "avg_balance_arithmetic"})
        days = DAGNode("d", "DAYS_FROM_TURNOVER", ("r",))
        plan = graph(lookup("s", "inventory", 2023), lookup("e", "inventory"), lookup("n", "net_profit"),
                     avg, ratio, days)
        self.assertEqual(validate_dag_plan(plan).error_code, "invalid_turnover")


class ComponentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        identity = fixture(Path(temp.name).resolve())
        cls.path = identity["financial_facts_path"]
        cls.context = dict(kb_version_id=identity["kb_version_id"],
                           documents=json.loads((Path(identity["snapshot_dir"]) / "catalog.json").read_text()))

    def calculate(self, metric, statuses):
        read = fact_executor._observations

        def observations(*args):
            for row in read(*args):
                status = statuses.get(int(row["period_end"][:4])) if row["metric_code"] == metric else None
                if status == "missing_observation":
                    continue
                if status:
                    row.update(verification_status=status, raw_value=None, normalized_value_yuan=None)
                yield row

        with patch.object(fact_executor, "_observations", observations):
            plan = build_derived_plan(self.path, **self.context, company=BYD, year=2024,
                                      formulas=("wc_cash_impact", "receivables_turnover", "dso"))
            result = fact_executor.execute_plan(self.path, plan, **self.context)
        return [n for n in result["dag_nodes"] if n["is_output"]]

    def test_two_empty_optional_endpoints(self):
        for prior in ("blank_cell", "not_listed_on_statement"):
            outputs = self.calculate("receivables_financing", {2023: prior, 2024: "blank_cell"})
            self.assertEqual(len(outputs), 3)
            for node in outputs:
                self.assertEqual(node["status"], "verified")
                self.assertIn("accounts_receivable", node["basis_spec"])
                self.assertIn("空白辅助项:receivables_financing", node["basis_spec"])
                self.assertNotIn("receivables_financing", node["basis_spec"].split("；")[0])

    def test_one_sided_or_missing_never_omitted(self):
        for year in (2023, 2024):
            for status in ("blank_cell", "missing_observation"):
                for metric in ("accounts_receivable", "inventory", "accounts_payable", "receivables_financing"):
                    outputs = self.calculate(metric, {year: status})
                    self.assertEqual(len(outputs), 3)
                    for node in outputs:
                        if metric in ("accounts_receivable", "receivables_financing") or "估算" in node["label"]:
                            self.assertEqual(node["status"], "rejected")
                            self.assertIsNone(node["computed_value"])
        for metric in ("accounts_receivable", "inventory", "accounts_payable"):
            outputs = self.calculate(metric, {2023: "blank_cell", 2024: "blank_cell"})
            self.assertTrue(any(n["status"] == "rejected" and "估算" in n["label"] for n in outputs))
