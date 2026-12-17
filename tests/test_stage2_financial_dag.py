"""Offline formal-entry regression over a managed, generated nine-report KB."""
from contextlib import closing
from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pymupdf

from financial_report_rag.facts import fact_executor
from financial_report_rag.facts.answer_path import run_fact_query
from financial_report_rag.facts.dag_executor import execute_dag
from financial_report_rag.facts.dag_ir import DAGNode, DAG_OPERATORS, FinancialDAGPlan
from financial_report_rag.facts.dag_planner import plan_dag_query
from financial_report_rag.facts.fact_store import connect_fact_store
from financial_report_rag.facts.metric_registry import METRIC_SPECS
from financial_report_rag.facts.type_checker import validate_dag_plan
from financial_report_rag.generation.answer_service import answer_question
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from financial_report_rag.pipeline_trace import PIPELINE_STAGES, current_trace_stages
from financial_report_rag.retrieval.index_identity import read_index_identity
from financial_report_rag.retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig
from test_v40_m1_fact_layer import BYD, SAIC, CHANGAN, offline_model


DATASET = Path(__file__).resolve().parents[1] / "data/eval/financial_dag_multistep_v1.jsonl"
CASES = {r["question_id"]: r for r in map(json.loads, DATASET.read_text().splitlines())}
OWNERS = (BYD, SAIC, CHANGAN)
REASONS = {"selling_expense": "销售费用增加主要系推广投入增加所致。",
           "net_profit": "净利润下降主要系材料成本上升所致。"}
TRAPS = dict(D15="temporal_kind_mismatch", D16="cutoff_conflict",
             D17="missing_required_period_for_avg_balance", D18="statement_scope_mismatch",
             D19="outside_universe_company")
# Independently calculated from the source amounts below, in question order (D10 sorted by issuer).
EXPECTED = dict(D01=[3], D02=[-5], D03=[60], D04=[60], D05=[50], D06=[40], D07=["0.8", "0.5", "1.2"],
                D08=[15], D09=[20], D10=[10, 8, 5], D11=[1200, 700], D12=[8, 15, 10, 8],
                D13=[20], D14=[50, -20], D20=[8], D21=[20], D22=[3000])


def amounts(company, year):
    i = year - 2023
    values = dict.fromkeys(METRIC_SPECS, 40)
    values.update(revenue=(1000, 1200, 1500)[i], operating_cost=(600, 720, 900)[i],
                  net_profit=(100, 96 if company == SAIC else 180, 200)[i],
                  net_profit_attributable=120, equity_attributable=(500, 700, 900)[i],
                  total_assets=(1000, 2000, 3000)[i], total_liabilities=(500, 900, 1200)[i],
                  total_equity=(500, 1100, 1800)[i],
                  rd_expense=(50, {BYD: 96, SAIC: 120, CHANGAN: 60}[company], 90)[i],
                  selling_expense=(40, 60, 90)[i], admin_expense=36, finance_expense=-12,
                  operating_cash_flow=(80, 48, 240)[i], investing_cash_flow=0)
    return values


def annual_pdf(path, company, year):
    values = amounts(company, year)
    with pymupdf.open() as pdf:
        for title in ("合并利润表", "合并资产负债表", "合并现金流量表", "母公司利润表"):
            page = pdf.new_page()
            def write(x, y, value):
                page.insert_text((x, y), str(value), fontname="china-s", fontsize=10)
            write(55, 90, f"{company} {year}年年度报告")
            write(55, 120, title)
            write(55, 145, "单位：人民币元")
            rows = [("项目", f"{year}年12月31日" if "负债" in title else f"{year}年度")]
            for code, spec in METRIC_SPECS.items():
                if title.endswith(spec.statement_family):
                    rows.append((spec.canonical_label, values[code] if title.startswith("合并") else 700))
            top, step = 165, 24
            for x in (55, 335, 565):
                page.draw_line((x, top), (x, top + step * len(rows)))
            for i in range(len(rows) + 1):
                y = top + i * step
                page.draw_line((55, y), (565, y))
                if i < len(rows):
                    write(62, y + 16, rows[i][0])
                    write(342, y + 16, rows[i][1])
        page = pdf.new_page()
        write(55, 100, "管理层讨论与分析")
        write(55, 130, "".join(REASONS.values()))
        pdf.save(path)


def fixture(directory):
    kb = KnowledgeBase(directory / "kb")
    kb.init(vector_backend="bm25")
    for i, owner in enumerate(OWNERS):
        for year in range(2023, 2026):
            path = directory / f"annual-{i}-{year}.pdf"
            annual_pdf(path, owner, year)
            job = kb.add(path, filing_date=f"{year + 1}-04-01")
            if job["status"] != "published":
                raise AssertionError(job)
    return read_index_identity(kb.root)


def ask(identity, question, mode="rules", *, cutoff=None, model=None):
    def search():
        return RoutedRetriever(RoutedRetrieverConfig(index_dir=identity["index_dir"],
                                                      retrieval_mode="bm25", rerank_mode="off"))
    client = Mock(return_value=model) if model else Mock(side_effect=AssertionError("no generation"))
    result, _ = answer_question(search, question, index_identity=identity, client_factory=client,
                                dry_run=model is None, as_of_date=cutoff, planner_mode=mode)
    if model is None:
        client.assert_not_called()
    return result


def lookup(key, code="revenue", year=2024, company=BYD, scope="consolidated", **params):
    return DAGNode(key, "FACT_LOOKUP", params=dict(company=company, period=year, metric_code=code,
                                                  statement_scope=scope, **params))


def graph(*nodes, outputs=None, **kw):
    return FinancialDAGPlan("rule_dag", "trend_calc", nodes, outputs or (nodes[-1].node_id,), **kw)


class StaticTests(unittest.TestCase):
    def test_fail_before_sql(self):
        a, b = lookup("a"), lookup("b", "total_assets")
        ratio = DAGNode("r", "RATIO", ("a", "a"))
        add = DAGNode("x", "ADD", ("a", "b"))
        cases = [
            (graph(a, a), "duplicate_node_id"),
            (graph(a, add), "dangling_input"),
            (graph(a, replace(add, inputs=("a", "x"))), "cycle"),
            (graph(a, replace(add, inputs=("a",))), "wrong_arity"),
            (graph(a, replace(add, op="EVAL")), "unknown_operator"),
            (graph(a, b, add), "temporal_kind_mismatch"),
            (graph(a, lookup("b", scope="parent"), add), "statement_scope_mismatch"),
            (graph(a, lookup("b", company=SAIC), add), "company_mismatch"),
            (graph(a, lookup("b", currency="USD"), add), "currency_mismatch"),
            (graph(a, lookup("b", year=2023), add), "period_mismatch"),
            (graph(a, ratio, replace(add, inputs=("a", "r"))), "dimension_mismatch"),
            (graph(a, b, replace(add, op="AVG_BALANCE")), "non_stock_avg_balance"),
            (graph(a, b, replace(add, op="PERCENTAGE_POINT")), "dimension_mismatch"),
            (graph(a, b, replace(add, op="RATIO")), "missing_basis_spec"),
            (graph(a, b, replace(add, op="RATIO", params={"basis_spec": "avg_equity_arithmetic"})),
             "missing_required_period_for_avg_balance"),
            (graph(a, as_of_date="2024-02-30"), "invalid_as_of_date"),
            (graph(lookup("a", knowledge_as_of="20240401")), "invalid_as_of_date"),
        ]
        with patch.object(fact_executor, "_observations") as sql:
            for plan, code in cases:
                with self.subTest(code=code):
                    self.assertEqual(validate_dag_plan(plan).error_code, code)
                    self.assertEqual(execute_dag(None, plan, kb_version_id="test", documents=[])["status"], "not_found")
            sql.assert_not_called()

    def test_ir_is_immutable_and_stable(self):
        a = lookup("a")
        with self.assertRaises(TypeError):
            a.params["company"] = "other"
        obj = graph(a).to_dict()
        self.assertEqual(json.loads(json.dumps(obj)), obj)
        self.assertEqual(obj["schema"], "financial.dag_plan.v1")
        self.assertEqual(validate_dag_plan(graph(a)).types["a"].period_start, "2024-01-01")

    def test_other_phrasings_and_unsupported_outer_operations(self):
        docs = [{"company": c} for c in OWNERS]
        for question in ("比亚迪2024年毛利率和净现比", "比亚迪2024年研发费用率和净利率合计",
                         "比亚迪2024年研发费用和营收合计占营业收入的比例", "上汽2025年ROE是多少？", "长安汽车2024年净利率和研发费用率的CAGR是多少？",
                         "比亚迪2024年研发费用率和净利率差额", "上汽2024年毛利率同比增长和差额"):
            self.assertEqual(plan_dag_query(question, documents=docs).status, "deferred")
        for q, op in [("上汽2025年管理费用率同比变化多少PP？", "PERCENTAGE_POINT"),
                      ("比亚迪2024年销售费用率同比增长多少？", "YOY"),
                      ("上汽2024年期间费用合计多少？", "ADD")]:
            plan = plan_dag_query(q, documents=docs).plan
            self.assertEqual(plan.nodes[-1].op, op)


class ManagedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory(prefix="financial-dag-")
        cls.addClassCleanup(temp.cleanup)
        cls.identity = fixture(Path(temp.name).resolve())
        cls.catalog = json.loads((Path(cls.identity["snapshot_dir"]) / "catalog.json").read_text())
        cls.path = cls.identity["financial_facts_path"]

    def execute(self, plan):
        return execute_dag(self.path, plan, kb_version_id=self.identity["kb_version_id"], documents=self.catalog)

    def test_fixture_all_registered_metrics(self):
        with closing(connect_fact_store(self.path)) as db:
            rows = db.execute("SELECT company,period_end,metric_code,normalized_value_yuan FROM fact_observations "
                              "WHERE statement_scope='consolidated' AND verification_status='verified'")
            cells = {(c, int(y[:4]), m): Decimal(v) for c, y, m, v in rows}
        expected = {(c, y, m): v for c in OWNERS for y in range(2023, 2026) for m, v in amounts(c, y).items()}
        self.assertEqual(cells, expected)

    def test_frozen_formal_answers_and_lineage(self):
        self.assertEqual(set(CASES), EXPECTED.keys() | TRAPS.keys())
        for key, case in CASES.items():
            with self.subTest(case=key):
                row = ask(self.identity, case["question"], cutoff=case.get("as_of_date"))
                self.assertIn("fact_layer", row, row.get("error"))
                layer = row["fact_layer"]
                self.assertEqual(layer["planner_mode"], "rules")
                self.assertEqual(tuple(current_trace_stages(row["pipeline_trace"])), PIPELINE_STAGES)
                self.assertEqual(row["pipeline_trace"]["fact_layer"]["dag_nodes"], layer["dag_nodes"])
                stages = current_trace_stages(row["pipeline_trace"])
                self.assertEqual(stages["prepare"]["output"]["type_check"], layer["type_check"])
                self.assertEqual(stages["answer"]["output"]["dag_nodes"], layer["dag_nodes"])
                if key in TRAPS:
                    self.assertEqual(row["status"], "not_found")
                    self.assertEqual(layer["type_check"]["error_code"], TRAPS[key])
                    self.assertFalse(row["facts"] or row["calculations"] or layer["dag_nodes"])
                    continue
                self.assertEqual(row["status"], "partial" if key in ("D13", "D14") else "answered", row["answer"])
                nodes = {n["node_id"]: n for n in layer["dag_nodes"]}
                outputs = [nodes[i] for i in layer["dag_plan"]["output_node_ids"]]
                self.assertEqual([Decimal(n["computed_value"]) for n in outputs], list(map(Decimal, EXPECTED[key])))
                sources = {r["observation_id"]: r for r in layer["observations_used"]}
                for node in nodes.values():
                    self.assertEqual(node["status"], "verified")
                    self.assertTrue(node["source_observation_ids"])
                    for oid in node["source_observation_ids"]:
                        cell = sources[oid]
                        ref = next(r for r in row["references"] if r.get("observation_id") == oid)
                        self.assertIn(f"[{ref['ref_id']}]", row["answer"])
                        self.assertTrue(cell["raw_row_quote"])
                        self.assertEqual(ref["pages"], [cell["physical_page"]])
                        with pymupdf.open(ref["source"]) as pdf:
                            page = "".join(pdf[cell["physical_page"] - 1].get_text().split())
                            self.assertIn(cell["metric_label_raw"], page)
                            self.assertIn(cell["raw_value"], page)
                if key in ("D01", "D02"):
                    self.assertEqual(outputs[0]["unit"], "个百分点")
                if key == "D07":
                    self.assertEqual(layer["ranking"][0]["period"], 2024)
                if key == "D09":
                    self.assertEqual(outputs[0]["basis_spec"], "avg_equity_arithmetic")
                    self.assertIn("avg_equity_arithmetic", row["answer"])
                if key == "D10":
                    self.assertEqual(layer["ranking"][0]["company"], SAIC)
                if key == "D11":
                    self.assertEqual([f["scope"] for f in row["facts"]], ["合并", "母公司"])
                if key == "D12":
                    self.assertEqual(len(sources), 6)
                if key in ("D13", "D14"):
                    self.assertEqual(layer["dual_engine"]["status"], "dry_run")

    def test_narrative_scope_verified_with_constructed_response(self):
        for key, metric, company, year in (("D13", "selling_expense", CHANGAN, 2025), ("D14", "net_profit", SAIC, 2024)):
            with self.subTest(case=key):
                result = ask(self.identity, CASES[key]["question"], model=offline_model(REASONS[metric]))
                layer = result["fact_layer"]
                self.assertEqual(layer["dual_engine"]["status"], "verified", result["answer"])
                self.assertEqual(layer["narrative_target"]["company"], company)
                self.assertEqual(layer["dual_engine"]["explanation_periods"], [year])
                self.assertEqual(layer["narrative_target"]["metrics"], [metric])
                self.assertEqual(result["analysis"][0]["point"], REASONS[metric])
                self.assertEqual(result["status"], "answered")
                self.assertEqual(len(layer["dual_engine"]["allowed_doc_ids"]), 1)

    def test_single_step_parity(self):
        for question in [CASES[k]["question"] for k in ("D20", "D21", "D22")] + [
                "比亚迪2024年母公司营业收入是多少？", "比亚迪2023至2025年营业收入复合增长率是多少？",
                "比亚迪2023至2024年营业收入相差多少？", "比亚迪和上汽2024年净利润差额",
                "2024年库内车企营业收入从高到低排名", "筛选库内2024年营业收入大于100元的公司",
                "比亚迪2024年研发费用率是多少？并结合年报原文说明研发费用变动原因。"]:
            with self.subTest(query=question):
                b, c = [run_fact_query(self.identity, question, "auto", planner_mode=m)
                        for m in ("legacy_single", "rules")]
                self.assertIsNotNone(b)
                for k in ("status", "plan", "observations_used", "calculations", "ranking", "narrative_target"):
                    self.assertEqual(b[k], c[k])

    def test_runtime_rejections_and_partial(self):
        plan = graph(lookup("a"), lookup("z", "investing_cash_flow"), lookup("neg", "finance_expense", 2023),
                     lookup("now", "finance_expense"), DAGNode("d", "DIVIDE", ("a", "z")),
                     DAGNode("y", "YOY", ("now", "neg")), DAGNode("c", "CAGR", ("neg", "now"), {"n": 1}),
                     outputs=("a", "d", "y", "c"))
        result = self.execute(plan)
        self.assertEqual(result["status"], "partial")
        self.assertEqual({n["node_id"]: n["error_code"] for n in result["dag_nodes"] if n["status"] == "rejected"},
                         {"d": "division_by_zero", "y": "non_positive_base", "c": "non_positive_base"})
        denied = self.execute(graph(lookup("a"), as_of_date="2025-03-31"))
        self.assertEqual(denied["dag_nodes"][0]["error_code"], "filing_cutoff")
        self.assertEqual(denied["status"], "not_found")
        question = CASES["D09"]["question"].replace("2024", "2023")
        result = run_fact_query(self.identity, question, "auto")
        self.assertEqual(result["status"], "not_found")
        self.assertEqual(len(result["observations_used"]), 2)
        self.assertEqual([r["status"] for r in result["calculations"]], ["rejected", "rejected"])
        self.assertTrue(result["dag_nodes"][-1]["missing_inputs"])

    def test_ties_and_node_reuse(self):
        with patch.object(fact_executor, "_pick_observation", wraps=fact_executor._pick_observation) as pick:
            run_fact_query(self.identity, CASES["D12"]["question"], "auto")
            self.assertEqual(pick.call_count, 6)
        tied = run_fact_query(self.identity, "2023年库内车企净利率最高的是哪家？", "auto")
        self.assertEqual([r["rank"] for r in tied["ranking"]], [1, 1, 1])

    def test_all_ops_including_non_topological_multi_step(self):
        plan = graph(DAGNode("m", "MULTIPLY", ("a", "r")), lookup("a"), lookup("b", "rd_expense"),
                     DAGNode("r", "DIVIDE", ("b", "a")), outputs=("m",))
        result = self.execute(plan)
        self.assertEqual(result["dag_nodes"][-1]["computed_value"], "96")
        executed = {n["op"] for n in result["dag_nodes"]}
        for key in ("D01", "D05", "D06", "D08", "D09"):
            executed.update(n["op"] for n in run_fact_query(self.identity, CASES[key]["question"], "auto")["dag_nodes"])
        cagr = run_fact_query(self.identity, "比亚迪2023至2025年营业收入CAGR是多少？", "auto")
        self.assertEqual(cagr["calculations"][0]["computed_value"], "22.47")
        from financial_report_rag.facts.derived_formulas import build_derived_plan
        plan = build_derived_plan(self.path, documents=self.catalog, kb_version_id=self.identity["kb_version_id"],
                                  company=BYD, year=2024, formulas=("wc_cash_impact", "dso", "dio", "dpo"))
        derived = self.execute(plan)
        self.assertFalse(derived["coverage_gaps"])
        outputs = [n for n in derived["dag_nodes"] if n["is_output"]]
        self.assertEqual({n["label"]: Decimal(n["computed_value"]) for n in outputs},
                         {"DSO": Decimal("36.50"), "DIO": Decimal("20.28"), "DPO": Decimal("40.56"),
                          "营运资本现金影响（主表估算）": 0})
        wc = next(n for n in outputs if "估算" in n["label"])
        self.assertEqual(len(wc["source_observation_ids"]), 14)
        executed.update(n["op"] for n in derived["dag_nodes"])
        self.assertEqual(executed | {cagr["dag_nodes"][-1]["op"]}, DAG_OPERATORS)

    def test_governance_and_cell_validation(self):
        plan = graph(lookup("a"))
        cell = self.execute(plan)["observations_used"][0]
        for status, code in (("blank_cell", "blank_cell"), ("verified", "observation_conflict")):
            rows = [{**cell, "verification_status": status, "normalized_value_yuan": None if status == "blank_cell" else "999"}]
            if status == "verified":
                rows.append(cell)
            with patch.object(fact_executor, "_observations", return_value=rows):
                result = self.execute(plan)
            self.assertFalse(result["observations_used"])
            self.assertEqual(result["dag_nodes"][0]["error_code"], code)
        adjusted = {**cell, "report_version": "restated", "observation_id": "adjusted", "raw_value": "999",
                    "normalized_value_yuan": "999", "raw_row_quote": "营业收入 999"}
        with patch.object(fact_executor, "_observations", return_value=[cell, adjusted]):
            self.assertEqual(self.execute(plan)["dag_nodes"][0]["computed_value"], "999")

    def test_cache_mode_and_exact_plan_partition(self):
        from financial_report_rag.facts.exact_cache import VerifiedFactCache
        def query(key, mode="rules"):
            return run_fact_query(self.identity, CASES[key]["question"], "auto", planner_mode=mode,
                                  cache_namespace=("stateless", None, None))["exact_cache"]["status"]
        with patch("financial_report_rag.facts.answer_path.FACT_CACHE", VerifiedFactCache()), \
                patch("financial_report_rag.facts.answer_path.fact_cache_enabled", return_value=True):
            self.assertEqual(query("D20"), "miss")
            self.assertEqual(query("D20", "legacy_single"), "miss")
            self.assertEqual(query("D20"), "hit")
            self.assertEqual(query("D01"), "miss")
            self.assertEqual(query("D03"), "miss")
            self.assertEqual(query("D04"), "hit")

    def test_no_early_rounding(self):
        # (40 / 1200) vs (40 / 1000) is -16.67%, not -16.75% from 3.33 / 4.
        plan = graph(lookup("a"), lookup("b", "operating_profit"),
                     lookup("c", year=2023), lookup("d", "operating_profit", 2023),
                     DAGNode("r", "RATIO", ("b", "a")), DAGNode("s", "RATIO", ("d", "c")),
                     DAGNode("y", "YOY", ("r", "s")))
        result = self.execute(plan)
        self.assertEqual(result["dag_nodes"][-1]["computed_value"], "-16.67")
        self.assertEqual(len(result["dag_nodes"][-1]["source_observation_ids"]), 4)
