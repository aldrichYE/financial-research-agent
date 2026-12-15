"""Offline integration using governed annual PDFs and controlled cell variations."""
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from financial_report_rag.analysis import AnalysisEngine, AnalysisRequest, render_markdown
from financial_report_rag.facts import fact_executor
from financial_report_rag.facts.dag_executor import execute_dag
from financial_report_rag.facts.derived_formulas import DUPONT_FACTORS, EFFECTS, build_derived_plan
from financial_report_rag.facts.type_checker import validate_dag_plan
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from test_stage2_financial_dag import OWNERS, annual_pdf

A, B, C = OWNERS
DUPONT = "dupont_roe_analysis"
PEER = "peer_comparison"


class PanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        kb = KnowledgeBase(Path(tmp.name) / "kb")
        kb.init(vector_backend="bm25")
        for i, owner in enumerate(OWNERS):
            for year in (2023, 2024, 2025):
                pdf = Path(tmp.name) / f"annual-{i}-{year}.pdf"
                annual_pdf(pdf, owner, year)
                job = kb.add(pdf, filing_date=f"{year + 1}-04-0{i + 1}")
                if job["status"] != "published":
                    raise AssertionError(job)
        forbidden = Mock(side_effect=AssertionError("offline only"))
        cls.engine = AnalysisEngine(kb.root, narrator=forbidden, evidence_collector=forbidden)

    def analyze(self, template=DUPONT, companies=(A,), periods=(2024, 2025), edit=None, **opts):
        request = AnalysisRequest(template, companies, periods, **opts)
        read = fact_executor._observations

        def edited(*args):
            rows = read(*args)
            if edit:
                edit(rows)
            return rows

        with patch.object(fact_executor, "_observations", edited):
            return self.engine.run(request)

    def test_exact_substitution_and_lineage(self):
        with patch("financial_report_rag.analysis.engine.execute_dag", wraps=execute_dag) as run:
            result = self.analyze()
        run.assert_called_once()
        self.assertEqual(result.status, "completed", result.coverage_gaps)
        self.assertIn("顺序敏感性", render_markdown(result))
        rows = {y: {m["metric_code"]: m for m in result.computed_metrics if m["period"] == y}
                for y in (2024, 2025)}
        factors = []
        for row in rows.values():
            m, t, l = (Fraction(row[k]["exact_value"]) for k in DUPONT_FACTORS)
            factors.append((m, t, l))
            self.assertEqual(m * t * l, Fraction(row["roe"]["exact_value"]))
            self.assertEqual(row["roe"]["unrounded_value"], row["dupont_roe_product"]["unrounded_value"])
        (m0, t0, l0), (m, t, l) = factors
        expected = ((m - m0) * t0 * l0, m * (t - t0) * l0, m * t * (l - l0))
        for code, value in zip(EFFECTS, expected, strict=True):
            self.assertEqual(Fraction(row[code]["exact_value"]), value)
            self.assertEqual(row[code]["unit"], "个百分点")
        self.assertEqual(row["dupont_effect_sum_pp"]["op"], "ADD")
        with localcontext() as ctx:
            ctx.prec = 220
            self.assertEqual(Decimal(row["dupont_effect_sum_pp"]["unrounded_value"])
                             - Decimal(row["roe_pp"]["unrounded_value"]), 0)
        self.assertEqual(sum(expected), -5)

    def test_shared_formula_graph(self):
        names = (*DUPONT_FACTORS, "roe", *EFFECTS, "dupont_effect_sum_pp", "roe_pp")
        plan = build_derived_plan(None, kb_version_id="offline", documents=[], company=A, year=2025,
                                  formulas=names)
        report = validate_dag_plan(plan)
        self.assertTrue(report.valid, report.error_code)
        self.assertEqual(len(plan.output_node_ids), len(names))
        for key in plan.output_node_ids[4:]:
            self.assertEqual(report.types[key].dimension, "percentage_point")
        codes = {n.params["metric_code"] for n in plan.nodes if n.op == "FACT_LOOKUP"}
        self.assertEqual(codes, {"net_profit_attributable", "revenue", "total_assets", "equity_attributable"})

    def test_driver_signals(self):
        for profit, revenue, equity, expected in (
                (600, 1500, 900, {"margin_driven"}),
                (120, 1500, 900, {"turnover_driven", "efficiency_drag", "leverage_masking_profit_drop"}),
                (120, 2000, 100, {"leverage_driven", "leverage_masking_profit_drop"})):
            def edit(rows):
                changes = dict(net_profit_attributable=profit, revenue=revenue, equity_attributable=equity)
                for r in rows:
                    if r["period_end"] == "2025-12-31" and r["metric_code"] in changes:
                        value = str(changes[r["metric_code"]])
                        r.update(normalized_value_yuan=value, raw_value=value)

            result = self.analyze(edit=edit)
            self.assertTrue({"dupont_" + x for x in expected} <= {s.signal_id for s in result.diagnostic_signals})
            self.assertTrue(all(s.caveat for s in result.diagnostic_signals))

    def test_nonpositive_balances_and_nonadjacent_years(self):
        def zero(rows):
            for r in rows:
                if r["metric_code"] in ("total_assets", "equity_attributable"):
                    r.update(normalized_value_yuan="0", raw_value="0")

        result = self.analyze(edit=zero)
        self.assertEqual(sum(g["code"] == "non_positive_denominator" for g in result.coverage_gaps), 4)
        self.assertFalse(result.diagnostic_signals)
        sparse = self.analyze(periods=(2023, 2025))
        self.assertFalse(any(m["metric_code"].endswith("_pp") for m in sparse.computed_metrics))

    def test_matrix_ties_and_unrounded_rank(self):
        def edit(rows):
            for r in rows:
                if r["company"] == B and r["metric_code"] == "net_profit_attributable":
                    r.update(normalized_value_yuan="120.001", raw_value="120.001")

        with patch("financial_report_rag.analysis.engine.execute_dag", wraps=execute_dag) as run:
            result = self.analyze(PEER, ("ALL_COVERED",), edit=edit)
        run.assert_called_once()
        self.assertEqual(result.status, "completed", result.coverage_gaps)
        self.assertEqual(len(result.comparison_matrix), 38)
        self.assertEqual(len({r["dimension"] for r in result.comparison_matrix}), 6)
        self.assertIn("横向对比矩阵", render_markdown(result.to_dict()))
        self.assertTrue(result.diagnostic_signals)
        self.assertTrue(all(s.caveat for s in result.diagnostic_signals))
        for r in result.rankings:
            self.assertEqual({e["company"] for e in r["entries"]}, set(OWNERS))
            if r["metric_code"] == "roe":
                self.assertEqual(r["entries"][0]["company"], B)
                self.assertEqual(len({e["computed_value"] for e in r["entries"]}), 1)
                self.assertEqual([e["rank"] for e in r["entries"]], [1, 2, 2])

    def test_cutoff(self):
        result = self.analyze(PEER, ("ALL_COVERED",), (2023, 2024, 2025), as_of_date="2025-04-01")
        self.assertEqual(result.status, "partial")
        self.assertTrue(all(f["filing_date"] <= "2025-04-01" for f in result.disclosed_facts))
        for r in result.rankings:
            owners = {e["company"] for e in r["entries"]}
            if r["period"] == 2023 and r["metric_code"] == "revenue":
                self.assertEqual(owners, set(OWNERS))
            if r["period"] >= 2024:
                self.assertEqual(owners, {A} if r["period"] == 2024 else set())
        self.assertEqual({g["company"] for g in result.coverage_gaps if g["period"] == 2024}, {B, C})
        self.assertFalse(any(s.periods == (2024,) for s in result.diagnostic_signals))

    def test_notices_and_one_sided_blank(self):
        def edit(rows):
            for r in rows:
                status = {(A, "notes_receivable"): "not_listed_on_statement",
                          (B, "receivables_financing"): "blank_cell"}.get((r["company"], r["metric_code"]))
                if status and r["period_end"] != "2025-12-31":
                    r.update(verification_status=status, normalized_value_yuan=None, raw_value="")
            rev = {r["period_end"]: r for r in rows if r["company"] == A and r["metric_code"] == "revenue"
                   and r["statement_scope"] == "consolidated"}
            if rev:
                rows.append(dict(rev["2024-12-31"], doc_id=rev["2025-12-31"]["doc_id"],
                                 observation_id="comparison", source_role="comparative_period",
                                 normalized_value_yuan="1199", raw_value="1199"))

        result = self.analyze(PEER, OWNERS, edit=edit)
        notes = " ".join(n["message"] for n in result.comparability_notices)
        for text in ("未列示辅助项:notes_receivable", "空白辅助项:receivables_financing", "原因未确认", "未含资本化"):
            self.assertIn(text, notes)
        self.assertEqual([set(r["cells"]) for r in result.comparison_matrix if r["metric_code"] == "dso"],
                         [set(OWNERS), {C}])

    def test_refusals(self):
        for companies in ((A,), (A, A), (A, "库外公司")):
            self.assertEqual(self.analyze(PEER, companies).status, "refused")
        for template, owners in ((DUPONT, (A,)), (PEER, (A, B))):
            for opts in (dict(statement_scope="parent"), dict(execution_mode="full_generation")):
                self.assertEqual(self.analyze(template, owners, **opts).status, "refused")
