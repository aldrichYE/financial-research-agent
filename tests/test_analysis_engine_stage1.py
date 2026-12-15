"""Offline integration over a managed KB of generated annual reports."""
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from financial_report_rag.analysis import AnalysisEngine, AnalysisRequest, AuditedClaim, render_markdown
from financial_report_rag.analysis.templates.profitability_cashflow import TEMPLATE_ID, RESIDUAL
from financial_report_rag.facts import fact_executor
from financial_report_rag.facts.dag_executor import execute_dag
from test_stage2_financial_dag import BYD, SAIC, fixture


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.identity = fixture(Path(temp.name))
        cls.engine = AnalysisEngine(cls.identity["kb_root"])
        cls.request = AnalysisRequest(TEMPLATE_ID, (BYD,), (2024, 2025))

    def analyze(self, **kwargs):
        return self.engine.run(replace(self.request, **kwargs))

    def with_rows(self, edit, **kwargs):
        read = fact_executor._observations

        def edited(*args):
            rows = read(*args)
            edit(rows)
            return rows

        with patch.object(fact_executor, "_observations", edited):
            return self.analyze(**kwargs)

    def test_complete_lineage_and_serialization(self):
        with patch("financial_report_rag.analysis.engine.execute_dag", wraps=execute_dag) as execute:
            r = self.analyze(kb_version=self.identity["kb_version_id"])
        execute.assert_called_once()
        self.assertEqual(r.status, "completed", r.coverage_gaps)
        self.assertEqual(json.loads(json.dumps(r.to_dict()))["schema"], "financial.analysis_result.v1")
        nodes = {n["node_id"]: n for n in r.dag_execution_receipt["dag_nodes"]}
        values = {}
        for metric in r.computed_metrics:
            n = nodes[metric["node_id"]]
            self.assertEqual(n["status"], "verified")
            self.assertTrue(n["input_node_ids"])
            self.assertEqual(n["unrounded_value"], metric["unrounded_value"])
            self.assertEqual(n["computed_value"], metric["computed_value"])
            values[metric["period"], metric["metric_code"]] = n["computed_value"]
        self.assertEqual(values[2024, "gross_profit"], "480")
        self.assertEqual(values[2024, "ocf_minus_net_profit"], "-132")
        self.assertEqual(values[2024, RESIDUAL], "-132")
        for code in ("gross_margin", "net_margin", "ocf_to_net_profit", "ocf_to_revenue", "dso", "dio", "dpo",
                     "receivables_turnover", "inventory_turnover", "payables_turnover", "working_capital_cash_impact",
                     "gross_margin_pp", "net_margin_pp", "inventory_yoy", "net_profit_diff", "revenue_yoy"):
            self.assertIn((2025, code), values)
        self.assertIn("折旧摊销", render_markdown(r))
        refs = {ref["ref_id"]: ref for ref in r.references}
        for claim in r.audited_claims:
            self.assertTrue(claim.node_ids)
            self.assertTrue(claim.observation_ids)
            self.assertEqual([refs[c["ref_id"]]["observation_id"] for c in claim.citations],
                             list(claim.observation_ids))
        with self.assertRaises(TypeError):
            r.computed_metrics[0]["computed_value"] = "0"
        with self.assertRaises(ValueError):
            AuditedClaim("c", "invalid", "", BYD, ())

    def test_divergence_and_thresholds(self):
        for owner, expected in ((BYD, "profit_up_ocf_down"), (SAIC, "revenue_up_profit_down")):
            r = self.analyze(companies=(owner,), periods=(2023, 2024))
            self.assertIn(expected, {s.signal_id for s in r.diagnostic_signals})
        r = self.analyze(rule_thresholds={"cash_conversion": "0.1"})
        self.assertNotIn("sustained_low_cash_conversion", {s.signal_id for s in r.diagnostic_signals})
        for overrides in ({"cash_conversion": "NaN"}, {"unregistered": "0"}):
            self.assertEqual(self.analyze(rule_thresholds=overrides).status, "refused")

    def test_other_signals_and_unrounded_triggers(self):
        def increase(rows):
            for row in rows:
                if row["period_end"] == "2024-12-31" and row["metric_code"] in ("accounts_receivable", "inventory"):
                    row.update(normalized_value_yuan="100", raw_value="100")
        r = self.with_rows(increase, periods=(2023, 2024))
        self.assertTrue({"wc_cash_drain", "sustained_low_cash_conversion", "inventory_outpace_revenue",
                         "receivables_outpace_revenue"} <= {s.signal_id for s in r.diagnostic_signals})
        nodes = {n["node_id"]: n for n in r.dag_execution_receipt["dag_nodes"]}
        for signal in r.diagnostic_signals:
            self.assertIn("仅为研究线索", signal.caveat)
            self.assertEqual(tuple(signal.trigger_values.values()),
                             tuple(nodes[i]["unrounded_value"] for i in signal.evidence_node_ids))
        other = self.analyze(companies=(SAIC,), periods=(2023, 2024))
        self.assertIn("margin_compression", {s.signal_id for s in other.diagnostic_signals})

    def test_missing_inputs_and_negative_base(self):
        def edit(rows):
            for row in rows:
                if row["metric_code"] == "net_profit" and row["period_end"] == "2024-12-31":
                    row.update(normalized_value_yuan="-20", raw_value="-20")
                if row["metric_code"] == "inventory" and row["period_end"] == "2025-12-31":
                    row.update(verification_status="blank_cell", normalized_value_yuan=None)
        r = self.with_rows(edit)
        self.assertEqual(r.status, "partial")
        self.assertTrue({"blank_cell", "non_positive_base", "non_positive_denominator"}
                        <= {g["code"] for g in r.coverage_gaps})
        self.assertIn("220", [m["computed_value"] for m in r.computed_metrics if m["metric_code"] == "net_profit_diff"])
        skipped = {i["signal_id"] for i in r.unconfirmed_items if i["code"] == "rule_skipped"}
        self.assertTrue({"inventory_outpace_revenue", "sustained_low_cash_conversion"} <= skipped)
        self.assertFalse(skipped.intersection(s.signal_id for s in r.diagnostic_signals))
        self.assertFalse(any(m["period"] == 2025 and m["metric_code"] in ("dio", RESIDUAL, "net_profit_yoy")
                             for m in r.computed_metrics))

    def test_restatement(self):
        def restate(rows):
            revenue = {r["period_end"]: r for r in rows
                       if r["metric_code"] == "revenue" and r["statement_scope"] == "consolidated"}
            if revenue:
                rows.append(dict(revenue["2024-12-31"], doc_id=revenue["2025-12-31"]["doc_id"],
                                 observation_id="comparison", source_role="comparative_period",
                                 normalized_value_yuan="1199", raw_value="1199"))
        r = self.with_rows(restate)
        notice, = [g for g in r.coverage_gaps if g["code"] == "restatement_notice"]
        self.assertEqual(notice["original_value_yuan"], "1200")
        self.assertTrue(notice["original_observation_id"])
        self.assertIn("原因未确认", render_markdown(r))

    def test_dates_and_missing_opening(self):
        for day, status, years in (("2025-03-31", "refused", ()), ("2025-04-01", "partial", (2024,)),
                                   ("2026-04-01", "completed", (2024, 2025))):
            r = self.analyze(as_of_date=day)
            self.assertEqual((r.status, r.request_resolved["periods"]), (status, years))
            self.assertTrue(all(f["filing_date"] <= day for f in r.disclosed_facts))
            self.assertEqual(len(r.request_resolved["excluded_reports"]), 2 - len(years))
        r = self.analyze(periods=None)
        self.assertEqual(r.status, "partial")
        self.assertNotIn("dso", {m["metric_code"] for m in r.computed_metrics if m["period"] == 2023})
        self.assertIn("dso", {m["metric_code"] for m in r.computed_metrics if m["period"] == 2024})
        sparse = self.analyze(periods=(2023, 2025))
        self.assertFalse(any(m["op"] == "YOY" for m in sparse.computed_metrics))

    def test_scope_refusals_and_no_generation(self):
        r = self.analyze(statement_scope="parent")
        self.assertEqual(r.status, "partial")
        self.assertEqual({f["statement_scope"] for f in r.disclosed_facts}, {"parent"})
        for args in (dict(companies=("库外公司",)), dict(companies=(BYD, SAIC)), dict(statement_scope="both"),
                     dict(periods=(2099,)), dict(template_id="missing"), dict(as_of_date="2025-02-30"),
                     dict(execution_mode="invalid")):
            self.assertEqual(self.analyze(**args).status, "refused")
        hook = Mock(side_effect=AssertionError("unexpected call"))
        result = AnalysisEngine(self.identity["kb_root"], evidence_collector=hook, narrator=hook).run(self.request)
        hook.assert_not_called()
        self.assertEqual(result.trace_summary["llm_calls"], 0)

    def test_optional_absence_requires_both_endpoints(self):
        def blank(rows):
            for row in rows:
                if row["metric_code"] == "notes_receivable" and row["period_end"] != "2025-12-31":
                    status = "blank_cell" if row["period_end"] == "2024-12-31" else "not_listed_on_statement"
                    row.update(verification_status=status, normalized_value_yuan=None, raw_value="")
        r = self.with_rows(blank)
        self.assertEqual(r.status, "partial")
        self.assertEqual([f["period_end"] for f in r.disclosed_facts if f["metric_code"] == "notes_receivable"],
                         ["2025-12-31"])
        dso, = [m for m in r.computed_metrics if m["metric_code"] == "dso"]
        self.assertEqual(dso["period"], 2024)
        self.assertIn("未列示/空白", dso["basis_spec"])
        self.assertIn("blank_cell", {g["code"] for g in r.coverage_gaps})

    def test_threshold_uses_unrounded_dag_output(self):
        # The 2024 ratio rounds to 0.2666666667, above this threshold.
        r = self.analyze(rule_thresholds={"cash_conversion": "0.26666666668"})
        low, = [s for s in r.diagnostic_signals if s.signal_id == "sustained_low_cash_conversion"]
        self.assertEqual(low.periods, (2024,))
        self.assertTrue(low.trigger_values["ocf_to_net_profit"].startswith("0.266666666666"))
        exact = self.analyze(periods=(2023,))
        self.assertNotIn("sustained_low_cash_conversion", {s.signal_id for s in exact.diagnostic_signals})

    def test_cli_with_pinned_version(self):
        import subprocess
        import sys

        with TemporaryDirectory() as output:
            root = Path(__file__).resolve().parents[1]
            out = Path(output)
            subprocess.run([sys.executable, str(root / "scripts/analysis/run_analysis.py"),
                            "--index-dir", self.identity["kb_root"], "--kb-version", self.identity["kb_version_id"],
                            "--company", BYD, "--periods", "2024,2025", "--template", TEMPLATE_ID,
                            "--as-of-date", "2025-04-01", "--scope", "consolidated", "--execution-mode", "calc_only",
                            "--output-json", str(out / "result.json"), "--output-md", str(out / "result.md")],
                           check=True, cwd=out)
            result = json.loads((out / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["request_resolved"]["periods"], [2024])
            self.assertIn("[资料1]", (out / "result.md").read_text(encoding="utf-8"))
