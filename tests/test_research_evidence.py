"""Presentation safety and traceability of the research evidence panel."""
from copy import deepcopy
from html import escape
import unittest

from demo.research.evidence import evidence_html
from financial_report_rag.analysis import AnalysisResult, AuditedClaim
from financial_report_rag.analysis.signals import CAVEAT


def report(*claims, **extra):
    return AnalysisResult(template_id="profitability_cashflow_quality", execution_mode="calc_plus_evidence",
                          status="partial", kb_version_id="example", as_of_date=None, request_resolved={},
                          audited_claims=claims, **extra).to_dict()


class ResearchEvidenceTests(unittest.TestCase):
    def test_disclosure_comparison_column_and_untrusted_text(self):
        quote = '<script>alert("x")</script> & 1 < 2'
        ref = dict(ref_id="资料1", source="/private/issuer/2024.pdf", pages=[145], observation_id="oa",
                   table_title="合并利润表", row_label="营业成本", col_header="2023年（经重述）", quote=quote)
        prose = dict(ref_id="资料2", source=r"C:\private\issuer\notes.pdf", pages=[10, 11], period=2024,
                     dimensions=["cashflow_wc"], section="MD&A", text=quote)
        fact = dict(observation_id="oa", period_end="2023-12-31", unit="千元")
        claim = AuditedClaim("C1", "disclosed_fact", "营业成本 490398945000人民币元", "公司", (2023,),
                             citations=(ref,))
        attrib = AuditedClaim("C2", "llm_inference", quote, "公司", (2024,), citations=(prose,))
        data = report(claim, attrib, disclosed_facts=[fact], references=[ref, prose])
        original = deepcopy(data)
        page = evidence_html(data)
        self.assertEqual(data, original)
        self.assertNotIn("private", page)
        self.assertNotIn("<script>", page)
        self.assertEqual(page.count(escape(quote)), 3)
        for text in ("合并利润表", "营业成本", "2023年（经重述）", "千元", "物理页 145", "2024.pdf",
                     "管理层讨论与分析", "物理页 10、11", "notes.pdf", "2024 年报"):
            self.assertIn(text, page)

    def test_numeric_precision_exclusions_and_diagnostic_basis(self):
        basis = "主表估算 Δ[inventory]；不含空白辅助项:receivables_financing；不含未列示辅助项:notes_receivable"
        metric = dict(node_id="n1", label="营运资本现金影响", computed_value="-123456789012345.70",
                      metric_code="working_capital_cash_impact", unit="人民币元")
        calc = AuditedClaim("C1", "computed_metric", "营运资本现金影响 -123456789012345.70人民币元", "公司",
                            (2025,), ("n1",), basis_spec=basis)
        signal = AuditedClaim("C2", "deterministic_signal", "现金流承压。" + CAVEAT, "公司", (2024, 2025),
                              ("n1",), basis_spec="working_capital_cash_impact < 0")
        page = evidence_html(report(calc, signal, computed_metrics=[metric], dag_execution_receipt={"dag_nodes": [metric]}))
        self.assertIn("-123,456,789,012,345.70 人民币元", page)
        self.assertIn(basis, page)
        self.assertIn("不含空白辅助项 · 应收款项融资", page)
        self.assertIn("不含未列示辅助项 · 应收票据", page)
        self.assertIn("营运资本现金影响 &lt; 0", page)
        self.assertEqual(page.count(CAVEAT), 1)

    def test_unconfirmed_years_keep_individual_citations_and_refusal_has_no_old_values(self):
        issues = [AuditedClaim(f"C{i}", "unconfirmed", "残差仍未核实。", "公司", (year,),
                               citations=({"ref_id": f"资料{i}"},)) for i, year in enumerate((2024, 2025), 1)]
        full = evidence_html(report(*issues))
        self.assertEqual(full.count("残差仍未核实。"), 1)
        for marker in ("2024", "2025", "资料1", "资料2"):
            self.assertIn(marker, full)
        refused = evidence_html(report(coverage_gaps=[dict(message="年报不可用")]))
        self.assertNotIn("资料1", refused)
        self.assertNotIn("残差仍未核实。", refused)
        self.assertIn("年报不可用", refused)
        self.assertIn("本次未启用模型归因", refused)
