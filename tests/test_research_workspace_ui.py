"""Streamlit report lifecycle against nine generated annual filings, with no live model."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from test_stage2_financial_dag import BYD, CHANGAN, SAIC, fixture


APP = Path(__file__).resolve().parents[1] / "demo" / "app.py"


class ResearchWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(TemporaryDirectory())).resolve()
        cls.identity = fixture(root)
        cls.enterClassContext(patch.dict(os.environ, {
            "FINANCIAL_RAG_INDEX_DIR": str(cls.identity["kb_root"]),
            "FINANCIAL_RAG_SESSION_DB": str(root / "sessions.sqlite"),
            "DEEPSEEK_API_KEY": "offline-test",
        }))

    def setUp(self):
        client = self.enterContext(patch("financial_report_rag.analysis.narrator.OpenAIChatClient"))
        self.generate = client.return_value.generate_response
        self.generate.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"claims": []}'))])
        self.ui = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertFalse(self.ui.exception)
        self.assertEqual(self.ui.selectbox(key="analysis_mode").value, "calc_plus_evidence")
        self.generate.assert_not_called()

    def submit(self):
        self.ui.button(key="run_analysis").click().run()
        self.assertFalse(self.ui.exception)
        result = self.ui.session_state["analysis_result"]
        self.assertIn(result["status"], ("partial", "completed"))
        self.assertEqual(result["kb_version_id"], self.identity["kb_version_id"])
        self.assertGreaterEqual(len(self.ui.tabs[1].download_button), 2)
        return result

    def assert_cleared(self):
        self.assertFalse(self.ui.exception)
        self.assertIsNone(self.ui.session_state.get("analysis_result"))
        self.assertFalse(self.ui.tabs[1].download_button)

    def test_shorter_disclosure_window_replaces_metrics_signals_and_sources(self):
        self.ui.selectbox(key="analysis_company").set_value(CHANGAN).run()
        self.ui.selectbox(key="analysis_start").set_value(2023)
        self.ui.selectbox(key="analysis_end").set_value(2025)
        full = self.submit()
        self.assertEqual(full["request_resolved"]["periods"], [2023, 2024, 2025])
        self.assertIn("增利不增现", {s["title"] for s in full["diagnostic_signals"]})
        self.assertTrue(any(r.get("period") == 2025 for r in full["references"]))

        # All fixture reports are filed on April 1 of the following year.
        self.ui.text_input(key="as_of_date").set_value("2025-03-31").run()
        self.assert_cleared()
        limited = self.submit()
        self.assertEqual(limited["as_of_date"], "2025-03-31")
        self.assertEqual(limited["request_resolved"]["periods"], [2023])
        self.assertEqual({m["period"] for m in limited["computed_metrics"]}, {2023})
        self.assertFalse(limited["diagnostic_signals"])
        tab = self.ui.tabs[1]
        for row in (*tab.html, *tab.markdown, *tab.text):
            self.assertNotIn("增利不增现", row.value)
        self.assertEqual({r["doc_id"] for r in limited["references"]},
                         set(limited["request_resolved"]["allowed_doc_ids"]))
        self.assertTrue(all(f["filing_date"] <= limited["as_of_date"] for f in limited["disclosed_facts"]))
        self.generate.assert_not_called()

    def test_issuer_scope_and_mode_are_bound_to_the_report(self):
        self.ui.selectbox(key="analysis_company").set_value(SAIC).run()
        self.ui.selectbox(key="analysis_start").set_value(2023)
        self.ui.selectbox(key="analysis_end").set_value(2024)
        first = self.submit()
        self.assertEqual(first["request_resolved"]["company"], SAIC)
        self.assertEqual(first["request_resolved"]["periods"], [2023, 2024])
        self.assertEqual(first["request_resolved"]["statement_scope"], "consolidated")
        self.ui.selectbox(key="analysis_company").set_value(BYD).run()
        self.assert_cleared()
        self.ui.selectbox(key="analysis_scope").set_value("parent")
        self.ui.selectbox(key="analysis_mode").set_value("calc_only")
        second = self.submit()
        self.assertEqual(second["request_resolved"]["company"], BYD)
        self.assertEqual({f["statement_scope"] for f in second["disclosed_facts"]}, {"parent"})
        self.assertEqual(second["trace_summary"]["retrieval_calls"], 0)
        self.assertFalse({r["doc_id"] for r in first["references"]} &
                         {r["doc_id"] for r in second["references"]})
        self.ui.selectbox(key="analysis_mode").set_value("calc_plus_evidence").run()
        self.assert_cleared()
        self.generate.assert_not_called()

    def test_unmatched_question_cannot_reuse_the_previous_report(self):
        self.ui.segmented_control(key="analysis_input").set_value("输入问题").run()
        query = self.ui.text_input(key="analysis_query")
        query.set_value("帮我看看比亚迪近三年赚钱和回款质量咋样").run()
        result = self.submit()
        self.assertEqual(result["request_resolved"]["company"], BYD)
        self.ui.text_input(key="analysis_query").set_value("对比比亚迪和上汽集团盈利与回款质量").run()
        self.assert_cleared()
        self.ui.button(key="run_analysis").click().run()
        self.assert_cleared()
        self.generate.assert_not_called()

    def test_model_runs_only_on_explicit_submit_even_after_a_rerun(self):
        self.ui.selectbox(key="analysis_mode").set_value("full_generation").run()
        self.generate.assert_not_called()
        result = self.submit()
        calls = self.generate.call_count
        self.assertGreater(calls, 0)
        self.assertEqual(result["trace_summary"]["llm_calls"], calls)
        self.ui.run()
        self.assertFalse(self.ui.exception)
        self.assertEqual(self.ui.session_state["analysis_result"], result)
        self.ui.text_input(key="as_of_date").set_value("2025-03-31").run()
        self.assert_cleared()
        self.assertEqual(self.generate.call_count, calls)

    def test_preview_is_local_only_and_invalid_years_disable_submission(self):
        preview = self.ui.session_state["analysis_result"]
        self.assertEqual(preview["execution_mode"], "calc_only")
        self.assertEqual(preview["trace_summary"]["retrieval_calls"], 0)
        self.ui.selectbox(key="analysis_start").set_value(2025)
        self.ui.selectbox(key="analysis_end").set_value(2023).run()
        self.assertTrue(self.ui.button(key="run_analysis").disabled)
        self.assert_cleared()
        self.generate.assert_not_called()

    def test_input_switch_replaces_controls_and_clears_old_exports(self):
        for mode in ("输入问题", "选择条件", "输入问题"):
            self.ui.segmented_control(key="analysis_input").set_value(mode).run()
            tab = self.ui.tabs[1]
            self.assertEqual(sum(field.key == "analysis_mode" for field in tab.selectbox), 1)
            self.assertEqual(sum(field.key == "run_analysis" for field in tab.button), 1)
            self.assertEqual(any(field.key == "analysis_company" for field in tab.selectbox), mode == "选择条件")
            self.assertEqual(any(field.key == "analysis_query" for field in tab.text_input), mode == "输入问题")
            self.assert_cleared()

    def report_html(self):
        return "".join(row.value for row in self.ui.tabs[1].html)

    def check_panels(self):
        for template, title in (("dupont_roe_analysis", "连环替代贡献拆解"),
                                ("peer_comparison", "横向对比矩阵")):
            self.ui.segmented_control(key="analysis_template").set_value(template).run()
            self.assert_cleared()
            self.assertNotIn("rr-summary", self.report_html())
            self.assertNotIn("report-evidence", self.report_html())
            self.ui.text_input(key="as_of_date").set_value("").run()
            if template == "peer_comparison":
                self.assertEqual(set(self.ui.multiselect(key="analysis_companies").value), {BYD, SAIC, CHANGAN})
            result = self.submit()
            self.assertEqual(result["template_id"], template)
            self.assertEqual(result["execution_mode"], "calc_only")
            self.assertIn(title, self.report_html())
            self.assertIn("物理页", self.report_html())
            self.assertIn("2025 年", self.report_html())
            self.ui.text_input(key="as_of_date").set_value("2025-04-01").run()
            self.assert_cleared()
            self.assertNotIn(title, self.report_html())
            self.assertNotIn("物理页", self.report_html())
            limited = self.submit()
            self.assertEqual(limited["request_resolved"]["periods"], [2023, 2024])
            self.assertNotIn("2025 年 ·", self.report_html().split("跨公司可比性提示")[0])
            self.assertNotIn("2025 年数据", self.report_html())
            self.assertIn(title, self.report_html())
        self.ui.multiselect(key="analysis_companies").set_value([BYD]).run()
        self.assert_cleared()
        self.assertTrue(self.ui.button(key="run_analysis").disabled)
        self.ui.multiselect(key="analysis_companies").set_value([BYD, SAIC]).run()
        self.assertEqual(set(self.submit()["request_resolved"]["companies"]), {BYD, SAIC})
        self.ui.selectbox(key="analysis_start").set_value(2024).run()
        self.assert_cleared()
        self.submit()
        self.ui.segmented_control(key="analysis_template").set_value("profitability_cashflow_quality").run()
        self.assert_cleared()
        self.assertNotIn("横向对比矩阵", self.report_html())
        self.assertNotIn("物理页", self.report_html())
        self.ui.segmented_control(key="analysis_input").set_value("输入问题").run()
        for question, template in (("上汽近两年杜邦分析", "dupont_roe_analysis"),
                                   ("库内车企近两年横向对比", "peer_comparison")):
            self.ui.text_input(key="analysis_query").set_value(question).run()
            self.assert_cleared()
            self.assertEqual(self.submit()["template_id"], template)
        self.generate.assert_not_called()

    def test_local_panels(self):
        self.check_panels()

    def test_api_panels(self):
        from contextlib import nullcontext
        from fastapi.testclient import TestClient
        from financial_report_rag.service.api import create_app

        root = Path(self.identity["kb_root"]).parent
        # AppTest reruns every tab for the entire sequence in seconds.
        app = create_app(index_dir=self.identity["kb_root"], api_token="offline", rate_limit_per_minute=300,
                         ops_db=root / "ops.sqlite", session_db=root / "api-sessions.sqlite")
        with TestClient(app, base_url="http://127.0.0.1:8000") as client, patch.dict(
                os.environ, FINANCIAL_RAG_API_TOKEN="offline", FINANCIAL_RAG_API_URL="http://127.0.0.1:8000"), \
                patch("httpx.Client", return_value=nullcontext(client)):
            self.ui.selectbox(key="qa_transport").select("FastAPI 服务").run()
            self.assert_cleared()
            self.check_panels()
