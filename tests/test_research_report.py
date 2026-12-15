"""Financial presentation uses the engine's period set, units, and supported facts."""
from copy import deepcopy
import unittest

from demo.research.report import overview_html


def payload():
    return dict(status="completed", request_resolved=dict(periods=[2024, 2025], requested_periods=[2024, 2025]),
                disclosed_facts=[dict(metric_code=key, normalized_value_yuan=value, period_end=year + "-12-31")
                                 for key, value, year in [
                                     ("revenue", "234567890123", "2025"),
                                     ("revenue", "9200000000", "2023"),
                                     ("operating_cash_flow", "-156000000", "2025"),
                                     ("net_profit", "400000000", "2024"),
                                     ("net_profit", "0", "2025")]],
                computed_metrics=[dict(period=2025, metric_code="revenue_yoy", computed_value="4.62")],
                diagnostic_signals=[], coverage_gaps=[])


class ResearchReportTests(unittest.TestCase):
    def test_money_rounding_missing_ratio_losses_and_opening_balances(self):
        data = payload()
        original = deepcopy(data)
        html = overview_html(data)
        self.assertIn("2,345.68", html)
        self.assertIn("+4.62%", html)
        self.assertIn("operating_cash_flow loss", html)
        self.assertIn("-1.56", html)
        self.assertIn("0.00", html)
        self.assertIn("<strong>—</strong>", html)
        self.assertNotIn("2023", html)
        self.assertEqual(data, original)

    def test_single_period_exclusions_and_safe_signals(self):
        data = payload()
        data["request_resolved"]["periods"] = [2024]
        data.update(status="partial", diagnostic_signals=[
            dict(periods=[2024], category="cash_quality", title="<b>核查</b>"),
            dict(periods=[2025], category="cash_quality", title="旧信号")])
        html = overview_html(data)
        self.assertIn("2025 年报", html)
        self.assertIn("已排除", html)
        self.assertNotIn("2025 年 ·", html)
        self.assertNotIn("旧信号", html)
        self.assertNotIn("-1.56", html)
        self.assertNotIn('class="spark"', html)
        self.assertIn("&lt;b&gt;", html)
        self.assertNotIn("<b>核查", html)

    def test_failure_shows_only_the_reason(self):
        data = payload()
        data.update(status="refused", coverage_gaps=[dict(message="公司不在库内 <x>")])
        html = overview_html(data)
        self.assertIn("公司不在库内 &lt;x&gt;", html)
        self.assertNotIn("营业收入", html)

    def test_dupont_renders_ledger_effects_and_signal(self):
        data = payload()
        data.update(template_id="dupont_roe_analysis", computed_metrics=[
            dict(period=2025, metric_code=code, computed_value=value, unit="个百分点")
            for code, value in (("dupont_margin_effect_pp", "-3.210"), ("dupont_turnover_effect_pp", "1.07"))],
            diagnostic_signals=[dict(periods=[2024, 2025], category="dupont", title="周转拖累")])
        html = overview_html(data)
        for text in ("顺序敏感性", "归母净利率", "权益乘数", "周转拖累", "-3.210个百分点", "negative", "positive"):
            self.assertIn(text, html)

    def test_peer_preserves_ranks_gaps_and_basis_notices(self):
        data = payload()
        data["request_resolved"]["companies"] = ["甲", "乙"]
        data.update(template_id="peer_comparison", comparison_matrix=[
            dict(period=2025, dimension="盈利能力", metric_code="roe", label="ROE",
                 cells={"甲": dict(computed_value="3.14", unit="%")})],
            rankings=[dict(period=2025, metric_code="roe", entries=[dict(company="甲", rank=1)])],
            comparability_notices=[dict(metric_code="dso", message="辅助项构成差异"),
                                   dict(message="营业成本比较列与原报不同"), dict(message="未含资本化")],
            coverage_gaps=[dict(period=2025, code="excluded_report", message="乙已排除")])
        html = overview_html(data)
        for text in ("第 1 名", "<td>—</td>", "DSO", "辅助项构成差异", "营业成本比较列", "未含资本化",
                     "2025 年 · 乙已排除", "3.14%"):
            self.assertIn(text, html)
