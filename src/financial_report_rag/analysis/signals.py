"""Verified DAG values only. All differences and ratios are plan outputs."""
import operator
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from types import MappingProxyType

from .schema import DiagnosticSignal

DEFAULT_THRESHOLDS = MappingProxyType({
    "cash_conversion": Decimal("0.80"),
    "margin_compression_pp": Decimal("-1.0"),
    "outpace_pp": Decimal("10"),
    "wc_drain_ratio": Decimal("0.30"),
})
CAVEAT = "仅为研究线索，不构成财务造假或必然恶化定论。"


def resolve_thresholds(overrides):
    if not isinstance(overrides, Mapping) or overrides.keys() - DEFAULT_THRESHOLDS.keys():
        raise ValueError("未知规则阈值")
    try:
        values = {**DEFAULT_THRESHOLDS, **{k: Decimal(str(v)) for k, v in overrides.items()}}
    except InvalidOperation as exc:
        raise ValueError("阈值须为十进制数") from exc
    if any(not v.is_finite() or (v > 0 if k == "margin_compression_pp" else v < 0)
           for k, v in values.items()):
        raise ValueError("规则阈值方向或范围无效")
    return values


def evaluate_signals(company, annual, nodes, thresholds):
    signals, skipped = [], []

    def check(key, category, title, terms, years):
        ids = tuple(row[name] for name, _, _ in terms)
        missing = [i for i in ids if nodes[i]["status"] != "verified" or nodes[i]["unrounded_value"] is None]
        if missing:
            skipped.append(dict(code="rule_skipped", signal_id=key, periods=years, node_ids=missing,
                                message=f"{title}所需节点未核实，跳过判断"))
            return
        values = {name: nodes[row[name]]["unrounded_value"] for name, _, _ in terms}
        if all(comparisons[op](Decimal(values[name]), limit) for name, op, limit in terms):
            expression = " AND ".join(f"{name} {op} {limit}" for name, op, limit in terms)
            signals.append(DiagnosticSignal(key, category, "watch", company, years, title,
                                            expression, ids, values, CAVEAT))

    comparisons = {">": operator.gt, "<": operator.lt, ">=": operator.ge, "<=": operator.le}
    for year, row in annual.items():
        check("sustained_low_cash_conversion", "cash_quality", "净现比偏弱",
              (("net_profit", ">", 0), ("ocf_to_net_profit", "<", thresholds["cash_conversion"])), (year,))
        pair = (year - 1, year)
        check("wc_cash_drain", "working_capital", "主表估算营运资本净占用显著拖累现金流",
              (("working_capital_cash_impact", "<", 0), ("ocf_minus_net_profit", "<", 0),
               ("wc_drain_ratio", ">=", thresholds["wc_drain_ratio"])), pair)
        if year - 1 not in annual:
            continue
        check("revenue_up_profit_down", "divergence", "增收不增利",
              (("revenue_yoy", ">", 0), ("net_profit_diff", "<", 0)), pair)
        check("profit_up_ocf_down", "divergence", "增利不增现",
              (("net_profit_diff", ">", 0), ("operating_cash_flow_diff", "<", 0)), pair)
        for name, title in (("gross_margin_pp", "毛利率收窄"), ("net_margin_pp", "净利率收窄")):
            check("margin_compression", "profitability", title,
                  ((name, "<=", thresholds["margin_compression_pp"]),), pair)
        for code, key, title in (("accounts_receivable", "receivables", "应收账款"), ("inventory", "inventory", "存货")):
            check(key + "_outpace_revenue", "working_capital", title + "增速显著快于营收",
                  ((code + "_spread_pp", ">=", thresholds["outpace_pp"]), (code + "_diff", ">", 0)), pair)
    return signals, skipped
