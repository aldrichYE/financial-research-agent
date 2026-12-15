"""One plan for all selected annual periods, including any required opening balances."""
from ...facts.derived_formulas import (
    DAYS, PAYABLES, RECEIVABLES, FormulaBuilder, add_formula, working_capital_exclusions,
)
from ...facts.metric_registry import EXACT_METRIC_LABELS, METRIC_LABELS
from ..signals import evaluate_signals, resolve_thresholds

TEMPLATE_ID = "profitability_cashflow_quality"
STOCKS = (*RECEIVABLES, "inventory", *PAYABLES, "contract_liabilities")
FLOWS = ("revenue", "operating_cost", "net_profit", "net_profit_attributable", "operating_cash_flow")
MARGINS = ("gross_margin", "net_margin")
RESIDUAL = "residual_unexplained_by_main_wc"
WC = "working_capital_cash_impact"


def build_plan(path, *, kb_version_id, documents, company, periods, scope, as_of_date):
    builder = FormulaBuilder()
    annual = {}
    for year in periods:
        row = annual[year] = {}
        excluded = working_capital_exclusions(
            path, kb_version_id=kb_version_id, documents=documents, company=company,
            year=year, scope=scope, as_of_date=as_of_date)
        for code in (*FLOWS, *STOCKS):
            if code in excluded or (code == "net_profit_attributable" and scope == "parent"):
                continue
            exact = METRIC_LABELS[code] if code in EXACT_METRIC_LABELS else None
            row[code] = builder.fact(company, year, code, scope, exact)
        start = len(builder.nodes)
        for code in (*MARGINS, "ocf_to_net_profit", "ocf_to_revenue", WC, *DAYS):
            row[code] = add_formula(builder, company, year, scope, code, exclusions=excluded)
        # Share the actual numerator and turnover nodes used by the registered formulas.
        formulas = {n.node_id: n for n in builder.nodes[start:]}
        row["gross_profit"] = formulas[row["gross_margin"]].inputs[0]
        for days, turnover in DAYS.items():
            row[turnover] = formulas[row[days]].inputs[0]
        gap = row["ocf_minus_net_profit"] = builder.add(
            "SUBTRACT", row["operating_cash_flow"], row["net_profit"], label="经营现金流净额减净利润")
        basis = formulas[row[WC]].params["basis_spec"]
        row[RESIDUAL] = builder.add("SUBTRACT", gap, row[WC], label="主表未解释残差", basis_spec=basis)
        row["wc_drain_ratio"] = builder.add("DIVIDE", row[WC], gap, label="营运资本现金影响与净现差额之比",
                                             basis_spec=basis)
        previous = annual.get(year - 1)
        if previous:
            for code in (*FLOWS, *STOCKS, "gross_profit"):
                if code not in row:
                    continue
                # A previously excluded auxiliary can reappear on just one side.
                prior = previous.get(code) or builder.fact(company, year - 1, code, scope)
                pair = row[code], prior
                label = METRIC_LABELS.get(code, "毛利")
                row[code + "_diff"] = builder.add("STOCK_CHANGE" if code in STOCKS else "SUBTRACT",
                                                   *pair, label=label + "变动额")
                row[code + "_yoy"] = builder.add("YOY", *pair, label=label + "同比")
            for code in MARGINS:
                row[code + "_pp"] = builder.add("PERCENTAGE_POINT", row[code], previous[code],
                                                label=("毛利率" if code == "gross_margin" else "净利率") + "变化")
            for code in ("accounts_receivable", "inventory"):
                row[code + "_spread_pp"] = builder.add(
                    "PERCENTAGE_POINT", row[code + "_yoy"], row["revenue_yoy"],
                    label=METRIC_LABELS[code] + "增速与营收增速之差")
        builder.outputs.extend(row.values())
    return builder.finish("trend_calc", as_of_date), annual


def boundaries(metrics):
    for node in metrics:
        if node["metric_code"] == RESIDUAL:
            yield dict(code=RESIDUAL, node_id=node["node_id"], period=node["period"],
                       message="主表估算残差可能包含折旧摊销、资产/信用减值、递延税项、财务费用调整与非经营损益，"
                               "各项金额未经附注核实，不能视为附注披露的实际经营现金流影响。")
