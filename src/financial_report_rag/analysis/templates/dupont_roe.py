"""Annual attributable ROE and ordered substitutions."""
from decimal import Decimal

from ...facts.derived_formulas import DUPONT_BASIS, DUPONT_FACTORS, EFFECTS, FormulaBuilder, add_dupont_year
from ..schema import DiagnosticSignal

TEMPLATE_ID = "dupont_roe_analysis"


def build_plan(path, *, kb_version_id, documents, company, periods, scope, as_of_date):
    builder = FormulaBuilder()
    annual = {}
    for year in periods:
        row = add_dupont_year(builder, company, year, scope, annual.get(year - 1))
        annual[year] = row
        builder.outputs.extend(row.values())
    return builder.finish("trend_calc", as_of_date), annual


def evaluate_signals(company, annual, nodes, thresholds):
    signals = []
    for year, row in annual.items():
        values = {k: Decimal(nodes[i]["unrounded_value"]) for k, i in row.items()
                  if nodes[i]["status"] == "verified"}
        if "dupont_effect_sum_pp" not in values:
            continue

        def emit(code, title, rule, keys):
            signals.append(DiagnosticSignal(
                "dupont_" + code, "dupont", "info", company, (year - 1, year), title, rule,
                tuple(row[k] for k in keys), {k: nodes[row[k]]["unrounded_value"] for k in keys},
                "仅为研究线索，不能推断经营原因。" + DUPONT_BASIS))

        largest = max(values[k].copy_abs() for k in EFFECTS)
        for key, factor, label in zip(EFFECTS, ("margin", "turnover", "leverage"),
                                      ("归母净利率", "总资产周转率", "权益乘数"), strict=True):
            if largest and values[key].copy_abs() == largest:
                emit(factor + "_driven", label + "对 ROE 变化的绝对贡献最大（含并列）",
                     f"abs({key}) = max(abs(三项贡献)) > 0", EFFECTS)
        if values["attributable_net_margin_pp"] < 0 and values["equity_multiplier_diff"] > 0 and values[EFFECTS[2]] > 0:
            emit("leverage_masking_profit_drop", "权益乘数上升缓冲了归母净利率下降",
                 "净利率变化 < 0，乘数变化 > 0，杠杆贡献 > 0",
                 ("attributable_net_margin_pp", "equity_multiplier_diff", EFFECTS[2]))
        if values["total_asset_turnover_diff"] <= Decimal("-0.1") and values[EFFECTS[1]] < 0:
            emit("efficiency_drag", "总资产周转率下滑拖累 ROE", "周转率变化 ≤ -0.1 次，周转贡献 < 0",
                 ("total_asset_turnover_diff", EFFECTS[1]))
    return signals, []


def markdown(result):
    lines = ["", DUPONT_BASIS, "", "各项独立显示，闭合校验采用未舍入值。贡献与 ROE 变化单位为百分点。",
             "", "|年度|归母净利率|周转率|权益乘数|ROE|净利率贡献|周转贡献|杠杆贡献|贡献合计|ROE 变化|",
             "|---|---|---|---|---|---|---|---|---|---|"]
    values = {(m["period"], m["metric_code"]): m["computed_value"] + m["unit"]
              for m in result["computed_metrics"]}
    for year in result["request_resolved"]["periods"]:
        cells = [values.get((year, code), "—") for code in
                 (*DUPONT_FACTORS, "roe", *EFFECTS, "dupont_effect_sum_pp", "roe_pp")]
        lines.append(f"|{year}|" + "|".join(cells) + "|")
    return lines
