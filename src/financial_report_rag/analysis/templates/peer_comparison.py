"""One annual panel per snapshot. Rank only verified outputs within each column."""
from decimal import Decimal

from ...facts.derived_formulas import FormulaBuilder, add_formula, working_capital_exclusions
from ...facts.metric_registry import EXACT_METRIC_LABELS, METRIC_LABELS
from ..schema import DiagnosticSignal

TEMPLATE_ID = "peer_comparison"
DIMENSIONS = {
    "规模与成长": ("revenue", "revenue_yoy", "net_profit_attributable", "net_profit_attributable_yoy"),
    "盈利能力": ("gross_margin", "net_margin", "attributable_net_margin", "roe"),
    "杜邦拆解": ("total_asset_turnover", "equity_multiplier"),
    "营运效率": ("dso", "dio", "dpo"),
    "偿债结构": ("资产负债率", "流动比率"),
    "研发与现金流质量": ("研发费用率", "operating_cash_flow", "ocf_to_net_profit", "ocf_to_revenue"),
}
FACTS = ("revenue", "net_profit_attributable", "operating_cash_flow")


def build_plan(path, *, kb_version_id, documents, company_periods, scope, as_of_date):
    builder = FormulaBuilder()
    annual = {}
    for company, years in company_periods.items():
        for year in years:
            excluded = working_capital_exclusions(path, kb_version_id=kb_version_id, documents=documents,
                                                  company=company, year=year, scope=scope, as_of_date=as_of_date)
            row = annual[company, year] = {}
            for code in FACTS:
                label = METRIC_LABELS[code]
                exact = label if code in EXACT_METRIC_LABELS else None
                row[code] = builder.fact(company, year, code, scope, exact)
                if code != "operating_cash_flow":
                    prior = builder.fact(company, year - 1, code, scope, exact)
                    row[code + "_yoy"] = builder.add("YOY", row[code], prior, label=label + "同比")
            for codes in DIMENSIONS.values():
                for code in codes:
                    if code not in row:
                        row[code] = add_formula(builder, company, year, scope, code, exclusions=excluded,
                                                exact_ratio=True)
            builder.outputs.extend(row.values())
    return builder.finish("compare", as_of_date), annual


def compare(annual, nodes, resolved):
    matrix, rankings, signals = [], [], []
    notices = [dict(code="rd_expense_basis", message="研发费用率仅基于利润表研发费用，未含资本化研发投入。")]
    labels = {code: nodes[i]["label"] for row in annual.values() for code, i in row.items()}
    for year in resolved["requested_periods"]:
        for dimension, codes in DIMENSIONS.items():
            for code in codes:
                cells = {}
                for company in resolved["companies"]:
                    key = annual.get((company, year), {}).get(code)
                    if key and nodes[key]["status"] == "verified":
                        node = nodes[key]
                        cells[company] = {k: node[k] for k in (
                            "node_id", "computed_value", "unrounded_value", "unit", "basis_spec")}
                column = dict(period=year, dimension=dimension, metric_code=code)
                label = labels[code]
                matrix.append(dict(**column, label=label, cells=cells))
                if code in ("dso", "dpo") and len({c["basis_spec"] for c in cells.values()}) > 1:
                    detail = "；".join(f"{owner} {cell['basis_spec']}" for owner, cell in cells.items())
                    notices.append(dict(**column, code="working_capital_basis_difference",
                                        node_ids=[c["node_id"] for c in cells.values()],
                                        message=f"{label} 营运资本辅助项构成差异，横比需谨慎。{detail}"))
                entries, extremes = _rank(cells, year, dimension, code, label)
                rankings.append(dict(**column, entries=entries))
                signals.extend(extremes)
    return signals, dict(comparison_matrix=matrix, rankings=rankings, comparability_notices=notices)


def _rank(cells, year, dimension, code, label):
    values = {owner: Decimal(cell["unrounded_value"]) for owner, cell in cells.items()}
    ordered = sorted(values, key=values.get, reverse=True)
    entries = []
    last = None
    for position, owner in enumerate(ordered, 1):
        if values[owner] != last:
            rank, last = position, values[owner]
        entries.append(dict(company=owner, rank=rank, **cells[owner]))
    signals = []
    if len(set(values.values())) < 2:
        return entries, signals
    for entry in entries:
        if entry["rank"] not in (1, entries[-1]["rank"]):
            continue
        high = entry["rank"] == 1
        owner = entry["company"]
        signals.append(DiagnosticSignal(
            "peer_highest" if high else "peer_lowest", dimension, "info", owner, (year,),
            f"{owner} {label}在可比样本中" + ("最高" if high else "最低"),
            f"{code} 未舍入值降序第 {entry['rank']} 位（含并列）",
            tuple(cells[c]["node_id"] for c in ordered),
            {c: cells[c]["unrounded_value"] for c in ordered},
            "仅为研究线索，数值高低不代表优劣，需核对披露口径和样本覆盖。"))
    return entries, signals


def markdown(result):
    lines = ["", "数值按未舍入值降序排名，括号内为名次，— 表示缺失或截止日不可用。"]
    owners = result["request_resolved"].get("companies", [])
    year = None
    for column, ranking in zip(result.get("comparison_matrix", []), result.get("rankings", []), strict=True):
        if column["period"] != year:
            year = column["period"]
            lines.extend(["", f"## {year} 年", "", "|维度|指标|" + "|".join(owners) + "|",
                          "|---|---|" + "---|" * len(owners)])
        cells = {e["company"]: f"{e['computed_value']}{e['unit']} ({e['rank']})" for e in ranking["entries"]}
        lines.append(f"|{column['dimension']}|{column['label']}|" + "|".join(cells.get(c, "—") for c in owners) + "|")
    return lines
