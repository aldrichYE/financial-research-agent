"""Annual financial subgraphs shared by rule planning and batch callers."""
from dataclasses import replace

from .dag_ir import DAGNode, FinancialDAGPlan
from .metric_registry import EXACT_METRIC_LABELS, KNOWN_RATIOS, METRIC_LABELS

EXPENSES = ("selling_expense", "admin_expense", "rd_expense", "finance_expense")

NAMES = {"gross_profit": "毛利", "gross_margin": "毛利率", "net_margin": "净利率",
         "ocf_to_net_profit": "净现比", "ocf_to_revenue": "收现比", "expense_ratio": "期间费用率",
         "roe": "ROE", "working_capital_cash_impact": "wc_cash_impact"}
RECEIVABLES = ("accounts_receivable", "notes_receivable", "receivables_financing")
PAYABLES = ("accounts_payable", "notes_payable")
OPTIONAL = {"notes_receivable", "receivables_financing", "notes_payable", "contract_liabilities"}
TURNOVER = {
    "receivables_turnover": ("revenue", RECEIVABLES),
    "inventory_turnover": ("operating_cost", ("inventory",)),
    "payables_turnover": ("operating_cost", PAYABLES),
}
DAYS = dict(zip(("dso", "dio", "dpo"), TURNOVER, strict=True))


class FormulaBuilder:
    def __init__(self):
        self.nodes = []
        self.lookups = {}
        self.outputs = []

    def add(self, op, *inputs, **params):
        key = f"n{len(self.nodes) + 1}"
        self.nodes.append(DAGNode(key, op, inputs, params))
        return key

    def fact(self, company, year, metric, scope="consolidated", exact=None):
        key = company, year, metric, scope, exact
        if key not in self.lookups:
            self.lookups[key] = self.add("FACT_LOOKUP", company=company, metric_code=metric, period=year,
                                         statement_scope=scope, exact_label=exact, label=exact or METRIC_LABELS[metric])
        return self.lookups[key]

    def finish(self, intent, cutoff, rank=None, explanation=None, market=False, single=None):
        outputs = set(self.outputs)
        nodes = tuple(replace(n, is_output=n.node_id in outputs) for n in self.nodes)
        return FinancialDAGPlan("rule_single_adapter" if single else "rule_dag", intent, nodes,
                                tuple(self.outputs), cutoff, rank, explanation, market, single)


def add_formula(b, company, year, scope, name, metrics=(), exact=None, *, unlisted=(), exclusions=None,
                days=365, exact_ratio=False):
    """Only exclude optional items confirmed blank or unlisted at both endpoints."""
    exact = exact or {}
    name = NAMES.get(name, name)
    omitted = {m: "未列示" for m in unlisted}
    omitted.update(exclusions or {})
    if not omitted.keys() <= OPTIONAL:
        raise ValueError("cannot omit a required working capital item")

    def exclusion_note(bucket):
        return "".join(f"；不含{omitted[m]}辅助项:{m}" for m in bucket if m in omitted)

    def fact(metric, period=year):
        return b.fact(company, period, metric, scope, exact.get(metric, METRIC_LABELS[metric] if metric in EXACT_METRIC_LABELS else None))

    if name == "dupont_roe_product":
        return add_dupont_year(b, company, year, scope, exact=exact)[name]
    if name in DUPONT_CHANGES:
        previous = add_dupont_year(b, company, year - 1, scope, exact=exact)
        return add_dupont_year(b, company, year, scope, previous, exact=exact)[name]
    if name == "attributable_net_margin":
        return b.add("RATIO", fact("net_profit_attributable"), fact("revenue"),
                     label="归母净利率", exact_ratio=True)
    if name in ("total_asset_turnover", "equity_multiplier"):
        def average(code):
            return b.add("AVG_BALANCE", fact(code, year - 1), fact(code),
                         basis_spec=f"avg_balance_arithmetic[{code}]")

        assets = average("total_assets")
        if name == "total_asset_turnover":
            return b.add("DIVIDE", fact("revenue"), assets, label="总资产周转率",
                         basis_spec="avg_balance_arithmetic[total_assets]",
                         positive_denominator_only=True, exact_ratio=True, unit="次")
        return b.add("DIVIDE", assets, average("equity_attributable"), label="归母权益乘数",
                     basis_spec="avg_balance_arithmetic[total_assets/equity_attributable]",
                     positive_denominator_only=True, exact_ratio=True, unit="倍")
    if name == "wc_cash_impact":
        assets = [m for m in (*RECEIVABLES, "inventory") if m not in omitted]
        debts = [m for m in (*PAYABLES, "contract_liabilities") if m not in omitted]

        def changes(items):
            nodes = [b.add("STOCK_CHANGE", fact(m), fact(m, year - 1), label=METRIC_LABELS[m] + "变动")
                     for m in items]
            return b.add("ADD", *nodes) if len(nodes) > 1 else nodes[0]

        basis = f"主表估算 Δ[{'+'.join(debts)}] − Δ[{'+'.join(assets)}]"
        basis += exclusion_note(sorted(OPTIONAL))
        return b.add("SUBTRACT", changes(debts), changes(assets), label="营运资本现金影响（主表估算）",
                     basis_spec=basis)
    turnover = DAYS.get(name.lower(), name)
    if turnover in TURNOVER:
        numerator, bucket = TURNOVER[turnover]
        items = [m for m in bucket if m not in omitted]
        basis = f"avg_balance_arithmetic[{'+'.join(items)}]"

        basis += exclusion_note(bucket)

        def balance(y):
            ids = [fact(m, y) for m in items]
            return b.add("ADD", *ids, basis_spec=basis) if len(ids) > 1 else ids[0]

        average = b.add("AVG_BALANCE", balance(year - 1), balance(year), basis_spec=basis)
        rate = b.add("DIVIDE", fact(numerator), average, basis_spec=basis,
                     positive_denominator_only=True, label=turnover)
        if name.lower() in DAYS:
            return b.add("DAYS_FROM_TURNOVER", rate, days=days, label=name.upper())
        return rate
    if name == "收现比":
        return b.add("RATIO", fact("operating_cash_flow"), fact("revenue"), label=name)
    if name == "合计":
        return b.add("ADD", *(fact(m) for m in metrics), label=name)
    if name in ("毛利", "毛利率"):
        numerator = b.add("SUBTRACT", fact("revenue"), fact("operating_cost"), label="毛利")
        if name == "毛利":
            return numerator
        denominator = fact("revenue")
    elif name == "净现比":
        return b.add("DIVIDE", fact("operating_cash_flow"), fact("net_profit"), positive_denominator_only=True, label=name)
    elif name == "期间费用率":
        numerator = b.add("ADD", *(fact(m) for m in EXPENSES), label="期间费用合计")
        denominator = fact("revenue")
    elif name == "ROE":
        basis = "avg_equity_arithmetic"
        average = b.add("AVG_BALANCE", fact("equity_attributable", year - 1), fact("equity_attributable"),
                        label="期初期末归母净资产算术平均值", basis_spec=basis)
        return b.add("RATIO", fact("net_profit_attributable"), average, label=name, basis_spec=basis,
                     **({"exact_ratio": True} if exact_ratio else {}))
    else:
        numerator, denominator = map(fact, KNOWN_RATIOS[name])
    return b.add("RATIO", numerator, denominator, label=name)


DUPONT_BASIS = "三因素连环替代法（归母净利率→总资产周转率→归母权益乘数），拆解结果存在顺序敏感性"
DUPONT_FACTORS = ("attributable_net_margin", "total_asset_turnover", "equity_multiplier")
EFFECTS = ("dupont_margin_effect_pp", "dupont_turnover_effect_pp", "dupont_leverage_effect_pp")
DUPONT_CHANGES = (*EFFECTS, "dupont_effect_sum_pp", "roe_pp", "attributable_net_margin_pp",
                  "total_asset_turnover_diff", "equity_multiplier_diff")


def add_dupont_year(b, company, year, scope, previous=None, *, exact=None):
    row = {code: add_formula(b, company, year, scope, code, exact=exact, exact_ratio=True)
           for code in (*DUPONT_FACTORS, "roe")}
    margin, turnover, leverage = DUPONT_FACTORS

    def product(m, t, leverage_id, label, *, prior_t=False, prior_l=False):
        first = b.add("MULTIPLY", m, t, prior_factor=prior_t, preserve_percent=True,
                      basis_spec=DUPONT_BASIS, label="杜邦中间乘积")
        return b.add("MULTIPLY", first, leverage_id, prior_factor=prior_l, preserve_percent=True,
                     basis_spec=DUPONT_BASIS, label=label)

    row["dupont_roe_product"] = product(row[margin], row[turnover], row[leverage], "三因素乘积")
    if previous:
        for code, label in zip(("roe", *DUPONT_FACTORS), ("ROE", "归母净利率", "总资产周转率", "归母权益乘数"), strict=True):
            percent = code in ("roe", margin)
            row[code + ("_pp" if percent else "_diff")] = b.add(
                "PERCENTAGE_POINT" if percent else "SUBTRACT", row[code], previous[code], label=label + "变化")
        row[EFFECTS[0]] = product(row[margin + "_pp"], previous[turnover], previous[leverage],
                                  "归母净利率贡献", prior_t=True, prior_l=True)
        row[EFFECTS[1]] = product(row[margin], row[turnover + "_diff"], previous[leverage],
                                  "总资产周转率贡献", prior_l=True)
        row[EFFECTS[2]] = product(row[margin], row[turnover], row[leverage + "_diff"], "权益乘数贡献")
        row["dupont_effect_sum_pp"] = b.add("ADD", *(row[k] for k in EFFECTS),
                                            label="三因素贡献合计", basis_spec=DUPONT_BASIS)
    return row


def working_capital_exclusions(path, *, kb_version_id, documents, company, year, scope,
                               as_of_date=None, version_registry=None):
    """Return only optional components absent at both governed endpoints."""
    from . import fact_executor as facts
    from .query_plan import FinancialQueryPlan

    exclusions = {}
    periods = (year - 1, year)
    docs, governance = facts._time_context(documents, as_of_date, version_registry)
    rows = facts._observations(path, kb_version_id, [company], sorted(OPTIONAL), periods)
    plan = FinancialQueryPlan("lookup", (company,), tuple(sorted(OPTIONAL)), periods, scope, as_of_date)
    _, gaps = facts._select_observations(rows, docs, governance, plan, [company])
    reasons = {"blank_cell": "空白", "not_listed_on_statement": "未列示"}
    absent = {(g["metric_code"], g["period"]): reasons[g["code"]]
              for g in gaps if g["code"] in reasons}
    for metric in OPTIONAL:
        if all((metric, y) in absent for y in periods):
            exclusions[metric] = "/".join(dict.fromkeys(absent[metric, y] for y in periods))
    return exclusions


def build_derived_plan(path, *, kb_version_id, documents, company, year, formulas,
                       scope="consolidated", as_of_date=None, version_registry=None):
    """Bind optional components to the governed snapshot, retaining missing or one-sided inputs."""
    names = tuple(formulas)
    exclusions = {}
    if any(NAMES.get(m, m) in {"wc_cash_impact", *TURNOVER} or m.lower() in DAYS for m in names):
        exclusions = working_capital_exclusions(
            path, kb_version_id=kb_version_id, documents=documents, company=company, year=year,
            scope=scope, as_of_date=as_of_date, version_registry=version_registry)
    builder = FormulaBuilder()
    dupont = {}
    if set(DUPONT_CHANGES).intersection(names):
        previous = add_dupont_year(builder, company, year - 1, scope)
        dupont = add_dupont_year(builder, company, year, scope, previous)
    for name in names:
        builder.outputs.append(dupont.get(name) or add_formula(builder, company, year, scope, name,
                                                              exclusions=exclusions))
    return builder.finish("trend_calc", as_of_date)
