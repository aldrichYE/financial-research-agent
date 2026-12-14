"""Bounded annual rules. Unsupported compositions must not become simpler queries."""
from __future__ import annotations

from dataclasses import dataclass, replace
import re
import unicodedata
from typing import Literal

from ..data.company_identity import CompanyDirectory, normalize_name
from . import query_plan as q
from .dag_ir import DAGNode, ExplanationSpec, FinancialDAGPlan, RankSpec
from .fact_executor import calculation_inputs
from .metric_registry import KNOWN_RATIOS, METRIC_LABELS
from .type_checker import ValidationReport, validate_dag_plan


@dataclass(frozen=True)
class PlanningOutcome:
    status: Literal["planned", "rejected", "deferred"]
    plan: FinancialDAGPlan | None = None
    error_code: str | None = None
    type_check: ValidationReport | None = None


def _checked(plan):
    report = validate_dag_plan(plan)
    return PlanningOutcome("planned" if report.valid else "rejected", plan, report.error_code, report)


def _reject(code):
    return PlanningOutcome("rejected", error_code=code, type_check=ValidationReport(False, error_code=code))


_DEFER = PlanningOutcome("deferred")


class _Builder:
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


def plan_to_dag(plan: q.FinancialQueryPlan, *, covered=None) -> FinancialDAGPlan:
    """ALL_COVERED remains symbolic until bound to the governed snapshot."""
    companies = covered if covered is not None and plan.companies == (q.ALL_COVERED,) else plan.companies
    b = _Builder()
    spec = plan.formula_spec
    labels = dict(spec.metric_labels)
    facts = {(c, y, m): b.fact(c, y, m, plan.statement_scope, labels.get(m))
             for c in companies for y in plan.periods for m in plan.metrics}
    for _, _, first, second in calculation_inputs(plan, companies):
        op = {"diff": "SUBTRACT", "yoy": "YOY", "ratio": "RATIO", "cagr": "CAGR"}[plan.operation]
        inputs = facts[first], facts[second]
        params = {}
        if op == "CAGR":
            inputs = inputs[::-1]
            params["n"] = spec.n
        if op == "SUBTRACT":
            params["absolute"] = spec.absolute
        b.outputs.append(b.add(op, *inputs, **params))
    if plan.operation in {"none", "filter", "rank"}:
        b.outputs.extend(facts.values())
    rank = explanation = None
    if plan.operation in {"rank", "filter"}:
        ids = tuple(i for (_, _, m), i in facts.items() if m == (spec.numerator or plan.metrics[0]))
        rank = RankSpec(ids, "highest" if spec.descending else "lowest", top_n=plan.top_n)
    if plan.needs_narrative_explanation:
        years = tuple(y for y in plan.periods if y > spec.start_period) if plan.operation == "cagr" else plan.periods[-1:]
        explanation = ExplanationSpec(companies[0] if len(companies) == 1 else None, years,
                                      plan.metrics, spec.narrative_selection)
    return b.finish(plan.intent, plan.as_of_date, rank, explanation, plan.market_scope_requested, plan)


_EXPENSES = ("selling_expense", "admin_expense", "rd_expense", "finance_expense")
_ROE = re.compile(r"roe|净资产收益率", re.I)
_SUM = re.compile(r"相加|合计|求和|加总")
_EXTRA = re.compile(r"利润表|资产负债表|现金流量表|毛利率|净现比|哪一?年|这?四项|期间费用率?|"
                    r"算术平均值?|期初|年初|归母净资产|计算|个百分点|百分点|pp|了|全年|把|元|相加|合计|求和|加总", re.I)


def _expression(b, company, year, scope, name, metrics, exact):
    def fact(metric, period=year):
        return b.fact(company, period, metric, scope, exact.get(metric, METRIC_LABELS[metric] if metric in q._EXACT_LABELS else None))

    if name == "合计":
        return b.add("ADD", *(fact(m) for m in metrics), label=name)
    if name == "毛利率":
        numerator = b.add("SUBTRACT", fact("revenue"), fact("operating_cost"), label="毛利")
        denominator = fact("revenue")
    elif name == "净现比":
        return b.add("DIVIDE", fact("operating_cash_flow"), fact("net_profit"), label=name)
    elif name == "期间费用率":
        numerator = b.add("ADD", *(fact(m) for m in _EXPENSES), label="期间费用合计")
        denominator = fact("revenue")
    elif name == "ROE":
        basis = "avg_equity_arithmetic"
        average = b.add("AVG_BALANCE", fact("equity_attributable", year - 1), fact("equity_attributable"),
                        label="期初期末归母净资产算术平均值", basis_spec=basis)
        return b.add("RATIO", fact("net_profit_attributable"), average, label=name, basis_spec=basis)
    else:
        numerator, denominator = map(fact, KNOWN_RATIOS[name])
    return b.add("RATIO", numerator, denominator, label=name)


def _patterns(head, codes, named, summing):
    """Return complete expression names and the admissible explicit operands."""
    if "毛利率" in head:
        return ["毛利率"], {"revenue", "operating_cost"}
    if "净现比" in head:
        return ["净现比"], {"operating_cash_flow", "net_profit"}
    if _ROE.search(head):
        if (re.search("期初|年初", head) and re.search("期末|年末", head) and "算术平均" in head
                and "net_profit_attributable" in codes and re.search("归母净资产|归母股东权益|归母所有者权益", head)):
            return ["ROE"], {"net_profit_attributable", "equity_attributable"}
        return [], set()
    if "期间费用" in head or set(_EXPENSES) <= set(codes) and summing:
        if set(codes) & set(_EXPENSES) and not set(_EXPENSES) <= set(codes):
            return [], set()
        if "占" in head or "除以" in head or "期间费用率" in head:
            return ["期间费用率"], {*_EXPENSES, "revenue"}
        if summing:
            return ["合计"], set(_EXPENSES)
    if named:
        return named, {m for name in named for m in KNOWN_RATIOS[name]}
    if summing and len(codes) >= 2 and not q._RATIO.search(head) and "占" not in head:
        return ["合计"], set(codes)
    return [], set()


def plan_dag_query(query: str, *, documents, as_of_date=None) -> PlanningOutcome:
    text = unicodedata.normalize("NFKC", query).strip()
    try:
        text, cutoff = q._cutoff(text, as_of_date)
    except ValueError:
        return _reject("cutoff_conflict")
    sections = q._NARRATIVE_TAIL.split(text, maxsplit=1)
    head = sections[0]
    tail = sections[1] if len(sections) > 1 else ""
    if q.FORWARD_LOOKING.search(head) or q._NON_ANNUAL.search(head):
        return _DEFER
    try:
        years = sorted(q._recognized_periods(head))
        named = sorted((name for name in KNOWN_RATIOS if name in head), key=head.index)
        stripped = head
        for name in named:
            stripped = stripped.replace(name, " ")
        codes, exact = q._metrics(stripped)
    except ValueError:
        return _DEFER
    # 合计 is also part of registered balance-sheet captions, not always an operator.
    summing = bool(_SUM.search(q._METRIC.sub(" ", head)))
    scope = q._query_statement_scope(head)
    if scope == "both" and (named or q._RATIO.search(head) or summing):
        return _reject("statement_scope_mismatch")
    if _ROE.search(head) and "平均" in head and re.search(r"只用|不(?:取|用|考虑|使用|含)|仅用", head):
        return _reject("missing_required_period_for_avg_balance")
    docs = q.document_rows(documents)
    directory = CompanyDirectory(docs)
    match = directory.match_query(q._METRIC.sub(" ", stripped))
    companies = match.companies
    if not years or match.status == "ambiguous":
        return _DEFER
    if companies:
        normalized = normalize_name(head)
        companies = tuple(sorted(companies, key=lambda c: min(
            (normalized.find(a) for a in directory.aliases_for(c) if a in normalized), default=len(normalized))))
    elif q._COVERED.search(head) or q._MARKET.search(head) or q._RANK.search(head):
        companies = tuple(sorted({c for d in docs for c in d["companies"] if d.get("status") != "deprecated"}))
    else:
        return _DEFER
    residue = q._name_residue(_EXTRA.sub(" ", _ROE.sub(" ", head)), directory, companies)
    if residue and (codes or named):
        # Both orders of an explicit issuer list must be accounted for.
        token = re.escape(residue)
        if re.search(rf"(?:和|与|及|、|vs)\s*{token}|{token}\s*(?:和|与|及|、|vs)", normalize_name(head)):
            return _reject("outside_universe_company")
    if tail:
        # A narrative clause must not inject another company, year or calculation.
        rest = q._name_residue(re.sub(r"变动|表现|一家|年报原文|原文|最弱|最强|导致", " ", tail),
                               directory, ())
        if rest or q._NON_ANNUAL.search(tail) or re.search(r"20\d{2}", tail):
            return _DEFER
    special = sum(("毛利率" in head, "净现比" in head, bool(_ROE.search(head)), "期间费用" in head))
    if (special > 1 or special and named or summing and (named or special and "期间费用" not in head)
            or q._PERCENTAGE_POINT.search(head) and re.search(r"(?:增长|增幅|相对).*(?:和|及|与|、)", head)):
        return _DEFER
    if not summing and not special:
        single = q.build_query_plan(query, documents=docs, as_of_date=as_of_date)
        if single:
            if single.operation in ("yoy", "cagr") and len(single.metrics) != 1:
                return _DEFER
            return _checked(plan_to_dag(single))
    if (residue or not companies or len(companies) > 100 or len(years) > 30 or q._CAGR.search(head)
            or q._DIFF.search(head) or q._AMOUNT.search(head) or q._SORT_DIRECTION.search(head)):
        return _DEFER
    b = _Builder()
    if scope == "both":
        if (len(codes) != 1 or tail or q._TREND.search(head) or q._RANK.search(head)
                or not re.search(r"(?:合并|母公司|单体)(?:和|及|与|、)(?:合并|母公司|单体)", head)):
            return _DEFER
        b.outputs = [b.fact(c, y, codes[0], s, exact.get(codes[0])) for c in companies for y in years
                     for s in ("consolidated", "parent")]
        return _checked(b.finish("compare", cutoff))
    scope = "parent" if scope == "parent_explicit" else "consolidated"
    names, allowed = _patterns(head, codes, named, summing)
    if (not names or set(codes) - allowed or set(named) - set(names)
            or len(names) > 1 and codes or "营业总收入" in head or "营业总成本" in head):
        return _DEFER
    if "期间费用" in head and ("除以" in head or "占" in head) and "revenue" not in codes:
        return _DEFER
    if names == ["合计"] and "期间费用" in head:
        codes = _EXPENSES
    pp = bool(q._PERCENTAGE_POINT.search(head))
    trend = bool(q._TREND.search(head))
    if ("变化" in head or "差异" in head) and not (trend or pp):
        return _DEFER
    if pp or trend:
        if len(years) == 1 and re.search("同比|比上年|较上年", head):
            years.insert(0, years[0] - 1)
        explicit = re.search(r"(20\d{2})年?.*?(?:相比|较|对比)(20\d{2})", head)
        if explicit and int(explicit[1]) < int(explicit[2]):
            return _DEFER
        if len(years) != 2 or years[1] != years[0] + 1:
            return _DEFER
    for company in companies:
        for name in names:
            ids = [_expression(b, company, y, scope, name, codes, exact) for y in years]
            if pp or trend:
                key = b.add("PERCENTAGE_POINT" if pp else "YOY", ids[1], ids[0],
                            label=name + ("百分点变化" if pp else "同比增幅"))
                b.outputs.append(key)
            else:
                b.outputs.extend(ids)
    selection = "lowest" if q._ASC.search(text) else "highest" if q._HIGHEST.search(text) else None
    rank = explanation = None
    if q._RANK.search(text):
        if not selection or len(names) != 1:
            return _DEFER
        axis = "year" if len(companies) == 1 else "company"
        rank = RankSpec(tuple(b.outputs), selection, axis, q._top_count(head))
    if tail:
        try:
            metrics, _ = q._metrics(tail)
        except ValueError:
            return _DEFER
        if (not metrics or set(metrics) - allowed or q._recognized_periods(tail)
                or directory.match_query(tail).companies or (len(companies) > 1 and not rank)):
            return _DEFER
        explanation = ExplanationSpec(companies[0] if len(companies) == 1 else None, (years[-1],), metrics, selection)
    intent = "hybrid_explain" if explanation else "screen_rank" if rank else "trend_calc"
    return _checked(b.finish(intent, cutoff, rank, explanation, bool(q._MARKET.search(head))))
