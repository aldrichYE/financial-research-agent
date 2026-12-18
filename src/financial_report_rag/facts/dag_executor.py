"""Phase two: resolve governed cells once, evaluate typed expressions and sign their lineage."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from decimal import Decimal, ROUND_HALF_UP, localcontext
from fractions import Fraction

from ..generation.calculator import _decimal_text, parse_decimal, ratio_percent, relative_percent
from . import fact_executor as facts
from .dag_ir import FinancialDAGPlan
from .metric_registry import METRIC_LABELS
from .query_plan import ALL_COVERED, _date
from .type_checker import ValidationReport, validate_dag_plan


_MESSAGES = {
    "temporal_kind_mismatch": "全年流量与时点余额不能直接相加或相减。",
    "statement_scope_mismatch": "不能混用母公司和合并报表口径。",
    "outside_universe_company": "所问公司未全部登记在本快照内，无法签发完整比较。",
    "cutoff_conflict": "问句中的披露截止日与固定时点冲突或格式无效。",
    "missing_required_period_for_avg_balance": "平均余额必须同时核实期初和期末，不能只用期末值。",
    "non_positive_denominator": "分母必须为正数。",
    "division_by_zero": "分母为零，无法计算。",
    "non_positive_base": "增长率基数必须大于零。",
    "calculation_rejected": "单步计算未通过核验。",
    "negative_end": "复合增长率的期末值不能为负。",
    "missing_inputs": "上游操作数未全部核实。",
    "label_conflict": "跨期或跨公司原始科目口径不一致。",
    "no_explanation_target": "缺少可比证据或存在并列，无法确定唯一解释对象。",
}
_UNITS = {"days": "天", "money": "人民币元", "percent": "%", "ratio": "", "percentage_point": "个百分点"}


def refusal(plan, report, kb_version_id, cutoff):
    code = report.error_code
    return dict(status="not_found", kb_version_id=kb_version_id, as_of_date=cutoff,
                plan={"intent": "compare", "periods": [], "companies": [], "metrics": []},
                dag_plan=plan.to_dict() if plan else None, type_check=report.to_dict(), dag_nodes=[],
                observations_used=[], calculations=[], ranking=[], narrative_required=False,
                narrative_target=None, coverage_summary={"complete": False},
                coverage_gaps=[facts._gap(code, _MESSAGES.get(code, f"财务计划校验失败（{code}）。"))])


def _check_values(node, a, b=None, *_):
    op = node.op
    if (op == "DAYS_FROM_TURNOVER" and a <= 0
            or op == "DIVIDE" and node.params.get("positive_denominator_only") and b <= 0):
        raise ValueError("non_positive_denominator")
    if op in ("RATIO", "DIVIDE") and not b:
        raise ValueError("division_by_zero")
    if op == "YOY" and b <= 0 or op == "CAGR" and a <= 0:
        raise ValueError("non_positive_base")
    if op == "CAGR" and b < 0:
        raise ValueError("negative_end")


def _arithmetic(node, args, types):
    """Inputs are unrounded. A ratio is a fraction, a percent already contains the factor 100."""
    if node.op == "DAYS_FROM_TURNOVER":
        return Decimal(node.params.get("days", 365)) / args[0]
    if node.op == "STOCK_CHANGE":
        return args[0] - args[1]
    op, (a, b, *_) = node.op, args
    if op == "ADD":
        return sum(args)
    if op == "SUBTRACT":
        return abs(a - b) if node.params.get("absolute") else a - b
    if op == "MULTIPLY":
        if node.params.get("preserve_percent") is True:
            return a * b
        x, y = (v / 100 if t.dimension == "percent" else v for v, t in zip(args, types, strict=True))
        return x * y
    if op == "DIVIDE":
        return a / b
    if op == "RATIO":
        return a / b * 100 if isinstance(a, Fraction) else ratio_percent(a, b)
    if op == "AVG_BALANCE":
        return (a + b) / 2
    if op == "YOY":
        return relative_percent(a, b)
    if op == "CAGR":
        return facts.cagr_value(b, a, node.params["n"])
    if op == "PERCENTAGE_POINT":
        x, y = (v * 100 if t.dimension == "ratio" else v for v, t in zip(args, types, strict=True))
        return x - y
    raise ValueError("unknown_operator")


def _formula(node, inputs):
    if node.op == "DAYS_FROM_TURNOVER":
        return f"{node.params.get('days', 365)} ÷ {inputs[0]}"
    if node.op == "STOCK_CHANGE":
        return f"{inputs[0]} − {inputs[1]}"
    a, b = inputs[:2]
    op = node.op
    if op == "ADD":
        return " + ".join(inputs)
    if op == "SUBTRACT":
        diff = f"{a} − {b}"
        return f"|{diff}|" if node.params.get("absolute") else diff
    if op == "CAGR":
        return f"(({b} ÷ {a}) ^ (1 ÷ {node.params['n']}) − 1) × 100"
    return {"MULTIPLY": f"{a} × {b}", "DIVIDE": f"{a} ÷ {b}", "RATIO": f"{a} ÷ {b} × 100",
            "YOY": f"({a} − {b}) ÷ {b} × 100", "AVG_BALANCE": f"({a} + {b}) ÷ 2",
            "PERCENTAGE_POINT": f"{a} − {b}（按百分数）"}[op]


def _bind(plan, docs, governance):
    covered = sorted({d["companies"][0] for d in docs.values() if d["doc_id"] not in governance["deprecated_doc_ids"]})
    if plan.single_plan and plan.single_plan.companies == (ALL_COVERED,):
        from .dag_planner import plan_to_dag
        plan = plan_to_dag(plan.single_plan, covered=covered)
    return plan, covered


def _slots(plan):
    if plan.single_plan:
        return plan.single_plan.to_dict()
    params = [n.params for n in plan.nodes if n.op == "FACT_LOOKUP"]
    scopes = {p.get("statement_scope", "consolidated") for p in params}
    return dict(intent=plan.intent, operation="dag", periods=sorted({p["period"] for p in params}),
                companies=list(dict.fromkeys(p["company"] for p in params)),
                metrics=list(dict.fromkeys(p["metric_code"] for p in params)),
                statement_scope=next(iter(scopes)) if len(scopes) == 1 else "both",
                as_of_date=plan.as_of_date, market_scope_requested=plan.market_scope_requested,
                needs_narrative_explanation=bool(plan.explanation_spec))


def _rank(spec, values, nodes, sources):
    if not spec or not set(spec.node_ids) <= values.keys():
        return []
    ordered = sorted(spec.node_ids, key=values.get, reverse=spec.selection == "highest")
    result = []
    last = None
    for position, key in enumerate(ordered, 1):
        if values[key] != last:
            rank = position
        if spec.top_n and rank > spec.top_n:
            break
        row = nodes[key]
        t = row["financial_type"]
        ids = row["source_observation_ids"]
        result.append(dict(rank=rank, company=t["company_id"], metric_code=t["metric_code"],
                           period=int(t["period_end"][:4]), value=row["computed_value"], unit=row["unit"],
                           node_id=key, observation=sources[ids[0]], source_observation_ids=ids))
        last = values[key]
    return result


def _explain(spec, docs, governance, periods, ranking, complete):
    if not complete:
        return None
    owner, basis = spec.company, "问题指定发行人"
    if spec.selection:
        winners = [r for r in ranking if r["rank"] == 1]
        if len(winners) != 1:
            return None
        owner = winners[0]["company"]
        basis = "按未舍入的计算结果" + ("最低" if spec.selection == "lowest" else "最高")
    if not owner:
        return None
    return facts.explanation_target(docs, governance, owner, periods, list(spec.years), spec.metrics,
                                    [METRIC_LABELS[m] for m in spec.metrics], basis)


class _Run:
    """All mutable state is isolated to this pinned request."""
    def __init__(self, plan, report, groups, docs, governance):
        self.plan, self.report = plan, report
        self.groups, self.docs, self.governance = groups, docs, governance
        self.values, self.nodes, self.sources, self.observations = {}, {}, {}, {}
        self.exact = {}
        self.calculations, self.gaps = [], []

    def single_calculation(self, node, parents):
        # Public single-step consumers expect current/prior order, including CAGR.
        terms = [self.sources[p["source_observation_ids"][0]] if p["status"] == "verified" else None
                 for p in parents]
        if node.op == "CAGR":
            terms.reverse()
        types = [self.report.types[i] for i in node.inputs]
        owners = list(dict.fromkeys(t.company_id for t in types))
        periods = sorted({int(t.period_end[:4]) for t in types})
        return facts.calculation_with_value(self.plan.single_plan, types[0].metric_code, owners, periods, *terms)

    def step(self, node):
        key, op = node.node_id, node.op
        t = self.report.types[key]
        owner, year = t.company_id, int(t.period_end[:4])
        parents = [self.nodes[i] for i in node.inputs]
        missing = [i for i in node.inputs if i not in self.values]
        ids = list(dict.fromkeys(i for p in parents for i in p["source_observation_ids"]))
        sources = [self.sources[i] for i in ids]
        label = node.params.get("label", op)
        unit = _UNITS[t.dimension]
        if t.dimension == "ratio" and node.params.get("unit") in ("次", "倍"):
            unit = node.params["unit"]
        error, value, calc = None, None, None
        if op == "FACT_LOOKUP":
            item, gap = facts._pick_observation(self.groups, self.docs, self.governance, owner, year, t.metric_code,
                                                t.statement_scope, node.params.get("exact_label"))
            if item:
                try:
                    value = parse_decimal(item["normalized_value_yuan"])
                    if not (item["raw_value"] or "").strip() or not item["raw_row_quote"].strip():
                        raise ValueError("blank")
                except ValueError:
                    item, value = None, None
                    gap = facts._gap("unverified_observation", "原始单元格或数值无效", company=owner,
                                     period=year, metric_code=t.metric_code)
            if item:
                ids = [item["observation_id"]]
                self.sources[ids[0]] = item
                self.observations[owner, year, t.metric_code] = item
            else:
                error = gap["code"]
                missing = [key]
                self.gaps.append({**gap, "node_id": key, "message": f"{owner} {year}年 {label}：{gap['message']}"})
            formula = label
        else:
            terms = [f"{p['label']}({p['computed_value']}{p['unit']})"
                     if p["op"] == "FACT_LOOKUP" and p["status"] == "verified" else p["node_id"]
                     for p in parents]
            formula = _formula(node, terms)
            if missing:
                error = "missing_inputs"
            elif any(facts._incompatible_captions((a, b)) for i, a in enumerate(sources) for b in sources[i + 1:]):
                error = "label_conflict"
            else:
                try:
                    args = [self.values[i] for i in node.inputs]
                    _check_values(node, *args)
                    if not self.plan.single_plan:
                        # Keep recurring quotients exact through substitution. Project each
                        # node independently into the receipt's 220-digit Decimal context.
                        exact = (op in ("RATIO", "DIVIDE") and node.params.get("exact_ratio") is True
                                 or op in ("MULTIPLY", "SUBTRACT", "ADD", "PERCENTAGE_POINT")
                                 and any(i in self.exact for i in node.inputs))
                        if exact:
                            args = [self.exact[i] if i in self.exact else Fraction(self.values[i])
                                    for i in node.inputs]
                        value = _arithmetic(node, args, [self.report.types[i] for i in node.inputs])
                        if exact:
                            self.exact[key] = value
                            value = Decimal(value.numerator) / value.denominator
                except ValueError as exc:
                    error = str(exc)
            if self.plan.single_plan:
                calc, value = self.single_calculation(node, parents)
                if error and value is not None:
                    raise ValueError("单步计算与财务校验不一致")
                if value is None and not error:
                    error = "calculation_rejected"
            if error:
                self.gaps.append({**facts._gap(error, f"{label}：{_MESSAGES[error]}", company=owner, period=year,
                                               metric_code=t.metric_code), "node_id": key})
        text = None
        if value is not None:
            self.values[key] = value
            digits = 2 if t.dimension in {"percent", "percentage_point", "days"} else None
            text = _decimal_text(value, digits)
            if t.dimension == "ratio":
                text = _decimal_text(value.quantize(Decimal("1e-10")))
            # Keep receipt values stable. Show extra digits for intermediate percentages.
            display = f"{value:.4f}" if t.dimension == "percent" and key not in self.plan.output_node_ids else text
            formula += f" = {display}{unit}"
            if op == "PERCENTAGE_POINT" and key in self.plan.output_node_ids:
                formula += "（中间值按未舍入精度计算，仅最终结果四舍五入至 2 位小数）"
        status = "rejected" if error else "verified"
        if parents:
            if calc is not None:
                formula = calc["formula"]
            else:
                calc = dict(operation=op.lower(), company=owner, companies=[owner] if owner else [],
                            periods=sorted({int(r["period_end"][:4]) for r in sources}) or [year],
                            metric_code=t.metric_code, operands=[facts._operand(r, "source") for r in sources],
                            status=status, computed_value=text, result_unit=unit, formula=formula,
                            reason=_MESSAGES.get(error, ""), node_id=key, label=label, basis_spec=t.basis_spec,
                            input_node_ids=list(node.inputs), period=year)
            self.calculations.append(calc)
        self.nodes[key] = dict(node_id=key, op=op, label=label, formula=formula, computed_value=text,
                               unrounded_value=_decimal_text(value) if value is not None else None,
                               unit=unit, financial_type=t.to_dict(), status=status, error_code=error,
                               missing_inputs=missing, basis_spec=t.basis_spec, input_node_ids=list(node.inputs),
                               source_observation_ids=ids, is_output=key in self.plan.output_node_ids)

        if key in self.exact:
            self.nodes[key]["exact_value"] = str(self.exact[key])

    def finish(self, kb_version_id, slots, companies, covered):
        plan, gaps = self.plan, self.gaps
        if plan.market_scope_requested:
            gaps.insert(0, facts._gap("market_scope_unavailable",
                                     f"仅覆盖 {len(covered)} 家库内发行人，可给出库内可比结果，无法确认全市场排名"))
        target = None
        complete = set(plan.output_node_ids) <= self.values.keys()
        if plan.single_plan:
            ranking, rank_gaps = facts._rank(plan.single_plan, self.observations)
            gaps.extend(rank_gaps)
            if plan.explanation_spec:
                target = facts._narrative_target(plan.single_plan, self.docs, self.governance, self.observations,
                                                 self.calculations, ranking, companies)
        else:
            ranking = _rank(plan.rank_spec, self.values, self.nodes, self.sources)
            if plan.explanation_spec:
                target = _explain(plan.explanation_spec, self.docs, self.governance, slots["periods"], ranking, complete)
        if plan.explanation_spec and target is None:
            gaps.append(facts._gap("no_explanation_target", _MESSAGES["no_explanation_target"]))
        coverage = dict(scope="registered_companies", covered_companies=covered, requested_companies=companies,
                        requested_periods=slots["periods"], full_market_refused=plan.market_scope_requested,
                        complete=not gaps)
        status = "answered" if not gaps else "partial" if set(plan.output_node_ids) & self.values.keys() else "not_found"
        return dict(status=status, plan=slots, dag_plan=plan.to_dict(), type_check=self.report.to_dict(),
                    dag_nodes=list(self.nodes.values()), kb_version_id=kb_version_id, as_of_date=plan.as_of_date,
                    observations_used=list(self.sources.values()), calculations=self.calculations, ranking=ranking,
                    coverage_gaps=gaps, coverage_summary=coverage, governance=self.governance,
                    narrative_target=target, narrative_required=bool(plan.explanation_spec))


def execute_dag(path, plan: FinancialDAGPlan, *, kb_version_id, documents, as_of_date=None, version_registry=None):
    if not isinstance(kb_version_id, str) or not kb_version_id:
        raise ValueError("需要已固定的快照版本")
    if as_of_date is not None:
        if plan.as_of_date and plan.as_of_date != as_of_date:
            return refusal(plan, ValidationReport(False, error_code="cutoff_conflict"), kb_version_id, as_of_date)
        plan = replace(plan, as_of_date=_date(as_of_date))
    report = validate_dag_plan(plan)
    if not report.valid:
        return refusal(plan, report, kb_version_id, plan.as_of_date)
    docs, governance = facts._time_context(documents, plan.as_of_date, version_registry)
    bound, covered = _bind(plan, docs, governance)
    if bound is not plan:
        plan = bound
        report = validate_dag_plan(plan)
        if not report.valid:
            return refusal(plan, report, kb_version_id, plan.as_of_date)
    slots = _slots(plan)
    slots["as_of_date"] = plan.as_of_date
    companies = covered if slots["companies"] == [ALL_COVERED] else slots["companies"]
    if set(companies) - {doc["companies"][0] for doc in docs.values()}:
        return refusal(plan, ValidationReport(False, error_code="outside_universe_company"),
                       kb_version_id, plan.as_of_date)
    groups = defaultdict(list)
    for row in facts._observations(path, kb_version_id, companies, slots["metrics"], slots["periods"]):
        groups[row["company"], int(row["period_end"][:4]), row["metric_code"]].append(row)
    run = _Run(plan, report, groups, docs, governance)
    nodes = {n.node_id: n for n in plan.nodes}
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = 220, ROUND_HALF_UP
        for key in report.topological_order:
            run.step(nodes[key])
    return run.finish(kb_version_id, slots, companies, covered)
