"""Phase one: structural and financial checks with no database access."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from graphlib import CycleError, TopologicalSorter

from .dag_ir import DAG_OPERATORS, FinancialDAGPlan, FinancialType
from .metric_registry import METRIC_CODES, get_metric_spec
from .query_plan import _date, _valid_year


@dataclass(frozen=True)
class ValidationReport:
    valid: bool
    topological_order: tuple[str, ...] = ()
    types: dict[str, FinancialType] = field(default_factory=dict)
    error_code: str | None = None
    node_id: str | None = None

    def to_dict(self):
        return dict(valid=self.valid, error_code=self.error_code, node_id=self.node_id,
                    topological_order=list(self.topological_order),
                    types={k: v.to_dict() for k, v in self.types.items()})


def _require(ok, code):
    if not ok:
        raise ValueError(code)


def _date_check(value):
    if value is not None:
        try:
            _date(value)
        except ValueError:
            raise ValueError("invalid_as_of_date") from None


def _lookup(p, cutoff):
    code, year = p.get("metric_code"), p.get("period")
    _require(code in METRIC_CODES, "unknown_metric")
    spec = get_metric_spec(code)
    _require(_valid_year(year), "invalid_period")
    company = p.get("company")
    _require(isinstance(company, str) and company.strip(), "missing_company")
    scope = p.get("statement_scope", "consolidated")
    _require(scope in ("parent", "consolidated"), "invalid_statement_scope")
    _require(p.get("exact_label") is None or p["exact_label"] in spec.extractor_labels, "invalid_label")
    _date_check(p.get("knowledge_as_of"))
    _require(p.get("knowledge_as_of", cutoff) == cutoff, "cutoff_conflict")
    _require(p.get("version_policy", "latest_as_of") == "latest_as_of", "unsupported_version_policy")
    _require(p.get("accounting_standard", "CAS") == "CAS" and p.get("scale", 1) == 1, "unsupported_basis")
    return FinancialType(code, spec.dimension, spec.temporal_kind,
                         f"{year}-01-01" if spec.temporal_kind == "flow" else None,
                         f"{year}-12-31", scope, company, currency=p.get("currency", "CNY"),
                         knowledge_as_of=cutoff, basis_spec=p.get("basis_spec"))


def _infer(node, args, cutoff, nodes):
    op, p = node.op, node.params
    if op == "FACT_LOOKUP":
        return _lookup(p, cutoff)
    if op == "DIVIDE":
        _require(type(p.get("positive_denominator_only", False)) is bool, "invalid_denominator_policy")
    if op == "DAYS_FROM_TURNOVER":
        t, = args
        days = p.get("days", 365)
        _require(type(days) is int and days > 0, "invalid_days")
        _require(t.dimension == "ratio" and t.temporal_kind == "hybrid_ratio"
                 and t.company_id and t.basis_spec != "avg_equity_arithmetic", "invalid_turnover")
        return replace(t, dimension="days", temporal_kind="derived")
    a, b = args[:2]
    dims = {t.dimension for t in args}
    companies = {t.company_id for t in args}
    years = {t.period_end for t in args}
    same_metric = len({t.metric_code for t in args}) == 1
    basis = p.get("basis_spec")
    _require(len({t.statement_scope for t in args}) == 1, "statement_scope_mismatch")
    _require(len({t.currency for t in args if t.dimension == "money"}) <= 1, "currency_mismatch")
    cross = op in {"RATIO", "DIVIDE", "PERCENTAGE_POINT"} and p.get("cross_company") is True
    _require(len(companies) == 1 or op == "SUBTRACT" or cross, "company_mismatch")
    base = replace(a, metric_code=a.metric_code if same_metric else None,
                   company_id=a.company_id if len(companies) == 1 else None, basis_spec=basis)
    if op in ("ADD", "SUBTRACT"):
        _require(len(dims) == 1, "dimension_mismatch")
        _require(len({t.temporal_kind for t in args}) == 1, "temporal_kind_mismatch")
        _require(len(years) == 1 or (op == "SUBTRACT" and same_metric and len(companies) == 1),
                 "period_mismatch")
        return base
    if op == "STOCK_CHANGE":
        _require(a.temporal_kind == b.temporal_kind == "stock" and a.company_id, "non_stock_change")
        _require(same_metric and a.metric_code, "metric_mismatch")
        _require(a.basis_spec == b.basis_spec, "basis_mismatch")
        _require(not a.period_start and not b.period_start
                 and int(a.period_end[:4]) == int(b.period_end[:4]) + 1, "period_mismatch")
        return replace(a, temporal_kind="flow", period_start=a.period_end[:4] + "-01-01")
    if op == "AVG_BALANCE":
        _require(a.temporal_kind == b.temporal_kind == "stock", "non_stock_avg_balance")
        _require(same_metric and (a.metric_code or a.basis_spec and a.basis_spec == b.basis_spec),
                 "metric_mismatch")
        _require(not a.period_start and not b.period_start, "period_mismatch")
        _require(int(a.period_end[:4]) + 1 == int(b.period_end[:4]), "period_mismatch")
        default = "avg_equity_arithmetic" if a.metric_code == "equity_attributable" else "avg_balance_arithmetic"
        _require(basis != "ending_balance", "basis_mismatch")
        return replace(b, period_start=b.period_end[:4] + "-01-01", basis_spec=basis or default)
    if op == "MULTIPLY":
        if p.get("preserve_percent") is True:
            _require(a.dimension in ("percent", "percentage_point") and b.dimension == "ratio",
                     "dimension_mismatch")
            prior = p.get("prior_factor", False)
            _require(type(prior) is bool and (not prior or a.dimension == "percentage_point")
                     and int(a.period_end[:4]) == int(b.period_end[:4]) + prior, "period_mismatch")
            # A percent times a ratio change contributes percentage points.
            dim = "percentage_point" if nodes[node.inputs[1]].op == "SUBTRACT" else a.dimension
            return replace(base, dimension=dim, temporal_kind="derived", currency=None)
        _require(len(years) == 1, "period_mismatch")
        _require(dims & {"ratio", "percent", "scalar"}, "dimension_mismatch")
        if "money" in dims:
            return replace(a if a.dimension == "money" else b, metric_code=None, basis_spec=basis)
        _require(dims <= {"ratio", "percent", "scalar"}, "dimension_mismatch")
        return replace(base, dimension="ratio", temporal_kind="derived", currency=None)
    derived = replace(base, metric_code=None, dimension="percent", temporal_kind="derived", currency=None)
    if op in ("DIVIDE", "RATIO"):
        _require(len(dims) == 1 and a.dimension in {"money", "ratio", "percent"}, "dimension_mismatch")
        _require(len(years) == 1, "period_mismatch")
        hybrid = a.temporal_kind == "flow" and b.temporal_kind == "stock"
        if hybrid:
            _require(basis, "missing_basis_spec")
            if b.period_start:
                _require(basis == b.basis_spec, "basis_mismatch")
            else:
                _require(basis == "ending_balance", "missing_required_period_for_avg_balance")
        return replace(derived, dimension="ratio" if op == "DIVIDE" else "percent",
                       temporal_kind="hybrid_ratio" if hybrid else "derived")
    if op == "PERCENTAGE_POINT":
        _require(dims <= {"ratio", "percent"}, "dimension_mismatch")
        return replace(derived, dimension="percentage_point")
    _require(len(dims) == 1 and a.dimension in {"money", "ratio", "percent"}, "dimension_mismatch")
    _require(same_metric and a.temporal_kind == b.temporal_kind, "metric_mismatch")
    start, end = (a, b) if op == "CAGR" else (b, a)
    span = int(end.period_end[:4]) - int(start.period_end[:4])
    _require(span > 0 and (span == 1 if op == "YOY" else type(p.get("n")) is int and p["n"] == span),
             "period_mismatch")
    return replace(derived, period_start=start.period_start or start.period_end, period_end=end.period_end)


def validate_dag_plan(plan: FinancialDAGPlan) -> ValidationReport:
    current = None
    try:
        _date_check(plan.as_of_date)
        nodes = {}
        for node in plan.nodes:
            current = node.node_id
            _require(isinstance(current, str) and current, "invalid_node_id")
            _require(current not in nodes, "duplicate_node_id")
            _require(node.op in DAG_OPERATORS, "unknown_operator")
            n = len(node.inputs)
            _require(n >= 2 if node.op == "ADD" else n == {"FACT_LOOKUP": 0, "DAYS_FROM_TURNOVER": 1}.get(node.op, 2),
                     "wrong_arity")
            nodes[current] = node
        for current, node in nodes.items():
            _require(all(i in nodes for i in node.inputs), "dangling_input")
        current = None
        order = tuple(TopologicalSorter({k: n.inputs for k, n in nodes.items()}).static_order())
        outputs = set(plan.output_node_ids)
        _require(outputs and outputs <= nodes.keys() and len(outputs) == len(plan.output_node_ids), "invalid_output")
        types = {}
        # Intern structural signatures, ignoring company/year, to compare like-for-like expressions.
        signatures, shapes = {}, {}
        for current in order:
            node = nodes[current]
            t = types[current] = _infer(node, [types[i] for i in node.inputs], plan.as_of_date, nodes)
            if node.op == "DAYS_FROM_TURNOVER":
                from .derived_formulas import TURNOVER
                rate = nodes[node.inputs[0]]
                _require(rate.op == "DIVIDE", "invalid_turnover")
                numerator, denominator = rate.inputs
                average = nodes[denominator]
                _require(average.op == "AVG_BALANCE", "invalid_turnover")
                balance = nodes[average.inputs[0]]
                items = balance.inputs if balance.op == "ADD" else (balance.node_id,)
                codes = [types[i].metric_code for i in items]
                _require(len(set(codes)) == len(codes) and any(
                    types[numerator].metric_code == flow and bucket[0] in codes and set(codes) <= set(bucket)
                    for flow, bucket in TURNOVER.values()), "invalid_turnover")
            children = tuple(shapes[i] for i in node.inputs)
            if node.op in ("YOY", "CAGR", "STOCK_CHANGE", "AVG_BALANCE"):
                _require(children[0] == children[1], "metric_mismatch")
            signature = (node.op, t.metric_code, t.basis_spec, node.params.get("exact_label"),
                         node.params.get("absolute"), node.params.get("n"), node.params.get("days"), children)
            shapes[current] = signatures.setdefault(signature, len(signatures))
        for current, t in types.items():
            _require(t.dimension != "money" or t.currency == "CNY", "currency_unsupported")
        current = None
        rank = plan.rank_spec
        if rank:
            _require(rank.node_ids and set(rank.node_ids) <= outputs and rank.axis in ("company", "year")
                     and rank.selection in ("highest", "lowest")
                     and len(set(rank.node_ids)) == len(rank.node_ids)
                     and (rank.top_n is None or type(rank.top_n) is int and rank.top_n > 0), "invalid_rank")
            group = [types[k] for k in rank.node_ids]
            _require(len({(t.dimension, t.statement_scope, t.metric_code, t.basis_spec) for t in group}) == 1,
                     "incompatible_rank")
            _require(len({shapes[i] for i in rank.node_ids}) == 1, "incompatible_rank")
            if not plan.single_plan:
                _require(len({t.company_id if rank.axis == "year" else t.period_end for t in group}) == 1,
                         "incompatible_rank")
        exp = plan.explanation_spec
        if exp:
            _require(exp.metrics and set(exp.metrics) <= METRIC_CODES and exp.years and all(map(_valid_year, exp.years))
                     and exp.selection in (None, "highest", "lowest"), "invalid_explanation")
            if not plan.single_plan:
                owners = {types[i].company_id for i in outputs}
                _require((exp.selection and rank and exp.selection == rank.selection and rank.axis == "company")
                         or (not exp.selection and exp.company in owners), "invalid_explanation")
                _require(set(exp.years) <= {int(types[k].period_end[:4]) for k in outputs}
                         and set(exp.metrics) <= {t.metric_code for t in types.values()}, "invalid_explanation")
        return ValidationReport(True, order, types)
    except CycleError:
        return ValidationReport(False, error_code="cycle")
    except ValueError as exc:
        return ValidationReport(False, error_code=str(exc), node_id=current)
