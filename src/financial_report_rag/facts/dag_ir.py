"""Closed annual calculation language. Only scalar parameters, never executable expressions."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Literal, Mapping, TYPE_CHECKING

if TYPE_CHECKING:
    from .query_plan import FinancialQueryPlan

PlannerMode = Literal["rules", "legacy_single"]
Selection = Literal["highest", "lowest"]
DAG_OPERATORS = frozenset(("FACT_LOOKUP", "ADD", "SUBTRACT", "MULTIPLY", "DIVIDE", "RATIO",
                           "STOCK_CHANGE", "DAYS_FROM_TURNOVER", "YOY", "CAGR", "AVG_BALANCE", "PERCENTAGE_POINT"))


@dataclass(frozen=True)
class FinancialType:
    metric_code: str | None
    dimension: Literal["money", "ratio", "percent", "percentage_point", "count", "scalar", "days"]
    temporal_kind: Literal["flow", "stock", "hybrid_ratio", "derived"]
    period_start: str | None
    period_end: str | None
    statement_scope: Literal["consolidated", "parent", "unspecified"]
    company_id: str | None
    currency: str | None = "CNY"
    scale: int | None = 1
    accounting_standard: str = "CAS"
    knowledge_as_of: str | None = None
    version_policy: Literal["latest_as_of", "as_reported", "restated_only"] = "latest_as_of"
    basis_spec: str | None = None

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class DAGNode:
    node_id: str
    op: str
    inputs: tuple[str, ...] = ()
    params: Mapping[str, str | int | bool | None] = field(default_factory=dict)
    is_output: bool = False

    def __post_init__(self):
        if any(not isinstance(k, str) or type(v) not in (str, int, bool, type(None))
               for k, v in self.params.items()):
            raise ValueError("DAG parameters must be scalar")
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "params", MappingProxyType(dict(sorted(self.params.items()))))

    def to_dict(self):
        return dict(node_id=self.node_id, op=self.op, inputs=list(self.inputs),
                    params=dict(self.params), is_output=self.is_output)


@dataclass(frozen=True)
class RankSpec:
    node_ids: tuple[str, ...]
    selection: Selection = "highest"
    axis: Literal["company", "year"] = "company"
    top_n: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "node_ids", tuple(self.node_ids))

    def to_dict(self):
        return {**asdict(self), "node_ids": list(self.node_ids)}


@dataclass(frozen=True)
class ExplanationSpec:
    company: str | None
    years: tuple[int, ...]
    metrics: tuple[str, ...]
    selection: Selection | None = None

    def __post_init__(self):
        object.__setattr__(self, "years", tuple(self.years))
        object.__setattr__(self, "metrics", tuple(self.metrics))

    def to_dict(self):
        return {**asdict(self), "years": list(self.years), "metrics": list(self.metrics)}


@dataclass(frozen=True)
class FinancialDAGPlan:
    planner_source: Literal["rule_single_adapter", "rule_dag"]
    intent: str
    nodes: tuple[DAGNode, ...]
    output_node_ids: tuple[str, ...]
    as_of_date: str | None = None
    rank_spec: RankSpec | None = None
    explanation_spec: ExplanationSpec | None = None
    market_scope_requested: bool = False
    # Retain the validated single-step slots for threshold filters and legacy response contracts.
    single_plan: FinancialQueryPlan | None = None
    schema: str = field(default="financial.dag_plan.v1", init=False)

    def __post_init__(self):
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "output_node_ids", tuple(self.output_node_ids))

    def to_dict(self):
        return dict(schema=self.schema, planner_source=self.planner_source, intent=self.intent,
                    nodes=[n.to_dict() for n in self.nodes], output_node_ids=list(self.output_node_ids),
                    as_of_date=self.as_of_date, market_scope_requested=self.market_scope_requested,
                    rank_spec=self.rank_spec.to_dict() if self.rank_spec else None,
                    explanation_spec=self.explanation_spec.to_dict() if self.explanation_spec else None,
                    single_plan=self.single_plan.to_dict() if self.single_plan else None)
