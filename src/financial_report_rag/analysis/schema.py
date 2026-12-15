"""Immutable analysis contracts. Use to_dict() at the JSON boundary."""
from dataclasses import dataclass, field, fields
from decimal import Decimal
from types import MappingProxyType
from typing import Literal, Mapping, get_args

Mode = Literal["calc_only", "calc_plus_evidence", "full_generation"]
Kind = Literal["disclosed_fact", "computed_metric", "deterministic_signal", "llm_inference", "unconfirmed"]
Status = Literal["completed", "partial", "refused", "error"]


def _convert(value, *, freeze):
    if isinstance(value, Mapping):
        data = {k: _convert(v, freeze=freeze) for k, v in value.items()}
        return MappingProxyType(data) if freeze else data
    if isinstance(value, (list, tuple)):
        return (tuple if freeze else list)(_convert(v, freeze=freeze) for v in value)
    if not freeze and isinstance(value, _Contract):
        return value.to_dict()
    return str(value) if isinstance(value, Decimal) else value


class _Contract:
    def __post_init__(self):
        for f in fields(self):
            object.__setattr__(self, f.name, _convert(getattr(self, f.name), freeze=True))

    def to_dict(self):
        return {f.name: _convert(getattr(self, f.name), freeze=False) for f in fields(self)}


@dataclass(frozen=True)
class AnalysisRequest(_Contract):
    template_id: str
    companies: tuple[str, ...]
    periods: tuple[int, ...] | None = None
    statement_scope: str = "consolidated"
    as_of_date: str | None = None
    kb_version: str | None = None
    execution_mode: Mode = "calc_only"
    retrieval_mode: str = "bm25"
    rule_thresholds: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class DiagnosticSignal(_Contract):
    signal_id: str
    category: str
    severity: str
    company: str
    periods: tuple[int, ...]
    title: str
    rule_expression: str
    evidence_node_ids: tuple[str, ...]
    trigger_values: Mapping[str, str]
    caveat: str


@dataclass(frozen=True)
class AuditedClaim(_Contract):
    claim_id: str
    kind: Kind
    statement: str
    company: str | None
    periods: tuple[int, ...]
    node_ids: tuple[str, ...] = ()
    observation_ids: tuple[str, ...] = ()
    citations: tuple[Mapping, ...] = ()
    basis_spec: str | None = None
    verification_status: str = "verified"

    def __post_init__(self):
        if self.kind not in get_args(Kind):
            raise ValueError("invalid claim kind")
        super().__post_init__()


@dataclass(frozen=True)
class AnalysisResult(_Contract):
    schema: str = field(default="financial.analysis_result.v1", init=False)
    template_id: str
    execution_mode: Mode
    status: Status
    kb_version_id: str | None
    as_of_date: str | None
    request_resolved: Mapping
    disclosed_facts: tuple[Mapping, ...] = ()
    computed_metrics: tuple[Mapping, ...] = ()
    diagnostic_signals: tuple[DiagnosticSignal, ...] = ()
    narrative_attribution: Mapping = field(default_factory=lambda: {"status": "skipped"})
    audited_claims: tuple[AuditedClaim, ...] = ()
    unconfirmed_items: tuple[Mapping, ...] = ()
    coverage_gaps: tuple[Mapping, ...] = ()
    references: tuple[Mapping, ...] = ()
    dag_execution_receipt: Mapping = field(default_factory=dict)
    trace_summary: Mapping = field(default_factory=lambda: dict(llm_calls=0, llm_tokens=0, retrieval_calls=0))

    def __post_init__(self):
        if self.status not in get_args(Status):
            raise ValueError("invalid analysis status")
        super().__post_init__()


@dataclass(frozen=True)
class PeerComparisonResult(AnalysisResult):
    comparison_matrix: tuple[Mapping, ...] = ()
    rankings: tuple[Mapping, ...] = ()
    comparability_notices: tuple[Mapping, ...] = ()
