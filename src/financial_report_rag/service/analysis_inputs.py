"""Shared transport validation for analysis calls."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..analysis import AnalysisRequest
from ..analysis.schema import Mode
from ..analysis.templates.profitability_cashflow import TEMPLATE_ID
from ..retrieval.index_identity import KB_VERSION_RE


class AnalysisOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    kb_version: str | None = Field(None, pattern=f"^{KB_VERSION_RE.pattern}$", max_length=80)
    as_of_date: str | None = Field(None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    execution_mode: Mode = "calc_plus_evidence"
    retrieval_mode: Literal["bm25", "auto", "hybrid", "dense"] = "bm25"


class AnalysisInput(AnalysisOptions):
    template_id: str = TEMPLATE_ID
    companies: list[str] = Field(min_length=1, max_length=1)
    periods: list[int] | None = Field(None, min_length=1, max_length=30)
    statement_scope: Literal["parent", "consolidated"] = "consolidated"
    rule_thresholds: dict[str, str] = Field(default_factory=dict)

    def request(self):
        return AnalysisRequest(**self.model_dump())


class AnalysisQueryInput(AnalysisOptions):
    query: str = Field(min_length=1, max_length=4000)
