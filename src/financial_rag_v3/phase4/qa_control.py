"""Program-level QA controls for a minimal Phase 4 vertical slice.

No generation model is called.  Claims are constructed by the test harness and
verified against the visible Phase 4 evidence packet with Decimal arithmetic.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re
import unicodedata



def norm(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text))
    return re.sub(r"[\s,、|]+", "", value).replace("−", "-")


@dataclass
class Claim:
    claim_id: str
    kind: str  # fact | ratio | difference | explanation
    metric: str
    period: str
    scope: str
    value: str | None
    unit: str | None
    citation: str | None
    explanation: str | None = None
    operands: list[dict] | None = None


def _find(packet: dict, citation: str | None) -> tuple[dict | None, dict | None]:
    if not citation:
        return None, None
    info = packet.get("citations", {}).get(citation)
    if not info:
        return None, None
    eid = info.get("evidence_id")
    for g in packet.get("groups", []):
        if citation in g.get("citations", []):
            for item in g["items"]:
                if item.get("evidence_id") == eid:
                    return g, item
    return None, None


def _period_ok(claim_period: str, field: str) -> bool:
    if not claim_period:
        return True
    c = norm(claim_period); f = norm(field)
    if c == f:
        return True
    years = re.findall(r"20\d{2}", c)
    if years:
        return all(y in f for y in years)
    return c in f


def _fact_fields(text: str) -> dict:
    out = {}
    for key in ("company", "period", "scope", "metric", "value", "unit", "currency"):
        m = re.search(rf"{key}=([^;\n]+)", text)
        if m:
            out[key] = m.group(1).strip()
    return out


def validate_claim(claim: Claim, packet: dict, *, allow_document: bool = True) -> dict:
    group, item = _find(packet, claim.citation)
    if item is None:
        return {"status": "rejected", "reason": "citation_not_visible"}
    text = norm(item["text"])
    if claim.metric and norm(claim.metric) not in text:
        return {"status": "rejected", "reason": "metric_not_in_citation"}
    if claim.period and norm(claim.period) not in text:
        return {"status": "rejected", "reason": "period_not_in_citation"}
    if claim.scope and norm(claim.scope) not in text and claim.scope not in ("consolidated",):
        return {"status": "rejected", "reason": "scope_not_in_citation"}
    if item["channel"] == "document" and not allow_document:
        return {"status": "rejected", "reason": "document_not_deliverable"}
    if item.get("trust") == "document_candidate" and claim.kind in ("document_amount", "ratio", "difference"):
        return {"status": "rejected", "reason": "candidate_requires_verified_fact"}
    if claim.kind == "document_amount":
        if item["channel"] != "document":
            return {"status": "rejected", "reason": "not_a_document_item"}
        if claim.value is None or norm(claim.value) not in text:
            return {"status": "rejected", "reason": "value_not_in_citation"}
        return {"status": "verified_document_candidate", "reason": "visible_text_supports_value"}
    if claim.kind == "fact":
        if not item.get("can_deliver_amount"):
            return {"status": "rejected", "reason": "not_a_verified_fact"}
        fields = _fact_fields(item["text"])
        if claim.period and not _period_ok(claim.period, fields.get("period", "")):
            return {"status": "rejected", "reason": "period_field_mismatch"}
        if claim.scope and claim.scope not in ("consolidated",) and fields.get("scope") != claim.scope:
            return {"status": "rejected", "reason": "scope_field_mismatch"}
        if claim.metric and norm(fields.get("metric", "")) != norm(claim.metric):
            return {"status": "rejected", "reason": "metric_field_mismatch"}
        if claim.value is None or norm(fields.get("value", "")) != norm(claim.value):
            return {"status": "rejected", "reason": "value_field_mismatch"}
        if claim.unit and fields.get("unit") != claim.unit:
            return {"status": "rejected", "reason": "unit_field_mismatch"}
        return {"status": "verified", "reason": "fact_field_match"}
    if claim.kind == "explanation":
        if not claim.explanation or norm(claim.explanation) not in text:
            return {"status": "rejected", "reason": "explanation_not_supported"}
        return {"status": "verified", "reason": "visible_text_supports"}
    if claim.kind in ("ratio", "difference"):
        ops = claim.operands or []
        if len(ops) != 2:
            return {"status": "rejected", "reason": "operand_count"}
        if claim.citation not in {op.get("citation") for op in ops}:
            return {"status": "rejected", "reason": "citation_not_operand"}
        vals = []
        for op in ops:
            g2, it2 = _find(packet, op.get("citation"))
            if it2 is None:
                return {"status": "rejected", "reason": "operand_not_visible"}
            if it2.get("trust") == "document_candidate":
                return {"status": "rejected", "reason": "candidate_requires_verified_fact"}
            if it2.get("channel") == "fact":
                if norm(_fact_fields(it2["text"]).get("value", "")) != norm(str(op.get("value"))):
                    return {"status": "rejected", "reason": "operand_value_mismatch"}
            elif norm(op.get("value")) not in norm(it2["text"]):
                return {"status": "rejected", "reason": "operand_not_visible"}
            try:
                vals.append(Decimal(str(op["value"]).replace(",", "")))
            except InvalidOperation:
                return {"status": "rejected", "reason": "operand_not_decimal"}
        try:
            result = vals[0] / vals[1] * 100 if claim.kind == "ratio" else vals[0] - vals[1]
        except ZeroDivisionError:
            return {"status": "rejected", "reason": "zero_denominator"}
        try:
            claimed = Decimal(str(claim.value).replace(",", ""))
        except InvalidOperation:
            return {"status": "rejected", "reason": "claim_not_decimal"}
        if abs(result - claimed) > Decimal("0.01"):
            return {"status": "rejected", "reason": "calculation_mismatch"}
        return {"status": "verified", "reason": "decimal_calculation_match"}
    return {"status": "rejected", "reason": "unsupported_claim_kind"}


def controls(packet: dict, correct: Claim, mutations: list[tuple[str, Claim]]) -> list[dict]:
    out = [{"label": "correct", **validate_claim(correct, packet)}]
    for label, claim in mutations:
        out.append({"label": label, **validate_claim(claim, packet)})
    return out
