"""Deterministic financial query planning without widening the issuer scope."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from ..data.company_identity import CompanyDirectory
from .bm25_store import expand_bm25_query
from .evidence import _report_year_mentions

# Use unambiguous investor abbreviations here. The broader caption additions
# stay on the lexical side, where they cannot change the requested metric.
_CANONICAL = {
    "扣非归母净利润": "归属于上市公司股东的扣除非经常性损益的净利润",
    "扣非净利润": "归属于上市公司股东的扣除非经常性损益的净利润",
    "归母净利润": "归属于上市公司股东的净利润",
    "归母利润": "归属于上市公司股东的净利润",
    "营收": "营业收入",
    "经营性现金流": "经营活动产生的现金流量净额",
    "研发人数": "研发人员数量",
}
_ALIASES = re.compile("|".join(map(re.escape, sorted(_CANONICAL, key=len, reverse=True)))
                      + r"(?![率量])")
_EXPLANATION = re.compile(r"原因|为什么|为何|解释|驱动|有何影响")
_COMPOUND = re.compile(r"占比|构成|变化|变动|增减|同比")
_SPLIT = re.compile(r"[，,；;。？?]|(?:并|以及)(?:简要)?(?:说明|解释|分析|列出)|(?:及其|和)原因")


@dataclass(frozen=True)
class Subquery:
    purpose: str
    query: str
    company: str | None = None


@dataclass(frozen=True)
class QueryRewritePlan:
    main_rewrite: str
    subqueries: list[Subquery]
    synonym_expansions: list[str]
    sanitized_query: str
    bm25_query: str


def plan_query(query: str, coverage: dict, kind: str) -> QueryRewritePlan:
    uncovered = coverage["uncovered_years"]
    sanitized = query
    for mention in reversed(list(_report_year_mentions(query))):
        if int(mention[1]) not in uncovered:
            continue
        quarter = re.match(r"\s*(?:q\s*[1-4](?!\d)|第?[一二三四1-4]季度|[一二三四]季报)", query[mention.end():], re.I)
        end = mention.end() + (quarter.end() if quarter else 0)
        sanitized = sanitized[:mention.start()] + " " + sanitized[end:]
    normalized = " ".join(unicodedata.normalize("NFKC", sanitized).split())
    main = _ALIASES.sub(lambda match: _CANONICAL[match[0]], normalized)
    lexical = expand_bm25_query(sanitized)
    additions = lexical[len(sanitized):].strip().split()
    additions.extend(value for key, value in _CANONICAL.items()
                     if key in normalized and value in main and value not in additions)
    subqueries = []
    companies = coverage.get("matched_companies", [])
    if kind == "compare" and len(companies) >= 2:
        directory = CompanyDirectory(coverage.get("documents", []))
        for company in companies[:3]:
            other_aliases = {alias for other in companies if company != other for alias in directory.aliases_for(other)}
            # English stock codes must be whole tokens. Chinese short names are
            # resolved by CompanyDirectory before this plan is constructed.
            aliases = sorted(other_aliases, key=lambda alias: (-len(alias), alias))
            isolated = main
            for alias in aliases:
                pattern = re.escape(alias)
                if alias.isascii():
                    pattern = rf"(?<![A-Za-z0-9]){pattern}(?![A-Za-z0-9])"
                isolated = re.sub(pattern, " ", isolated, flags=re.IGNORECASE)
            isolated = re.sub(r"\b(?:vs|versus)\b|对比|相比", " ", isolated, flags=re.IGNORECASE)
            subqueries.append(Subquery("company", f"{company} {' '.join(isolated.split())}", company))
    elif _EXPLANATION.search(main) or _COMPOUND.search(main):
        parts = [part.strip() for part in _SPLIT.split(main) if part.strip()]
        subject = re.sub(r"为什么|为何|原因|解释", "", parts[0] if parts else main).strip()
        subqueries = [Subquery("metric", f"{subject} 金额 期末余额 合计"),
                      Subquery("explanation" if _EXPLANATION.search(main) else "composition",
                               f"{subject} {'变动原因 说明' if _EXPLANATION.search(main) else '明细 构成'}")]
    return QueryRewritePlan(main, subqueries, additions, sanitized, " ".join([sanitized, *additions]).strip())
