"""Deterministic coverage signals for evidence assembled before generation."""

from __future__ import annotations

import re

from ..data.company_identity import CompanyDirectory, normalize_name
from .bm25_store import _ACCOUNT_CAPTIONS, is_table_chunk
from .query_rewrite import BroadQueryAnalysis, _CANONICAL, broad_slot_residue, extract_broad_slots, plan_query

SCHEMA = "financial.crag_precheck.v1"
_EXPLANATION = re.compile(r"原因|为什么|为何|解释|变动|附注|明细")
_EXPLANATORY_PROSE = re.compile(r"原因|由于|源于|所致|主要由|系因|说明|管理层讨论|主营业务|面对的风险")
_NUMERIC_LINE = re.compile(r"\d[\d,.]*\s*(?:元|人|股|%|‰|倍)")
_TIME_PREFIX = re.compile(
    r"^\s*(?:假设|假如|如果|若|按|以)(?:今天|当前|目前|当时)?(?:是|为)?[\s\d年月日,，。/-]+"
)
_RECENT_YEARS = re.compile(r"(?:最近|近|过去)\s*[一二两三四五六七八九十0-9]+\s*年")
_SUBJECT = re.compile(
    r"^[\s“「]*(?:(?:请问|请说明|请给出|根据|依据|按照|"
    r"(?:请)?(?:帮我)?(?:查询|检查|核查|分析|评估|对比|比较|看看|查看|梳理|诊断))\s*)?"
    r"(?P<name>[\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9·]{1,29}?)(?:的|在)?[”」]?(?=\s|$)"
)
_GENERIC_SUBJECT = re.compile(
    r"^(?:本(?:公司|集团|企业|年度|期)|该|这|其|各|某|上述|境内|境外|国内|国外|全球|报告期|截至|比较|对比|披露)"
    r"|政策|准则|行业|市场|统计|合计|总计|平均|最高|最低|变动|变化|占比|年度|报表|确认|计量|明细|附注|原因"
    r"|核算|方法|同比|环比|金额|数量|是否|能否|有无|没有|怎么|为何|为什么"
)
_CJK_SPACING = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")


def bound_evidence_doc_ids(coverage):
    """Intersect the original issuer binding with the original active snapshot."""
    matched = coverage.get("matched_doc_ids")
    active = (coverage.get("governance") or {}).get("active_doc_ids", coverage.get("active_doc_ids"))
    allowed = set((active if matched is None else matched) or ())
    if active is not None:
        allowed.intersection_update(active)
    if matched is None and (companies := set(coverage.get("matched_companies") or ())):
        allowed.intersection_update(doc["doc_id"] for doc in coverage.get("documents", ())
                                    if companies.intersection(doc.get("companies", ())))
    uncovered = {str(year) for year in coverage.get("uncovered_years") or ()}
    allowed.difference_update(doc["doc_id"] for doc in coverage.get("documents", ())
                              if any(end[:4] in uncovered for _, end in doc.get("periods", ()) if end))
    return allowed.difference(coverage.get("excluded_older_doc_ids") or ())


def _external_subject(slots, residue, coverage, documents, bodies, formatted):
    if (not documents or coverage.get("matched_companies")
            or coverage.get("company_match_status") != "unknown"
            or not (slots["metric"] or slots["broad_topic"])):
        return None
    residue = _RECENT_YEARS.sub(" ", _TIME_PREFIX.sub("", residue))
    name = _SUBJECT.match(residue)
    if not name:
        return None
    token = name["name"]
    if not broad_slot_residue(token) or _GENERIC_SUBJECT.search(token):
        return None
    directory = CompanyDirectory([{"companies": doc["companies"], "aliases": doc.get("aliases", [])}
                                  for doc in documents])
    normalized = normalize_name(token)
    if directory.resolve(token).status != "unknown":
        return None
    # Eligible source text can contain a subsidiary or supplier mention that
    # was omitted from the prompt by the formatter's budget.
    candidates = (getattr(formatted, "trace", {}) or {}).get("input_results", ())
    if any(normalized in _CJK_SPACING.sub("", body) for body in bodies) or any(
            normalized in _CJK_SPACING.sub("", normalize_name(row.get("text"))) for row in candidates):
        return None
    return token


def _metric_aliases(metric):
    names = {metric, *(name for name, canonical in _CANONICAL.items() if canonical == metric)}
    for aliases, captions in _ACCOUNT_CAPTIONS:
        # Several BM25 expansions deliberately add related rows rather
        # than equivalent captions, such as cost when searching for margin.
        if len(captions) > 1 and aliases[0] not in {"归母净利润", "总资产"}:
            continue
        if metric in captions or metric in aliases:
            names.update((*aliases, *captions))
    return {normalize_name(name) for name in names}


def _dimensions(formatted, retrieval_trace):
    candidates = (getattr(formatted, "trace", {}) or {}).get("candidates", [])
    chunks = {(row["chunk"].get("doc_id"), row["chunk_id"]): row["chunk"] for row in candidates
              if row["decision"] == "selected"}
    for row in (retrieval_trace or {}).get("parent_results", []):
        chunks.setdefault((row["chunk"].get("doc_id"), row["chunk_id"]), row["chunk"])
    numeric = prose = False
    for context in formatted.contexts:
        chunk = chunks.get((context.doc_id, context.chunk_id), {})
        lines = [line.strip() for line in context.text.splitlines() if line.strip()]
        table = is_table_chunk(chunk) or any(line.count("|") >= 2 for line in lines)
        numeric |= table or bool(_NUMERIC_LINE.search(context.text))
        narrative = [line for line in lines if line.count("|") < 2]
        explanatory = any(_EXPLANATORY_PROSE.search(line) for line in narrative)
        # Table headings and unit lines do not turn a numeric schedule into prose.
        prose |= bool(not table and narrative or explanatory
                      or any(len(line) >= 16 and re.search(r"[。；]", line) for line in narrative))
    return numeric, prose


def _corrective_queries(query, coverage, question_type, gaps):
    planning_scope = {**coverage, "uncovered_years": coverage.get("uncovered_years") or [],
                      "broad_query": {**BroadQueryAnalysis().metadata(), **(coverage.get("broad_query") or {})}}
    base = plan_query(query, planning_scope, question_type).main_rewrite
    qualifiers = []
    if "missing_explanation_context" in gaps or "missing_broad_dimension:prose" in gaps:
        qualifiers.append("管理层讨论与分析 变动原因 附注")
    if any(gap.startswith(("missing_metric:", "missing_year:", "missing_company:")) for gap in gaps):
        missing_metrics = [gap.partition(":")[2] for gap in gaps if gap.startswith("missing_metric:")]
        qualifiers.append(" ".join([*missing_metrics, "财务报表 对应科目 附注 明细"]))
    if "missing_broad_dimension:table" in gaps:
        qualifiers.append("主要会计数据 财务报表 年度金额")
    return list(dict.fromkeys(f"{base} {suffix}" for suffix in qualifiers))[:2]


def evaluate_retrieved_evidence(query: str, coverage: dict, formatted, retrieval_trace: dict | None = None,
                                *, question_type: str = "fact") -> dict:
    """Check presence of evidence signals. The answer verifier still checks claims."""
    contexts = formatted.contexts if formatted is not None else ()
    signals = {"context_count": len(contexts), "company_coverage": 0.0, "period_coverage": 0.0,
               "term_coverage": 0.0, "aspect_coverage": None}
    receipt = {"schema": SCHEMA, "grade": "insufficient", "confidence": 0.0, "action": "skip",
               "signals": signals, "missing_signals": [], "corrective_queries": [],
               "reason": "已由前置覆盖范围或澄清守卫拦截", "corrective_attempted": False,
               "corrective_improved": False, "added_chunk_ids": []}
    if coverage.get("allow_context") is False:
        return receipt
    if not contexts:
        return {**receipt, "action": "short_circuit_insufficient", "reason": "检索后没有可用证据片段"}

    documents = coverage.get("documents") or []
    issuers = [doc for doc in documents if doc.get("companies")]
    slots, residue = extract_broad_slots(query)
    bodies = [normalize_name(context.text) for context in contexts]
    if token := _external_subject(slots, residue, coverage, issuers, bodies, formatted):
        return {**receipt, "action": "short_circuit_insufficient", "missing_signals": [f"unregistered_entity:{token}"],
                "reason": "当前知识库及召回片段均未覆盖所问主体，未调用生成模型。"}

    gaps = []
    exposed_ids = {context.doc_id for context in contexts}
    companies = coverage.get("matched_companies") or []
    groups = coverage.get("matched_company_doc_ids") or {}
    missing_companies = [company for company in companies if len(companies) >= 2 and not exposed_ids.intersection(
        groups.get(company, [doc["doc_id"] for doc in issuers if company in doc["companies"]]))]
    signals["company_coverage"] = 1 - len(missing_companies) / max(1, len(companies))
    gaps.extend(f"missing_company:{company}" for company in missing_companies)

    years = [str(year) for year in coverage.get("covered_years") or []]
    registered_years = {day[:4] for doc in documents if doc["doc_id"] in exposed_ids
                        for period in doc.get("periods", ()) for day in period if day}
    missing_years = [year for year in years if year not in registered_years
                     and not any(re.search(rf"(?<!\d){re.escape(year)}(?!\d)", body) for body in bodies)]
    signals["period_coverage"] = 1 - len(missing_years) / max(1, len(years))
    gaps.extend(f"missing_year:{year}" for year in missing_years)

    metrics = slots["metric"]
    missing_metrics = [metric for metric in metrics
                       if not any(alias in body for alias in _metric_aliases(metric) for body in bodies)]
    signals["term_coverage"] = 1 - len(missing_metrics) / max(1, len(metrics))
    gaps.extend(f"missing_metric:{metric}" for metric in missing_metrics)
    explanation_requested = bool(_EXPLANATION.search(query))
    confidence = [signals[key] for key in ("company_coverage", "period_coverage", "term_coverage")]
    broad = coverage.get("broad_query")
    if explanation_requested or broad:
        numeric, prose = _dimensions(formatted, retrieval_trace)
        if explanation_requested:
            if not prose:
                gaps.append("missing_explanation_context")
            confidence.append(float(prose))
        if broad:
            if not numeric:
                gaps.append("missing_broad_dimension:table")
            if not prose:
                gaps.append("missing_broad_dimension:prose")
            signals["aspect_coverage"] = (int(numeric) + int(prose)) / 2
            confidence.append(signals["aspect_coverage"])

    receipt.update(grade="sufficient", action="proceed", confidence=round(sum(confidence) / len(confidence), 4),
                   reason="已找到可供核验的检索证据", missing_signals=gaps)
    if gaps and bound_evidence_doc_ids(coverage):
        receipt.update(grade="ambiguous", action="corrective_retrieve",
                       corrective_queries=_corrective_queries(query, coverage, question_type, gaps),
                       reason="检索证据缺少部分问题所需的覆盖信号")
    return receipt


def pre_generation_summary(receipt):
    """Expose status and counts without internal corrective queries or chunk IDs."""
    keys = ("schema", "grade", "action", "confidence", "corrective_attempted", "corrective_improved", "after_grade")
    return {key: receipt[key] for key in keys if key in receipt}
