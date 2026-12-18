"""Resolve snapshot-bound annual observations and calculate with Decimal."""

from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from decimal import Decimal, localcontext
import operator
import re

from .. import access
from ..generation.calculator import _decimal_text, calculate_with_value, parse_decimal
from ..retrieval.report_governance import _identity, resolve_document_versions
from .dag_ir import FinancialDAGPlan
from .fact_extractor import canonical_metric_label
from .fact_store import connect_fact_store
from .metric_registry import STOCK_METRIC_CODES as _ANNUAL_STOCKS
from .query_plan import ALL_COVERED, METRIC_LABELS, FinancialQueryPlan, _date, document_rows


_FINANCIAL_STATEMENT = re.compile(r"利润表|损益表|资产负债表|现金流量表")
_VERSIONS = {"restated", "corrected", "revised"}
_ADJUSTED = re.compile(r"重述后|调整后|更正后|(?<!未)经重述|(?<!未)经调整")
_OPERATORS = {"gt": operator.gt, "ge": operator.ge, "lt": operator.lt, "le": operator.le, "eq": operator.eq}
_SCOPE_LABELS = {"consolidated": "合并", "parent": "母公司"}
_RANK_SENSITIVE_LABELS = {"revenue", "operating_cost"}


def _gap(code, message, *, company=None, period=None, metric_code=None):
    return {"code": code, "company": company, "period": period, "metric_code": metric_code, "message": message}


def _clean_label(value):
    return canonical_metric_label(value) or value


def _placeholders(size):
    return ",".join("?" for _ in range(size))


def _observations(path, kb_version_id, companies, metrics, periods):
    companies = [name for name in companies if access.permitted(name)]
    if not companies:
        return []
    # SQL changes only by the number of placeholders. The schema and all
    # operators are fixed, and issuer, report period, metric and KB are bound.
    sql = (
        "SELECT * FROM fact_observations WHERE kb_version_id = ? "
        f"AND company IN ({_placeholders(len(companies))}) "
        f"AND metric_code IN ({_placeholders(len(metrics))}) "
        f"AND substr(period_end, 1, 4) IN ({_placeholders(len(periods))}) "
        "ORDER BY company, period_end, metric_code, observation_id"
    )
    with closing(connect_fact_store(path)) as connection:
        return [dict(row) for row in connection.execute(sql, (kb_version_id, *companies, *metrics, *map(str, periods)))]


def _time_context(documents, cutoff, version_registry):
    rows = document_rows(documents)
    if any(not isinstance(doc.get("doc_id"), str) or len(doc["companies"]) != 1 for doc in rows):
        raise ValueError("快照财务事实要求每份登记报告对应一个发行人及 doc_id")
    governance = resolve_document_versions(rows, as_of_date=cutoff, version_registry=version_registry)
    return {doc["doc_id"]: doc for doc in rows}, governance


def _match_period(row, metric, year):
    valid_type = "point_in_time" if metric in _ANNUAL_STOCKS else "annual"
    if row["period_type"] != valid_type:
        return False
    if row["period_end"] != f"{year:04}-12-31":
        return False
    return metric in _ANNUAL_STOCKS or row["period_start"] == f"{year:04}-01-01"


def _precedence(observation, doc, metric, chosen_label):
    adjusted = observation["report_version"] in _VERSIONS or bool(_ADJUSTED.search(observation["col_header"] or ""))
    direct = observation["source_role"] == "primary_period"
    main_statement = bool(_FINANCIAL_STATEMENT.search(observation["table_title"] or ""))
    caption = _clean_label(observation["metric_label_raw"])
    preferred_caption = caption == (chosen_label or METRIC_LABELS[metric]) if metric in _RANK_SENSITIVE_LABELS else True
    return adjusted, direct, main_statement, preferred_caption, observation["filing_date"] or "", doc.get("version_rank", 1)


def _source(row, doc):
    path = doc.get("stored_pdf") or doc.get("source") or ""
    if not path and len(doc.get("sources", [])) == 1:
        path = doc["sources"][0]
    citation = {"source": path, "doc_id": row["doc_id"], "physical_page": row["physical_page"],
                "chunk_id": row["chunk_id"], "table_title": row["table_title"], "row_label": row["row_label"],
                "col_index": row["col_index"], "col_header": row["col_header"], "quote": row["raw_row_quote"]}
    return {**row, "source": path, "citation": citation}


def _pick_observation(by_cell, docs, governance, company, year, metric, scope, exact_label):
    location = {"company": company, "period": year, "metric_code": metric}
    period_rows = [row for row in by_cell[company, year, metric]
                   if row["doc_id"] in docs and docs[row["doc_id"]]["companies"] == [company]
                   and _match_period(row, metric, year)]
    active_ids = governance["active_doc_ids"]
    eligible = [row for row in period_rows if row["doc_id"] in active_ids]
    official_dates = governance.get("official_filing_date_sources", {})
    matching_scope = [
        {**row, "filing_date": official_dates[row["doc_id"]]["filing_date"]}
        if row["doc_id"] in official_dates else row for row in eligible if row["statement_scope"] == scope
    ]
    matching_label = [row for row in matching_scope if not exact_label or _clean_label(row["metric_label_raw"]) == exact_label]
    if not matching_label:
        if matching_scope:
            return None, _gap("label_conflict", f"该年度的{exact_label}科目未得到同口径证据", **location)
        if eligible:
            return None, _gap("scope_conflict", f"没有对应{_SCOPE_LABELS[scope]}口径的观测", **location)
        excluded = set(governance["future_excluded_doc_ids"]) | set(governance["unknown_filing_date_doc_ids"])
        if any(row["doc_id"] in excluded for row in period_rows):
            return None, _gap("filing_cutoff", "该观测的报告在截止日尚未披露，或披露时点无法核实", **location)
        return None, _gap("missing_observation", "未在有效年报中找到所问年度和科目的可用观测", **location)

    def key(row):
        return _precedence(row, docs[row["doc_id"]], metric, exact_label)

    # Only a newer, comparable, verified disclosure can supersede the original.
    # Resolve ties before comparing values, so disagreement cannot hide a conflict.
    originals = [r for r in matching_label if r["source_role"] == "primary_period"]
    original = max(originals, key=key, default=None)
    if original and original["verification_status"] == "verified":
        comparisons = []
        for item in matching_label:
            identity = _identity(docs[item["doc_id"]])
            if (item["source_role"] == "comparative_period" and identity
                    and identity[1][1] > original["period_end"]
                    and item["verification_status"] == "verified"
                    and "调整前" not in item["col_header"]
                    and not _incompatible_captions((original, item))):
                comparisons.append((identity[1][1], item))
        if comparisons:
            latest = max(end for end, _ in comparisons)
            candidates = [item for end, item in comparisons if end == latest]
            if any(Decimal(r["normalized_value_yuan"]) != Decimal(original["normalized_value_yuan"])
                   for r in candidates):
                matching_label = candidates
    best_key = max(map(key, matching_label))
    best = [row for row in matching_label if key(row) == best_key]
    values = {(row["verification_status"], row["normalized_value_yuan"], row["currency"]) for row in best}
    if len(values) != 1:
        return None, _gap("observation_conflict", "同等权威的披露值冲突，无法唯一取数", **location)
    row = min(best, key=lambda item: (item["physical_page"], item["col_index"], item["observation_id"]))
    if row["verification_status"] == "not_listed_on_statement":
        return None, _gap("not_listed_on_statement", "已核对资产负债表，未列示该科目", **location)
    if row["verification_status"] == "blank_cell":
        return None, _gap("blank_cell", "已定位到空白单元格，原报表未给出数字", **location)
    if row["verification_status"] != "verified":
        return None, _gap("unverified_observation", "表格中的期间、金额或单位无法无歧义核对", **location)
    if row["currency"] not in {"CNY", "RMB"} or row["normalized_value_yuan"] is None:
        return None, _gap("currency_unsupported", "无法将原币种与人民币金额无损对齐", **location)
    source = _source(row, docs[row["doc_id"]])
    if (original and original["verification_status"] == "verified" and row["source_role"] == "comparative_period"
            and Decimal(row["normalized_value_yuan"]) != Decimal(original["normalized_value_yuan"])):
        source.update(differs_from_original=True, original_observation_id=original["observation_id"],
                      original_value_yuan=original["normalized_value_yuan"],
                      original_citation=_source(original, docs[original["doc_id"]])["citation"])
    if not source["source"]:
        return None, _gap("missing_source", "快照未登记该观测的 PDF 证据路径", **location)
    return source, None


def _select_observations(rows, docs, governance, plan, companies):
    groups = defaultdict(list)
    for row in rows:
        groups[row["company"], int(row["period_end"][:4]), row["metric_code"]].append(row)
    observations, gaps = {}, []
    labels = dict(plan.formula_spec.metric_labels)
    for company in companies:
        for year in plan.periods:
            for metric in plan.metrics:
                item, gap = _pick_observation(groups, docs, governance, company, year, metric,
                                              plan.statement_scope, labels.get(metric))
                if item is not None:
                    observations[company, year, metric] = item
                else:
                    gaps.append(gap)
    return observations, gaps


def _operand(item, role):
    if item is None:
        return None
    return {**item, "role": role, "value": item["normalized_value_yuan"], "unit": "人民币元",
            "raw_unit": item["unit"],
            "scope": _SCOPE_LABELS[item["statement_scope"]]}


def _unavailable(reason):
    return {"status": "rejected", "computed_value": None, "result_unit": "", "formula": "", "reason": reason}


def _incompatible_captions(operands):
    first, second = operands
    return (first["metric_code"] == second["metric_code"] and first["metric_code"] in _RANK_SENSITIVE_LABELS
            and _clean_label(first["metric_label_raw"]) != _clean_label(second["metric_label_raw"]))


def cagr_value(a, b, n):
    return ((a / b) ** (Decimal(1) / Decimal(n)) - 1) * 100


def _cagr_with_value(end, start, n):
    a, b = parse_decimal(end["value"]), parse_decimal(start["value"])
    if b <= 0:
        return _unavailable("CAGR 基数须大于 0，零基数或负基数拒算"), None
    if a < 0:
        return _unavailable("CAGR 期末值为负，无法计算可解释的复合增长率"), None
    with localcontext() as ctx:
        ctx.prec = 220
        raw = cagr_value(a, b, n)
        value = _decimal_text(raw, 2)
    return {"status": "verified", "computed_value": value, "result_unit": "%",
            "formula": f"(({a} ÷ {b}) ^ (1 ÷ {n}) − 1) × 100 = {value}%", "reason": ""}, raw


def calculation_with_value(plan, metric, companies, periods, first, second):
    raw = None
    operation = plan.operation
    roles = {"ratio": ("numerator", "denominator"), "diff": ("left", "right"),
             "yoy": ("current", "prior"), "cagr": ("current", "prior")}[operation]
    operands = [_operand(first, roles[0]), _operand(second, roles[1])]
    if not all(operands):
        result = _unavailable("缺少对应公司、科目或年度的操作数")
    elif operation != "ratio" and _incompatible_captions(operands):
        result = _unavailable("原始科目不同，无法将营业收入与营业总收入或营业成本与营业总成本直接比较")
    elif operation == "cagr":
        result, raw = _cagr_with_value(*operands, plan.formula_spec.n)
    else:
        op = {"yoy": "yoy_growth", "ratio": "ratio_percent", "diff": "subtract"}[operation]
        result, raw = calculate_with_value(op, operands)
        if result["status"] == "verified" and operation == "diff" and plan.formula_spec.absolute:
            raw = raw.copy_abs()
            value = _decimal_text(raw)
            expression = result["formula"].rsplit(" = ", 1)[0]
            result.update(computed_value=value, formula=f"|{expression}| = {value}{result['result_unit']}")
    payload = {"operation": operation, "company": companies[0] if len(companies) == 1 else None,
               "companies": list(companies), "metric_code": metric, "periods": list(periods),
               "operands": operands, **result}
    if operation == "cagr":
        payload["n"] = plan.formula_spec.n
    return payload, raw


def calculation_inputs(plan, companies):
    """Single source of operand order for the legacy executor and DAG adapter."""
    spec = plan.formula_spec
    metric = spec.numerator or plan.metrics[0]
    if plan.operation == "ratio" or (plan.operation == "diff" and spec.denominator):
        for company in companies:
            for year in plan.periods:
                yield (company,), (year,), (company, year, metric), (company, year, spec.denominator)
    elif plan.operation == "diff" and len(plan.periods) == 1:
        year, = plan.periods
        if len(companies) == 2:
            yield companies, (year,), (companies[0], year, metric), (companies[1], year, metric)
    elif plan.operation in {"diff", "cagr", "yoy"}:
        if plan.operation == "cagr":
            spans = [(spec.start_period, spec.end_period)]
        elif plan.operation == "diff":
            spans = [(min(plan.periods), max(plan.periods))]
        else:
            spans = [(year - 1, year) for year in plan.periods if year - 1 in plan.periods]
        for company in companies:
            for start, end in spans:
                yield (company,), (start, end), (company, end, metric), (company, start, metric)


def _calculate_plan(plan, observations, companies):
    return [calculation_with_value(plan, first[2], owners, periods, observations.get(first), observations.get(second))[0]
            for owners, periods, first, second in calculation_inputs(plan, companies)]


def _rank(plan, observations):
    if plan.operation not in {"rank", "filter"}:
        return [], []
    metric = plan.formula_spec.numerator or plan.metrics[0]
    threshold = plan.formula_spec.threshold
    groups = defaultdict(list)
    for row in observations.values():
        if row["metric_code"] == metric:
            groups[int(row["period_end"][:4])].append(row)
    result, gaps = [], []
    for year, rows in sorted(groups.items()):
        if metric in _RANK_SENSITIVE_LABELS and len({_clean_label(row["metric_label_raw"]) for row in rows}) > 1:
            gaps.append(_gap("ranking_caption_conflict", "各公司披露的原始科目不一致，不能在同一榜单混排",
                             period=year, metric_code=metric))
            continue
        qualified = [(row, parse_decimal(row["normalized_value_yuan"])) for row in rows]
        if threshold is not None:
            compare = _OPERATORS[plan.formula_spec.comparator]
            qualified = [(row, value) for row, value in qualified if compare(value, parse_decimal(threshold))]
        qualified.sort(key=lambda pair: pair[0]["company"])
        qualified.sort(key=lambda pair: pair[1], reverse=plan.formula_spec.descending)
        last, rank = None, 0
        for position, (row, value) in enumerate(qualified, start=1):
            if value != last:
                rank = position
            if plan.top_n is not None and rank > plan.top_n:
                break
            result.append({"rank": rank, "company": row["company"], "metric_code": metric, "period": year,
                           "value": row["normalized_value_yuan"], "unit": "人民币元", "observation": row})
            last = value
    return result, gaps


def _target_company(plan, observations, calculations, ranking, companies):
    if len(companies) == 1 and plan.operation not in {"rank", "filter"}:
        return companies[0], "问题指定发行人"
    selection = plan.formula_spec.narrative_selection
    metric = plan.formula_spec.numerator or plan.metrics[0]
    final_year = max(plan.periods)
    values = {}
    if plan.operation in {"rank", "filter"}:
        values = {row["company"]: parse_decimal(row["value"]) for row in ranking if row["period"] == final_year}
        basis = f"库内筛选或排序入选公司的 {final_year} 年{METRIC_LABELS[metric]}"
        if len(values) == 1:
            return next(iter(values)), basis + "唯一入选"
    elif plan.operation in {"yoy", "cagr", "diff", "ratio"}:
        for entry in calculations:
            if entry["status"] != "verified" or entry["periods"][-1] != final_year or entry["company"] is None:
                continue
            operands = entry["operands"]
            # Use the unrounded ratio for comparisons. With the same strictly
            # positive interval, CAGR is monotone in end divided by start.
            with localcontext() as ctx:
                ctx.prec = 220
                a, b = map(lambda item: parse_decimal(item["value"]), operands)
                value = (a / b) if plan.operation in {"cagr", "yoy", "ratio"} else a - b
                if plan.operation == "diff" and plan.formula_spec.absolute:
                    value = value.copy_abs()
            values[entry["company"]] = value
        label = {"yoy": "同比", "cagr": "复合增长率", "ratio": "比率", "diff": "差值"}
        basis = f"库内可比公司的 {final_year} 年{METRIC_LABELS[metric]}{label[plan.operation]}"
    else:
        rows = [row for (company, year, code), row in observations.items() if year == final_year and code == metric]
        if metric in _RANK_SENSITIVE_LABELS and len({_clean_label(row["metric_label_raw"]) for row in rows}) > 1:
            return None, ""
        values = {row["company"]: parse_decimal(row["normalized_value_yuan"]) for row in rows}
        basis = f"库内可比公司的 {final_year} 年{METRIC_LABELS[metric]}"
    if not selection or len(values) < 2:
        return None, ""
    extreme = (min if selection == "lowest" else max)(values.values())
    matching = [name for name, value in values.items() if value == extreme]
    if len(matching) != 1:
        return None, ""
    return matching[0], f"{basis}{'最低' if selection == 'lowest' else '最高'}"


def _narrative_target(plan, docs, governance, observations, calculations, ranking, companies):
    company, basis = _target_company(plan, observations, calculations, ranking, companies)
    if not company or not any(row["company"] == company for row in observations.values()):
        return None
    arithmetic_periods = list(plan.periods)
    start = plan.formula_spec.start_period
    explanation_periods = ([year for year in arithmetic_periods if year > start]
                           if plan.operation == "cagr" and start is not None else [max(arithmetic_periods)])
    labels = dict(plan.formula_spec.metric_labels)
    topics = [labels.get(metric, METRIC_LABELS[metric]) for metric in plan.metrics]
    return explanation_target(docs, governance, company, arithmetic_periods, explanation_periods,
                              plan.metrics, topics, basis)


def explanation_target(docs, governance, company, arithmetic_periods, explanation_periods, metrics, topics, basis):
    annual_periods = {(f"{year}-01-01", f"{year}-12-31") for year in explanation_periods}
    allowed = []
    for doc_id in governance["active_doc_ids"]:
        doc = docs[doc_id]
        if doc["companies"] != [company]:
            continue
        identity = _identity(doc)
        if identity and identity[1] in annual_periods:
            allowed.append(doc_id)
    years_text = "、".join(f"{year}年" for year in explanation_periods)
    query = f"{company} {years_text} {'、'.join(topics)} 经营变动原因 年报附注及经营讨论原文"
    return {"company": company, "periods": arithmetic_periods, "arithmetic_periods": arithmetic_periods,
            "explanation_periods": explanation_periods, "metrics": list(metrics), "metric_labels": topics,
            "query": query, "allowed_doc_ids": sorted(allowed), "selection_basis": basis}


def execute_plan(path, plan: FinancialQueryPlan | FinancialDAGPlan, *, kb_version_id: str, as_of_date=None, documents,
                 version_registry=None):
    """Run a validated plan against a pinned SQLite file and its signed catalog."""
    if isinstance(plan, FinancialDAGPlan):
        from .dag_executor import execute_dag
        return execute_dag(path, plan, kb_version_id=kb_version_id, as_of_date=as_of_date,
                           documents=documents, version_registry=version_registry)
    if not isinstance(plan, FinancialQueryPlan) or not isinstance(kb_version_id, str) or not kb_version_id:
        raise ValueError("需要经校验的财务计划及快照版本")
    cutoff = _date(as_of_date) if as_of_date is not None else plan.as_of_date
    if plan.as_of_date is not None and cutoff != plan.as_of_date:
        raise ValueError("查询计划与固定披露截止日期冲突")
    docs, governance = _time_context(documents, cutoff, version_registry)
    legal_companies = {doc["companies"][0] for doc in docs.values()}
    covered = sorted({doc["companies"][0] for doc in docs.values()
                      if doc["doc_id"] not in governance["deprecated_doc_ids"]})
    companies = covered if plan.companies == (ALL_COVERED,) else list(plan.companies)
    if set(companies) - legal_companies:
        raise ValueError("查询公司不在快照发行人白名单")
    rows = _observations(path, kb_version_id, companies, plan.metrics, plan.periods)
    observations, gaps = _select_observations(rows, docs, governance, plan, companies)
    if not companies:
        gaps.append(_gap("no_covered_companies", "当前快照暂无可比较的库内发行人"))
    if plan.market_scope_requested:
        gaps.insert(0, _gap("market_scope_unavailable",
                            f"仅覆盖 {len(covered)} 家库内发行人，可给出库内可比结果，无法确认全市场排名"))
    calculations = _calculate_plan(plan, observations, companies)
    for row in calculations:
        if row["status"] == "rejected":
            gaps.append(_gap("calculation_rejected", row["reason"], company=row["company"],
                             period=row["periods"][-1], metric_code=row["metric_code"]))
    ranking, rank_gaps = _rank(plan, observations)
    gaps.extend(rank_gaps)
    narrative_target = None
    if plan.needs_narrative_explanation:
        narrative_target = _narrative_target(plan, docs, governance, observations, calculations, ranking, companies)
    if plan.needs_narrative_explanation and narrative_target is None:
        gaps.append(_gap("no_explanation_target", "可比事实不足，无法唯一确定需要解释的公司"))
    coverage = {"scope": "registered_companies", "covered_companies": covered, "requested_companies": companies,
                "requested_periods": list(plan.periods), "full_market_refused": plan.market_scope_requested,
                "complete": not gaps}
    status = ("partial" if gaps else "answered") if observations else "not_found"
    return {"status": status, "plan": {**plan.to_dict(), "as_of_date": cutoff}, "kb_version_id": kb_version_id,
            "as_of_date": cutoff, "observations_used": list(observations.values()), "calculations": calculations,
            "ranking": ranking, "coverage_gaps": gaps, "coverage_summary": coverage,
            **({"governance": governance} if governance.get("official_filing_date_sources") else {}),
            "narrative_target": narrative_target, "narrative_required": plan.needs_narrative_explanation}
