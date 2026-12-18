"""Shared financial question answering over one bounded retrieval result."""
from __future__ import annotations

import inspect
import json
import os
import re
import sqlite3
import time

from financial_report_rag.data.company_identity import CompanyDirectory
from financial_report_rag.pipeline_trace import _safe_snapshot, build_pipeline_trace
from financial_report_rag.request_context import RequestDisconnected, check_request_connected
from financial_report_rag.retrieval.query_service import assess_retriever_coverage, run_evidence_query
from financial_report_rag.retrieval.routed_retriever import (
    EmbeddingUnavailableError, GraphUnavailableError, graph_receipt, retrieval_error_detail,
)
from financial_report_rag.retrieval.snapshot_leases import lease_managed_answer
from .. import access
from .calculator import calculate, parse_decimal
from .citation_verifier import CitationVerifier, _anchored_numbers, literal_text_is_present, reference_number
from ..facts.dag_ir import PlannerMode
from ..retrieval.query_rewrite import (
    BUSINESS, LATEST, calendar_years, extract_broad_slots, implicit_subject, pure_narrative, valid_periods,
)
from ..retrieval.bm25_store import is_table_chunk, narrative_terms
from ..retrieval.evidence import assess_query_coverage
from .fact_answer import (FACT_PROTOCOL, NUMBER, UNIT, canonical_unit, compact, company_key, metric_text,
                          metric_years, ref_number, validate_facts)
from .context_formatter import render_context_text
from .llm_client import MissingAPIKeyError
from .prompt_builder import (SYSTEM_PROMPT, build_answer_messages, build_grounded_answer_messages,
                             build_summary_evidence_messages, with_session_background)
from .summary_evidence import build_summary_evidence_pack

FLASH_MODEL = "deepseek-flash"
FLASH_BASE_URL = "https://api.deepseek.com"


def default_deepseek_model() -> str:
    return os.getenv("DEEPSEEK_MODEL") or "deepseek-chat"


def _base_result(query, kind, identity):
    return {"query": query, "question_type": kind, "status": None, "answer": "", "missing": [],
            "scope": {"index_dir": identity.get("index_dir"), "index_id": identity.get("identity_id"),
                      "sources": []}, "references": [], "facts": [], "calculations": [], "analysis": [], "messages": [],
            "generation_mode": "default", "generation_requests": 0, "usage": None, "error": None}


def _error(result, stage, reason, exc=None):
    result.update(status="error", answer=reason, error={"stage": stage, "reason": reason})
    if exc is not None:
        result["error"]["type"] = type(exc).__name__
        result["error"]["http_status"] = getattr(exc, "status_code", None)
    return result


def _unavailable(result, reason):
    scope = result["scope"]
    location = scope.get("index_dir") or scope.get("index_id") or "所选索引"
    result.update(status="not_found", missing=[reason],
                  answer=f"{reason} 查找范围：{location}，本次检索提供的 {len(scope['sources'])} 条资料。")
    return result


# Reporting periods and explicit groups can own a metric, too.
_FINANCIAL_POSSESSOR = re.compile(
    r"(?:本期|上期|报告期(?:内)?|本年度|上年度|上年同期|期初|期末|年初|年末"
    r"|(?:前[一二三四五六七八九十0-9]+(?:名|大))?(?:供应商|客户|关联方|股东|员工))"
)


def _has_disclosed_metric(subject, bodies):
    label = metric_text(subject)
    for body in bodies:
        for line in body.splitlines():
            disclosed = re.match(r'指标“([^”]+)”的披露值为', line)
            if disclosed and metric_text(disclosed[1]) == label:
                return True
            for clause in re.split(r"[，；;。]", compact(line)):
                statement = re.sub(r"^(?:19|20)\d{2}年(?:度)?", "", clause)
                prefix = re.match(r"(.+?)(?:为|是|:)\s*(?=" + NUMBER.pattern + ")", statement)
                if prefix and metric_text(prefix[1]) == label:
                    return True
    return False


def _requested_company(query, aliases, bodies):
    """Recognize explicit report/possessive subjects without guessing from a retrieved document."""
    text = re.sub(r"^\s*(?:请问|请说明|请给出|计算)\s*", "", query)
    intro = re.match(r"^(?:根据|依据|按照|据)\s*", text)
    if intro:
        text = text[intro.end():]
    name = r'[“「]?([\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9· &]{1,30}?)[”」]?'
    dated = re.match(name + r"(?:在|的)?\s*20\d{2}(?!\d)", text)
    if dated and not re.search(r"截至|查询|报告|该公司|本公司|多少|的", dated[1]):
        return company_key(dated[1])
    possessive = re.match(name + r"的", text)
    if not possessive:
        return ""
    subject = possessive[1]
    wanted = company_key(subject)
    if wanted in aliases or intro:
        return wanted
    qualifier = text[possessive.end():].lstrip()
    # Exact table dimensions may own a measure within that table. The
    # numeric validator still checks the dimension on the cited row.
    if any(re.search(r"(?:^|;)\s*(?:产品|地区|业务):\s*" + re.escape(compact(subject)) + r"(?=;|$)",
                     compact(line))
           for body in bodies for line in body.splitlines()):
        return ""
    if re.match(r'[“「][^”」]+(?:产品|业务)[”」]的', text) and any(
        re.search(r"(?m)^(?:产品|业务)[：:]", body) for body in bodies
    ):
        return ""
    labels = re.split(r"与|和", subject)
    if _FINANCIAL_POSSESSOR.fullmatch(subject) or (
        re.match(r"(?:数值|金额|数额|值|单位|比重|比例|占比|增幅|增长率|增量|变化|相对变化率|绝对变化)", qualifier)
        and all(_has_disclosed_metric(label, bodies) for label in labels)
    ):
        return ""
    return wanted


def _scope_gap(query, body, companies, wanted, registered_owners, aliases):
    """Reject contradictions between the question and the source's known subjects."""
    owner = re.search(r"(?m)^来源公司[：:]\s*([^\n]+)", body)
    source_companies = {company_key(name) for name in registered_owners}
    if owner:
        source_companies.add(company_key(owner[1]))
    names = aliases.get(wanted, {wanted}) if wanted else {company_key(name) for name in companies or ()}
    if wanted and not re.search(r"(?:19|20)\d{2}年", query) and not source_companies:
        return "本次证据未能确认所问公司。"
    if source_companies and names and not source_companies <= names:
        return "来源公司与所问公司不符。"
    period = re.search(r"(?m)^指标期间[：:]\s*([^\n]+)", body)
    years = metric_years(query)
    if period and years and not years.intersection(re.findall(r"(?:19|20)\d{2}", period[1])):
        return "资料的指标期间与所问期间不符。"
    return ""


def _uncovered(query, facts, known_gaps):
    requested = metric_years(query)
    covered = set(re.findall(r"(?:19|20)\d{2}", " ".join(f["period"] for f in facts)))
    gaps = [f"{y}年的指标" for y in sorted(requested - covered)]
    for part in re.split(r"[？?；;]", query):
        if not re.search(r"多少|什么|哪|几|如何|分别", part):
            continue
        if any(metric_text(part.rstrip("？?")) == metric_text(gap) + suffix
               for gap in known_gaps for suffix in ("", "是什么", "是多少")):
            continue
        if not any(metric_text(f["target"]) in metric_text(part) for f in facts):
            gaps.append(part.strip())
    # A single question can request two coordinated metrics with only one “多少”.
    for left, right in re.findall(r"([\u4e00-\u9fff]+?)(?:和|以及|、)([\u4e00-\u9fff]+?)(?:分别|各是|是多少)", query):
        if not any(metric_text(f["target"]) in metric_text(left) for f in facts):
            gaps.append(left)
        if not any(metric_text(f["target"]) in metric_text(right) for f in facts):
            gaps.append(right)
    return gaps


def _text_field(item, key, *, required=False):
    value = item.get(key, "")
    if not isinstance(value, str) or (required and not value.strip()):
        raise ValueError(f"缺少有效的 {key}")
    return value.strip()


def _model_reference(value: object) -> int:
    """Coerce supported model spellings before validating against sent sources."""
    if type(value) is int and value > 0:
        return value
    if isinstance(value, str):
        match = re.fullmatch(r"(?:资料)?([1-9][0-9]*)", value)
        if match:
            return int(match[1])
    raise ValueError("引用编号须为正整数或对应的资料编号")


def _ground_fact(item, verifier):
    fields = {key: _text_field(item, key, required=key in {"label", "value", "quote"})
              for key in ("label", "company", "period", "scope", "value", "unit", "quote")}
    ref, value = _model_reference(item.get("ref")), fields["value"]
    try:
        parse_decimal(value)
    except ValueError:
        quote = verifier.anchor(ref, fields["quote"])
        if not literal_text_is_present(value, quote):
            raise ValueError("原文引文中没有所报道的事实值")
    else:
        quote = verifier.anchor(ref, fields["quote"], value, period=fields["period"])
    return {**fields, "ref": ref, "quote": quote}, [ref]


def _allow_scope_comparison(query):
    return ("合并" in query and "母公司" in query
            and bool(re.search(r"相比|比较|对比|差额|差异|相差|差多少|差几个|比值", query)))


def _ground_calculation(item, verifier, query):
    label = _text_field(item, "label", required=True)
    op = _text_field(item, "op", required=True)
    submitted = item.get("operands")
    if not isinstance(submitted, list) or len(submitted) != 2 or not all(isinstance(term, dict) for term in submitted):
        raise ValueError("缺少两项带引文的操作数")
    operands = []
    for term in submitted:
        fields = {key: _text_field(term, key, required=key in {"value", "role", "quote"})
                  for key in ("role", "value", "unit", "period", "scope", "quote")}
        ref = _model_reference(term.get("ref"))
        quote = verifier.anchor(ref, fields["quote"], fields["value"], period=fields["period"])
        operands.append({**fields, "ref": ref, "quote": quote})
    computed = calculate(op, operands, allow_scope_comparison=_allow_scope_comparison(query))
    if computed["status"] != "verified":
        raise ValueError(computed["reason"])
    return {"label": label, "op": op, "operands": operands, **computed}, [term["ref"] for term in operands]


def _ground_analysis(item, verifier):
    point = _text_field(item, "point", required=True)
    kind = _text_field(item, "kind", required=True)
    if kind not in {"source_fact", "inference"}:
        raise ValueError("分析类型须标明原文事实或推断")
    if "citations" in item:
        citations = item["citations"]
        if not isinstance(citations, list) or not citations or any(not isinstance(c, dict) for c in citations):
            raise ValueError("分析须提供一条或多条成对引用")
        pairs = ((citation.get("ref"), citation.get("quote")) for citation in citations)
    else:
        refs, quotes = item.get("refs"), item.get("quotes")
        if not isinstance(refs, list) or not isinstance(quotes, list) or not refs or not quotes:
            raise ValueError("分析须提供资料编号和原文引文")
        if len(refs) == 1:
            refs = refs * len(quotes)
        if len(refs) != len(quotes):
            raise ValueError("分析中的每个资料编号须对应一条原文引文")
        pairs = zip(refs, quotes, strict=True)
    verified_refs, original_quotes = [], []
    for submitted_ref, quote in pairs:
        ref = _model_reference(submitted_ref)
        original_quotes.append(verifier.anchor(ref, quote))
        verified_refs.append(ref)
    return {"point": point, "kind": kind, "refs": verified_refs, "quotes": original_quotes}, verified_refs


def _citation_suffix(refs):
    return "".join(f"[资料{ref}]" for ref in dict.fromkeys(refs))


def _plain_markdown(text):
    return re.sub(r"([\\\[\]<>])", r"\\\1", " ".join(text.split()))


_NON_UNIT_LABELS = {"原文短语", "短语", "文本", "无", "不适用"}
_FACT_SCOPES = {"合并": "consolidated", "母公司": "parent"}
_STATEMENT_HEADING = re.compile(
    r"(?m)^[ \t#]*(?:[(（]?[一二三四五六七八九十0-9]+[)）、.．][ \t]*)?(合并|母公司)[ \t]*"
    r"(?:资产负债表|利润表|现金流量表|(?:所有者|股东)权益变动表)(?:[（(]续[）)])?[ \t:：]*$")
_ANNUAL_FACT_PERIOD = re.compile(r"((?:19|20)[0-9]{2})(?:年(?:度)?)?")
_FACT_UNIT = rf"(?:{UNIT.pattern}|(?:万|亿)?(?:辆|股|人|名|户|台|套|件|千瓦时))(?:/[股人辆件])?"
_DECLARED_FACT_UNIT = re.compile(rf"单位(?:均)?(?:为:?|:)\(?({_FACT_UNIT})")
_INLINE_FACT_UNIT = re.compile(rf"(?<=[0-9(|])({_FACT_UNIT})(?=$|[)|、,。;:!?])")
_CAPTION_PREFIX = re.compile(r"^(?:(?:其中|减|加):|[(]?[一二三四五六七八九十0-9]+[)）、.])+")
_TABLE_HEADER_CAPTIONS = {"项目", "科目", "指标", "财务指标", "项目名称", "会计科目"}
# A value with a unit (e.g. "4.6%" or "6562.4 亿元") is not a bare Decimal.
_QUANTITY_IN_EXCERPT = re.compile(
    rf"\d|[%‰¥$€£]|[百千]分之|(?!零件)[零〇一二两三四五六七八九十百千万亿兆]+(?:余|多)?(?:{_FACT_UNIT}|万|亿|成)"
)
_PROSE_IDENTIFIERS = re.compile(
    r"(?<!\d)(?:\d{4}年\d{1,2}月\d{1,2}日|[23]d(?![a-z])|(?<=[街路巷道])\d+号)"
    r'|[“"]\d+(?:\+\d+)+[”"](?=\w{0,6}(?:战略|策略|规划|模式|体系))'
)
_YEAR_DIGITS = str.maketrans("零〇一二三四五六七八九", "00123456789")


def _prose_excerpt(fact, chunk, rows):
    """Only a literal, non-quantitative passage may replace an unsupported heading."""
    if (rows or is_table_chunk(chunk) or (fact["unit"] and fact["unit"] not in _NON_UNIT_LABELS)
            or extract_broad_slots(fact["label"])[0]["metric"]):
        return False
    # Check both strings so a number taken out of an address/date cannot pass by itself.
    return all(not _QUANTITY_IN_EXCERPT.search(_PROSE_IDENTIFIERS.sub("", compact(text)))
               for text in (fact["value"], fact["quote"]))


def _outlook_report(period, context, documents, contexts):
    """An outlook horizon on the same printed page is not a second reporting period."""
    year = _ANNUAL_FACT_PERIOD.fullmatch(compact(period))
    if not year or not context.doc_id or len(context.pages) != 1:
        return None
    prior = str(int(year[1]) - 1)
    if not any(start == prior + "-01-01" and end == prior + "-12-31"
               for doc in documents for start, end in doc.get("periods", [])):
        return None
    for other in contexts:
        if (other.doc_id == context.doc_id and other.source == context.source and other.pages == context.pages
                and re.search(rf"(?<!\d){year[1]}年", compact(other.text).translate(_YEAR_DIGITS))):
            return prior + "年报"
    return None


def _supports_fact_period(period, source, documents):
    period = compact(period)
    registered = [pair for doc in documents for pair in doc.get("periods", [])]
    if annual := _ANNUAL_FACT_PERIOD.fullmatch(period):
        year = annual[1]
        return (any(first.startswith(year + "-") and last.startswith(year + "-") for first, last in registered)
                or any(re.search(rf"(?<![0-9]){year}(?:年|[-./][0-9])", compact(line))
                       or (_table_cells(line)[:1] and _table_cells(line)[0] in _TABLE_HEADER_CAPTIONS
                           and year in _table_cells(line)[1:]) for line in source.splitlines()))
    return (literal_text_is_present(period, compact(source))
            or any(period in {last, f"{first}至{last}"} or last.endswith("-12-31") and period == f"{last[:4]}年末"
                   for first, last in registered))


def _table_cells(line):
    line = compact(line)
    return line[1:-1].split("|") if line.startswith("|") and line.endswith("|") else []


def _fact_units(quoted_lines, preceding, rows, value):
    inline = compact(quoted_lines)
    units = _INLINE_FACT_UNIT.findall(inline) + _DECLARED_FACT_UNIT.findall(inline)
    if units:
        return units

    try:
        amount = parse_decimal(value)
    except ValueError:
        amount = None
    for line in reversed(preceding.splitlines()):
        if _STATEMENT_HEADING.fullmatch(line):
            break
        if units := _DECLARED_FACT_UNIT.findall(compact(line)):
            return units
        cells = _table_cells(line)
        if amount is None or not cells or cells[0] not in _TABLE_HEADER_CAPTIONS:
            continue
        # A percent in the growth column's heading does not describe the
        # monetary values in the adjacent year columns.
        units = [unit for row in rows if len(row) == len(cells)
                 for heading, cell in zip(cells[1:], row[1:], strict=True)
                 if any(number == amount for number in _anchored_numbers(cell, cell))
                 for unit in _INLINE_FACT_UNIT.findall(heading)]
        if units:
            return units
    return []


def _verify_broad_fact(fact, context, chunk, documents, directory, *, narrative=False, outlook_contexts=()):
    company = fact["company"]
    owners = {owner for doc in documents for owner in doc.get("companies", [])}
    if company and owners and not any(directory.same_company(company, owner) for owner in owners):
        raise ValueError("所报公司与引用文档登记的公司不一致")

    quote, source = fact["quote"], context.text
    # Include the rest of the quoted line so a numeric-only quote can bind to
    # its row caption and a unit printed in that row.
    before, _, after = source.partition(quote)
    preceding, _, line_start = before.rpartition("\n")
    quoted_lines = line_start + quote + after.partition("\n")[0]
    headings = list(_STATEMENT_HEADING.finditer(preceding + "\n" + quoted_lines))
    if scope := _FACT_SCOPES.get(fact["scope"]):
        metadata_scope = context.effective_statement_scope or chunk.get("effective_statement_scope")
        if metadata_scope not in _FACT_SCOPES.values():
            metadata_scope = chunk.get("statement_scope")
        named_heading = _STATEMENT_HEADING.fullmatch(context.statement_name or "")
        heading = headings[-1] if headings else named_heading
        if (metadata_scope in _FACT_SCOPES.values() and metadata_scope != scope
                or heading and _FACT_SCOPES[heading[1]] != scope):
            raise ValueError("所报口径与引用资料的报表口径不一致")

    label = metric_text(fact["label"])
    rows = [cells for line in quoted_lines.splitlines() if (cells := _table_cells(line))]
    excerpt = narrative and label and _prose_excerpt(fact, chunk, rows)
    if excerpt and outlook_contexts:
        report = _outlook_report(fact["period"], context, documents, outlook_contexts)
        if report:
            return {**fact, "period": report, "label": "展望原文", "value": quote, "unit": ""}
    if fact["period"] and not _supports_fact_period(fact["period"], source, documents):
        raise ValueError("引用资料缺少所报期间的依据")
    captions = {metric_text(re.sub(rf"\(({_FACT_UNIT})\)$", "", _CAPTION_PREFIX.sub("", compact(row))))
                for row, *_ in rows}
    if not label or (label not in captions if rows else label not in metric_text(quoted_lines)):
        # _ground_fact already anchored both the value and its quote. A model's
        # descriptive heading is not evidence. Keep only the verbatim excerpt,
        # including any qualifiers or negation around the selected phrase.
        if excerpt:
            return {**fact, "label": "原文摘录", "value": quote, "unit": ""}
        raise ValueError("引用原文或对应行中找不到所报指标")

    if fact["unit"] and fact["unit"] not in _NON_UNIT_LABELS:
        units = {canonical_unit(item) for item in _fact_units(quoted_lines, preceding, rows, fact["value"])}
        unit = canonical_unit(fact["unit"])
        if unit not in units and "人民币" + unit not in units:
            raise ValueError("所报单位或量级与引用资料不一致")
    return fact


def _broad_fact_verifier(formatted, coverage, *, narrative=False, outlook=False):
    documents = coverage.get("documents", [])
    directory = CompanyDirectory(documents)
    contexts = {context.index: context for context in formatted.contexts}
    selected = {reference_number(candidate["reference"]["ref_id"]): candidate["chunk"]
                for candidate in formatted.trace.get("candidates", []) if candidate["decision"] == "selected"}

    def verify(fact):
        ref = fact["ref"]
        context, chunk = contexts[ref], selected.get(ref, {})
        doc_id = context.doc_id or chunk.get("doc_id")
        cited = [doc for doc in documents if doc.get("doc_id") == doc_id] if doc_id else []
        if not doc_id:
            cited = [doc for doc in documents if context.source in doc.get("sources", [])]
        return _verify_broad_fact(fact, context, chunk, cited, directory, narrative=narrative,
                                  outlook_contexts=formatted.contexts if outlook else ())

    return verify


def _render_grounded(result):
    facts = []
    for item in result["facts"]:
        keys = ("company", "period", "scope", "label")
        if compact(item["label"]) == compact(item["value"]):
            keys = keys[:-1]
        summary = " · ".join(_plain_markdown(item[key]) for key in keys if item[key])
        value, unit = item["value"].strip(), item["unit"].strip()
        if unit and unit not in _NON_UNIT_LABELS and not value.endswith(unit):
            value += unit
        value = _plain_markdown(value)
        facts.append(f"- {summary} {value} {_citation_suffix([item['ref']])}")
    calculations = [
        f"- {_plain_markdown(item['label'])}。{_plain_markdown(item['formula'])} "
        + _citation_suffix(term["ref"] for term in item["operands"])
        for item in result["calculations"]
    ]
    analysis = [
        f"- {'【原文事实】' if item['kind'] == 'source_fact' else '【基于原文推断】'}"
        f"{_plain_markdown(item['point'])} {_citation_suffix(item['refs'])}"
        for item in result["analysis"]
    ]
    gaps = [f"- {_plain_markdown(gap)}" for gap in result["missing"]]
    sections = (("原文事实", facts), ("计算结果", calculations), ("原文解释与分析", analysis), ("证据缺口", gaps))
    return "\n\n".join(f"### {title}\n\n" + "\n".join(lines) for title, lines in sections if lines)


def _apply_grounded_answer(result, data, query, sources, references, *, verify_fact_metadata=None):
    if not isinstance(data, dict) or data.get("status") not in ("answered", "partial", "insufficient"):
        raise ValueError("回答缺少有效的状态字段")
    sections = {key: data.get(key, []) for key in ("facts", "calculations", "analysis", "missing")}
    if any(not isinstance(items, list) for items in sections.values()):
        raise ValueError("事实、计算、分析和缺口须为数组")
    missing = sections.pop("missing")
    if any(not isinstance(gap, str) for gap in missing):
        raise ValueError("缺口须为文字说明")
    gaps = [gap.strip() for gap in missing if gap.strip()]
    verified_refs = set()
    rejected = False
    verifier = CitationVerifier(sources, references)
    handlers = (
        ("facts", "原文事实", _ground_fact),
        ("calculations", "计算", lambda item, checker: _ground_calculation(item, checker, query)),
        ("analysis", "分析", _ground_analysis),
    )
    for key, title, handler in handlers:
        for index, item in enumerate(sections[key], start=1):
            name = item.get("label") if isinstance(item, dict) else None
            label = name.strip() if isinstance(name, str) and name.strip() else f"第 {index} 条{title}"
            try:
                if not isinstance(item, dict):
                    raise ValueError("条目格式无效")
                grounded, refs = handler(item, verifier)
                if key == "facts" and verify_fact_metadata is not None:
                    grounded = verify_fact_metadata(grounded)
            except ValueError as exc:
                rejected = True
                gaps.append(f"{label}未获核验。{exc}。")
                continue
            result[key].append(grounded)
            verified_refs.update(refs)
    if rejected or verified_refs:
        result["verification_status"] = "failed" if rejected else "verified"
    if data["status"] in {"partial", "insufficient"} and not gaps:
        gaps.append("已发送资料未能覆盖问题的全部要求。")
    if not verified_refs and not gaps:
        raise ValueError("回答未提供可核验内容或证据缺口")
    result["missing"] = list(dict.fromkeys(gaps))
    if data["status"] == "insufficient" and not result["facts"] and not result["calculations"]:
        # Explanation-only citations cannot turn an explicit refusal into a
        # grounded answer. Keep the missing reason and omit its claim references.
        result.update(status="not_found", references=[], analysis=[])
    else:
        result["references"] = [ref for ref in references if reference_number(ref.get("ref_id")) in verified_refs]
        result["status"] = "not_found" if not verified_refs else "partial" if gaps else "answered"
    result["answer"] = _render_grounded(result)


def _supports_request_id(fn) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return "request_id" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _has_readback_failure(formatted):
    return any(item.get("action") == "skip_whole_evidence" and item.get("code") != "evidence_over_budget"
               or item.get("code") == "missing_evidence_text" for item in formatted.skipped)


def answer_from_evidence(query, question_type, execution, *, client_factory, dry_run=False, summary_config=None,
                         answer_engine=None, request_id=None, session_background=""):
    """Answer using exactly the formatted sources returned by run_evidence_query."""
    fmt, coverage = execution["formatted"], execution["coverage"]
    record = execution["record"]
    result = _base_result(query, question_type, record["index_identity"])
    requested_graph = record.get("graph_mode_requested", "off")
    if requested_graph != "off":
        result.update(graph_mode_requested=requested_graph, graph_retrieval=record.get("graph_retrieval"))
    broad = coverage.get("broad_query")
    outlook = "展望" in query and not extract_broad_slots(query)[0]["metric"]
    narrative = coverage.get("scope_bound") and (outlook or pure_narrative(query))
    legacy = not broad and (answer_engine or os.getenv("FINANCIAL_RAG_ANSWER_ENGINE")) == "legacy"
    result["answer_engine"] = "legacy" if legacy else "grounded"
    result["scope"]["sources"] = [{k: ref.get(k) for k in ("ref_id", "source", "pages")} for ref in fmt.references]
    if not coverage.get("allow_context", True):
        return _unavailable(result, coverage["message"])
    if _has_readback_failure(fmt):
        return _error(result, "readback", "来源回读失败，无法验证本次证据。")
    sources = {c.index: c.text for c in fmt.contexts if c.text.strip()}
    if not fmt.text.strip() or not sources:
        if fmt.skipped:
            return _error(result, "context", "已找到候选资料，但本次未能组装可核验上下文。")
        return _unavailable(result, "检索和范围检查后没有可用资料。")

    if legacy and question_type == "fact":
        if not dry_run:
            from .statement_row import printed_statement_answer
            original = printed_statement_answer(query, fmt, coverage)
            if original is not None:
                result.update(original)
                return result
        owners, aliases = {}, {}
        for document in coverage.get("documents", []):
            companies = document.get("companies", [])
            for path in document.get("sources", []):
                owners.setdefault(path, set()).update(companies)
            for alias in document.get("aliases", []):
                aliases.setdefault(company_key(alias), set()).update(company_key(name) for name in companies)
        aliases = {alias: names for alias, names in aliases.items() if len(names) == 1}
        wanted = _requested_company(query, aliases, sources.values())
        scope_gaps = {
            c.index: _scope_gap(query, sources[c.index], coverage.get("matched_companies"), wanted,
                                owners.get(c.source, ()), aliases)
            for c in fmt.contexts if c.index in sources
        }
        allowed = {i: body for i, body in sources.items() if not scope_gaps[i]}
        if not allowed:
            return _unavailable(result, next(iter(scope_gaps.values())))
        # Preserve original reference numbers when excluding out-of-scope bodies.
        context = render_context_text([c for c in fmt.contexts if c.index in allowed])
        result["messages"] = [{"role": "system", "content": SYSTEM_PROMPT + "\n" + FACT_PROTOCOL},
                              {"role": "user", "content": f"问题：{query}\n可用资料：\n{context}"}]
        sources = allowed
    elif legacy and question_type == "compare":
        result["messages"] = build_answer_messages(query, question_type, fmt.text)
        result["messages"][0]["content"] += (
            "\n" + FACT_PROTOCOL + "\n比较题仅提供可分别验证的事实。每条事实增加 company 字段，"
            "必须指向明确标明来源公司的资料。没有证据的对象列为缺口，不输出比较结论。"
        )
    elif question_type == "summary" and summary_config and not broad:
        context = build_summary_evidence_pack(query, fmt, summary_config)
        if legacy:
            result["messages"] = build_summary_evidence_messages(query, context)
            result["messages"][0]["content"] += "\n" + FACT_PROTOCOL
        else:
            result["messages"] = build_grounded_answer_messages(query, context)
        # Validate quotes within their own presented block, never against
        # content omitted by the evidence-pack budget.
        blocks = re.split(r"(?m)^\[资料(\d+)\] source=[^\n]*\n", context)
        sources = {int(index): text for index, text in zip(blocks[1::2], blocks[2::2])
                   if int(index) in sources}
        result["generation_mode"] = "summary_evidence_pack"
    elif legacy:
        result["messages"] = build_answer_messages(query, question_type, fmt.text)
        result["messages"][0]["content"] += "\n" + FACT_PROTOCOL
    else:
        result["messages"] = build_grounded_answer_messages(query, fmt.text, broad_query=broad)
        if BUSINESS.search(query):
            result["messages"][0]["content"] += "\n业务范围按报告期内实际主营业务回答，不得以注册经营范围替代。"
        if narrative:
            result["messages"][0]["content"] += (
                "\n叙事问题只回答所问主题，避免附带未要求的财务指标。文字事实的 label 和 value 均取自同一条连续引文，"
                "归纳要点放入 analysis 并逐条引用原文。保留限定语、否定词及计划与已发生事项的区别。"
                "若问工商注册范围，优先说明年报披露的最近一次变更日期和相应范围，区分历史记录。")
        if coverage.get("follow_up_topics"):
            result["messages"][0]["content"] += "\n逐项核验各子问题，并分别给出原文引文。证据不足的子项须逐项列入缺口。"
        if not dry_run and coverage.get("uncovered_years"):
            result["messages"][0]["content"] += f"\n仅回答可核验部分，以下年份没有报告，须列为缺口：{coverage['uncovered_years']}。"
    if dry_run:
        result["answer"] = "当前为 dry-run，仅展示检索证据与提示词。"
        return result
    if session_background:
        result["messages"] = with_session_background(result["messages"], session_background)

    check_request_connected()
    try:
        client = client_factory()
        options = {"response_format": {"type": "json_object"}}
        if getattr(getattr(client, "config", None), "model", None) == FLASH_MODEL:
            options["extra_body"] = {"thinking": {"type": "disabled"}}
        if request_id and _supports_request_id(client.generate_response):
            options["request_id"] = request_id
        result["model"] = getattr(getattr(client, "config", None), "model", None)
        started = time.perf_counter()
        result["generation_requests"] = 1
        response = client.generate_response(result["messages"], **options)
    except RequestDisconnected:
        raise
    except MissingAPIKeyError as exc:
        return _error(result, "generation", "未配置 API Key，请设置对应环境变量（如 DEEPSEEK_API_KEY）或通过参数传入。", exc)
    except Exception as exc:
        return _error(result, "generation", "生成服务未能返回回答。", exc)
    finally:
        if result["generation_requests"]:
            result["generation_seconds"] = time.perf_counter() - started
    check_request_connected()
    try:
        usage = getattr(response, "usage", None)
        if usage is not None:
            result["usage"] = {k: getattr(usage, k, None) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
        choice = response.choices[0]
        result["raw_response"] = choice.message.content
        result["finish_reason"] = getattr(choice, "finish_reason", None)
        if result["finish_reason"] not in ("stop", None):
            raise ValueError("模型输出被截断或未正常结束")
        data = json.loads(choice.message.content)
        if not legacy:
            strict = broad or coverage.get("follow_up_topics") or coverage.get("scope_bound") or coverage.get("uncovered_years")
            verify_fact_metadata = (_broad_fact_verifier(fmt, coverage, narrative=narrative, outlook=outlook)
                                    if strict else None)
            _apply_grounded_answer(result, data, query, sources, fmt.references,
                                   verify_fact_metadata=verify_fact_metadata)
            if broad and broad["missing_coverage"]:
                result["missing"] = list(dict.fromkeys([*result["missing"], *broad["missing_coverage"]]))
                if result["status"] == "answered":
                    result["status"] = "partial"
                result["answer"] = _render_grounded(result)
            return result
        lines, refs, facts, gaps = validate_facts(
            data, query, sources, fmt.references, comparison=question_type == "compare"
        )
        if not facts:
            raise ValueError("模型未提供可验证事实，现有证据无法独立确认资料不足")
        gaps = list(dict.fromkeys(gaps + _uncovered(query, facts, gaps)))
        result.update(facts=facts, missing=gaps, answer="\n\n".join(lines))
        if gaps:
            result["answer"] += "\n\n缺少依据：" + "；".join(gaps)
        result["references"] = [r for r in fmt.references if ref_number(r["ref_id"]) in refs]
        result["status"] = "partial" if result["missing"] else "answered"
    except (ValueError, ArithmeticError, TypeError, KeyError, IndexError, AttributeError) as exc:
        reason = str(exc) if type(exc) is ValueError else "返回格式无法解析或引用无效"
        return _error(result, "validation", f"模型输出未通过核验：{reason}。", exc)
    return result


def _scope_query(query, coverage, cutoff):
    """Resolve report defaults only from eligible, single-owner documents."""
    documents = coverage.get("documents", [])
    matched = coverage.get("matched_companies", [])
    owners = {name for row in documents for name in row["companies"]}
    defaults = []
    if not matched and len(owners) == 1 and implicit_subject(query) and coverage.get("allow_context"):
        matched = list(owners)
        query = f"{matched[0]} {query}"
        defaults.append(f"当前库仅有一家有效公司，按{matched[0]}回答")
    if len(matched) != 1:
        return query, defaults, None
    periods = valid_periods(documents, matched[0])
    slots, _ = extract_broad_slots(query)
    chosen = None
    latest = LATEST.search(query)
    narrative = narrative_terms(query)
    if periods and not slots["year"] and (latest or narrative or slots["metric"] and not re.search(
            r"近|过去|连续|历年|排名|最高|最低|年度间", query)):
        annual = [key for key in periods if key.endswith("年")]
        choices = list(periods) if latest and latest[0] != "最新一年" else annual
        if choices:
            ends = {doc["doc_id"]: doc["periods"][0][1] for doc in documents if doc.get("periods")}
            chosen = max(choices, key=lambda k: max(ends[d] for d in periods[k]))
            prefix = f"截至 {cutoff}，" if cutoff else ""
            defaults.append(prefix + ("按最新有效报告" if latest else "未指定年份，默认使用最新有效报告") + f"（{chosen}）")
            query = LATEST.sub(chosen, query) if latest else f"{query.rstrip('？?')} {chosen}"
    if BUSINESS.search(query):
        defaults.append("默认按报告期内实际主营业务口径回答")
    if not chosen and len(slots["year"]) == 1 and (narrative or "展望" in query or "收入结构" in query):
        chosen = slots["year"][0]
    return query, defaults, periods.get(chosen)


def _attach_follow_up(result, query, coverage, defaults, cutoff, rewrite, *, research_intent=None):
    """Offer only registered alternatives after citation and calculation verification."""
    result["follow_up"] = None
    result.setdefault("follow_up_suggestions", [])
    broad = result.get("broad_query") or {}
    notes = list(dict.fromkeys([*defaults, *result.get("assumed_defaults", []), *broad.get("assumed_defaults", [])]))
    result["assumed_defaults"] = notes
    status = result["status"]
    if notes and not broad and status in {"answered", "partial", "dry_run"}:
        result["answer_scope_note"] = "\n".join(notes)
        result["answer"] += "\n\n" + result["answer_scope_note"]
    companies = coverage.get("matched_companies", [])
    if len(companies) != 1 or result.get("clarification") or status == "error":
        return
    company = companies[0]
    periods = valid_periods(coverage.get("documents", []), company)
    if not periods:
        return
    slots, _ = extract_broad_slots(query)
    annual = sorted(k for k in periods if k.endswith("年"))
    covered = [k for k in slots["year"] if k in periods]
    outside = coverage.get("code") in {"outside_registered_report_periods", "no_effective_report_version"}
    gap = outside or bool(coverage.get("uncovered_years")) or status == "partial"
    focus = covered or annual[-1:] or sorted(periods)[-1:]
    period = focus[-1]
    selected = rewrite.get("selected_topics", [])
    scope = "母公司口径" if "母公司口径" in slots["scope"] else "合并口径"
    subject = f"{company} {period}{scope}"
    principal = bool(BUSINESS.search(query) or "实际主营业务" in query)
    answered = list(rewrite.get("answered_topics", []))
    if status in {"answered", "partial"} and result.get("references"):
        if status == "answered":
            answered.extend(selected)
            labels = {item["label"] for item in result.get("facts", []) if item.get("label")}
            if "营业收入" in labels:
                answered.append("revenue")
            if labels.intersection({"归母净利润", "归属于母公司所有者的净利润"}):
                answered.append("profit")
            if any("毛利率" in item.get("label", "") for item in result.get("calculations", [])):
                answered.append("profitability")
        if principal and status == "answered":
            answered.append("principal_business")
    options = []

    def offer(topic, label, question, *keywords):
        if topic in answered or topic in selected or len(options) >= 4:
            return
        options.append({"ordinal": len(options)+1, "label": label, "query": question,
                        "topic": topic, "keywords": list(keywords)})

    if gap:
        reason = "partial_answer" if status == "partial" else "coverage_gap_alternative"
        metric = "、".join(slots["metric"]) or ("实际主营业务" if principal else "经营情况")
        if status == "partial" and len(annual) >= 2 and slots["metric"]:
            focus = annual[-2:]
            label = f"{'与'.join(focus)}{metric}对比"
            offer("comparison", label, f"{company} {'与'.join(focus)}{scope}{metric}分别是多少？", "对比", "同比")
        elif outside or coverage.get("uncovered_years"):
            offer("principal_business" if principal else "latest", f"改查{period}{metric}",
                  f"{subject}{metric}是什么？", "最新", "改查")
        offer("outlook", f"{period}未来发展与经营展望", f"{subject}报告披露的未来发展计划与经营展望是什么？", "未来", "展望", "计划")
    elif status == "not_found":
        return
    elif principal or "principal_business" in answered:
        reason = "business_scope_default"
        offer("registered_business_scope", "工商注册经营范围", f"{subject}报告披露的工商注册经营范围是什么？",
              "工商", "注册", "经营范围", "营业执照")
        offer("revenue_breakdown", "分产品/分地区收入结构", f"{subject}营业收入按产品和地区的收入结构如何？",
              "收入结构", "分产品", "分地区", "收入构成")
        earnings = "归母净利润" if scope == "合并口径" else "净利润"
        offer("profitability", "盈利能力与毛利率变化", f"{subject}营业收入、{earnings}及毛利率变化如何？",
              "盈利能力", "盈利", "利润", "毛利率")
    elif broad or notes:
        reason = "broad_overview" if broad else "assumed_defaults"
        if "营业收入" not in slots["metric"]:
            offer("revenue", "营业收入", f"{subject}营业收入是多少？", "营收")
        if "归母净利润" not in query and "母公司口径" not in scope:
            offer("profit", "归母净利润", f"{subject}归母净利润是多少？", "利润")
    else:
        result["follow_up_suggestions"] = []
        return
    result["follow_up_suggestions"] = [option["query"] for option in options]
    if not options:
        return
    prompt = f"{company}（{period}）还有以下可选方向，想继续看哪一项？" if not gap else "如需继续，可以改查以下已登记报告。"
    # Never export model-provided missing labels or draft text via the session/SSE card.
    gaps = [f"{year}年没有有效报告" for year in coverage.get("uncovered_years", [])]
    if layer := result.get("fact_layer"):
        gaps.extend(item["message"] for item in layer.get("coverage_gaps", []) if item.get("message"))
    if gap and not gaps:
        gaps.append("所问期间没有有效报告" if outside else "已核验资料只覆盖问题的一部分")
    result["follow_up"] = {
        "active": True, "prompt": prompt, "options": options, "reason": reason,
        "answered_topics": list(dict.fromkeys(answered)), "pending_gaps": list(dict.fromkeys(gaps)),
        "assumed_defaults": notes, "research_intent": research_intent,
        "context_snapshot": {"companies": companies, "periods": focus, "as_of_date": cutoff,
                             "statement_scope": "parent" if scope.startswith("母") else "consolidated"},
    }


@lease_managed_answer
def answer_question(retriever_factory, query, question_type="auto", *, index_identity=None, client_factory,
                    index_dir=None, kb_version=None,
                    question_id="demo_001", context_config=None, summary_config=None, dry_run=False,
                    as_of_date=None, version_registry=None, agent_mode="off", max_agent_steps=2,
                    session_id=None, session_rewrite=None, progress=None, answer_engine=None, rollout_bucket=None,
                    context_mode="stateless", memory_context=None, request_id=None, graph_mode_requested="off",
                    use_fact_layer=True, planner_mode: PlannerMode = "rules", qa_mode="legacy"):
    """Run a scoped query. Evidence consumers may bypass the audited fact shortcut."""
    from ..agent.bounded_agent import correct_pre_generation_evidence, run_bounded_agent, validate_agent_options
    from ..facts.answer_path import compose_fact_answer, explanation_coverage, run_fact_query
    from ..retrieval.evidence_evaluator import evaluate_retrieved_evidence
    from ..retrieval.index_identity import read_index_identity, snapshot_trace_fields
    from ..retrieval.query_rewrite import analyze_broad_query, bind_broad_coverage, correct_financial_typos
    from ..retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig
    from ..service.context_mode import display_amounts, resolve_context

    check_request_connected()
    if not access.safe_input(query):
        raise ValueError("查询未通过安全检查")
    validate_agent_options(agent_mode, max_agent_steps)
    index_identity = index_identity or {}
    if index_dir is not None:
        if index_identity:
            raise ValueError("请提供索引目录或已钉死的索引身份，其一即可")
        index_identity = read_index_identity(index_dir, kb_version=kb_version)
    elif kb_version is not None:
        raise ValueError("kb_version 需要 KB 根目录")

    def make_retriever():
        if index_dir is None:
            return retriever_factory()
        kwargs = RoutedRetrieverConfig(index_dir=index_identity["index_dir"])
        return retriever_factory(kwargs) if retriever_factory else RoutedRetriever(kwargs)

    if qa_mode not in ("legacy", "llm_native"):
        raise ValueError("unknown qa_mode")
    if qa_mode == "llm_native":
        from ..agent.native_qa import answer_native
        return answer_native(_base_result(query, question_type, index_identity), identity=index_identity,
                             retriever_factory=make_retriever, client_factory=client_factory, query=query,
                             memory=memory_context or {}, context_mode=context_mode, session_id=session_id,
                             as_of_date=as_of_date, progress=progress, question_id=question_id, request_id=request_id,
                             rollout_bucket=rollout_bucket, dry_run=dry_run)
    observation = {"progress": progress} if progress else {}
    pre_generation_traces = []
    query, typo_corrections = correct_financial_typos(query)
    if typo_corrections:
        observation["typo_corrections"] = typo_corrections
    requested_type = question_type
    classify_ms = None
    memory = None
    if memory_context is not None or context_mode != "stateless":
        memory = resolve_context(query, context_mode, memory=memory_context, identity=index_identity,
                                 as_of_date=as_of_date, session_id=session_id)
        as_of_date = memory.as_of_date
        session_rewrite = memory.rewrite
        query = session_rewrite["standalone_query"]
        if progress:
            progress("rewrite", "applied" if session_rewrite["rewritten"] else "skipped")
    query, changes = calendar_years(query, as_of_date)
    if changes:
        observation["calendar_years"] = changes
    scope_coverage, scope_notes, bound_ids = {}, [], None
    session_background = memory.session_background if memory is not None else ""

    def with_display(result):
        if memory is not None and (conversions := display_amounts(result, memory.display_unit)):
            result["display_amounts"] = conversions
            lines = [f"- {' · '.join(_plain_markdown(item[key]) for key in ('company', 'period', 'label') if item.get(key))}"
                     f" {item['display_value']} {item['display_unit']} {_citation_suffix([item['ref']])}"
                     for item in conversions]
            result["answer"] += "\n\n展示单位换算\n" + "\n".join(lines)
        return result

    def snapshot(stage_query, result, execution, observed, answer_ms=None):
        actual_type = execution["record"]["question_type"] if execution else result.get("question_type", question_type)
        if memory is not None:
            observed = {**observed, "memory_context": memory.receipt}
        trace = build_pipeline_trace(query=stage_query, requested_type=requested_type, actual_type=actual_type,
                                    identity=index_identity, question_id=question_id, dry_run=dry_run,
                                    summary_config=summary_config, result=result, execution=execution,
                                    observed=observed, classify_ms=classify_ms, answer_ms=answer_ms,
                                    session_id=session_id, session_rewrite=session_rewrite,
                                    rollout_bucket=rollout_bucket, request_id=request_id)
        raw = execution["record"] if execution else observed.get("failed_retrieval_trace", {})
        if receipt := raw.get("graph_retrieval") or result.get("graph_retrieval"):
            trace["graph_retrieval"] = _safe_snapshot(receipt)
        return trace

    def retrieval_error(exc):
        result = _error(_base_result(query, question_type, index_identity), "retrieval",
                        "所选索引检索或证据回读失败。", exc)
        result["error"]["detail"] = retrieval_error_detail(exc)
        if isinstance(exc, GraphUnavailableError):
            result["error"]["code"] = "graph_unavailable"
            observation.setdefault("failed_retrieval_trace", {
                "graph_retrieval": graph_receipt(observation.get("graph_mode_requested", graph_mode_requested), "unavailable")
            })
        return finish(result, None)

    def search(followup, coverage, observed):
        return run_evidence_query(retriever, followup, question_type, index_identity=index_identity,
                                  question_id=question_id, context_config=context_config, observation=observed,
                                  request_id=request_id, _fixed_coverage=coverage)

    def precheck(stage_query, execution):
        nonlocal pre_generation_traces
        coverage, formatted = execution["coverage"], execution["formatted"]
        raw = execution["record"].get("retrieval_trace") or {}
        receipt = evaluate_retrieved_evidence(stage_query, coverage, formatted, raw, question_type=question_type)
        observation["pre_generation_eval"] = receipt
        if dry_run or not coverage.get("allow_context", True) or _has_readback_failure(formatted):
            return execution, None
        if receipt["action"] == "short_circuit_insufficient":
            result = _base_result(stage_query, question_type, index_identity)
            reason = receipt["reason"]
            result.update(status="not_found", answer=reason, missing=[reason])
            return execution, result
        if (receipt["action"] == "corrective_retrieve" and agent_mode == "auto" and max_agent_steps > 0
                and raw.get("retrieval_mode_actual") != "bm25_fallback" and not raw.get("fallback_reason")
                and (raw.get("cloud_rerank") or {}).get("status") != "fallback"):
            execution, pre_generation_traces = correct_pre_generation_evidence(
                execution, receipt, query=stage_query, search=search, snapshot=snapshot)
        return execution, None

    def attach_evidence_receipts(result, execution):
        if pre_eval := observation.get("pre_generation_eval"):
            result["pre_generation_eval"] = _safe_snapshot(pre_eval)
        if execution and (threshold := execution["record"]["retrieval_trace"].get("dynamic_threshold")):
            result["dynamic_threshold"] = _safe_snapshot(threshold)
        return result

    def finish(result, execution, answer_ms=None):
        check_request_connected()
        with_display(result)
        attach_evidence_receipts(result, execution)
        requested_graph = observation.get("graph_mode_requested", graph_mode_requested)
        if requested_graph != "off":
            record = execution["record"] if execution else {}
            receipt = record.get("graph_retrieval") or observation.get("failed_retrieval_trace", {}).get("graph_retrieval")
            status = "skipped_coverage" if observation.get("coverage", {}).get("allow_context") is False else "skipped"
            result.update(graph_mode_requested=requested_graph,
                          graph_retrieval=receipt or graph_receipt(requested_graph, status))
        trace = snapshot(query, result, execution, observation, answer_ms)
        result.update(run_id=trace["run_id"], pipeline_trace=trace)
        if execution:
            execution["record"].update(run_id=trace["run_id"], pipeline_trace=trace)

        def answer(merged):
            outcome = answer_from_evidence(query, question_type, merged, client_factory=client_factory,
                                           summary_config=summary_config, answer_engine=result.get("answer_engine"),
                                           request_id=request_id, session_background=session_background)
            return attach_evidence_receipts(with_display(outcome), merged)

        document_answer = result.get("fact_layer") is None and (memory is None or memory.shortcut is None)
        if document_answer or pre_generation_traces:
            if progress:
                progress("agent", "evaluating" if document_answer and agent_mode == "auto" and not dry_run else "skipped")
            result, execution = run_bounded_agent(
                result, execution, query=query, agent_mode=agent_mode if document_answer else "off",
                max_agent_steps=max(0, max_agent_steps - int(bool(pre_generation_traces))),
                dry_run=dry_run, search=search, answer=answer, snapshot=snapshot,
                pre_generation_traces=pre_generation_traces)
        if broad := observation.get("broad_query"):
            result["broad_query"] = broad
            result["follow_up_suggestions"] = broad["follow_up_suggestions"]
            if result["status"] in {"answered", "partial"}:
                footer = [*broad["assumed_defaults"]]
                if broad["coverage_note"]:
                    footer.append(broad["coverage_note"])
                if broad["assumed_defaults"] and broad["report_periods"]:
                    periods = "；".join(f"{company} {'、'.join(years)}"
                                       for company, years in broad["report_periods"].items())
                    footer.append(f"本次检索绑定报告：{periods}。")
                if footer:
                    result["answer_scope_note"] = "\n".join(footer)
                    result["answer"] += "\n\n" + result["answer_scope_note"]
        if defaults := observation.get("default_scope"):
            result["assumed_defaults"] = defaults["assumed_defaults"]
            if defaults["follow_up_suggestions"]:
                result["follow_up_suggestions"] = defaults["follow_up_suggestions"]
        if (not result.get("fact_layer") and scope_coverage.get("uncovered_years")
                and result["status"] in {"answered", "partial"}):
            for year in scope_coverage["uncovered_years"]:
                message = f"当前有效报告未覆盖{year}年。"
                if message not in result["missing"]:
                    result["missing"].append(message)
                    result["answer"] += "\n\n" + message
            result["status"] = "partial"
        # Preserve the legacy evidence-only dry-run record when there is no conversation or default.
        if not dry_run or session_rewrite is not None or scope_notes or index_identity.get("kb_version_id"):
            _attach_follow_up(result, query, scope_coverage, scope_notes, as_of_date, session_rewrite or {})
        result.update(snapshot_trace_fields(index_identity))
        if rollout_bucket is not None:
            result["rollout_bucket"] = rollout_bucket
        if session_id is not None or session_rewrite is not None:
            result.update(session_id=session_id, session_rewrite=session_rewrite)
        if memory is not None:
            result.update(memory.receipt, memory_constraint_updates=memory.updates)
        if request_id is not None:
            result["request_id"] = request_id
        if typo_corrections:
            result["typo_corrections"] = typo_corrections
        return result, execution

    def apply_scope(initial):
        nonlocal query, scope_coverage, scope_notes, bound_ids
        scope_coverage = initial
        query, scope_notes, bound_ids = _scope_query(query, initial, as_of_date)
        if session_rewrite is not None and query != session_rewrite["standalone_query"]:
            session_rewrite.update(standalone_query=query, rewritten=True)
            slots = session_rewrite["resolved_slots"]
            slots["year"] = extract_broad_slots(query)[0]["year"]
            slots["company"] = list(CompanyDirectory(initial["documents"]).match_query(query).companies)

    if index_identity.get("snapshot_dir") and (not memory or not memory.shortcut or
                                               memory.shortcut["code"] == "outside_registered_report_periods"):
        from ..service.context_mode import _read_identity_documents
        try:
            rows = _read_identity_documents(index_identity)
            if rows:
                initial = assess_query_coverage(query, rows, as_of_date=as_of_date, version_registry=version_registry,
                                                version_metadata={"documents": {doc["doc_id"]: doc for doc in rows}})
                apply_scope(initial)
        except (ValueError, OSError) as exc:
            return finish(_error(_base_result(query, question_type, index_identity), "fact_layer",
                                 "无法读取或核对当前快照的财报登记。", exc), None)
    if memory is not None and memory.shortcut is not None:
        shortcut = dict(memory.shortcut)
        code = shortcut.pop("code")
        boundary = {"allow_context": False, "code": code}
        if code == "outside_registered_report_periods" and scope_coverage.get("allow_context") is False:
            boundary = scope_coverage
            shortcut.update(answer=boundary["message"], missing=[boundary["message"]])
        observation.update(query=query, coverage=boundary)
        result = _base_result(query, question_type, index_identity)
        result.update(shortcut)
        return finish(result, None)

    cache_namespace = None
    if not dry_run:
        state = memory.receipt if memory is not None else {"context_mode": "stateless"}
        cache_namespace = (state["context_mode"], session_id, state.get("profile_id"))
    try:
        structured = None
        if (use_fact_layer and not narrative_terms(query) and "经营展望" not in query
                and "收入结构" not in query and scope_coverage.get("company_match_status") != "ambiguous"
                and not (scope_coverage and not scope_coverage.get("matched_companies") and implicit_subject(query))):
            structured = run_fact_query(index_identity, query, question_type, as_of_date=as_of_date,
                                        version_registry=version_registry, cache_namespace=cache_namespace,
                                        planner_mode=planner_mode)
    except (ValueError, sqlite3.Error, OSError) as exc:
        result = _error(_base_result(query, question_type, index_identity), "fact_layer", "无法读取或核对当前快照的财务事实。", exc)
        return finish(result, None)
    if structured is not None:
        elapsed = time.perf_counter()
        target = structured["narrative_target"]
        cutoff = structured["as_of_date"]
        narrative, execution, unavailable = None, None, False
        question_type = "fact" if target or structured["plan"]["intent"] == "lookup" else "compare"
        observation.update(coverage={"allow_context": False, "code": "structured_fact_only",
                                     **({"governance": structured["governance"]} if "governance" in structured else {})},
                           query=query.strip(), prepare_ms=structured["elapsed_ms"])
        if target and target["allowed_doc_ids"]:
            try:
                retriever = make_retriever()
                coverage = explanation_coverage(retriever, target, as_of_date=cutoff,
                                                version_registry=version_registry)
                execution = run_evidence_query(retriever, target["query"], "fact", index_identity=index_identity,
                                               question_id=question_id, context_config=context_config,
                                               observation=observation, as_of_date=cutoff,
                                               version_registry=version_registry, request_id=request_id,
                                               _fixed_coverage=coverage)
                execution, narrative = precheck(target["query"], execution)
                if narrative is None:
                    narrative = answer_from_evidence(target["query"], "fact", execution, client_factory=client_factory,
                                                     dry_run=dry_run, answer_engine="grounded", request_id=request_id,
                                                     session_background=session_background)
                unavailable = bool(narrative.get("error"))
            except RequestDisconnected:
                raise
            except GraphUnavailableError as exc:
                return retrieval_error(exc)
            except (Exception, SystemExit):
                # Retrieval and prose generation are optional once the audited numbers are available.
                unavailable = True
        result = compose_fact_answer(_base_result(query, question_type, index_identity), structured,
                                     narrative=narrative, execution=execution,
                                     explanation_error=unavailable, dry_run=dry_run)
        return finish(result, execution, structured["elapsed_ms"] + (time.perf_counter() - elapsed) * 1000)
    try:
        retriever = make_retriever()
        classify_started = time.perf_counter()
        coverage = assess_retriever_coverage(retriever, query.strip(), as_of_date=as_of_date,
                                             version_registry=version_registry)
        if not scope_coverage:
            previous_query = query
            apply_scope(coverage)
            if query != previous_query:
                coverage = assess_retriever_coverage(retriever, query, as_of_date=as_of_date,
                                                     version_registry=version_registry)
        scope_coverage = coverage
        selected = (session_rewrite or {}).get("selected_topics", [])
        if len(selected) > 1 and len(selected) == len(query.split("；")):
            coverage["follow_up_topics"] = selected
        if bound_ids and len(coverage.get("matched_companies", [])) == 1:
            owner = coverage["matched_companies"][0]
            ids = sorted(set(bound_ids).intersection(coverage.get("matched_doc_ids", [])))
            if ids:
                coverage.update(matched_doc_ids=ids, matched_company_doc_ids={owner: ids}, scope_bound=True)
        analysis = analyze_broad_query(query, coverage, question_type=question_type)
        if question_type == "auto":
            if analysis.mode == "broad_overview":
                question_type = "compare" if len(analysis.companies) >= 2 else "summary"
            else:
                question_type = "compare" if len(coverage.get("matched_company_doc_ids", {})) >= 2 else "fact"
        classify_ms = (time.perf_counter() - classify_started) * 1000
        if clarification := analysis.clarification:
            if calendar := (session_rewrite or {}).get("calendar_years") or changes:
                clarification["calendar_years"] = calendar
            coverage = {**coverage, "allow_context": False, "code": clarification["code"],
                        "message": clarification["prompt"]}
            config = getattr(retriever, "config", None)
            observation.update(query=query.strip(), coverage=coverage, prepare_ms=classify_ms,
                               mode_requested=getattr(config, "retrieval_mode", None),
                               graph_mode_requested=getattr(config, "graph_mode", graph_mode_requested))
            observation["pre_generation_eval"] = evaluate_retrieved_evidence(query, coverage, None,
                                                                             question_type=question_type)
            answer = clarification["prompt"]
            if clarification["suggested_queries"]:
                answer += "\n\n可直接查询的示例\n" + "\n".join(f"- {item}" for item in clarification["suggested_queries"])
            result = _unavailable(_base_result(query, question_type, index_identity), answer)
            result.update(clarification=clarification, missing=[clarification["reason"]])
            if progress:
                progress("retrieval", "skipped")
                progress("rerank", "skipped")
                progress("answer", "skipped")
            return finish(result, None)
        coverage = bind_broad_coverage(coverage, analysis)
        if analysis.mode == "broad_overview":
            observation["broad_query"] = coverage["broad_query"]
        elif analysis.mode == "default_scoped":
            observation["default_scope"] = analysis.metadata()
        if agent_mode == "auto" and hasattr(retriever, "_is_cloud_index") and (
                retriever.config.retrieval_mode != "bm25" and not retriever._is_cloud_index()
                and not getattr(retriever, "kb_version_id", None)):
            raise EmbeddingUnavailableError("受控补检只支持 BM25 或已登记的云端混合索引")
        execution = run_evidence_query(retriever, query, question_type, index_identity=index_identity,
                                       question_id=question_id, context_config=context_config, observation=observation,
                                       as_of_date=as_of_date, version_registry=version_registry, request_id=request_id,
                                       _fixed_coverage=coverage)
    except RequestDisconnected:
        raise
    except (Exception, SystemExit) as exc:
        return retrieval_error(exc)
    execution, refusal = precheck(query, execution)
    if refusal is not None:
        if progress:
            progress("answer", "skipped")
        return finish(refusal, execution)
    if progress:
        progress("answer", "skipped" if dry_run or not execution["coverage"]["allow_context"] else "started")
    answer_started = time.perf_counter()
    try:
        result = answer_from_evidence(query, question_type, execution, client_factory=client_factory,
                                      dry_run=dry_run, summary_config=summary_config, answer_engine=answer_engine,
                                      request_id=request_id, session_background=session_background)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError) as exc:
        result = _error(_base_result(query, question_type, index_identity), "context",
                        "无法组装或核对本次来源。", exc)
    return finish(result, execution, (time.perf_counter() - answer_started) * 1000)
