"""Shared financial question answering over one bounded retrieval result."""
from __future__ import annotations

import json
import os
import re
import time

from financial_report_rag.retrieval.query_service import run_evidence_query
from financial_report_rag.retrieval.routed_retriever import retrieval_error_detail
from .fact_answer import FACT_PROTOCOL, NUMBER, compact, company_key, metric_text, metric_years, ref_number, validate_facts
from .context_formatter import render_context_text
from .prompt_builder import SYSTEM_PROMPT, build_answer_messages, build_summary_evidence_messages
from .summary_evidence import build_summary_evidence_pack

FLASH_MODEL = "deepseek-flash"
FLASH_BASE_URL = "https://api.deepseek.com"


def default_deepseek_model() -> str:
    return os.getenv("DEEPSEEK_MODEL") or "deepseek-chat"


def _base_result(query, kind, identity):
    return {"query": query, "question_type": kind, "status": None, "answer": "", "missing": [],
            "scope": {"index_dir": identity.get("index_dir"), "index_id": identity.get("identity_id"),
                      "sources": []}, "references": [], "facts": [], "messages": [],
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


def _missing_metric(query, bodies):
    # A bounded table of labelled facts can corroborate an absent dimension.
    # Ordinary prose or synonymous labels alone cannot establish absence.
    if re.search(r"和|以及|同时|分别|另外|[？?].+|[、；;]", query):
        return ""
    if not all('指标“' in body for body in bodies):
        return ""
    labels = metric_text(" ".join(label for body in bodies for label in re.findall('指标“([^”]+)”', body)))
    for a, b in (("客户", "供应商"), ("销售", "采购"), ("境内", "境外")):
        for wanted, other in ((a, b), (b, a)):
            if wanted in query and other not in query and wanted not in labels and other in labels:
                return f"所给指标表仅列出{other}口径，缺少所问的{wanted}口径。"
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


def answer_from_evidence(query, question_type, execution, *, client_factory, dry_run=False, summary_config=None):
    """Answer using exactly the formatted sources returned by run_evidence_query."""
    fmt, coverage = execution["formatted"], execution["coverage"]
    result = _base_result(query, question_type, execution["record"]["index_identity"])
    result["scope"]["sources"] = [{k: ref.get(k) for k in ("ref_id", "source", "pages")} for ref in fmt.references]
    if not coverage.get("allow_context", True):
        return _unavailable(result, coverage["message"])
    if any(s.get("action") == "skip_whole_evidence" and s.get("code") != "evidence_over_budget"
           or s.get("code") == "missing_evidence_text" for s in fmt.skipped):
        return _error(result, "readback", "来源回读失败，无法验证本次证据。")
    sources = {c.index: c.text for c in fmt.contexts if c.text.strip()}
    if not fmt.text.strip() or not sources:
        if fmt.skipped:
            return _error(result, "context", "已找到候选资料，但本次未能组装可核验上下文。")
        return _unavailable(result, "检索和范围检查后没有可用资料。")

    if question_type == "fact":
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
        gap = _missing_metric(query, allowed.values())
        if gap:
            return _unavailable(result, gap)
        # Preserve original reference numbers when excluding out-of-scope bodies.
        context = render_context_text([c for c in fmt.contexts if c.index in allowed])
        result["messages"] = [{"role": "system", "content": SYSTEM_PROMPT + "\n" + FACT_PROTOCOL},
                              {"role": "user", "content": f"问题：{query}\n可用资料：\n{context}"}]
        sources = allowed
    elif question_type == "compare":
        result["messages"] = build_answer_messages(query, question_type, fmt.text)
        result["messages"][0]["content"] += (
            "\n" + FACT_PROTOCOL + "\n比较题仅提供可分别验证的事实。每条事实增加 company 字段，"
            "必须指向明确标明来源公司的资料。没有证据的对象列为缺口，不输出比较结论。"
        )
    elif question_type == "summary" and summary_config:
        context = build_summary_evidence_pack(query, fmt, summary_config)
        result["messages"] = build_summary_evidence_messages(query, context)
        # Validate quotes within their own presented block, never against
        # content omitted by the evidence-pack budget.
        blocks = re.split(r"(?m)^\[资料(\d+)\] source=[^\n]*\n", context)
        sources = {int(index): text for index, text in zip(blocks[1::2], blocks[2::2])
                   if int(index) in sources}
        result["messages"][0]["content"] += "\n" + FACT_PROTOCOL
        result["generation_mode"] = "summary_evidence_pack"
    else:
        result["messages"] = build_answer_messages(query, question_type, fmt.text)
        result["messages"][0]["content"] += "\n" + FACT_PROTOCOL
    if dry_run:
        result["answer"] = "当前为 dry-run，仅展示检索证据与提示词。"
        return result

    try:
        client = client_factory()
        options = {"response_format": {"type": "json_object"}}
        if getattr(getattr(client, "config", None), "model", None) == FLASH_MODEL:
            options["extra_body"] = {"thinking": {"type": "disabled"}}
        result["model"] = getattr(getattr(client, "config", None), "model", None)
        started = time.perf_counter()
        result["generation_requests"] = 1
        response = client.generate_response(result["messages"], **options)
    except Exception as exc:
        return _error(result, "generation", "生成服务未能返回回答。", exc)
    finally:
        if result["generation_requests"]:
            result["generation_seconds"] = time.perf_counter() - started
    try:
        usage = getattr(response, "usage", None)
        if usage is not None:
            result["usage"] = {k: getattr(usage, k, None) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
        choice = response.choices[0]
        result["raw_response"] = choice.message.content
        result["finish_reason"] = getattr(choice, "finish_reason", None)
        if result["finish_reason"] not in ("stop", None):
            raise ValueError("模型输出被截断或未正常结束")
        raw = choice.message.content
        lines, refs, facts, gaps = validate_facts(
            json.loads(raw), query, sources, fmt.references, comparison=question_type == "compare"
        )
        if not facts:
            raise ValueError("模型未提供可验证事实，现有证据无法独立确认资料不足")
        if question_type == "compare":
            gaps.append("比较结论尚未通过核验")
        elif question_type == "summary":
            gaps.append("综述的完整性尚未通过核验")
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


def answer_question(retriever_factory, query, question_type="fact", *, index_identity, client_factory,
                    question_id="demo_001", context_config=None, summary_config=None, dry_run=False):
    """Run one query. The second return value is its retrieval receipt for UI/CLI auditing."""
    try:
        retriever = retriever_factory()
        execution = run_evidence_query(retriever, query, question_type, index_identity=index_identity,
                                       question_id=question_id, context_config=context_config)
    except (Exception, SystemExit) as exc:
        result = _error(_base_result(query, question_type, index_identity), "retrieval",
                        "所选索引检索或证据回读失败。", exc)
        result["error"]["detail"] = retrieval_error_detail(exc)
        return result, None
    try:
        result = answer_from_evidence(query, question_type, execution, client_factory=client_factory,
                                      dry_run=dry_run, summary_config=summary_config)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError) as exc:
        result = _error(_base_result(query, question_type, index_identity), "context",
                        "无法组装或核对本次来源。", exc)
    return result, execution
