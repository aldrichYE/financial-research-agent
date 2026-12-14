"""Deterministic, bounded supplementary retrieval for verified financial answers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from copy import deepcopy
import os
import re
import time
import unicodedata

from ..generation.calculator import parse_decimal
from ..generation.context_formatter import format_contexts
from ..pipeline_trace import _safe_snapshot, current_trace_stages
from ..request_context import RequestDisconnected, check_request_connected
from ..retrieval.evidence_evaluator import bound_evidence_doc_ids, evaluate_retrieved_evidence
from ..retrieval.query_rewrite import plan_query
from ..retrieval.routed_retriever import retrieval_error_detail, trace_results
from ..retrieval.vector_store import SearchResult

SCHEMA = "financial.bounded_agent.v1"
_YEAR = re.compile(r"(?<!\d)20\d{2}(?!\d)")
_MATH = re.compile(r"同比基数必须大于\s*0|分母不能为\s*0|单位量纲不兼容|币种不一致|币种无法对齐|"
                   r"报告口径不一致|百分点差需要|相乘需要|操作数角色缺失|不支持的计算操作")
_BLANK = re.compile(r"留空|空白|未单独披露")
_CHILD = re.compile(r"其中[：:]|子行|子项|金额格")
_EVIDENCE = re.compile(r"未披露|未找到|缺失|缺少|缺乏|未提供|资料中无|不足|未获核验|不明确|"
                         r"附注|明细|构成|分部|原因|同比|金额|余额|数量|口径|证据|数据")
_FOCUS = re.compile(r"长期股权投资|合同负债|外币货币性项目|应收账款|营业收入|营业成本|研发人员|研发费用|"
                    r"销售费用|管理费用|财务费用|投资收益|资产减值|信用减值|会计政策变更|追溯调整|重述|"
                    r"流动负债|非流动负债|流动资产|非流动资产|所有者权益|存货|资本化|政府补助|"
                    r"现金流量|投资活动|筹资活动|归母净利润|归属于上市公司股东的净利润|联营企业|合营企业|"
                    r"前五名客户|前五名供应商|分地区|分行业|分产品|外销收入|"
                    r"附注|明细|构成|分部|变动原因|原因|期末余额|期初余额|账面价值|报告期")
_ACTION_HINT = re.compile(r"补充|缺少|缺失|未找到|未披露|未获|无法|不足|未见|不明确")


def validate_agent_options(agent_mode, max_agent_steps):
    if agent_mode not in {"off", "auto"}:
        raise ValueError("agent_mode 须为 off 或 auto")
    if type(max_agent_steps) is not int or not 0 <= max_agent_steps <= 2:
        raise ValueError("max_agent_steps 须为 0 至 2 的整数")


def _normalized(text):
    return "".join(unicodedata.normalize("NFKC", str(text or "")).casefold().split())


def classify_actionable_gaps(result, coverage, *, agent_mode="auto", dry_run=False):
    """Treat hard refusals and grounded blank rows as terminal."""
    gaps = [gap for gap in result.get("missing") or [] if isinstance(gap, str) and gap.strip()]
    if not coverage.get("allow_context", True):
        reason = "coverage_blocked"
    elif agent_mode == "off":
        reason = "agent_off"
    elif dry_run:
        reason = "dry_run"
    elif result.get("status") == "answered":
        reason = "already_answered"
    elif result.get("status") not in {"partial", "not_found"}:
        reason = "ineligible_answer_status"
    elif result.get("status") == "not_found" and coverage.get("company_match_status") in {"unknown", "no_match", "ambiguous"}:
        reason = "outside_company"
    elif (result.get("pre_generation_eval") or {}).get("action") == "short_circuit_insufficient":
        reason = "pre_generation_short_circuit"
    else:
        reason = None
    if reason:
        return {"actionable_gaps": [], "skipped_gaps": [{"gap": gap, "reason": reason} for gap in gaps],
                "stop_reason": reason}

    uncovered = {str(year) for year in coverage.get("uncovered_years") or []}
    blank_quotes = [
        quote for item in result.get("analysis") or []
        if item.get("kind") == "source_fact" and item.get("refs") and _BLANK.search(item.get("point") or "")
        for quote in item.get("quotes") or []
        if _CHILD.search(item["point"] + quote)
    ]
    actionable, skipped = [], []
    for gap in gaps:
        years = set(_YEAR.findall(gap))
        if years and years <= uncovered:
            exclusion = "uncovered_year"
        elif blank_quotes and (_BLANK.search(gap) and _CHILD.search(gap) or any(
                _normalized(gap) in _normalized(quote) for quote in blank_quotes)):
            exclusion = "confirmed_blank_row"
        elif _MATH.search(gap):
            exclusion = "mathematical_refusal"
        elif not _EVIDENCE.search(gap) and not _ACTION_HINT.search(gap):
            exclusion = "not_a_locatable_evidence_gap"
        else:
            actionable.append(gap)
            continue
        skipped.append({"gap": gap, "reason": exclusion})
    return {"actionable_gaps": actionable, "skipped_gaps": skipped,
            "stop_reason": (skipped[0]["reason"] if len({item["reason"] for item in skipped}) == 1
                            else "no_actionable_gap") if not actionable else None}


def plan_followup_queries(query, actionable_gaps, coverage, seen_queries):
    """Use the registered query scope and fixed caption vocabulary, not free-form model instructions."""
    kind = "compare" if len(coverage.get("matched_companies") or []) > 1 else "fact"
    rewrite = plan_query(query, coverage, kind)
    base = rewrite.main_rewrite
    seen = {_normalized(text) for text in seen_queries}
    planned = []
    for gap in actionable_gaps:
        terms = " ".join(dict.fromkeys(_FOCUS.findall(gap)))[:90]
        if re.search(r"重述|政策变更|追溯调整|会计准则", gap):
            qualifiers = ["重要会计政策变更 追溯调整 附注", "财务报表附注 会计政策 重述"]
        elif re.search(r"原因|变动|解释", gap):
            qualifiers = ["附注 财务报表 变动说明", "管理层讨论 重大变动"]
        elif re.search(r"流动负债|非流动负债|流动资产|非流动资产|所有者权益", gap):
            qualifiers = ["合并资产负债表 合计 期末余额", "财务报表 附注 期末余额"]
        elif re.search(r"分部|构成|附注|明细", gap):
            qualifiers = ["附注 业务分部 明细", "财务报表 科目 列示"]
        else:
            qualifiers = ["财务报表 对应科目 年度 金额", "年度报告 附注 披露值"]
        for suffix in qualifiers:
            followup = " ".join(part for part in (base, terms, suffix) if part)
            normalized = _normalized(followup)
            if normalized not in seen:
                planned.append(followup)
                seen.add(normalized)
                break
        if len(planned) == 2:
            break
    return planned


def _scope(coverage):
    # Supplementing an unbound/ambiguous company using text from model gaps
    # can otherwise expand an unanswered question to another issuer.
    allowed = set(coverage.get("matched_doc_ids") or [])
    if governance := coverage.get("governance"):
        allowed.intersection_update(governance["active_doc_ids"])
    return allowed


def _identity(context):
    return context.doc_id, context.source, tuple(context.pages), context.chunk_id


def _evidence_rows(execution):
    formatted = execution["formatted"]
    chosen = {(candidate["chunk"].get("doc_id"), candidate["chunk_id"]): candidate["chunk"]
              for candidate in formatted.trace.get("candidates", [])
              if candidate["decision"] == "selected"}
    return [(context, chosen[key]) for context in formatted.contexts
            if (key := (context.doc_id, context.chunk_id)) in chosen]


def _merge_evidence(first, incumbent, result, attempts, query, allowed, *, preserve_initial=False):
    """Keep pinned prompt blocks intact while formatting new evidence under the same budget."""
    previous = _evidence_rows(incumbent)
    if preserve_initial and len(previous) != len(incumbent["formatted"].contexts):
        return None, []
    initial = _evidence_rows(first)
    exposed = {_identity(context) for context, _ in [*initial, *previous]}
    refs = {ref["ref_id"] for ref in result.get("references") or []}
    pinned = [(context, chunk) for context, chunk in previous
              if preserve_initial or f"资料{context.index}" in refs]
    coverage = first["coverage"]
    requested_scope = coverage.get("query_statement_scope")
    opposite_scope = {"parent_explicit": "consolidated", "consolidated_default": "parent",
                      "consolidated_explicit": "parent"}.get(requested_scope)
    fresh = [(context, chunk) for attempt in attempts for context, chunk in _evidence_rows(attempt)
             if _identity(context) not in exposed and context.doc_id in allowed
             and (not preserve_initial or not opposite_scope
                  or (context.effective_statement_scope or chunk.get("statement_scope")) != opposite_scope)]
    if not fresh:
        return None, []
    ranked, seen = [], set()
    for context, chunk in [*pinned, *fresh, *previous]:
        key = _identity(context)
        if key in seen or context.doc_id not in allowed:
            continue
        seen.add(key)
        ranked.append(SearchResult(context.score, len(ranked) + 1, {
            **chunk, "source": context.source, "pages": context.pages, "_agent_display_text": context.text,
        }))

    basis = first if preserve_initial else attempts[-1]
    config = first["format_config"]
    record = dict(basis["record"])
    formatted = format_contexts(ranked, config, query=query, question_type=record["question_type"],
                                document_sources={doc["doc_id"]: doc["sources"] for doc in coverage["documents"]})
    sent = {_identity(context): context.text for context in formatted.contexts}
    if any(sent.get(_identity(context)) != context.text for context, _ in pinned):
        return None, []
    added = [context.chunk_id for context in formatted.contexts if _identity(context) not in exposed]
    if not added:
        return None, []
    digests = {(ref.get("doc_id"), ref["chunk_id"], ref["source"], tuple(ref["pages"])): ref["source_sha256"]
               for item in (first, incumbent, *attempts) for ref in item["formatted"].references
               if ref.get("source_sha256")}
    for ref in formatted.references:
        if digest := digests.get((ref.get("doc_id"), ref["chunk_id"], ref["source"], tuple(ref["pages"]))):
            ref["source_sha256"] = digest

    raw = dict(record["retrieval_trace"])
    children = {}
    for item in (first, *attempts):
        for child in item["record"]["retrieval_trace"].get("selected_child_results", []):
            doc_id = child["chunk"].get("doc_id")
            if doc_id in allowed:
                children.setdefault((doc_id, child["chunk_id"]), child)
    raw.update(selected_child_results=list(children.values()), parent_results=trace_results(ranked))
    record.update(query=query, retrieval_trace=raw, coverage=coverage,
                  context=formatted.text, references=formatted.references, context_trace=formatted.trace,
                  skipped=formatted.skipped, token_count=formatted.token_count, final_context_count=len(formatted.contexts))
    return {**basis, "coverage": coverage, "record": record, "formatted": formatted}, added


def _retrieval_fallback(stages):
    return stages["retrieval"]["status"] == "fallback" or stages["rerank"]["status"] == "fallback"


def _retrieve_followups(queries, coverage, *, search, snapshot):
    def retrieve(query):
        check_request_connected()
        observed = {}
        try:
            attempted = search(query, coverage, observed)
        except RequestDisconnected:
            raise
        except (Exception, SystemExit) as exc:
            return None, observed, {"stage": "retrieval", "detail": retrieval_error_detail(exc)}
        return attempted, observed, None

    if len(queries) <= 1 or os.getenv("FINANCIAL_RAG_FOLLOWUP_WORKERS") == "1":
        results = [retrieve(query) for query in queries]
    else:
        # Each worker needs its own Context. Join before releasing the request's snapshot lease.
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="rag-followup") as pool:
            futures = [pool.submit(copy_context().run, retrieve, query) for query in queries]
            results = [future.result() for future in futures]
    check_request_connected()

    # Snapshot on the caller in plan order, including work completed after a sibling failed.
    attempts, traces, observed, first_failure = [], [], {}, None
    for query, (attempted, observed, failure) in zip(queries, results, strict=True):
        trace = snapshot(query, {"status": "error" if failure else None, "error": failure,
                                 "generation_requests": 0, "messages": [], "references": []},
                         attempted, observed)
        traces.append(trace)
        if not failure and _retrieval_fallback(current_trace_stages(trace)):
            failure = {"stage": "retrieval", "detail": "受控补检的云端检索或精排发生降级"}
        if failure:
            first_failure = first_failure or failure
        else:
            attempts.append(attempted)
    return attempts, traces, observed, first_failure


def correct_pre_generation_evidence(execution, receipt, *, query, search, snapshot):
    """Spend one shared agent step on scoped retrieval and retain only an improved result."""
    coverage = execution["coverage"]
    allowed = bound_evidence_doc_ids(coverage)
    queries = receipt["corrective_queries"][:2]
    if not allowed or not queries:
        return execution, []
    # Pin the allowed intersection even for retrievers given only active IDs.
    fixed = coverage if allowed == set(coverage.get("matched_doc_ids") or ()) else {
        **coverage, "matched_doc_ids": sorted(allowed),
    }
    receipt["corrective_attempted"] = True
    attempts, traces, _, failure = _retrieve_followups(queries, fixed, search=search, snapshot=snapshot)
    if failure:
        return execution, traces
    try:
        merged, added = _merge_evidence(execution, execution, {}, attempts, query, allowed, preserve_initial=True)
        if merged is not None:
            record = merged["record"]
            after = evaluate_retrieved_evidence(query, coverage, merged["formatted"], record["retrieval_trace"],
                                                question_type=record["question_type"])
            # Every original context is retained. Accept only a change that
            # closes a gap or improves the measured coverage.
            if (len(after["missing_signals"]) < len(receipt["missing_signals"])
                    or after["confidence"] > receipt["confidence"] or after["grade"] == "sufficient"):
                receipt.update(corrective_improved=True, added_chunk_ids=added, after_grade=after["grade"])
                return merged, traces
    except RequestDisconnected:
        raise
    except (Exception, SystemExit):
        return execution, traces
    return execution, traces


def _claims(result, field):
    fields = ("company", "period", "scope", "label", "value", "unit") if field == "facts" else (
        "label", "op", "computed_value", "result_unit")
    values = set()
    for item in result.get(field) or []:
        cells = []
        for name in fields:
            value = item.get(name)
            if name in {"value", "computed_value"}:
                try:
                    value = format(parse_decimal(value), "f")
                    if "." in value:
                        value = value.rstrip("0").rstrip(".")
                except ValueError:
                    pass
            cells.append(_normalized(value))
        values.add(tuple(cells))
    return values


def _preserves_answer(before, after):
    return all(_claims(before, key) <= _claims(after, key) for key in ("facts", "calculations")) and (
        {item["kind"] for item in before.get("analysis") or []} <=
        {item["kind"] for item in after.get("analysis") or []})


def _sum_known(values):
    values = list(values)
    return sum(values) if all(type(value) is int for value in values) else None


def _usage(retrieval_traces, answer_traces):
    retrieval = [current_trace_stages(trace) for trace in retrieval_traces]
    answers = [current_trace_stages(trace)["answer"]["output"] for trace in answer_traces]
    generated = [item for item in answers if item["generation_requests"]]
    tokens = {key: _sum_known((item.get("usage") or {}).get(key) for item in generated)
              for key in ("prompt_tokens", "completion_tokens", "total_tokens")} if generated else None
    embedding = [receipt for stages in retrieval
                 for receipt in (stages["retrieval"]["output"].get("embedding_usage") or {}).get("requests", [])]
    reranks = [stages["rerank"]["output"] for stages in retrieval if stages["rerank"]["output"].get("attempts")]
    return {"retrieval_calls": sum(s["retrieval"]["output"]["retrieval_calls"] for s in retrieval),
            "generation_requests": sum(item["generation_requests"] for item in generated), "usage": tokens,
            "embedding_usage": {"requests": embedding, "request_count": len(embedding),
                                "prompt_eval_count": _sum_known(r.get("prompt_eval_count") for r in embedding) if embedding else None},
            "rerank_usage": {"batches": len(reranks), "attempts": sum(r["attempts"] for r in reranks),
                             "total_tokens": _sum_known(r.get("total_tokens") for r in reranks) if reranks else 0}}


def _finalize(result, execution, loop, retrieval_traces, answer_traces):
    totals = _usage(retrieval_traces, answer_traces)
    loop["totals"] = totals
    trace = deepcopy(result["pipeline_trace"])
    if loop["steps_executed"] or loop["pre_generation_steps"]:
        phases = current_trace_stages(trace)
        phases["answer"]["output"].update(generation_requests=totals["generation_requests"], usage=totals["usage"])
        phases["judge"]["input"]["prediction"].update(
            generation_requests=totals["generation_requests"], usage=totals["usage"],
            retrieval_calls=totals["retrieval_calls"], embedding_usage=totals["embedding_usage"])
        phases["retrieval"]["output"].update(retrieval_calls=totals["retrieval_calls"], embedding_usage=totals["embedding_usage"])
        phases["rerank"]["output"].update(totals["rerank_usage"])
        result = {**result, "generation_requests": totals["generation_requests"], "usage": totals["usage"]}
    trace["agent_loop"] = _safe_snapshot(loop)
    result["pipeline_trace"] = trace
    if execution:
        execution["record"].update(run_id=trace["run_id"], pipeline_trace=trace)
        if loop["steps_executed"] or loop["pre_generation_steps"]:
            execution["record"].update(embedding_usage=totals["embedding_usage"], rerank_usage=totals["rerank_usage"],
                                       generation_requests=totals["generation_requests"])
    return result, execution


def run_bounded_agent(first_result, first_execution, *, query, agent_mode, max_agent_steps, dry_run,
                      search, answer, snapshot, pre_generation_traces=()):
    """Run at most two evidence-only follow-ups per round, preserving a grounded fallback."""
    validate_agent_options(agent_mode, max_agent_steps)
    first_trace = first_result["pipeline_trace"]
    coverage = first_execution["coverage"] if first_execution else current_trace_stages(first_trace)["prepare"]["output"]["coverage"]
    triage = classify_actionable_gaps(first_result, coverage, agent_mode=agent_mode, dry_run=dry_run)
    allowed = _scope(coverage)
    stop = triage["stop_reason"]
    first_stages = current_trace_stages(first_trace)
    if not stop and _retrieval_fallback(first_stages):
        stop = "initial_retrieval_fallback"
    if not stop and max_agent_steps == 0:
        stop = "step_budget_exhausted"
    if not stop and (not first_execution or not allowed or first_result.get("answer_engine") != "grounded"):
        stop = "unbound_evidence_scope"
    loop = {"schema": SCHEMA, "enabled": agent_mode == "auto" and not dry_run, "agent_mode": agent_mode,
            "max_steps": max_agent_steps, "steps_executed": 0, "triggered": False, "stop_reason": stop,
            "pre_generation_steps": int(bool(pre_generation_traces)),
            "gap_triage": triage, "rounds": []}
    if pre_generation_traces:
        loop["pre_generation_traces"] = pre_generation_traces
    retrieval_traces, answer_traces = [first_trace, *pre_generation_traces], [first_trace]
    if stop:
        return _finalize(first_result, first_execution, loop, retrieval_traces, answer_traces)

    loop["rounds"].append({"round_index": 1, "followup_queries": [], "added_chunk_ids": [],
                           "before_status": None, "after_status": first_result["status"], "round_trace": first_trace})
    incumbent, execution = first_result, first_execution
    seen = {query}
    if pre_generation_traces:
        seen.update((first_result.get("pre_generation_eval") or {}).get("corrective_queries", ()))
    actionable = triage["actionable_gaps"]
    for step in range(max_agent_steps):
        queries = plan_followup_queries(query, actionable, coverage, seen)
        if not queries:
            stop = "no_distinct_followup_query"
            break
        loop["triggered"] = True
        loop["steps_executed"] += 1
        round_data = {"round_index": step + 2, "followup_queries": [], "added_chunk_ids": [],
                      "before_status": incumbent["status"], "after_status": incumbent["status"],
                      "retrieval_traces": [], "accepted": False}
        attempts, traces, observed, failure = _retrieve_followups(queries, coverage, search=search, snapshot=snapshot)
        seen.update(queries)
        round_data.update(followup_queries=queries, retrieval_traces=traces)
        retrieval_traces.extend(traces)
        outcome = None
        round_trace = traces[-1]
        if failure:
            round_data["error"] = failure
            # The last query may have succeeded. Replay the first failed query instead.
            for trace in traces:
                stages = current_trace_stages(trace)
                if stages["answer"]["output"].get("error") or _retrieval_fallback(stages):
                    round_trace = trace
                    break
            stop = "followup_error"
        else:
            try:
                merged, added = _merge_evidence(first_execution, execution, incumbent, attempts, query, allowed)
                round_data["added_chunk_ids"] = added
                if merged is None:
                    stop = "no_new_evidence"
                else:
                    started = time.perf_counter()
                    outcome = answer(merged)
                    outcome["pipeline_trace"] = snapshot(
                        query, outcome, merged, {**observed, "query": query.strip()},
                        answer_ms=(time.perf_counter() - started) * 1000)
                    outcome["run_id"] = outcome["pipeline_trace"]["run_id"]
                    answer_traces.append(outcome["pipeline_trace"])
                    round_data["after_status"] = outcome["status"]
                    if outcome.get("error"):
                        round_data["error"] = outcome["error"]
                        stop = "followup_error"
                    else:
                        after = classify_actionable_gaps(outcome, coverage)
                        round_data["gap_triage"] = after
                        next_gaps = after["actionable_gaps"]
                        converges = outcome["status"] == "answered" or (
                            outcome["status"] == "partial" and len(next_gaps) < len(actionable)
                            and len(outcome.get("missing") or []) <= len(incumbent.get("missing") or []))
                        if converges and _preserves_answer(incumbent, outcome):
                            incumbent, execution = outcome, merged
                            round_data["accepted"] = True
                            actionable = next_gaps
                            if outcome["status"] == "answered":
                                stop = "answered"
                            elif not next_gaps:
                                stop = "no_actionable_gap"
                        else:
                            stop = "gaps_not_converging"
            except RequestDisconnected:
                raise
            except Exception as exc:
                round_data["error"] = {"stage": "context", "detail": retrieval_error_detail(exc)}
                stop = "followup_error"
        round_data["round_trace"] = outcome["pipeline_trace"] if outcome and "pipeline_trace" in outcome else round_trace
        loop["rounds"].append(round_data)
        if stop:
            break

    if stop == "followup_error":
        incumbent, execution = first_result, first_execution
    loop["stop_reason"] = stop or "step_budget_exhausted"
    return _finalize(incumbent, execution, loop, retrieval_traces, answer_traces)
