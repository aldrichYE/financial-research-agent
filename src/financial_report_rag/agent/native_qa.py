"""Opt-in research route over an already pinned snapshot."""
from datetime import date
from pathlib import Path
from time import perf_counter

from ..facts.query_plan import _cutoff
from ..generation.llm_client import MissingAPIKeyError, OpenAIChatClient
from ..pipeline_trace import build_pipeline_trace, current_trace_stages, _safe_snapshot
from ..request_context import check_request_connected
from ..retrieval.index_identity import snapshot_trace_fields
from ..service.context_mode import ContextModeError
from .native_loop import LIMIT, conversation, elapsed
from .native_render import check_narrative, render_summary, verified_table
from .native_tools import FinancialTools


def turn_context(query, memory, version, as_of_date):
    history = [t for t in memory.get("history", []) if t.get("kb_version_id") == version][-3:]
    previous = history[-1] if history else {}
    card = previous.get("clarification") or {}
    choice = query in (card.get("options") or []) and previous.get("qa_mode") == "llm_native"
    try:
        _, cutoff = _cutoff(query, as_of_date)
        cutoff = cutoff or (memory.get("constraints") or {}).get("as_of_date") or previous.get("as_of_date")
        _, cutoff = _cutoff("", cutoff or date.today().isoformat())
    except ValueError as exc:
        raise ContextModeError(str(exc)) from exc
    if choice and cutoff != previous.get("as_of_date"):
        raise ContextModeError("重新确认前请保持同一截止日")
    history = [t for t in history if (t.get("as_of_date") or date.today().isoformat()) == cutoff]
    standalone = query
    if choice:
        standalone = previous["original_query"] + "\n用户已确认以下选择，请按该选择执行。\n" + query
    rewrite = dict(original_query=query, standalone_query=standalone, resolved_slots={}, rewritten=choice,
                   clarification_completed=choice, history_turns_used=[t["turn_id"] for t in history if t.get("turn_id")])
    return history, rewrite, cutoff


def _compose(result, record):
    if card := record.get("card"):
        prompt = card["question"]
        result.update(status="not_found", answer=prompt,
                      clarification=dict(**card, needed=True, prompt=prompt, code="clarification_required",
                                         reason="请确认后继续", suggested_queries=card["options"]))
        return 0
    table, references = verified_table(record["steps"], result)
    sections = [render_summary(table)]
    for entry in result["calculations"]:
        sections.append(f"{entry['label']}计算式：{entry['formula']}")
    for point in result["analysis"]:
        kind = "原文事实" if point["kind"] == "source_fact" else "分析推断"
        links = "".join(f"[资料{n}]" for n in dict.fromkeys(point["refs"]))
        sections.append(f"**{kind}** {point['point']} {links}")
    signed = "\n\n".join(filter(None, sections))
    text, removed = check_narrative(record["text"], table["rows"], steps=record["steps"], references=references)
    items = [i for step in record["steps"] for i in step.get("results", [])]
    if record["outcome"] == "dry_run":
        result.update(status="dry_run", answer="未调用模型。")
    elif not signed:
        if record["outcome"] != "answer" or any(i["result"].get("error") == "tool_exception" for i in items):
            result.update(status="error", answer="本轮未能完成核验。", error=dict(stage="answer", reason=record["outcome"]))
        else:
            # A search snippet or an unsupported model assertion cannot sign an answer.
            reason = "当前公司或报告期没有可核验数据。"
            if any(i["result"].get("error") == "库外公司" for i in items):
                reason = "目标公司未收录在当前知识库。"
            result.update(status="not_found", answer=reason, missing=[reason])
    else:
        gaps = result["missing"]
        if removed:
            gaps.append("正文中未匹配本轮回执或原文的数字已标记，金额和来源请以核验表为准。")
        if record["outcome"] != "answer":
            gaps.append("模型解读未完成，仅展示已核验的数据。")
        if any(i["result"].get("status") in ("partial", "not_found", "refused", "error")
               or i["result"].get("error") for i in items):
            gaps.append("部分查询缺少可用数据或未通过检查。")
        result.update(status="partial" if gaps else "answered", references=references,
                      verified_table=table, verified_answer=signed, narrative=text,
                      answer="\n\n".join(filter(None, (text, signed))))
    return removed


def answer_native(result, *, identity, retriever_factory, client_factory, query, memory, context_mode,
                  session_id, as_of_date, progress, question_id, request_id, rollout_bucket, dry_run):
    started = perf_counter()
    pin = snapshot_trace_fields(identity)
    version = pin["kb_version_id"]
    history, rewrite, cutoff = turn_context(query, memory if context_mode != "stateless" else {}, version, as_of_date)
    result.update(pin, qa_mode="llm_native", generation_mode="llm_native", answer_engine="llm_native",
                  session_id=session_id, session_rewrite=rewrite, context_mode=context_mode, effective_as_of_date=cutoff,
                  verified_answer="", rollout_bucket=rollout_bucket or "default")
    record = dict(steps=[], outcome="dry_run", text="")
    tools = None
    if not dry_run:
        if not version or not pin["kb_root"] or not pin["snapshot_dir"]:
            raise ContextModeError("llm_native 需要受管知识库")
        snapshot = (Path(pin["snapshot_dir"]), Path(pin["kb_root"]), version)
        retriever = retriever_factory()
        if Path(retriever.index_dir).resolve() != snapshot[0].resolve():
            raise ValueError("retriever snapshot mismatch")
        tools = FinancialTools(snapshot, retriever.bm25_store, cutoff)
        try:
            client = client_factory()
        except MissingAPIKeyError:
            record["outcome"] = "missing_key"
        else:
            try:
                record = conversation(rewrite["standalone_query"], history, tools, client, progress)
            finally:
                if isinstance(client, OpenAIChatClient):
                    client.close()
    check_request_connected()
    if progress:
        progress("judge", "started")
    removed = _compose(result, record)
    steps = record["steps"]
    items = [item for s in steps for item in s.get("results", [])]
    searches = [item for item in items if item["name"] == "search_filings"]
    ids = [hit["chunk_id"] for i in searches for hit in i["result"].get("hits", [])]
    usage = {k: sum(s.get("usage", {}).get(k) or 0 for s in steps)
             for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
    result.update(usage=usage, generation_requests=len(steps), model=steps[-1].get("model") if steps else None,
                  retrieval_mode_actual="bm25" if searches else "skipped")
    coverage = dict(allow_context=bool(tools and tools.allowed),
                    code="clarification_required" if record.get("card") else record["outcome"])
    observed = dict(coverage=coverage, retrieval_calls=len(searches), mode_requested="bm25",
                    retrieval_ms=sum(i["ms"] for i in searches))
    trace = build_pipeline_trace(query=query, requested_type=result["question_type"], actual_type="auto",
                                 identity=identity, question_id=question_id, dry_run=dry_run, summary_config=None,
                                 result=result, execution=None, observed=observed, classify_ms=None, answer_ms=None,
                                 session_id=session_id, session_rewrite=rewrite, rollout_bucket=rollout_bucket,
                                 request_id=request_id)
    stages = current_trace_stages(trace)
    for name in ("route", "boundary", "answer", "judge", "retrieval", "truncation", "rewrite"):
        node = stages[name]
        node["version"] = f"{name}.llm_native.v1"
        node["status"] = "skipped" if dry_run else "executed"
    if not history:
        stages["rewrite"]["status"] = "skipped"
    if not searches:
        stages["retrieval"]["status"] = stages["truncation"]["status"] = "skipped"
    stages["route"]["output"].update(strategy="llm_native", retrieval_mode_actual=result["retrieval_mode_actual"])
    stages["route"]["output"]["algorithms"]["bm25"]["enabled"] = bool(searches)
    stages["boundary"]["output"].update(as_of_date=cutoff, active_doc_ids=sorted(tools.allowed) if tools else [])
    stages["truncation"]["output"].update(selected_ids=ids,
        duplicates_skipped=sum(i["result"].get("duplicates_skipped", 0) for i in searches))
    stages["answer"]["elapsed_ms"] = sum(s["llm_ms"] for s in steps)
    if result["error"]:
        stages["answer"]["status"] = "error"
    anchored = bool(result["references"])
    stages["answer"]["output"].update(verified_table=result.get("verified_table"), citation_anchored=anchored)
    stages["judge"]["input"]["prediction"].update(citation_anchored=anchored)
    stages["judge"]["output"].update(citation_anchored=anchored, withheld_numbers=removed)
    if not dry_run and (removed or result.get("verified_table", {}).get("rows")):
        stages["judge"]["output"]["verification_status"] = "failed" if removed else "verified"
    rounds = [dict(tools_enabled=s["tools_enabled"], llm_ms=s["llm_ms"], usage=s.get("usage"),
                   mixed=s.get("mixed", False), suppressed=s.get("suppressed", []), hard_stop=s.get("hard_stop", False),
                   actions=[dict(name=i["name"], ms=i["ms"], error=i["result"].get("error"),
                                 status=i["result"].get("status")) for i in s.get("results", [])]) for s in steps]
    trace["agent_loop"] = dict(triggered=bool(steps), steps_executed=len(steps), max_steps=LIMIT, rounds=rounds,
                               outcome=record["outcome"], elapsed_ms=elapsed(started),
                               totals=dict(generation_requests=len(steps), retrieval_calls=len(searches), usage=usage))
    result.update(run_id=trace["run_id"], pipeline_trace=_safe_snapshot(trace))
    return result, None
