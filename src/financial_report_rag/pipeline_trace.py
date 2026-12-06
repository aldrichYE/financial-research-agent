"""Versioned observations of the official answer pipeline and its replay inputs."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import os
import re
import time
from uuid import uuid4

PIPELINE_TRACE_SCHEMA = "financial.pipeline_trace.v1"
PIPELINE_STAGES = ("prepare", "rewrite", "classify", "route", "retrieval", "rerank",
                   "boundary", "truncation", "answer", "judge")
_COVERAGE_FIELDS = (
    "allow_context", "code", "message", "documents", "matched_companies", "company_match_status",
    "matched_doc_ids", "matched_company_doc_ids", "requested_period", "requested_years", "covered_years",
    "uncovered_years", "excluded_older_doc_ids", "query_statement_scope", "report_year_weights",
)
_ANSWER_FIELDS = (
    "answer_engine", "generation_mode", "model", "generation_requests", "usage", "finish_reason",
    "status", "facts", "calculations", "analysis", "missing", "references", "answer", "error", "messages",
)


def current_trace_stages(trace):
    if not isinstance(trace, dict) or trace.get("schema") != PIPELINE_TRACE_SCHEMA:
        raise ValueError("需要 financial.pipeline_trace.v1")
    stages = trace.get("stages", [])
    if tuple(node.get("stage") for node in stages) != PIPELINE_STAGES:
        raise ValueError("流水线 Trace 的阶段不完整或顺序无效")
    return {node["stage"]: node for node in stages}


def _only(record, keys):
    return {key: record.get(key) for key in keys}


def _safe_snapshot(value):
    names = ("DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY", "MINERU_API_TOKEN")
    secrets = {secret for name in names if len(secret := os.getenv(name, "").strip()) >= 4}

    def scrub(item):
        if isinstance(item, dict):
            return {scrub(k): scrub(v) for k, v in item.items()
                    if str(k).lower() not in {"api_key", "access_token", "authorization", "headers",
                                               "request_headers", "cookie", "password", "secret"}}
        if isinstance(item, (list, tuple)):
            return [scrub(v) for v in item]
        if isinstance(item, str):
            for secret in sorted(secrets, key=len, reverse=True):
                item = item.replace(secret, "[REDACTED]")
            item = re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1[REDACTED]", item)
            return re.sub(r"(?i)([?&](?:api[_-]?key|token|signature|secret|password)=)[^&\s]+",
                          r"\1[REDACTED]", item)
        return item

    return scrub(value)


def candidate_delta(before=(), after=()):
    before, after = list(before), list(after)
    old, new = dict.fromkeys(before), dict.fromkeys(after)
    return {"before_count": len(before), "after_count": len(after),
            "added_ids": [i for i in new if i not in old], "dropped_ids": [i for i in old if i not in new],
            "reordered": [i for i in old if i in new] != [i for i in new if i in old]}


def _node(stage, status, version, *, ms=None, inputs=None, output=None, delta=None, notes=()):
    return {"stage": stage, "status": status, "version": version, "elapsed_ms": round(ms, 3) if ms is not None else None,
            "input": inputs or {}, "output": output or {}, "candidate_delta": delta or candidate_delta(),
            "notes": list(notes)}


def _candidate(snapshot):
    chunk = snapshot.get("chunk", {})
    return {**_only(chunk, ("chunk_id", "doc_id", "pages", "has_table", "table_kind", "statement_scope")),
            **_only(snapshot, ("rank", "score"))}


def _ids(rows):
    return [row["chunk_id"] for row in rows if row.get("chunk_id")]


def _candidates(trace, key):
    return [_candidate(item) for item in trace.get(key, [])]


def evidence_for_scoring(result, execution):
    """Preserve exactly the benchmark's existing definition of an exposed evidence block."""
    from financial_report_rag.generation.context_formatter import render_context_text

    record = execution["record"] if execution else {}
    context = execution["formatted"] if execution else None
    contexts = {f"资料{c.index}": c for c in context.contexts} if context else {}
    prompt = "\n".join(m["content"] for m in result["messages"] if m["role"] == "user")
    evidence = []
    for candidate in record.get("context_trace", {}).get("candidates", []):
        if candidate["decision"] != "selected":
            continue
        reference = candidate["reference"]
        text = candidate["after_text"]
        if text and render_context_text([contexts[reference["ref_id"]]]) in prompt:
            evidence.append({**_only(candidate["chunk"], ("company", "report_period", "statement_scope", "doc_id")),
                             **reference, "text": text})
    refs = {item["ref_id"] for item in evidence}
    raw = record.get("retrieval_trace", {}).get("selected_child_results", [])
    return {
        "selected_child_results": [_only(hit["chunk"], ("chunk_id", "doc_id", "source", "pages", "statement_scope", "text"))
                                   for hit in raw],
        "context_evidence": evidence, "context_references": [ref for ref in record.get("references", [])
                                                            if ref["ref_id"] in refs],
        "context_text": "\n\n".join(item["text"] for item in evidence),
    }


def build_pipeline_trace(*, query, requested_type, actual_type, identity, question_id, dry_run, summary_config,
                         result, execution, observed, classify_ms, answer_ms):
    record = execution["record"] if execution else {}
    routed = observed.get("routed")
    raw = record.get("retrieval_trace") or getattr(routed, "trace", {})
    coverage = _only(record.get("coverage") or observed.get("coverage") or {}, _COVERAGE_FIELDS)
    fmt = execution["formatted"] if execution else None
    ctx = fmt.trace if fmt else {}
    requested = raw.get("retrieval_mode_requested", observed.get("mode_requested"))
    actual = raw.get("retrieval_mode_actual", record.get("retrieval_mode_actual"))
    coverage_skip = coverage["allow_context"] is False
    routing_state = "fallback" if actual == "bm25_fallback" else ("skipped" if coverage_skip or actual == "skipped"
                    else "executed" if actual else "error")
    if routing_state == "skipped":
        retrieval_state = "skipped"
    elif actual:
        retrieval_state = routing_state
    else:
        retrieval_state = "error" if observed.get("retrieval_calls") else "skipped"
    durations = raw.get("stage_elapsed_ms", {})
    selected = _candidates(raw, "selected_child_results")
    parents = _candidates(raw, "parent_results")
    sparse, dense = _candidates(raw, "bm25_candidates"), _candidates(raw, "dense_candidates")
    fused = _candidates(raw, "fused_before_compare")
    after_rerank = _candidates(raw, "rerank_results")
    rerank_before = _candidates(raw, "hybrid_results")
    prose, tables = _candidates(raw, "prose_candidates"), _candidates(raw, "table_candidates")
    constraints = raw.get("constraints", {})
    lanes = bool(raw.get("dual_channel_enabled"))
    by_channel = {"prose": prose, "table": tables,
                  "narrative_table": [c for c in prose if c["table_kind"] == "narrative"]}
    targeted = {"enabled": bool(constraints.get("company") is not None or constraints.get("company_slots")
                                or raw.get("report_year_weights") or raw.get("excluded_older_doc_ids")),
                "applied_constraints": constraints,
                "excluded_older_doc_ids": coverage["excluded_older_doc_ids"],
                "report_year_weights": raw.get("report_year_weights", {}),
                "query_statement_scope": coverage["query_statement_scope"]}
    policies = {"targeted": targeted, "general": {"enabled": False}}
    router_config = raw.get("config", {})
    algorithms = {"bm25": {"enabled": actual in {"bm25", "bm25_fallback", "hybrid"}},
                  "dense": {"enabled": actual in {"dense", "hybrid"}},
                  "fusion": {"enabled": actual == "hybrid", **_only(
                      router_config, ("fusion", "vector_weight", "bm25_weight", "rrf_k"))}}
    route = {"strategy": record.get("strategy") or (routed.strategy if routed else None),
             "retrieval_mode_requested": requested, "retrieval_mode_actual": actual,
             "fallback_reason": raw.get("fallback_reason"),
             "content_channels": {"prose": {"enabled": lanes}, "table": {"enabled": lanes},
                                  "narrative_table": {"enabled": lanes, "routed_to": "prose"},
                                  "table_quotas": raw.get("table_quotas", [])},
             "algorithms": algorithms, "filter_policy": policies}
    normalized = observed.get("query", query.strip())
    sanitized, expanded = raw.get("sanitized_bm25_query"), raw.get("expanded_bm25_query")
    additions = (expanded[len(sanitized):].split()
                 if isinstance(sanitized, str) and isinstance(expanded, str) and expanded.startswith(sanitized) else [])
    eligible = [{"chunk": c["chunk"], "rank": c["rank"], "score": c["score"],
                 "context_input_rank": c.get("context_input_rank"), "restore_input_rank": c.get("restore_input_rank", False)}
                for c in ctx.get("input_results", [])]
    eligible_ids = [c["chunk"].get("chunk_id") for c in eligible if c["chunk"].get("chunk_id")]
    final_contexts = [asdict(c) for c in fmt.contexts] if fmt else []
    diagnostics = ctx.get("candidates", [])
    exposed = evidence_for_scoring(result, execution)
    usage = record.get("embedding_usage", observed.get("embedding_usage"))
    err = result.get("error") or {}
    answer_state = ("skipped" if coverage_skip or not execution else "error" if err
                    else "executed" if result.get("messages") or result.get("references") else "skipped")
    anchors = {r.get("ref_id") for r in result.get("references", [])}
    refs = {r.get("ref_id") for r in fmt.references} if fmt else set()
    citation_anchored = bool(anchors) and anchors <= refs
    reranked = bool(after_rerank) or "rerank" in durations
    answer = {**_only(result, _ANSWER_FIELDS), "dry_run": dry_run, "citation_anchored": citation_anchored,
              "decimal_calculation_count": sum(c.get("status") == "verified" for c in result.get("calculations", [])),
              "scope_guard_applied": coverage_skip or targeted["enabled"] or bool(observed.get("rejections")) or
              bool(actual_type == "fact" and result.get("answer_engine") == "legacy" and result.get("messages"))}
    stage8_prediction = {**answer, **exposed, "question_id": question_id, "retrieval_mode_requested": requested,
                         "retrieval_calls": observed.get("retrieval_calls", 0), "embedding_usage": usage}
    parent_ids = _ids(parents)
    rerank_delta = candidate_delta(_ids(rerank_before), _ids(after_rerank if reranked else rerank_before))
    judge_started = time.perf_counter()
    runtime = {"status": result.get("status"), "has_error": bool(err), "citation_anchored": citation_anchored,
               "has_missing": bool(result.get("missing")), "offline_benchmark": None}
    judge_ms = (time.perf_counter() - judge_started) * 1000
    stages = [
        _node("prepare", "executed" if "coverage" in observed else "error", "prepare.coverage.v1",
              ms=observed.get("prepare_ms"), inputs={"query": query},
              output={"query": normalized, "index_identity": identity, "coverage": coverage,
                      "embedding": {"model": identity.get("model"), "dimension": identity.get("dimension"),
                                    "text_version": identity.get("text_version")}}),
        _node("rewrite", "executed" if expanded is not None else "skipped", "rewrite.bm25_synonym.v1",
              ms=durations.get("rewrite"), inputs={"original_query": normalized},
              output={"sanitized_query": sanitized, "expanded_bm25_query": expanded, "synonym_expansions": additions,
                      "main_rewrite": None, "main_rewrite_status": "not_configured", "subqueries": []}),
        _node("classify", "executed" if classify_ms is not None else "skipped", "classify.auto_company_count.v1",
              ms=classify_ms, inputs={"question_type_requested": requested_type},
              output={"question_type_requested": requested_type, "question_type_actual": actual_type,
                      "classification_reason": ("explicit" if requested_type != "auto" else
                                                "auto_multi_company" if actual_type == "compare" else
                                                "auto_default_fact" if actual_type == "fact" else None),
                      "query_statement_scope": coverage["query_statement_scope"]}),
        _node("route", routing_state, "route.issuer_scope.v1", ms=durations.get("route"),
              inputs={"requested_mode": requested}, output=route),
        _node("retrieval", retrieval_state, "retrieval.hybrid_dual_channel.v1",
              ms=(observed.get("retrieval_ms") if actual == "bm25_fallback" else
                  durations.get("retrieval", observed.get("retrieval_ms"))),
              inputs={k: route[k] for k in ("content_channels", "algorithms", "filter_policy")},
              output={"by_channel": by_channel,
                      "by_algorithm": {"bm25": sparse, "dense": dense, "fused": fused if actual == "hybrid" else []},
                      "by_filter": {"targeted": dense + sparse, "general": []},
                      "selected_child_results": selected, "parent_expanded": parents,
                      "embedding_usage": usage, "retrieval_calls": observed.get("retrieval_calls", 0),
                      "fusion_delta": candidate_delta(dict.fromkeys(_ids(dense) + _ids(sparse)), _ids(fused)),
                      "parent_delta": candidate_delta(_ids(selected), parent_ids)},
              delta=candidate_delta(dict.fromkeys(_ids(dense) + _ids(sparse)), parent_ids),
              notes=("fallback time includes failed dense attempt",) if actual == "bm25_fallback" else ()),
        _node("rerank", "executed" if reranked else "skipped" if retrieval_state in {"skipped", "error"} else "not_configured",
              "rerank.existing_cross_encoder.v1", ms=durations.get("rerank"),
              inputs={"before_ids": _ids(rerank_before)},
              output={"enabled": reranked, "backend": router_config.get("reranker_backend") if reranked else None,
                      "model": router_config.get("reranker_model") if reranked else None,
                      "before_ids": _ids(rerank_before), "after_ids": _ids(after_rerank if reranked else rerank_before)},
              delta=rerank_delta),
        _node("boundary", "executed" if coverage_skip or routed else "skipped", "boundary.registered_scope.v1",
              ms=observed.get("boundary_ms"), inputs={"candidate_ids": parent_ids},
              output={"allow_context": coverage["allow_context"], "code": coverage["code"],
                      "query_statement_scope": coverage["query_statement_scope"],
                      "rejections": observed.get("rejections", []), "eligible_candidates": eligible},
              delta=candidate_delta(parent_ids, eligible_ids)),
        _node("truncation", "skipped" if coverage_skip else "executed" if fmt else "error" if routed else "skipped",
              "truncation.context_format.v1", ms=observed.get("truncation_ms"),
              inputs={"config": ctx.get("config"), "custom_formatter": observed.get("custom_formatter", False)},
              output={"selected_ids": _ids(final_contexts), "skipped": fmt.skipped if fmt else [],
                      "trims": [{"chunk_id": c["chunk_id"], **trim} for c in diagnostics for trim in c.get("trims", [])],
                      "final_tokens": fmt.token_count if fmt else None, "final_body_chars": ctx.get("final_body_chars"),
                      "final_contexts": final_contexts, "references": fmt.references if fmt else [],
                      "prompt_contexts": exposed["context_evidence"],
                      "before_budget": [{**_only(c["chunk"], ("source", "pages", "statement_scope", "chunk_id")),
                                         **(c.get("reference") or {}), "text": c["before_text"]}
                                        for c in diagnostics if c.get("before_text")]},
              delta=candidate_delta(eligible_ids, _ids(final_contexts))),
        _node("answer", answer_state, "answer.existing_grounded_protocol.v1",
              ms=answer_ms if answer_state != "skipped" else None,
              inputs={"query": query, "dry_run": dry_run,
                      "summary_config": asdict(summary_config) if summary_config else None},
              output=answer),
        _node("judge", "executed", "runtime_guard.v1", ms=judge_ms,
              inputs={"prediction": stage8_prediction}, output=runtime),
    ]
    return _safe_snapshot({"schema": PIPELINE_TRACE_SCHEMA, "run_id": str(uuid4()),
                           "created_at": datetime.now(timezone.utc).isoformat(), "question_id": question_id,
                           "stages": stages})


def failed_stage_hint(trace, score):
    """Assign an observable first failure, preserving the scorer's original verdict."""
    stages = current_trace_stages(trace)
    cause = score.get("badcase")
    if not cause:
        return None
    if cause == "citation_or_protocol_error":
        error = stages["answer"]["output"].get("error") or {}
        stage = error.get("stage")
        if stage == "retrieval":
            return "truncation" if stages["truncation"]["status"] == "error" else "retrieval"
        if stage in {"readback", "context"}:
            return "truncation"
        return "answer"
    if cause == "retrieval_miss_synonym_or_lexical":
        # The run can inspect the actual saved pre-budget sources without any search.
        return "retrieval"
    if cause == "scope_or_period_mismatch" and not score.get("retrieval_hit"):
        return "boundary"
    if score.get("zero_retrieval_ok") is False:
        return "boundary"
    return "answer"


def attach_judge_stage(pipeline_trace, case_score, *, elapsed_ms=None, stage_hint=None):
    node = current_trace_stages(pipeline_trace)["judge"]
    score = _safe_snapshot(deepcopy(case_score))
    metrics = {k: v for k, v in score.items()
               if k in {"top5_retrieval_hit", "retrieval_hit", "status_ok", "values_ok", "citations_ok",
                        "analysis_separated", "zero_retrieval_ok", "zero_embedding_ok", "negative_guard_ok", "no_error"}}
    node.update(version="benchmark_judge.v1", elapsed_ms=round(elapsed_ms, 3) if elapsed_ms is not None else None,
                output={"strict_pass": score["passed"], "metrics": metrics,
                        "badcases": [score["badcase"]] if score["badcase"] else [],
                        "primary_badcase": score["badcase"],
                        "failed_stage_hint": stage_hint or failed_stage_hint(pipeline_trace, score),
                        "case_score": score})
    return pipeline_trace
