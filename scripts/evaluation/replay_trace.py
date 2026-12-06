"""Replay saved evidence stages without retrieving or embedding the question again."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from financial_report_rag.evaluation.benchmark import score_case
from financial_report_rag.generation.answer_service import answer_from_evidence, default_deepseek_model
from financial_report_rag.generation.context_formatter import (
    ContextFormatConfig, FormattedContext, FormattedContexts, format_contexts, render_context_text,
)
from financial_report_rag.generation.llm_client import OpenAIChatClient, OpenAIChatConfig
from financial_report_rag.generation.provider import resolve_provider_route
from financial_report_rag.generation.summary_evidence import SummaryEvidenceConfig
from financial_report_rag.pipeline_trace import attach_judge_stage, candidate_delta, current_trace_stages
from financial_report_rag.retrieval.evidence import configure_context_for_index
from financial_report_rag.retrieval.vector_store import SearchResult
from scripts.evaluation.run_benchmark import load_cases, source_page_counts, stage_hint_for_case


def load_trace(path, question_id=None):
    raw = path.read_text(encoding="utf-8")
    try:
        value = json.loads(raw)
        rows = value if isinstance(value, list) else [value]
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    traces = [row.get("pipeline_trace", row) for row in rows]
    picked = [trace for trace in traces if question_id is None or trace["question_id"] == question_id]
    if len(picked) != 1:
        raise ValueError("需要唯一 Trace，请用 --question-id 指定题号")
    current_trace_stages(picked[0])
    return picked[0]


def replay_truncation(stages, overrides):
    node = stages["truncation"]
    old = node["output"]
    if node["status"] != "executed":
        return {"status": node["status"], "selected_ids_match": True, "skipped_match": True, "selected_ids": []}
    if node["input"].get("custom_formatter"):
        raise ValueError("原运行使用未序列化的自定义 tokenizer 或 resolver")
    prepare = stages["prepare"]["output"]
    coverage = prepare["coverage"]
    config = ContextFormatConfig(**(node["input"]["config"] or {}))
    for name, value in overrides.items():
        setattr(config, name, value)
    identity = prepare["index_identity"]
    if identity.get("fact_chunk_count"):
        config = configure_context_for_index(identity["index_dir"], config)

    inputs = []
    boundary = stages["boundary"]["output"]
    for item in boundary["eligible_candidates"]:
        result = SearchResult(score=item["score"], rank=item["rank"], chunk=item["chunk"])
        if item.get("restore_input_rank"):
            result._context_input_rank = item["context_input_rank"]
        inputs.append(result)
    formatter_query = stages["answer"]["input"]["query"] if stages["answer"]["version"] == "answer.financial_facts.v1" else prepare["query"]
    fmt = format_contexts(inputs, config, formatter_query, stages["classify"]["output"]["question_type_actual"],
                          document_sources={doc["doc_id"]: doc["sources"] for doc in coverage["documents"] or []})
    ids = [ctx.chunk_id for ctx in fmt.contexts]
    skipped = fmt.skipped + boundary.get("rejections", [])
    new_contexts = [asdict(c) for c in fmt.contexts]
    optional_fields = {"effective_statement_scope", "table_granularity", "statement_name", "inherited_from_page"}
    def compatible(context):
        return {key: value for key, value in context.items() if key not in optional_fields or value is not None}
    return {"status": "executed", "old_selected_ids": old["selected_ids"], "selected_ids": ids,
            "selected_ids_match": old["selected_ids"] == ids, "selected_delta": candidate_delta(old["selected_ids"], ids),
            "old_skipped": old["skipped"], "skipped": skipped, "skipped_match": old["skipped"] == skipped,
            "final_contexts_match": [compatible(c) for c in old["final_contexts"]] == [compatible(c) for c in new_contexts],
            "final_contexts": new_contexts, "tokens": fmt.token_count}


def replay_answer(stages, *, live=False, client_factory=None):
    prepare = stages["prepare"]["output"]
    answer = stages["answer"]
    start = answer["output"]
    layer_answer = answer["version"] == "answer.financial_facts.v1"
    if answer["version"] in {"answer.session_recap.v1", "answer.session_constraint.v1"}:
        return {"status": "skipped", "reason": "会话结果由确定性规则生成，无模型输入",
                "signed_result": start, "generation_requests": 0}
    if layer_answer and not answer["input"].get("document_answer_engine"):
        return {"status": "skipped", "reason": "结构化事实直接签发，无模型回答输入",
                "signed_result": start, "generation_requests": 0}
    if stages["truncation"]["status"] not in {"executed", "skipped"} or not start.get("answer_engine"):
        return {"status": "skipped", "reason": "原运行没有可重放的回答输入", "generation_requests": 0}
    truncation = stages["truncation"]["output"]
    contexts = [FormattedContext(**chunk) for chunk in truncation["final_contexts"]]
    formatted = FormattedContexts(render_context_text(contexts), truncation["references"], contexts,
                                  truncation["skipped"], truncation["final_tokens"])
    summary = answer["input"].get("summary_config")
    identity = prepare["index_identity"]

    def make_client():
        model = start.get("model") or default_deepseek_model()
        use_key, base, model = resolve_provider_route(provider="deepseek", key_env=None, base_url="", model=model)
        return OpenAIChatClient(OpenAIChatConfig(api_key=os.getenv(use_key, ""), base_url=base,
                                                model=model, temperature=0.0, max_retries=0))

    result = answer_from_evidence(answer["input"]["query"], stages["classify"]["output"]["question_type_actual"],
                                  {"formatted": formatted, "coverage": prepare["coverage"],
                                   "record": {"index_identity": identity}},
                                  client_factory=client_factory or make_client, dry_run=not live,
                                  summary_config=SummaryEvidenceConfig(**summary) if summary else None,
                                  answer_engine=answer["input"].get("document_answer_engine") if layer_answer else start["answer_engine"])
    return {"status": "executed", "messages_match": start["messages"] == result["messages"],
            "generation_requests": result["generation_requests"], "result": result}


def replay_judge(trace, stages, dataset=None, *, case=None):
    if case is None:
        case = next((case for case in load_cases(dataset) if case["question_id"] == trace["question_id"]), None)
    prepare = stages["prepare"]["output"]
    expected_query = prepare["query"]
    if prepare.get("context_mode") and (rewrite := prepare.get("session_rewrite")):
        expected_query = rewrite["original_query"]
    if not case or case["query"].strip() != expected_query:
        raise ValueError("题集与 Trace 的题号或问句不匹配")
    node = stages["judge"]
    pred = node["input"]["prediction"]
    pages = source_page_counts(stages["prepare"]["output"]["index_identity"])
    scored = score_case(case, pred, dry_run=bool(pred["dry_run"]), pdf_pages=pages,
                        require_zero_embedding=pred["retrieval_mode_requested"] in (None, "bm25"))
    stage_hint = stage_hint_for_case(case, scored, trace, pages)
    original = node["output"].get("case_score")
    original_stage = node["output"].get("failed_stage_hint")
    attach_judge_stage(trace, scored, stage_hint=stage_hint)
    return {"status": "executed", "matches_original_score": original == scored if original is not None else None,
            "matches_original_stage": original_stage == node["output"]["failed_stage_hint"] if original is not None else None,
            **node["output"]}


def replay(trace, from_stage, *, dataset=None, live=False, overrides=None, client_factory=None, case=None):
    stages = current_trace_stages(trace)
    started = time.perf_counter()
    if from_stage == "truncation":
        result = replay_truncation(stages, overrides or {})
    elif from_stage == "answer":
        result = replay_answer(stages, live=live, client_factory=client_factory)
    elif from_stage == "judge" and (dataset or case is not None):
        result = replay_judge(trace, stages, dataset, case=case)
    else:
        raise ValueError("judge 重放需要 --eval")
    return {"parent_run_id": trace["run_id"], "question_id": trace["question_id"], "from_stage": from_stage,
            "retrieval_calls": 0, "embedding_requests": 0, "rerank_requests": 0, "generation_requests": 0,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 3), **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--question-id")
    parser.add_argument("--from-stage", choices=("truncation", "answer", "judge"), required=True)
    parser.add_argument("--eval", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="默认仅重建提示词")
    modes.add_argument("--live", action="store_true", help="仅 answer 阶段，显式调用 DeepSeek")
    parser.add_argument("--max-contexts", type=int)
    parser.add_argument("--max-total-chars", type=int)
    parser.add_argument("--max-chars-per-context", type=int)
    args = parser.parse_args()
    overrides = {key: getattr(args, key) for key in ("max_contexts", "max_total_chars", "max_chars_per_context")
                 if getattr(args, key) is not None}
    if args.live and args.from_stage != "answer":
        parser.error("--live 仅适用于 answer")
    if overrides and args.from_stage != "truncation":
        parser.error("预算覆盖仅适用于 truncation")
    if any(value < 0 for value in overrides.values()) or overrides.get("max_contexts") == 0:
        parser.error("--max-contexts 须为正整数，字符预算须为非负整数")
    try:
        result = replay(load_trace(args.trace, args.question_id), args.from_stage, dataset=args.eval,
                        live=args.live, overrides=overrides)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
