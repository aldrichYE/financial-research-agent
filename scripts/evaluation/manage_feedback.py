"""Manage run-linked feedback and verify independent financial RAG regressions."""

from __future__ import annotations

import argparse
from functools import cache
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from financial_report_rag.evaluation.benchmark import score_case
from financial_report_rag.evaluation.feedback_loop import (
    ANSWER_STATUSES, FEEDBACK_STATUSES, TRIAGE_CATEGORIES, FeedbackStore, load_run_trace,
)
from financial_report_rag.generation.answer_service import default_deepseek_model
from financial_report_rag.generation.llm_client import OpenAIChatClient, OpenAIChatConfig
from financial_report_rag.generation.provider import resolve_provider_route
from financial_report_rag.pipeline_trace import PIPELINE_STAGES, attach_judge_stage, current_trace_stages
from financial_report_rag.retrieval.index_identity import read_index_identity
from financial_report_rag.retrieval.query_service import persist_query_record
from financial_report_rag.retrieval.routed_retriever import RoutedRetrieverConfig
from scripts.evaluation.replay_trace import replay
from scripts.evaluation.run_benchmark import MeasuredRetriever, predict, source_page_counts, stage_hint_for_case


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feedback-dir", type=Path, default=ROOT / "work/feedback")
    commands = parser.add_subparsers(dest="command", required=True)
    submit = commands.add_parser("submit", help="登记并绑定已落盘的运行")
    submit.add_argument("--trace-path", type=Path, required=True)
    submit.add_argument("--run-id")
    submit.add_argument("--rating", required=True, choices=["positive", "negative"])
    submit.add_argument("--category", required=True, choices=TRIAGE_CATEGORIES)
    submit.add_argument("--comment", default="")

    listing = commands.add_parser("list", help="筛选反馈")
    listing.add_argument("--status", choices=FEEDBACK_STATUSES)
    listing.add_argument("--category", choices=TRIAGE_CATEGORIES)
    listing.add_argument("--stage", choices=PIPELINE_STAGES)

    for name in ("show", "triage", "mark-fixed", "promote", "verify"):
        command = commands.add_parser(name)
        command.add_argument("feedback_id")
        if name == "triage":
            command.add_argument("--category", choices=TRIAGE_CATEGORIES, required=True)
            command.add_argument("--stage", choices=PIPELINE_STAGES)
            command.add_argument("--summary", required=True)
            command.add_argument("--evidence-notes", default="")
        elif name == "mark-fixed":
            command.add_argument("--commit-or-patch", required=True)
            command.add_argument("--change-summary", required=True)
        elif name == "promote":
            command.add_argument("--case-json", type=Path, help="含预期值、来源和守卫的评测 JSON 对象。")
            command.add_argument("--expected-status", choices=ANSWER_STATUSES, action="append")
            command.add_argument("--expected-token", action="append", help="回归应命中的原文关键词，可重复。")
            command.add_argument("--verification-note")
        elif name == "verify":
            command.add_argument("--mode", choices=["replay", "dry-run", "live"], default="replay")
            command.add_argument("--verification-trace", type=Path, help="离线验证时使用修复后的已落盘 Trace。")
            command.add_argument("--verification-run-id")
            command.add_argument("--index-dir", type=Path)
            command.add_argument("--version-registry", type=Path)
            command.add_argument("--retrieval-mode", choices=["bm25", "dense", "hybrid", "auto"])
    return parser.parse_args(argv)


def _replay_verification(trace, case):
    stages = current_trace_stages(trace)
    governance = stages["prepare"]["output"].get("governance") or {}
    if governance.get("as_of_date") != case.get("as_of_date"):
        raise ValueError("复验 Trace 的截止时点与回归题不一致")
    restored = replay(trace, "truncation")
    prompted = replay(trace, "answer")
    judged = replay(trace, "judge", case=case)
    receipts = {"truncation": restored, "answer": prompted, "judge": judged}
    for receipt in receipts.values():
        if any(receipt[name] for name in ("retrieval_calls", "embedding_requests", "rerank_requests", "generation_requests")):
            raise ValueError("离线重放不应产生模型或检索调用")
    consistent = (restored["selected_ids_match"] and restored["skipped_match"] and
                  restored.get("final_contexts_match", True) and prompted.get("messages_match", False))
    evaluation = judged["case_score"]
    retrieval_only = bool(stages["judge"]["input"]["prediction"]["dry_run"])
    measurable = not retrieval_only or _has_retrieval_expectation(case)
    details = {"truncation_matches": restored["selected_ids_match"] and restored["skipped_match"] and
               restored.get("final_contexts_match", True), "messages_match": prompted.get("messages_match"),
               "calls": {"retrieval": 0, "embedding": 0, "rerank": 0, "generation": 0}}
    return trace["run_id"], evaluation, consistent and measurable, details


def _has_retrieval_expectation(case):
    return bool(case["expected_sources"] or case["expected_retrieval_tokens"] or case["expect_zero_retrieval"])


def _rerun(args, case, original, store):
    prepare = current_trace_stages(original)["prepare"]["output"]
    selected_index = args.index_dir or prepare["index_identity"]["index_dir"]
    identity = read_index_identity(selected_index)
    dry = args.mode == "dry-run"
    mode = args.retrieval_mode or ("hybrid" if not dry and identity.get("index_mode") == "hybrid" else "bm25")
    if dry and mode != "bm25":
        raise ValueError("dry-run 回归固定使用 BM25，以保持零模型调用")
    if mode != "bm25" and identity.get("index_mode") != "hybrid":
        raise ValueError("向量回归须选择已登记的云端混合索引")
    old_source = (prepare.get("governance") or {}).get("version_registry_source")
    if old_source in {"external_file", "external_mapping"} and args.version_registry is None:
        raise ValueError("历史运行使用了外部版本登记表，重新检索须提供 --version-registry")
    retriever = MeasuredRetriever(RoutedRetrieverConfig(index_dir=identity["index_dir"], retrieval_mode=mode,
                                                        rerank_mode="off" if dry else None))

    @cache
    def client():
        if dry:
            raise AssertionError("dry-run must not call the model")
        key, endpoint, model = resolve_provider_route(provider="deepseek", key_env=None, base_url="",
                                                      model=default_deepseek_model())
        return OpenAIChatClient(OpenAIChatConfig(api_key=os.getenv(key, ""), base_url=endpoint,
                                                 model=model, temperature=0.0, max_retries=0))

    prediction = predict(case["question_id"], case["query"], retriever, identity, client, dry,
                         as_of_date=case.get("as_of_date"), version_registry=args.version_registry)
    pages = source_page_counts(identity)
    score = score_case(case, prediction, dry_run=dry, pdf_pages=pages, require_zero_embedding=mode == "bm25")
    trace = prediction["pipeline_trace"]
    attach_judge_stage(trace, score, stage_hint=stage_hint_for_case(case, score, trace, pages))
    path = persist_query_record(trace, store.directory / "verification_runs")
    return trace["run_id"], score, not dry or _has_retrieval_expectation(case), {"trace_path": str(path)}


def _verify(args, store):
    item = store.get(args.feedback_id)
    if item["status"] not in {"fixed", "verified_regression"}:
        raise ValueError("须先登记修复")
    original = load_run_trace(item["trace_path"], item["run_id"])
    case = store.regression_case(item)
    if args.mode == "replay":
        target = (load_run_trace(args.verification_trace or item["trace_path"], args.verification_run_id)
                  if args.verification_trace or args.verification_run_id else original)
        verified_id, evaluation, eligible, details = _replay_verification(target, case)
        scope = "retrieval" if current_trace_stages(target)["answer"]["input"]["dry_run"] else "answer_and_evidence"
    else:
        if args.verification_trace or args.verification_run_id:
            raise ValueError("仅 replay 使用 --verification-trace 和 --verification-run-id")
        verified_id, evaluation, eligible, details = _rerun(args, case, original, store)
        scope = "retrieval" if args.mode == "dry-run" else "answer_and_evidence"
    return store.record_verification(item, {"mode": args.mode, "verification_scope": scope,
                                            "verified_run_id": verified_id,
                                            "before_status": current_trace_stages(original)["answer"]["output"]["status"],
                                            "after_status": evaluation["status"], "passed": eligible and evaluation["passed"],
                                            "failed_checks": evaluation["details"]["failed_checks"], **details})


def execute(args):
    store = FeedbackStore(args.feedback_dir)
    if args.command == "submit":
        return store.submit(trace_path=args.trace_path, run_id=args.run_id, rating=args.rating,
                            category=args.category, comment=args.comment)
    if args.command == "list":
        return store.list(status=args.status, category=args.category, stage=args.stage)
    if args.command == "show":
        item = store.get(args.feedback_id)
        stages = current_trace_stages(load_run_trace(item["trace_path"], item["run_id"]))
        return {"feedback": item, "trace": {name: {k: node[k] for k in ("status", "elapsed_ms", "candidate_delta")}
                                           for name, node in stages.items()}}
    if args.command == "triage":
        return store.triage(args.feedback_id, category=args.category, stage=args.stage,
                            summary=args.summary, evidence_notes=args.evidence_notes)
    if args.command == "mark-fixed":
        return store.mark_fixed(args.feedback_id, commit_or_patch=args.commit_or_patch, change_summary=args.change_summary)
    if args.command == "promote":
        expectations = json.loads(args.case_json.read_text(encoding="utf-8")) if args.case_json else {}
        if not isinstance(expectations, dict):
            raise ValueError("--case-json 须为 JSON 对象")
        for key, value in (("expected_status", args.expected_status), ("expected_retrieval_tokens", args.expected_token),
                           ("verification_note", args.verification_note)):
            if value is not None:
                expectations[key] = value
        return store.promote(args.feedback_id, expectations)
    return _verify(args, store)


def main():
    args = parse_args()
    try:
        item = execute(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"反馈操作未完成：{exc}", file=sys.stderr)
        return 2
    print(json.dumps(item, ensure_ascii=False, indent=2, allow_nan=False))
    return int(args.command == "verify" and not item["verification"]["passed"])


if __name__ == "__main__":
    sys.exit(main())
