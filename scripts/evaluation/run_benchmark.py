"""Run the financial report benchmark through the production question-answering service."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import cache
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import pymupdf

from financial_report_rag.evaluation.benchmark import VerifiedSourcePages, _gold_evidence, render_report, score_case, summarize
from financial_report_rag.generation.answer_service import answer_question, default_deepseek_model
from financial_report_rag.pipeline_trace import (
    PIPELINE_STAGES, attach_judge_stage, current_trace_stages, evidence_for_scoring,
)
from financial_report_rag.generation.llm_client import OpenAIChatClient, OpenAIChatConfig
from financial_report_rag.generation.provider import resolve_provider_route
from financial_report_rag.parsing.mineru_source import file_sha256
from financial_report_rag.retrieval.index_identity import read_index_identity
from financial_report_rag.retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig


class MeasuredRetriever(RoutedRetriever):
    retrieval_calls = 0

    def retrieve(self, *args, **kwargs):
        self.retrieval_calls += 1
        return super().retrieve(*args, **kwargs)


def create_run_directory(output_dir, run_name, *, root=None):
    if output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        parent = root or ROOT / "work/eval_runs"
        output_dir = parent / f"{run_name}_{stamp}"
    path = Path(output_dir).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def load_cases(path):
    with path.open(encoding="utf-8") as handle:
        cases = [json.loads(line) for line in handle if line.strip()]
    ids = [case["question_id"] for case in cases]
    if not cases or len(ids) != len(set(ids)):
        raise ValueError("题集须非空且 question_id 唯一")
    required = {"question_id", "category", "query", "expected_status", "expected_retrieval_tokens",
                "expected_values", "forbidden_values", "expected_sources", "expect_zero_retrieval", "verification_note"}
    for case in cases:
        missing = required.difference(case)
        if missing:
            raise ValueError(f'{case["question_id"]} 缺少评测字段 {sorted(missing)}')
        if not case["query"].strip() or case.get("question_type", "auto") != "auto":
            raise ValueError(f'{case["question_id"]} 需要有效问句和 auto 路由')
    return cases


def source_page_counts(identity):
    documents = json.loads(Path(identity["manifest_path"]).read_text(encoding="utf-8"))["documents"]
    counts = VerifiedSourcePages()
    for doc in documents:
        source = Path(doc["source"]).resolve(strict=True)
        if file_sha256(source) != doc["source_sha256"]:
            raise ValueError(f"原件哈希与索引不符 {source}")
        with pymupdf.open(source) as pdf:
            counts[str(source)] = len(pdf)
        if identity.get("is_managed_kb") and doc.get("source_filename"):
            counts.filenames[str(source)] = doc["source_filename"]
    return counts


def predict(question_id, query, retriever, identity, client_factory, dry_run, *, as_of_date=None,
            version_registry=None, agent_mode="off", max_agent_steps=2):
    before = retriever.retrieval_calls
    started = time.perf_counter()
    result, execution = answer_question(
        lambda: retriever, query, "auto", question_id=question_id, index_identity=identity,
        client_factory=client_factory, dry_run=dry_run, as_of_date=as_of_date, version_registry=version_registry,
        agent_mode=agent_mode, max_agent_steps=max_agent_steps,
    )
    record = execution["record"] if execution else {}
    stages = current_trace_stages(result["pipeline_trace"])
    observed = stages["retrieval"]["output"]
    return {**result, "question_id": question_id, "dry_run": dry_run,
            "retrieval_calls": retriever.retrieval_calls - before, "retrieval_mode_actual": record.get("retrieval_mode_actual"),
            "retrieval_mode_requested": retriever.config.retrieval_mode, "coverage": record.get("coverage", {}),
            "fallback_reason": record.get("fallback_reason"),
            "embedding_usage": record.get("embedding_usage", observed["embedding_usage"]), "elapsed_seconds": time.perf_counter() - started,
            "rerank_usage": stages["rerank"]["output"],
            **evidence_for_scoring(result, execution)}


def stage_hint_for_case(case, score, pipeline_trace, pdf_pages):
    if score["badcase"] != "retrieval_miss_synonym_or_lexical":
        return None
    stages = current_trace_stages(pipeline_trace)
    candidates = stages["truncation"]["output"]["before_budget"]
    if _gold_evidence(case, {"context_evidence": candidates}, pdf_pages)[0]:
        return "truncation"
    return None



def run(args):
    if args.max_requests < 0:
        raise ValueError("--max-requests 须为非负整数")
    dataset = args.eval.resolve()
    cases = load_cases(dataset)
    identity = read_index_identity(args.index_dir, kb_version=getattr(args, "kb_version", None))
    pdf_pages = source_page_counts(identity)
    retriever = MeasuredRetriever(RoutedRetrieverConfig(index_dir=identity["index_dir"], retrieval_mode=args.retrieval_mode,
                                                                 embedding_backend=args.embedding_backend,
                                                                 rerank_mode=args.rerank_mode))
    rerank_mode = retriever.config.rerank_mode
    key_env, endpoint, model = resolve_provider_route(provider=args.provider, key_env=None, base_url="",
                                                       model=default_deepseek_model())

    @cache
    def client_factory():
        return OpenAIChatClient(OpenAIChatConfig(api_key=os.getenv(key_env, ""), base_url=endpoint,
                                                model=model, temperature=0.0, max_retries=0))

    if not args.dry_run and args.max_requests:
        client_factory()
    mode = "dry" if args.dry_run else "live"
    directory = create_run_directory(args.output_dir, f"{dataset.stem}_{mode}")
    print(directory, flush=True)
    started = time.perf_counter()
    used = 0
    embedding_batches, embedding_attempts = 0, 0
    embedding_tokens = 0
    rerank_batches, rerank_attempts, rerank_tokens = 0, 0, 0
    rerank_statuses = {}
    actual_modes = {}
    agent_mode = getattr(args, "agent_mode", "off")
    max_steps = getattr(args, "max_agent_steps", 2)
    agent_stats = {"agent_triggered_count": 0, "steps_executed": 0, "extra_retrieval_calls": 0,
                   "extra_embedding_batches": 0, "extra_rerank_batches": 0, "extra_generation_requests": 0}
    predictions_file = directory / "predictions.jsonl"
    with predictions_file.open("x", encoding="utf-8") as handle:
        for position, case in enumerate(cases):
            if not args.dry_run and used >= args.max_requests:
                break
            # Reserve one answer per remaining question before spending the
            # surplus on follow-ups within the existing global request limit.
            options = {}
            if agent_mode == "auto":
                remaining = len(cases) - position
                steps = max_steps if args.dry_run else min(max_steps, max(0, args.max_requests - used - remaining))
                options = {"agent_mode": agent_mode, "max_agent_steps": steps}
            prediction = predict(case["question_id"], case["query"], retriever, identity, client_factory, args.dry_run, **options)
            used += prediction["generation_requests"]
            loop = prediction["pipeline_trace"].get("agent_loop") or {}
            if loop.get("triggered"):
                agent_stats["agent_triggered_count"] += 1
                agent_stats["steps_executed"] += loop["steps_executed"]
                baseline = current_trace_stages(loop["rounds"][0]["round_trace"])
                before_retrieval = baseline["retrieval"]["output"]
                before_rerank = baseline["rerank"]["output"]
                totals = loop["totals"]
                agent_stats["extra_retrieval_calls"] += totals["retrieval_calls"] - before_retrieval["retrieval_calls"]
                agent_stats["extra_embedding_batches"] += totals["embedding_usage"]["request_count"] - (
                    before_retrieval["embedding_usage"] or {}).get("request_count", 0)
                agent_stats["extra_rerank_batches"] += totals["rerank_usage"]["batches"] - int(bool(before_rerank.get("attempts")))
                agent_stats["extra_generation_requests"] += totals["generation_requests"] - baseline["answer"]["output"]["generation_requests"]
            actual = prediction.get("retrieval_mode_actual") or "error"
            actual_modes[actual] = actual_modes.get(actual, 0) + 1
            requests = (prediction.get("embedding_usage") or {}).get("requests", [])
            embedding_batches += len(requests)
            embedding_attempts += sum(request.get("attempts", 1) for request in requests)
            for request in requests:
                tokens = request.get("prompt_eval_count")
                embedding_tokens = (embedding_tokens + tokens
                                    if embedding_tokens is not None and tokens is not None else None)
            rerank = prediction["rerank_usage"]
            status = rerank.get("status") or ("skipped" if actual == "skipped" else "not_configured")
            rerank_statuses[status] = rerank_statuses.get(status, 0) + 1
            if rerank.get("attempts"):
                rerank_batches += rerank.get("batches", 1)
                rerank_attempts += rerank["attempts"]
                tokens = rerank.get("total_tokens")
                rerank_tokens = rerank_tokens + tokens if rerank_tokens is not None and tokens is not None else None
            handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            handle.flush()
            print(f'{case["question_id"]}  {prediction["status"]}  requests={used}', flush=True)

    results = []
    trace_file = directory / "traces.jsonl"
    with predictions_file.open(encoding="utf-8") as predictions, trace_file.open("x", encoding="utf-8") as traces:
        for case, line in zip(cases, predictions):
            prediction = json.loads(line)
            stage_started = time.perf_counter()
            score = score_case(case, prediction, dry_run=args.dry_run, pdf_pages=pdf_pages,
                               require_zero_embedding=args.retrieval_mode == "bm25")
            pipeline_trace = prediction["pipeline_trace"]
            stage_hint = stage_hint_for_case(case, score, pipeline_trace, pdf_pages)
            attach_judge_stage(pipeline_trace, score, stage_hint=stage_hint,
                               elapsed_ms=(time.perf_counter() - stage_started) * 1000)
            score.update(run_id=pipeline_trace["run_id"],
                         failed_stage_hint=current_trace_stages(pipeline_trace)["judge"]["output"]["failed_stage_hint"])
            results.append(score)
            traces.write(json.dumps(pipeline_trace, ensure_ascii=False, allow_nan=False) + "\n")
    evaluation = summarize(results, dry_run=args.dry_run)
    evaluation["failed_stages"] = {stage: sum(r["failed_stage_hint"] == stage for r in results)
                                   for stage in PIPELINE_STAGES}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    candidate = subprocess.run(["git", "rev-parse", "--verify", "MERGE_HEAD"], cwd=ROOT,
                               capture_output=True, text=True)
    evaluation.update(eval_file=str(dataset), eval_sha256=file_sha256(dataset), index_identity=identity,
                      git_commit=commit.stdout.strip(), integration_candidate=candidate.stdout.strip() or None, dataset_size=len(cases), complete=len(cases) == len(results),
                      not_run=[c["question_id"] for c in cases[len(results):]], provider=args.provider,
                      model=model, retrieval_mode=args.retrieval_mode, max_requests=args.max_requests,
                      retrieval_modes_actual=actual_modes, rerank_mode=rerank_mode, agent_mode=agent_mode,
                      max_agent_steps=max_steps, agent_usage=agent_stats,
                      rerank_usage={"batches": rerank_batches, "attempts": rerank_attempts,
                                    "total_tokens": rerank_tokens, "statuses": rerank_statuses},
                      embedding_usage={"batches": embedding_batches, "attempts": embedding_attempts,
                                       "prompt_eval_count": embedding_tokens},
                      elapsed_seconds=round(time.perf_counter() - started, 3))
    with (directory / "evaluation.json").open("x", encoding="utf-8") as handle:
        json.dump(evaluation, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    with (directory / "report.md").open("x", encoding="utf-8") as handle:
        handle.write(render_report(evaluation))
        handle.write(f"\n实际模式题数：{json.dumps(actual_modes, ensure_ascii=False)}。"
                     f"Embedding 共 {embedding_batches} 批 / {embedding_attempts} 次尝试，"
                     f"输入 Token：{embedding_tokens if embedding_tokens is not None else '未返回'}。\n")
        handle.write(f"云端精排共 {rerank_batches} 批 / {rerank_attempts} 次尝试，"
                     f"Token：{rerank_tokens if rerank_tokens is not None else '未返回'}。\n")
        handle.write("\n## 受控 Agent 补检统计\n\n")
        handle.write(f"触发 {agent_stats['agent_triggered_count']} 题，补检 {agent_stats['steps_executed']} 步。"
                     f"额外检索 {agent_stats['extra_retrieval_calls']} 次，"
                     f"Embedding {agent_stats['extra_embedding_batches']} 批，精排 {agent_stats['extra_rerank_batches']} 批，"
                     f"生成 {agent_stats['extra_generation_requests']} 次。\n")
        handle.write("\n## 十阶段错因汇总\n\n")
        handle.write("阶段计数 " + " / ".join(f"{stage} {count}"
                                                for stage, count in evaluation["failed_stages"].items()) + "。\n\n")
        handle.write("| 题号 | 主要错因 | 阶段 | Run ID |\n|---|---|---|---|\n")
        for row in results:
            if not row["passed"]:
                handle.write(f"| {row['question_id']} | {row['badcase']} | {row['failed_stage_hint']} | {row['run_id']} |\n")
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", type=Path, default=ROOT / "data/eval/auto_financial_benchmark_v1.jsonl")
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--kb-version", help="固定本轮评测的受管 KB 历史快照")
    parser.add_argument("--agent-mode", choices=["off", "auto"], default="off")
    parser.add_argument("--max-agent-steps", type=int, choices=range(3), default=2)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--provider", choices=["deepseek"], default="deepseek")
    parser.add_argument("--retrieval-mode", choices=["bm25", "dense", "auto", "hybrid"], default="bm25")
    parser.add_argument("--rerank-mode", choices=["off", "auto", "cloud"])
    parser.add_argument("--embedding-backend",
                        choices=["sentence-transformers", "flagembedding", "ollama", "openai-compatible"],
                        default="sentence-transformers", help="正式混合索引以登记的后端为准")
    parser.add_argument("--max-requests", type=int, default=24, help="达到生成请求上限即结束本轮，余题记入 not_run")
    parser.add_argument("--output-dir", type=Path, help="新建的本次运行目录，已存在时退出")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
