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

from financial_report_rag.evaluation.benchmark import render_report, score_case, summarize
from financial_report_rag.generation.answer_service import answer_question, default_deepseek_model
from financial_report_rag.generation.context_formatter import render_context_text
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
    counts = {}
    for doc in documents:
        source = Path(doc["source"]).resolve(strict=True)
        if file_sha256(source) != doc["source_sha256"]:
            raise ValueError(f"原件哈希与索引不符 {source}")
        with pymupdf.open(source) as pdf:
            counts[str(source)] = len(pdf)
    return counts


def predict(question_id, query, retriever, identity, client_factory, dry_run):
    before = retriever.retrieval_calls
    started = time.perf_counter()
    result, execution = answer_question(
        lambda: retriever, query, "auto", question_id=question_id, index_identity=identity,
        client_factory=client_factory, dry_run=dry_run,
    )
    record = execution["record"] if execution else {}
    trace = record.get("retrieval_trace", {})
    # Restrict the evidence used for grading to blocks exposed in the actual prompt.
    prompt = "\n".join(m["content"] for m in result["messages"] if m["role"] == "user")
    contexts = {f"资料{c.index}": c for c in execution["formatted"].contexts} if execution else {}
    evidence = []
    for candidate in record.get("context_trace", {}).get("candidates", []):
        if candidate["decision"] != "selected":
            continue
        text = candidate["after_text"]
        ctx = contexts[candidate["reference"]["ref_id"]]
        if not text or render_context_text([ctx]) not in prompt:
            continue
        chunk = candidate["chunk"]
        evidence.append({
            **{k: chunk.get(k) for k in ("company", "report_period", "statement_scope", "doc_id")},
            **candidate["reference"], "text": text,
        })
    child_hits = [{k: hit["chunk"].get(k) for k in ("chunk_id", "doc_id", "source", "pages", "statement_scope", "text")}
                  for hit in trace.get("selected_child_results", [])]
    return {**result, "question_id": question_id, "dry_run": dry_run,
            "retrieval_calls": retriever.retrieval_calls - before, "retrieval_mode_actual": record.get("retrieval_mode_actual"),
            "retrieval_mode_requested": retriever.config.retrieval_mode, "coverage": record.get("coverage", {}),
            "fallback_reason": record.get("fallback_reason"),
            "embedding_usage": record.get("embedding_usage"), "elapsed_seconds": time.perf_counter() - started,
            "selected_child_results": child_hits, "context_evidence": evidence,
            "context_references": [ref for ref in record.get("references", []) if any(
                item["ref_id"] == ref["ref_id"] for item in evidence)],
            "context_text": "\n\n".join(item["text"] for item in evidence)}


def run(args):
    if args.max_requests < 0:
        raise ValueError("--max-requests 须为非负整数")
    dataset = args.eval.resolve()
    cases = load_cases(dataset)
    identity = read_index_identity(args.index_dir)
    pdf_pages = source_page_counts(identity)
    retriever = MeasuredRetriever(RoutedRetrieverConfig(index_dir=identity["index_dir"], retrieval_mode=args.retrieval_mode,
                                                                 embedding_backend=args.embedding_backend))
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
    actual_modes = {}
    predictions_file = directory / "predictions.jsonl"
    with predictions_file.open("x", encoding="utf-8") as handle:
        for case in cases:
            if not args.dry_run and used >= args.max_requests:
                break
            prediction = predict(case["question_id"], case["query"], retriever, identity, client_factory, args.dry_run)
            used += prediction["generation_requests"]
            actual = prediction.get("retrieval_mode_actual") or "error"
            actual_modes[actual] = actual_modes.get(actual, 0) + 1
            requests = (prediction.get("embedding_usage") or {}).get("requests", [])
            embedding_batches += len(requests)
            embedding_attempts += sum(request.get("attempts", 1) for request in requests)
            for request in requests:
                tokens = request.get("prompt_eval_count")
                embedding_tokens = (embedding_tokens + tokens
                                    if embedding_tokens is not None and tokens is not None else None)
            handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            handle.flush()
            print(f'{case["question_id"]}  {prediction["status"]}  requests={used}', flush=True)

    with predictions_file.open(encoding="utf-8") as handle:
        results = [score_case(case, json.loads(line), dry_run=args.dry_run, pdf_pages=pdf_pages,
                              require_zero_embedding=args.retrieval_mode == "bm25")
                   for case, line in zip(cases, handle)]
    evaluation = summarize(results, dry_run=args.dry_run)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    evaluation.update(eval_file=str(dataset), eval_sha256=file_sha256(dataset), index_identity=identity,
                      git_commit=commit.stdout.strip(), dataset_size=len(cases), complete=len(cases) == len(results),
                      not_run=[c["question_id"] for c in cases[len(results):]], provider=args.provider,
                      model=model, retrieval_mode=args.retrieval_mode, max_requests=args.max_requests,
                      retrieval_modes_actual=actual_modes,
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
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", type=Path, default=ROOT / "data/eval/auto_financial_benchmark_v1.jsonl")
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--provider", choices=["deepseek"], default="deepseek")
    parser.add_argument("--retrieval-mode", choices=["bm25", "dense", "auto", "hybrid"], default="bm25")
    parser.add_argument("--embedding-backend",
                        choices=["sentence-transformers", "flagembedding", "ollama", "openai-compatible"],
                        default="sentence-transformers", help="正式混合索引以登记的后端为准")
    parser.add_argument("--max-requests", type=int, default=24, help="达到生成请求上限即结束本轮，余题记入 not_run")
    parser.add_argument("--output-dir", type=Path, help="新建的本次运行目录，已存在时退出")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
