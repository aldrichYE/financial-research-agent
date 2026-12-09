#!/usr/bin/env python
"""Compare GraphRAG modes using the formal retriever and formatted evidence."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from financial_report_rag.retrieval.index_identity import read_index_identity
from financial_report_rag.retrieval.parent_document import parse_pages
from financial_report_rag.retrieval.query_service import run_evidence_query
from financial_report_rag.retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig


MODES = ("off", "auto", "on")
HIT_METRICS = ("top5_hit", "final_context_hit")


def read_dataset(path):
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if (not isinstance(row, dict)
                or any(not isinstance(row.get(key), str) or not row[key].strip()
                       for key in ("question_id", "question", "question_type", "category"))
                or type(row.get("should_refuse")) is not bool
                or any(not isinstance(row.get(key), list) for key in
                       ("expected_doc_ids", "expected_pages", "expected_tokens"))
                or not all(isinstance(page, int) and page > 0 for page in row["expected_pages"])
                or not all(isinstance(value, str) and value.strip()
                           for key in ("expected_doc_ids", "expected_tokens") for value in row[key])
                or (not row["should_refuse"] and not any(
                    row[key] for key in ("expected_doc_ids", "expected_pages", "expected_tokens")))):
            raise ValueError(f"无效的图谱消融数据，第 {number} 行")
        rows.append(row)
    if not rows or len({row["question_id"] for row in rows}) != len(rows):
        raise ValueError("数据集须包含至少一道题，且 question_id 唯一")
    return rows


def evidence_hit(row, chunks):
    """Require all annotated documents, pages and tokens in the relevant evidence."""
    docs, pages = set(row["expected_doc_ids"]), set(row["expected_pages"])
    eligible = [chunk for chunk in chunks if (not docs or chunk.get("doc_id") in docs)
                and (not pages or pages.intersection(parse_pages(chunk.get("pages"))))]
    return (bool(eligible)
            and docs <= {chunk.get("doc_id") for chunk in eligible}
            and pages <= {page for chunk in eligible for page in parse_pages(chunk.get("pages"))}
            and all(any(token in str(chunk.get("evidence_text") or chunk.get("text") or "")
                        for chunk in eligible) for token in row["expected_tokens"]))


def run_case(retriever, identity, row):
    started = time.perf_counter()
    execution = run_evidence_query(
        retriever, row["question"], row["question_type"], index_identity=identity, question_id=row["question_id"])
    elapsed_ms = (time.perf_counter() - started) * 1000
    routed, formatted, record = execution["routed"], execution["formatted"], execution["record"]
    graph = record["graph_retrieval"]
    top5 = [hit.chunk for hit in routed.hybrid_results[:5]]
    contexts = [asdict(context) for context in formatted.contexts]
    negative = row["should_refuse"]
    leaked = bool(routed.hybrid_results or routed.results or contexts or formatted.references or graph["paths"])
    return {
        "top5_hit": None if negative else evidence_hit(row, top5),
        "final_context_hit": None if negative else evidence_hit(row, contexts),
        "negative_guard_passed": not leaked if negative else None,
        "latency_ms": elapsed_ms,
        "coverage_code": record["coverage"]["code"],
        "retrieval_mode_actual": record["retrieval_mode_actual"],
        "top5_chunk_ids": [chunk.get("chunk_id") for chunk in top5],
        "final_context_chunk_ids": [chunk["chunk_id"] for chunk in contexts],
        "graph_retrieval": graph,
    }


def summarize(questions, mode):
    results = [item["modes"][mode] for item in questions]
    positives = [item for item in results if item["top5_hit"] is not None]
    negatives = [item for item in results if item["negative_guard_passed"] is not None]
    leaks = [item["question_id"] for item in questions if item["modes"][mode]["negative_guard_passed"] is False]
    return {
        **{f"{metric}_rate": mean(item[metric] for item in positives) if positives else None for metric in HIT_METRICS},
        "answerable_count": len(positives),
        "graph_activation_rate": mean(item["graph_retrieval"]["status"] in {"applied", "no_new_candidates"}
                                      for item in results),
        "average_added_chunks": mean(len(item["graph_retrieval"]["added_chunk_ids"]) for item in results),
        "average_latency_ms": mean(item["latency_ms"] for item in results),
        "average_latency_delta_ms": mean(item["modes"][mode]["latency_ms"] - item["modes"]["off"]["latency_ms"]
                                         for item in questions),
        "negative_guard": {"checked": len(negatives), "leak_question_ids": leaks,
                           "zero_leaks": not leaks if negatives else None},
    }


def evaluate(args):
    rows = read_dataset(args.dataset)
    identity = read_index_identity(args.index_dir)
    retriever = RoutedRetriever(RoutedRetrieverConfig(
        index_dir=identity["index_dir"], retrieval_mode=args.retrieval_mode,
        rerank_mode="off", graph_db_path=str(args.graph_db.resolve()) if args.graph_db else None))
    graph_path = retriever._resolve_graph_db_path()
    questions = []
    try:
        # Rotate the first mode so cold caches are spread across the arms.
        for index, row in enumerate(rows):
            offset = index % len(MODES)
            results = {}
            for mode in MODES[offset:] + MODES[:offset]:
                with retriever.routing_options(retrieval_mode=args.retrieval_mode, graph_mode=mode):
                    results[mode] = run_case(retriever, identity, row)
            questions.append({
                "question_id": row["question_id"], "category": row["category"], "modes": results,
                "diff_from_off": {
                    mode: {metric: (None if row["should_refuse"] else
                                    int(results[mode][metric]) - int(results["off"][metric])) for metric in HIT_METRICS}
                    for mode in ("auto", "on")
                },
            })
    finally:
        retriever.close()
    return {
        "schema": "financial.graph_ablation.v1",
        "index_identity_id": identity["identity_id"],
        "kb_version_id": identity.get("kb_version_id"),
        "dataset": str(args.dataset.resolve()),
        "graph_db": str(graph_path) if graph_path else None,
        "retrieval_mode": args.retrieval_mode, "rerank_mode": "off",
        "modes": {mode: summarize(questions, mode) for mode in MODES},
        "questions": questions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--graph-db", type=Path)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--retrieval-mode", choices=("bm25", "hybrid", "auto"), default="bm25")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    if any(mode["negative_guard"]["zero_leaks"] is False for mode in report["modes"].values()):
        raise SystemExit("图谱消融未通过负样本零泄漏检查，详见输出报告。")


if __name__ == "__main__":
    main()
