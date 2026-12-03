"""One evidence query path shared by the daily application and its regression.

Retrieval stays untouched. A report-coverage decision separates diagnostic
candidates from evidence permitted in the final model context.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
import threading
import uuid

from financial_report_rag.generation.context_formatter import ContextFormatConfig, format_contexts
from .evidence import assess_query_coverage, configure_context_for_index, registered_documents


_QUERY_LOCK_INITIALIZATION = threading.Lock()


def run_evidence_query(retriever, query: str, question_type: str = "fact", *, index_identity: dict, retrieve=None,
                       question_id="demo_001", context_config=None) -> dict:
    """Retrieve once, assemble once, and return evidence plus that call's trace.

    ``retrieve`` preserves existing compare/summary entry adapters. No model
    generation, external fallback, query rewrite or additional search is added.
    """
    # Streamlit caches retrievers across sessions. Keep this call's request-list
    # boundary, retrieval and context assembly together; otherwise another query
    # can append receipts between the start offset and the final usage snapshot.
    with _QUERY_LOCK_INITIALIZATION:
        lock = getattr(retriever, "_evidence_query_lock", None)
        if lock is None:
            lock = threading.RLock()
            retriever._evidence_query_lock = lock
    with lock:
        return _run_evidence_query(retriever, query, question_type,
                                   index_identity=index_identity, retrieve=retrieve,
                                   question_id=question_id, context_config=context_config)


def _run_evidence_query(retriever, query: str, question_type: str, *, index_identity: dict, retrieve=None,
                       question_id="demo_001", context_config=None) -> dict:
    """Run the unchanged pipeline while holding this retriever's query lock."""
    if not query.strip():
        raise ValueError("请输入问题")
    query = query.strip()
    started = time.perf_counter()
    embedder = getattr(retriever, "embedder", None)
    request_start = len(getattr(embedder, "requests", []))
    routed = (retrieve(retriever, {"query": query, "question_type": question_type, "question_id": question_id})
              if retrieve else retriever.retrieve(query, question_type=question_type))
    native = index_identity.get("fact_chunk_count", 0) > 0
    config = configure_context_for_index(retriever.index_dir, context_config or ContextFormatConfig(
        max_contexts=8, max_chars_per_context=0 if native else 1800,
        max_total_chars=0 if native else 9000, token_budget=4096 if native else None))
    coverage = (assess_query_coverage(query, getattr(retriever, "metadata", [])) if question_type == "fact"
                else {"code": "not_assessed_for_non_fact", "allow_context": True, "message": ""})
    eligible, rejected = [], []
    company_docs = set(coverage.get("matched_doc_ids") or [])
    known_docs = {doc["doc_id"] for doc in coverage.get("documents", [])}
    for item in routed.results:
        code = None
        if not coverage["allow_context"]:
            code = coverage["code"]
        elif company_docs and item.chunk.get("doc_id") not in company_docs:
            code = "query_company_mismatch" if item.chunk.get("doc_id") in known_docs else "query_company_unverified"
        if code:
            rejected.append({"chunk_id": item.chunk.get("chunk_id", ""), "doc_id": item.chunk.get("doc_id"),
                             "code": code, "reason": "retrieved_candidate_does_not_match_explicit_query_scope"})
        else:
            eligible.append(item)
    documents = coverage.get("documents")
    if documents is None:
        documents = registered_documents(getattr(retriever, "metadata", []))
    formatted = format_contexts(eligible, config, query=query, question_type=routed.question_type,
                                document_sources={doc["doc_id"]: doc["sources"] for doc in documents})
    if rejected:
        formatted.skipped.extend(rejected)
        formatted.trace["coverage_rejections"] = rejected
        formatted.trace["skipped"] = list(formatted.skipped)
    requests = [dict(item) for item in getattr(embedder, "requests", [])[request_start:]]
    tokens = (sum(item["prompt_eval_count"] for item in requests)
              if requests and all(isinstance(item.get("prompt_eval_count"), int) for item in requests) else None)
    usage = {"requests": requests, "request_count": len(requests), "prompt_eval_count": tokens,
             "model_digest": getattr(embedder, "model_digest", "")}
    record = {"schema": "financial.query_evidence_flow.v1", "index_identity": index_identity,
              "query": query, "question_type": routed.question_type, "strategy": routed.strategy,
              "context": formatted.text, "references": formatted.references, "token_count": formatted.token_count,
              "skipped": formatted.skipped, "embedding_usage": usage,
              "elapsed_seconds": time.perf_counter() - started,
              "retrieval_trace": getattr(routed, "trace", {}), "context_trace": formatted.trace,
              "coverage": coverage,
              "constraint_application": {"retrieval": "see retrieval_trace.constraints",
                                         "context_eligibility": coverage["code"],
                                         "context_company_doc_ids": sorted(company_docs),
                                         "candidate_ranking_changed": False,
                                         "backfill_performed": False},
              "candidate_count_before_eligibility": len(routed.results),
              "final_context_count": len(formatted.contexts), "generation_requests": 0}
    return {"routed": routed, "formatted": formatted, "coverage": coverage, "record": record}


def persist_query_record(record: dict, directory: str | Path) -> Path:
    """Persist a new query receipt; an older receipt is never overwritten."""
    root = Path(directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex + ".json"
    path = root / name
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return path
