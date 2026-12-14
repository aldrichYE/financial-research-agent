"""Apply registered report coverage, retrieve and assemble evidence for the daily entry."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import threading
import uuid

from financial_report_rag.generation.context_formatter import ContextFormatConfig, format_contexts
from ..request_context import check_request_connected, request_scope
from .deterministic_vectors import DeterministicVectors
from .embeddings import FlagEmbeddingModel, capture_embedding_requests
from .index_identity import read_index_identity, snapshot_trace_fields
from .evidence import assess_query_coverage, configure_context_for_index
from .query_rewrite import analyze_broad_query, bind_broad_coverage
from .routed_retriever import RoutedRetrievalOutput, RoutedRetriever, normalize_question_type


_ADAPTER_LOCK_INITIALIZATION = threading.Lock()


def assess_retriever_coverage(retriever, query, *, as_of_date=None, version_registry=None):
    if isinstance(retriever, RoutedRetriever):
        return retriever.assess_coverage(query, as_of_date=as_of_date, version_registry=version_registry)
    return assess_query_coverage(query, getattr(retriever, "metadata", []),
                                 inventory=getattr(retriever, "documents", None),
                                 as_of_date=as_of_date, version_registry=version_registry,
                                 version_metadata=getattr(retriever, "version_metadata", None))


def run_evidence_query(retriever, query: str, question_type: str = "fact", *, index_identity: dict | None = None, retrieve=None,
                       question_id="demo_001", context_config=None, observation=None,
                       as_of_date=None, version_registry=None, request_id=None, _fixed_coverage=None) -> dict:
    """Use one coverage decision for candidate selection and evidence validation."""
    version = getattr(retriever, "kb_version_id", None)
    if index_identity is None:
        index_identity = read_index_identity(retriever.index_dir) if version else {}
    if index_identity.get("kb_version_id") != version:
        raise ValueError("问答索引身份与检索器的 KB 版本不一致")
    if version and index_identity.get("snapshot_dir") != str(retriever.index_dir):
        raise ValueError("问答引用与检索器须来自同一 KB 快照")
    with request_scope(request_id):
        check_request_connected()
        return _run_evidence_query(retriever, query, question_type,
                                   index_identity=index_identity, retrieve=retrieve,
                                   question_id=question_id, context_config=context_config, observation=observation,
                                   as_of_date=as_of_date, version_registry=version_registry, _fixed_coverage=_fixed_coverage)


def _run_evidence_query(retriever, query: str, question_type: str, *, index_identity: dict, retrieve=None,
                       question_id="demo_001", context_config=None, observation=None,
                        as_of_date=None, version_registry=None, _fixed_coverage=None) -> dict:
    """Build a receipt using only this request's observations."""
    if not query.strip():
        raise ValueError("请输入问题")
    query = query.strip()
    started = time.perf_counter()
    question_type = normalize_question_type(question_type)
    settings = getattr(retriever, "config", None)
    mode = getattr(settings, "retrieval_mode", None)
    graph_mode = getattr(settings, "graph_mode", "off")
    # 先用选定索引登记的公司和报告期判断是否需要检索。
    prepare_started = time.perf_counter()
    if _fixed_coverage is not None:
        coverage = _fixed_coverage
    else:
        coverage = assess_retriever_coverage(retriever, query, as_of_date=as_of_date, version_registry=version_registry)
        coverage = bind_broad_coverage(coverage, analyze_broad_query(query, coverage, question_type=question_type))
    if observation is None:
        observation = {}
    observation.update(query=query, mode_requested=mode, graph_mode_requested=graph_mode, coverage=coverage,
                       prepare_ms=(time.perf_counter() - prepare_started) * 1000)
    governance = coverage.get("governance")
    active = set(governance["active_doc_ids"]) if governance else None
    company_docs = set(coverage.get("matched_doc_ids", []))
    company_slots = {company: set(ids) for company, ids in coverage.get("matched_company_doc_ids", {}).items()}
    progress = observation.get("progress")
    if progress:
        progress("retrieval", "started" if coverage["allow_context"] else "skipped")
    if not coverage["allow_context"]:
        routed = RoutedRetrievalOutput.skipped_for_coverage(query, question_type, mode, coverage, graph_mode)
        config = ContextFormatConfig()
    else:
        allowed = company_docs if company_docs else active
        scope = {"allowed_doc_ids": allowed} if allowed is not None else {}
        native_retrieval = retrieve is None and isinstance(retriever, RoutedRetriever)
        if native_retrieval:
            scope["_coverage"] = coverage
        if len(company_slots) >= 2:
            scope["company_doc_ids"] = company_slots
        retrieval_started = time.perf_counter()
        observation["retrieval_calls"] = 1
        with _track_embedding_requests(retriever, native_retrieval) as requests:
            try:
                routed = (retrieve(retriever, {"query": query, "question_type": question_type,
                                              "question_id": question_id, **scope})
                          if retrieve else retriever.retrieve(query, question_type=question_type, **scope))
            except Exception as exc:
                if getattr(exc, "retrieval_trace", None):
                    observation["failed_retrieval_trace"] = exc.retrieval_trace
                raise
            finally:
                observation["retrieval_ms"] = (time.perf_counter() - retrieval_started) * 1000
                observation["embedding_usage"] = _embedding_usage(retriever, requests())
        native = index_identity.get("fact_chunk_count", 0) > 0
        default_contexts = max(8, 2 * len(company_slots)) if coverage.get("broad_query") else 8
        config = configure_context_for_index(retriever.index_dir, context_config or ContextFormatConfig(
            max_contexts=default_contexts, max_chars_per_context=0 if native else 1800,
            max_total_chars=0 if native else 9000, token_budget=4096 if native else None))
    check_request_connected()
    retrieval_trace = getattr(routed, "trace", {})
    if progress:
        rerank_receipt = retrieval_trace.get("cloud_rerank") or {}
        progress("rerank", "completed" if routed.rerank_results else
                 rerank_receipt.get("status", "skipped"))
    observation["routed"] = routed
    boundary_started = time.perf_counter()
    # 分别保存通过范围检查的候选和被拒绝的候选。
    eligible, rejected = [], []
    known_docs = {doc["doc_id"] for doc in coverage.get("documents", [])}
    for item in routed.results:
        # code 初始为空；只有候选不符合范围要求时才设置拒绝原因。
        code = None
        if active is not None and item.chunk.get("doc_id") not in active:
            code = "query_document_version_excluded"
        elif company_docs and item.chunk.get("doc_id") not in company_docs:
            code = "query_company_mismatch" if item.chunk.get("doc_id") in known_docs else "query_company_unverified"
        if code:
            rejected.append({"chunk_id": item.chunk.get("chunk_id", ""), "doc_id": item.chunk.get("doc_id"),
                             "code": code, "reason": "retrieved_candidate_does_not_match_explicit_query_scope"})
        else:
            eligible.append(item)
    observation.update(boundary_ms=(time.perf_counter() - boundary_started) * 1000, rejections=rejected)
    truncation_started = time.perf_counter()
    # 把通过检查的候选整理成上下文文本、引用和结构化上下文。
    formatted = format_contexts(eligible, config, query=query, question_type=routed.question_type,
                                document_sources={doc["doc_id"]: doc["sources"] for doc in coverage["documents"]})
    graph = retrieval_trace.get("graph_retrieval")
    if graph and graph["added_chunk_ids"]:
        added = set(graph["added_chunk_ids"])
        digests = {(hit.chunk["doc_id"], hit.chunk["chunk_id"]): hit.chunk["source_sha256"]
                   for hit in eligible if hit.chunk.get("chunk_id") in added and hit.chunk.get("source_sha256")}
        for reference in formatted.references:
            if digest := digests.get((reference.get("doc_id"), reference["chunk_id"])):
                reference["source_sha256"] = digest
    if rejected:
        formatted.skipped.extend(rejected)
        formatted.trace["coverage_rejections"] = rejected
        formatted.trace["skipped"] = list(formatted.skipped)
    observation.update(truncation_ms=(time.perf_counter() - truncation_started) * 1000,
                       custom_formatter=bool(getattr(context_config, "tokenizer", None)
                                             or getattr(context_config, "evidence_resolver", None)))
    usage = observation.get("embedding_usage") or _embedding_usage(retriever, ())
    record = {
        **snapshot_trace_fields(index_identity),
        "schema": "financial.query_evidence_flow.v1", "index_identity": index_identity,
              "query": query, "question_type": routed.question_type, "strategy": routed.strategy,
              "context": formatted.text, "references": formatted.references, "token_count": formatted.token_count,
              "skipped": formatted.skipped, "embedding_usage": usage,
              "elapsed_seconds": time.perf_counter() - started,
              "retrieval_mode_requested": retrieval_trace.get("retrieval_mode_requested", mode),
              "retrieval_mode_actual": retrieval_trace.get("retrieval_mode_actual", mode),
              "graph_mode_requested": graph_mode, "graph_retrieval": retrieval_trace.get("graph_retrieval"),
              "fallback_reason": retrieval_trace.get("fallback_reason"),
              "retrieval_trace": retrieval_trace, "context_trace": formatted.trace,
              "coverage": coverage,
              "constraint_application": {"retrieval": "see retrieval_trace.constraints",
                                         "context_eligibility": coverage["code"],
                                         "context_company_doc_ids": sorted(company_docs),
                                         "candidate_ranking_changed": "company" in retrieval_trace.get("constraints", {}).get("applied", []),
                                         "backfill_performed": False},
              "candidate_count_before_eligibility": len(routed.results),
              "final_context_count": len(formatted.contexts), "generation_requests": 0}
    return {"routed": routed, "formatted": formatted, "coverage": coverage, "record": record,
            "format_config": config}


@contextmanager
def _track_embedding_requests(retriever, native):
    embedder = getattr(retriever, "embedder", None)
    if native and (embedder is None or isinstance(embedder, (FlagEmbeddingModel, DeterministicVectors))):
        with capture_embedding_requests() as receipts:
            yield lambda: receipts
        return

    # Injected retrievers and providers can append into their own shared, mutable list.
    # Keep that adapter's accounting window atomic, outside coverage/formatting.
    with _ADAPTER_LOCK_INITIALIZATION:
        lock = getattr(retriever, "_adapter_retrieval_lock", None)
        if lock is None:
            lock = threading.RLock()
            retriever._adapter_retrieval_lock = lock
    with lock:
        # A sibling follow-up may have held the adapter lock across a provider call.
        check_request_connected()
        embedder = getattr(retriever, "embedder", None)
        start = len(getattr(embedder, "requests", []))

        def requests():
            active = getattr(retriever, "embedder", None)
            return getattr(active, "requests", [])[start if embedder is active else 0:]

        yield requests


def _embedding_usage(retriever, receipts):
    active_embedder = getattr(retriever, "embedder", None)
    requests = [dict(item) for item in receipts]
    tokens = (sum(item["prompt_eval_count"] for item in requests)
              if requests and all(isinstance(item.get("prompt_eval_count"), int) for item in requests) else None)
    return {"requests": requests, "request_count": len(requests), "prompt_eval_count": tokens,
             "model_digest": getattr(active_embedder, "model_digest", "")}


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
