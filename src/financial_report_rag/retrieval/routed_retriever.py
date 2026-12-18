"""按问题类型选择检索策略。"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import json
import math
import os
import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field, replace
from itertools import zip_longest
from pathlib import Path
from threading import Lock
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

from .. import access
from ..data.company_identity import CompanyDirectory
from ..graph.schema import GRAPH_STORE_NAME
from ..request_context import RequestDisconnected, check_request_connected
from .bm25_store import BM25Store, expand_bm25_query, is_table_chunk
from .embeddings import (CloudEmbeddingError, EmbeddingConfig, FlagEmbeddingModel,
                         cloud_endpoint, embedding_config_from_manifest, is_cloud_embedding)
from .index_identity import HYBRID_INDEX_SCHEMA, hybrid_embedding_config, resolve_snapshot
from .evidence import assess_query_coverage, registered_documents, remove_uncovered_years
from .hybrid_retriever import HybridSearchResult
from .hybrid_retriever import FusionMethod, fuse_results
from .hybrid_retriever import result_key
from .parent_document import ParentDocumentStore, SearchLikeResult, expand_results_to_parents, parse_pages, structure_rejection
from .query_rewrite import analyze_broad_query, bind_broad_coverage, plan_query, pure_narrative
from .report_governance import ReportGovernanceError, index_version_metadata
from .reranker import CloudRerankError, CloudReranker, CrossEncoderReranker, RerankConfig, RerankResult
from .vector_backends import VectorStoreUnavailableError, open_vector_store
from .vector_store import SearchResult, load_chunk_metadata


@dataclass
class RoutedRetrievalConfig:
    """保存当前实验采用的任务路由策略。"""

    parent_window_pages: int = 0
    parent_max_chars: int = 0
    fact_top_k: int = 6
    compare_candidate_top_k: int = 20
    compare_entity_top_k: int = 8
    compare_top_k: int = 6
    summary_candidate_top_k: int = 50
    summary_top_k: int = 8
    summary_per_source: int = 2
    table_channel_top_k: int = 2


@dataclass
class RoutedRetrieverConfig:
    """保存默认 routed 检索入口需要加载的资源和参数。"""

    index_dir: str = "data/processed/indexes/bge_large_zh_v15"
    index_type: str = "flat"
    kb_version: str | None = None
    bm25_path: str = ""
    embedding_model: str = "models/bge-large-zh-v1.5"
    embedding_backend: str = "sentence-transformers"
    embedding_batch_size: int = 16
    embedding_max_length: int = 512
    normalize_embeddings: bool = True
    use_fp16: bool = False
    reranker_model: str = "models/bge-reranker-v2-m3"
    reranker_backend: str = "transformers"
    reranker_batch_size: int = 2
    reranker_max_length: int = 512
    score_activation: str = "none"
    score_threshold: float | None = None
    relative_drop_threshold: float | None = None
    vector_weight: float = 0.6
    bm25_weight: float = 0.4
    fusion: FusionMethod = "weighted"
    rrf_k: int = 60
    vector_higher_is_better: bool = True
    retrieval_mode: Literal["bm25", "dense", "auto", "hybrid"] = "bm25"
    rerank_mode: Literal["off", "auto", "cloud"] | None = None
    graph_mode: Literal["off", "auto", "on"] = "off"
    graph_db_path: str | None = None
    dynamic_threshold_mode: Literal["off", "auto"] = "auto"


@dataclass
class RoutedRetrievalOutput:
    """保存一次 routed 检索的中间结果和最终结果。"""

    query: str
    question_type: str
    strategy: str
    results: list[SearchLikeResult]
    hybrid_results: list[HybridSearchResult]
    rerank_results: list[RerankResult]
    trace: dict = field(default_factory=dict)

    @classmethod
    def skipped_for_coverage(cls, query, question_type, mode, coverage, graph_mode="off"):
        trace = {key: coverage[key] for key in (
            "requested_years", "covered_years", "uncovered_years", "excluded_older_doc_ids", "query_statement_scope")}
        trace.update(query=query, retrieval_mode_requested=mode, retrieval_mode_actual="skipped",
                     fallback_reason=None, skipped_reason=coverage["code"], expanded_bm25_query=None,
                     dense_candidates=[], bm25_candidates=[], selected_child_results=[],
                     graph_retrieval=graph_receipt(graph_mode, "skipped_coverage"))
        return cls(query, question_type, "coverage_skipped", [], [], [], trace)


def trace_results(results: list[SearchLikeResult]) -> list[dict]:
    """Snapshot actual results before parent replacement or later mutation."""
    snapshots = []
    for result in results:
        snapshot = asdict(result)
        chunk = snapshot["chunk"]
        explicit = isinstance(chunk.get("embedding_text"), str) and bool(chunk["embedding_text"].strip())
        snapshot.update(chunk_id=str(chunk.get("chunk_id") or ""), text=str(chunk.get("text") or ""),
                        embedding_text=chunk["embedding_text"] if explicit else str(chunk.get("text") or ""),
                        embedding_text_origin="embedding_text" if explicit else "text_fallback",
                        encoding_scope="runtime_parent_context" if chunk.get("parent_id") else "index_chunk",
                        context_input_rank=getattr(result, "_context_input_rank", result.rank))
        snapshots.append(snapshot)
    return snapshots


class EmbeddingUnavailableError(RuntimeError):
    """A retrieval error with an endpoint and diagnostic safe to share."""


class GraphUnavailableError(RuntimeError):
    pass


def graph_receipt(mode, status):
    return {"requested_mode": mode, "status": "off" if mode == "off" else status,
            "triggers": [], "hops_traversed": 0, "added_chunk_ids": [], "paths": [], "elapsed_ms": 0.0}


def retrieval_error_detail(exc: BaseException) -> str:
    """Describe known failures without exporting raw exception text or credentials."""
    if isinstance(exc, (EmbeddingUnavailableError, GraphUnavailableError, CloudEmbeddingError, CloudRerankError, ReportGovernanceError,
                        VectorStoreUnavailableError)):
        return str(exc)
    if isinstance(exc, HTTPError):
        return f"HTTP {exc.code}"
    if isinstance(exc, URLError) and isinstance(exc.reason, BaseException):
        return retrieval_error_detail(exc.reason)
    if isinstance(exc, ConnectionRefusedError):
        return "Connection refused"
    if isinstance(exc, TimeoutError):
        return "Connection timed out"
    if isinstance(exc, OSError) and isinstance(exc.errno, int):
        return os.strerror(exc.errno)
    if isinstance(exc, FileNotFoundError):
        return "Required file could not be found"
    if isinstance(exc, ImportError):
        return "Required Python dependency could not be imported"
    if isinstance(exc, json.JSONDecodeError):
        return f"Invalid JSON at line {exc.lineno}, column {exc.colno}"
    known_embedding_errors = {
        "Embedding service returned an invalid response",
        "Configured embedding model is not installed in Ollama",
        "Embedding model digest differs from index identity",
        "Embedding model changed during encoding",
        "Invalid embedding response shape or nonfinite values",
        "Embedding service returned a zero vector",
    }
    if isinstance(exc, (RuntimeError, ValueError)) and str(exc) in known_embedding_errors:
        return str(exc)
    return {
        "URLError": "Embedding endpoint could not be reached",
        "ValueError": "Invalid configuration or evidence data",
        "RuntimeError": "A retrieval dependency failed at runtime",
        "SystemExit": "A retrieval dependency exited before completing",
    }.get(type(exc).__name__, f"{type(exc).__name__} while loading or querying retrieval resources")


def _candidate_pool(chunks: list[dict], top_k: int, scopes: list[set[str] | None]) -> int:
    """Overfetch enough to fill the smallest issuer slot even if its hits rank last."""
    if scopes == [None]:
        return top_k
    sizes = [sum(1 for chunk in chunks if chunk.get("doc_id") in scope) for scope in scopes]
    # A slot with no rows contributes no candidates.
    return max((min(len(chunks), top_k + len(chunks) - size) for size in sizes if size), default=0)


def _scoped_results(results: list[SearchResult], top_k: int, scope: set[str] | None) -> list[SearchResult]:
    if scope is None:
        return results[:top_k]
    selected = [result for result in results if result.chunk.get("doc_id") in scope][:top_k]
    return [replace(result, rank=rank) for rank, result in enumerate(selected, start=1)]


def _interleave(batches):
    return [result for row in zip_longest(*batches) for result in row if result is not None]


_TABLE_SCOPE_WEIGHTS = {
    "consolidated_default": {"consolidated": 1.25, "parent": 0.25},
    "parent_explicit": {"parent": 1.35, "consolidated": 0.45},
    "both": {},
}


def _unique_candidates(hits):
    selected = {}
    for hit in hits:
        selected.setdefault(result_key(hit.chunk), hit)
    return list(selected.values())


def _annotate_hits(hits, parent_store):
    return [replace(hit, chunk=parent_store.annotate(hit.chunk)) for hit in hits]


def _general_candidates(store, dense, scope, lexical_queries, parent_store):
    # Search one lexical pool per query and reuse the single query embedding.
    # This lane has no year weighting, table quotas or statement penalties.
    pool = _candidate_pool(store.chunks, 4, [scope])
    lexical = _unique_candidates([
        hit for query in dict.fromkeys(lexical_queries)
        for hit in _scoped_results(store.search(query, top_k=pool), 4, scope)
    ])
    dense = _scoped_results(dense, 4, scope)
    return fuse_results(dense, _annotate_hits(lexical, parent_store), top_k=4, method="rrf")


_BROAD_ASPECT_TERMS = {
    "registered_business_scope": re.compile(r"经营范围|經營範圍|营业执照|registeredbusinessscope", re.I),
    "revenue_breakdown": re.compile(r"分产品|分地区|营业收入构成|收入结构|收入分解"),
    "profitability": re.compile(r"归属于.{0,16}净利润|毛利率|营业收入|营业成本"),
    "revenue": re.compile(r"营业收入"),
    "profit": re.compile(r"归属于.{0,16}净利润"),
    "latest": re.compile(r"经营情况|营业收入|净利润|现金流量"),
    "comparison": re.compile(r"营业收入|净利润|现金流量"),
    "principal_business": re.compile(r"主要业务|主营业务|主要从事"),
    "outlook": re.compile(r"展望|未来发展|经营计划"),
    "broad_profitability": re.compile(r"营业(?:总)?收入|归属.{0,20}净利润|毛利率|盈利能力"),
    "broad_cashflow_balance": re.compile(r"经营活动.{0,8}现金流量净额|资产总计|负债合计|资产负债率"),
    "broad_business_mda": re.compile(r"主营业务|分行业|分产品|研发(?:投入|费用|人员|项目)|核心竞争力|经营模式"),
    "broad_risk_outlook": re.compile(r"面[对临].{0,8}风险|可能.{0,8}风险|风险因素|未来发展|发展战略|发展展望"),
}


def _broad_candidates(store, subqueries, scope, limit, report_weights, statement_scope, eligible):
    """Interleave numeric and narrative aspects before filling the rest of a slot."""
    tables, prose = [], []
    for subquery in subqueries:
        numeric = subquery.purpose in {"broad_profitability", "broad_cashflow_balance", "revenue_breakdown",
                                       "profitability", "revenue", "profit", "comparison", "latest"}
        search = store.search_tables if numeric else store.search_prose
        signal = _BROAD_ASPECT_TERMS[subquery.purpose]
        hits = []
        for hit in search(subquery.query, top_k=len(store.chunks), allowed_doc_ids=scope):
            text = re.sub(r"\s+", "", hit.chunk.get("text") or "")
            if terms := set(signal.findall(text)):
                hits.append(replace(hit, score=hit.score * (1 + 0.25 * len(terms))))
        ranked = _rank_report_candidates(eligible(hits), limit, report_weights, statement_scope if numeric else None)
        (tables if numeric else prose).append(ranked)
    table_hits = _unique_candidates(_interleave(tables))
    prose_hits = _unique_candidates(_interleave(prose))
    candidates = _unique_candidates(_interleave((table_hits, prose_hits)))
    return [HybridSearchResult(hit.score, rank, hit.chunk, bm25_score=hit.score, bm25_rank=hit.rank)
            for rank, hit in enumerate(candidates, 1)]


def _semantic_slots(slots, quotas, targets, candidate_scores, protected_keys, statement_scope):
    selected = []
    for hits, quota, target, tables in zip(slots, quotas, targets, protected_keys, strict=True):
        # Retain the targeted prefix as an anchor when semantic relevance is
        # close. Every issuer is still cut to its own original slot budget.
        original = {result_key(hit.chunk): index for index, hit in enumerate(hits)}
        def priority(hit):
            key = result_key(hit.chunk)
            rank = original[key]
            opposite_scope = statement_scope in {"consolidated_default", "consolidated_explicit"} and (
                hit.chunk.get("effective_statement_scope") == "parent")
            detail = hit.chunk.get("table_granularity") == "entity_detail"
            score = candidate_scores.get(key)
            penalty = .6 * opposite_scope + .4 * detail
            return (score is None, rank if score is None else .66 * rank + .34 * score + penalty)

        ranked = sorted(hits, key=priority)
        anchors = [hit for hit in ranked if result_key(hit.chunk) in tables][:quota]
        if len(slots) > 1 and target > quota:
            numeric = [hit for hit in ranked if hit.chunk.get("table_kind") == "data"]
            anchors = _unique_candidates([*anchors, *numeric])[:quota]
            prose = [hit for hit in ranked if hit.chunk.get("table_kind") != "data"]
            if prose:
                anchors.append(prose[0])
        prefix = _unique_candidates([*anchors, *ranked])[:target]
        prefix_ids = {result_key(hit.chunk) for hit in prefix}
        selected.append([hit for hit in ranked if result_key(hit.chunk) in prefix_ids]
                        + [hit for hit in ranked if result_key(hit.chunk) not in prefix_ids])
    return selected


def _rank_report_candidates(hits, top_k, report_weights, statement_scope=None, table_quota=0):
    scope_weights = _TABLE_SCOPE_WEIGHTS.get(statement_scope, {})
    weighted = [
        replace(hit, score=hit.score * report_weights.get(hit.chunk.get("doc_id"), 1.0)
                * scope_weights.get(hit.chunk.get("effective_statement_scope", hit.chunk.get("statement_scope")), 1.0))
        for hit in hits
    ]
    # A default financial query uses parent-scope tables as backfill.
    ranked = sorted(weighted, key=lambda hit: (
        statement_scope == "consolidated_default" and hit.chunk.get("effective_statement_scope", hit.chunk.get("statement_scope")) == "parent",
        -hit.score,
    ))
    if statement_scope == "both" and table_quota >= 2:
        # Select from the full channel before the cutoff. The weaker scope can
        # be below every same-scope slice from the other statement.
        first = {}
        for hit in ranked:
            scope = hit.chunk.get("effective_statement_scope", hit.chunk.get("statement_scope"))
            if scope in {"consolidated", "parent"}:
                first.setdefault(scope, hit)
                if len(first) == 2:
                    break
        if len(first) == 2:
            pair_keys = {result_key(hit.chunk) for hit in first.values()}
            ranked = [*first.values(), *(hit for hit in ranked if result_key(hit.chunk) not in pair_keys)]
    return [replace(hit, rank=rank) for rank, hit in enumerate(ranked[:top_k], 1)]


def _merge_bm25_channels(prose: list[SearchResult], tables: list[SearchResult], top_k: int,
                         table_quota: int) -> list[SearchResult]:
    """Interleave independent ranks and use available hits when a lane runs short."""
    if tables:
        table_keys = {result_key(hit.chunk) for hit in tables}
        prose = [hit for hit in prose if hit.score > 0 and result_key(hit.chunk) not in table_keys]
    ordered = _interleave((prose, tables[:table_quota])) + tables[table_quota:]
    unique = {}
    for hit in ordered:
        unique.setdefault(result_key(hit.chunk), hit)
        if len(unique) == top_k:
            break
    return [replace(hit, rank=rank) for rank, hit in enumerate(unique.values(), start=1)]


def _protect_table_prefix(ranked, tables, top_k: int, quota: int):
    """Keep ranked results unless a protected table needs a place before the cutoff."""
    if not quota or not tables:
        return ranked
    prefix = ranked[:top_k]
    prefix_keys = {result_key(hit.chunk) for hit in prefix}
    table_keys = {result_key(hit.chunk) for hit in tables}
    missing = quota - len(prefix_keys & table_keys)
    if missing <= 0:
        return ranked
    add = [hit for hit in tables if result_key(hit.chunk) not in prefix_keys][:missing]
    evict = len(prefix) + len(add) - top_k
    if evict > 0:
        positions = [index for index, hit in enumerate(prefix) if result_key(hit.chunk) not in table_keys]
        dropped = set(positions[-evict:])
        prefix = [hit for index, hit in enumerate(prefix) if index not in dropped]
    prefix.extend(add)
    kept = {result_key(hit.chunk) for hit in prefix}
    return prefix + [hit for hit in ranked if result_key(hit.chunk) not in kept]


def _protected_table_keys(hits, tables, limit, quota):
    eligible = {result_key(hit.chunk) for hit in tables}
    return set([result_key(hit.chunk) for hit in hits[:limit] if result_key(hit.chunk) in eligible][:quota])


def apply_dynamic_threshold(hits, *, mode="auto", score_threshold=None, relative_drop_threshold=None,
                            protected_keys=(), min_keep=2, score_getter=lambda hit: hit.score,
                            score_kind="positive"):
    """Filter one ordered slot without changing ranks or comparing unscored candidates."""
    if mode not in {"off", "auto"}:
        raise ValueError("dynamic_threshold_mode must be off or auto")
    explicit = score_threshold is not None or relative_drop_threshold is not None
    anchors = set(protected_keys) | {result_key(hit.chunk) for hit in hits[:min_keep]}
    scores = [score_getter(hit) for hit in hits] if mode == "auto" else [None] * len(hits)
    best = max((score for score in scores if score is not None and math.isfinite(score)), default=0)

    def low_confidence(score):
        if score is None or not math.isfinite(score):
            return False
        if explicit:
            return ((score_threshold is not None and score < score_threshold) or
                    (relative_drop_threshold is not None and best > 0
                     and (best - score) / abs(best) > relative_drop_threshold))
        if score_kind == "cloud_rerank":
            return best > 0 and score < best * .25 and score < .15
        return score_kind == "positive" and best > 0 and score < best * .20

    kept, dropped = [], []
    protected_count = 0
    for hit, score in zip(hits, scores, strict=True):
        protected = result_key(hit.chunk) in anchors
        protected_count += protected
        if not protected and low_confidence(score):
            dropped.append(str(hit.chunk.get("chunk_id") or result_key(hit.chunk)))
        else:
            kept.append(hit)
    return kept, {"mode": mode, "applied": bool(dropped), "score_threshold": score_threshold,
                  "relative_drop_threshold": relative_drop_threshold, "before_count": len(hits),
                  "after_count": len(kept), "dropped_count": len(dropped), "dropped_chunk_ids": dropped,
                  "protected_count": protected_count}


def _prune_ranked_slots(hits, scopes, targets, anchors, config, *, actual, cloud_scores, incomparable_keys):
    """Preserve the interleaved order after scoring each company against its own best hit."""
    slot_by_doc = {doc_id: index for index, scope in enumerate(scopes) for doc_id in scope or ()}
    slots = [[] for _ in scopes]
    for hit in hits:
        slots[slot_by_doc.get(hit.chunk.get("doc_id"), 0)].append(hit)
    explicit = config.score_threshold is not None or config.relative_drop_threshold is not None
    lexical = actual in {"bm25", "bm25_fallback"}
    if cloud_scores:
        kind = "cloud_rerank"
    elif actual == "hybrid" and config.fusion == "rrf":
        kind = "rrf"
    else:
        kind = "positive"

    def score(hit):
        key = result_key(hit.chunk)
        if cloud_scores:
            return cloud_scores.get(key)
        if not explicit and key in incomparable_keys:
            return None
        return -hit.score if actual == "dense" and not config.vector_higher_is_better else hit.score

    kept_ids, receipts = set(), []
    for slot, target in zip(slots, targets, strict=True):
        # BM25 interleaves independent table/prose scores. Keep the routed
        # slot prefix for auto pruning and use the confidence cliff on its tail.
        kept, receipt = apply_dynamic_threshold(
            slot, mode=config.dynamic_threshold_mode, score_threshold=config.score_threshold,
            relative_drop_threshold=config.relative_drop_threshold, protected_keys=anchors,
            min_keep=max(2, target) if lexical and not explicit else 2, score_getter=score, score_kind=kind)
        kept_ids.update(map(id, kept))
        receipts.append(receipt)
    kept = [hit for hit in hits if id(hit) in kept_ids]
    dropped = [str(hit.chunk.get("chunk_id") or result_key(hit.chunk)) for hit in hits if id(hit) not in kept_ids]
    return kept, {**receipts[0], "applied": bool(dropped), "before_count": len(hits), "after_count": len(kept),
                  "dropped_count": len(dropped), "dropped_chunk_ids": dropped,
                  "protected_count": sum(receipt["protected_count"] for receipt in receipts)}


_REQUEST_CONFIG = ContextVar("routed_request_config", default=(None, None))
_UNSET = object()
_MISSING_GRAPH = "当前索引未配备财报知识图谱 graph.sqlite"
_DATED_ISSUER = re.compile(
    r"^(?:(?:请问|请说明|请给出|根据|依据|按照)\s*)?"
    r"[“「]?(?P<issuer>[\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9·]{1,29}?)[”」]?"
    r"(?:的|在)?\s*20\d{2}\s*年(?:度)?(?:的|年报|财报|合并|母公司|营业收入|营业成本|净利润|附注)"
)


class RoutedRetriever:
    """Shared retrieval for fact, compare and summary questions."""

    def __init__(
        self,
        config: RoutedRetrieverConfig | None = None,
        route_config: RoutedRetrievalConfig | None = None,
        base_dir: Path | str | None = None,
    ):
        self.config = config or RoutedRetrieverConfig()
        self.route_config = route_config or RoutedRetrievalConfig()
        if self.config.retrieval_mode not in {"bm25", "dense", "auto", "hybrid"}:
            raise ValueError("retrieval_mode must be bm25, dense, auto or hybrid")
        if self.config.rerank_mode not in {None, "off", "auto", "cloud"}:
            raise ValueError("rerank_mode must be off, auto or cloud")
        if self.config.graph_mode not in {"off", "auto", "on"}:
            raise ValueError("graph_mode must be off, auto or on")
        if self.config.dynamic_threshold_mode not in {"off", "auto"}:
            raise ValueError("dynamic_threshold_mode must be off or auto")
        self.base_dir = Path(base_dir) if base_dir else Path.cwd()
        self.index_dir, self.kb_root, self.kb_version_id = resolve_snapshot(
            self._resolve_path(self.config.index_dir), self.config.kb_version)
        self.bm25_path = self._resolve_path(self.config.bm25_path) if self.config.bm25_path else self.index_dir / "bm25.pkl"
        if self.kb_version_id and self.bm25_path != self.index_dir / "bm25.pkl":
            raise ValueError("受管 KB 必须使用同一快照中的 BM25")
        self.manifest = load_index_manifest(self.index_dir)
        self.vector_backend = (self.manifest.get("vector_store") or {}).get(
            "backend", "bm25" if self.manifest.get("index_mode") == "bm25" else "faiss")
        self.version_metadata = index_version_metadata(self.manifest)
        if self.config.rerank_mode is None:
            self.config = replace(self.config, rerank_mode="auto" if self._is_cloud_index() else "off")
        self.metadata = load_chunk_metadata(self.index_dir / "chunks_meta.jsonl")
        self._restricted = access.companies() is not None
        self.metadata = [row for row in self.metadata if access.safe_chunk(row)]
        self._chunks_by_id = {chunk["chunk_id"]: chunk for chunk in self.metadata if chunk.get("chunk_id")}
        self.documents = registered_documents(self.metadata)
        self.embedder = None
        self.vector_store = None
        self._vector_lock = Lock()
        self._embedder_lock = Lock()
        self._local_encode_lock = Lock()
        self._local_rerank_lock = Lock()
        self._validated_vector_dimension = None
        self.bm25_store = BM25Store.load(self.bm25_path)
        store = self.bm25_store
        selected = [(row, terms) for row, terms in zip(store.chunks, store.tokenized_corpus, strict=True)
                    if access.safe_chunk(row)]
        if len(selected) != len(store.chunks):
            self.bm25_store = BM25Store([r for r, _ in selected], [t for _, t in selected],
                                       store.tokenizer, store.include_source)
            self._restricted = True
        structured = self._is_cloud_index() or bool(self.kb_version_id)
        self.parent_store = ParentDocumentStore(self.metadata, structured=structured)
        self._graph_parent_store = self.parent_store if structured else None
        self._graph_parent_lock = Lock()
        self._reranker: CrossEncoderReranker | None = None

    def evidence_chunk(self, chunk_id, doc_id):
        """Project only the referenced document's indexed text under the caller's lease."""
        chunk = self._chunks_by_id.get(chunk_id)
        if not doc_id or not chunk or chunk.get("doc_id") != doc_id:
            return None
        text = chunk.get("evidence_text") or chunk.get("text")
        if not isinstance(text, str) or not text.strip():
            return None
        return {**{key: chunk.get(key) for key in ("chunk_id", "doc_id", "company", "document_title",
                                                    "report_period", "pages", "chunk_type", "statement_scope",
                                                    "table_context", "section_title")},
                "text": text, "is_table": is_table_chunk(chunk)}

    @property
    def config(self):
        owner, config = _REQUEST_CONFIG.get()
        return config if owner is self else self._config

    @config.setter
    def config(self, config):
        self._config = config

    @contextmanager
    def routing_options(self, *, retrieval_mode, rerank_mode=None, graph_mode=None, graph_db_path=_UNSET,
                        dynamic_threshold_mode=None):
        """Select request modes while sharing the pinned snapshot's stores."""
        config = self.config
        selected_graph_mode = config.graph_mode if graph_mode is None else graph_mode
        if selected_graph_mode not in {"off", "auto", "on"}:
            raise ValueError("graph_mode must be off, auto or on")
        threshold_mode = config.dynamic_threshold_mode if dynamic_threshold_mode is None else dynamic_threshold_mode
        if threshold_mode not in {"off", "auto"}:
            raise ValueError("dynamic_threshold_mode must be off or auto")
        options = replace(config, retrieval_mode=retrieval_mode,
                          rerank_mode=config.rerank_mode if rerank_mode is None else rerank_mode,
                          graph_mode=selected_graph_mode,
                          graph_db_path=config.graph_db_path if graph_db_path is _UNSET else graph_db_path,
                          dynamic_threshold_mode=threshold_mode)
        token = _REQUEST_CONFIG.set((self, options))
        try:
            yield
        finally:
            _REQUEST_CONFIG.reset(token)

    def _resolve_graph_db_path(self):
        override = self.config.graph_db_path
        path = Path(override).expanduser().resolve() if override else self.index_dir / GRAPH_STORE_NAME
        return path if path.is_file() else None

    def assess_coverage(self, query, *, as_of_date=None, version_registry=None):
        coverage = assess_query_coverage(
            query, getattr(self, "metadata", []), inventory=getattr(self, "documents", None),
            as_of_date=as_of_date, version_registry=version_registry,
            version_metadata=getattr(self, "version_metadata", None))
        if (self.config.graph_mode == "off" and not getattr(self, "kb_version_id", None)) or not coverage["allow_context"] or coverage.get("matched_doc_ids"):
            return coverage
        if coverage.get("company_match_status") == "ambiguous":
            return {**coverage, "allow_context": False, "code": "company_ambiguous",
                    "message": "公司名称匹配到多个发行人，请指定完整公司名称。"}
        # Deprecated issuers are still in the catalog after all their chunks
        # have been removed. Do not turn such a query into a corpus-wide search.
        if self.kb_version_id and self.manifest.get("deprecated_doc_ids"):
            catalog = json.loads((self.index_dir / "catalog.json").read_text(encoding="utf-8"))
            deprecated = [{"companies": [row["company"]], "aliases": row.get("aliases", [])}
                          for row in catalog.values() if row.get("status") == "deprecated"]
            if CompanyDirectory(deprecated).match_query(query).companies:
                return {**coverage, "allow_context": False, "code": "no_effective_report_version",
                        "message": "所问公司在当前快照中没有有效财报。"}
        if analyze_broad_query(query, coverage).mode in {"clarification_needed", "broad_overview"}:
            return coverage
        if owner := _DATED_ISSUER.match(query.strip()):
            issuer = owner["issuer"]
            if issuer not in {"报告期", "本公司", "该公司", "截至", "比较", "对比", "披露", "查询"}:
                return {**coverage, "allow_context": False, "code": "company_not_in_index",
                        "message": f"当前索引没有登记所问公司 {issuer} 的财报。"}
        return coverage

    def retrieve(self, query: str, question_type: str = "fact", *,
                 allowed_doc_ids: set[str] | None = None,
                 company_doc_ids: dict[str, set[str]] | None = None,
                 as_of_date=None, version_registry=None, _coverage=None) -> RoutedRetrievalOutput:
        kind = normalize_question_type(question_type)
        scope = _coverage if _coverage is not None else self.assess_coverage(
            query, as_of_date=as_of_date, version_registry=version_registry)
        if _coverage is None:
            scope = bind_broad_coverage(scope, analyze_broad_query(query, scope, question_type=kind))
        if not scope["allow_context"]:
            return RoutedRetrievalOutput.skipped_for_coverage(query, kind, self.config.retrieval_mode, scope,
                                                                 self.config.graph_mode)
        if governance := scope.get("governance"):
            active = set(governance["active_doc_ids"])
            allowed_doc_ids = active if allowed_doc_ids is None else allowed_doc_ids & active
            if not allowed_doc_ids:
                return RoutedRetrievalOutput.skipped_for_coverage(query, kind, self.config.retrieval_mode,
                                                                 {**scope, "code": "no_effective_report_version"},
                                                                 self.config.graph_mode)
        if getattr(self, "_restricted", False):
            visible = {doc["doc_id"] for doc in self.documents}
            allowed_doc_ids = visible if allowed_doc_ids is None else visible & allowed_doc_ids
        matched = scope.get("matched_doc_ids")
        if matched is not None:
            allowed_doc_ids = set(matched) if allowed_doc_ids is None else allowed_doc_ids & set(matched)
        if company_doc_ids is None and (kind == "compare" or scope.get("broad_query")):
            company_doc_ids = scope.get("matched_company_doc_ids", {})
        groups = {company: set(ids) if allowed_doc_ids is None else set(ids) & allowed_doc_ids
                  for company, ids in (company_doc_ids or {}).items()}
        groups = {company: ids for company, ids in groups.items() if ids}
        mode = self.config.retrieval_mode
        # A shared FAISS index cannot enforce a document predicate before scoring.
        if getattr(self, "_restricted", False):
            mode = "bm25"
        if mode == "bm25" or allowed_doc_ids == set():
            return self._retrieve(query, kind, allowed_doc_ids, groups, scope, "bm25" if mode == "bm25" else "skipped")
        try:
            return self._retrieve(query, kind, allowed_doc_ids, groups, scope, "dense" if mode == "dense" else "hybrid")
        except EmbeddingUnavailableError as exc:
            if mode != "auto":
                raise
            return self._retrieve(query, kind, allowed_doc_ids, groups, scope, "bm25_fallback", str(exc))

    def _retrieve(self, query, kind, allowed_doc_ids, groups, coverage, actual, fallback_reason=None):
        route_started = time.perf_counter()
        if actual in {"dense", "hybrid"} and self.config.graph_mode == "on" and self._resolve_graph_db_path() is None:
            # Check required local resources before a strict request can call the embedding backend.
            raise GraphUnavailableError(_MISSING_GRAPH)
        grouped = len(groups) >= 2
        broad = coverage.get("broad_query")
        route_config = self.route_config
        if route_config.table_channel_top_k > 1 and pure_narrative(query):
            route_config = replace(route_config, table_channel_top_k=1)
        if broad and grouped:
            route_config = replace(route_config, compare_top_k=max(route_config.compare_top_k, 2 * len(groups)),
                                   compare_entity_top_k=max(route_config.compare_entity_top_k, 2))
        scopes = list(groups.values()) if grouped else [allowed_doc_ids]
        candidate_top_k = max_candidate_top_k(route_config)
        slot_top_k = route_config.compare_entity_top_k if grouped else candidate_top_k
        target_top_k = {"fact": route_config.fact_top_k, "compare": route_config.compare_top_k,
                        "summary": route_config.summary_top_k}[kind]
        slot_targets = [min(slot_top_k, (target_top_k + len(scopes) - 1 - position) // len(scopes))
                        for position in range(len(scopes))]
        metadata = getattr(self, "metadata", [])
        store = getattr(self, "bm25_store", None)
        cloud = self._is_cloud_index()
        dual_channel = actual not in {"dense", "skipped"} and store is not None and route_config.table_channel_top_k > 0
        report_weights = coverage["report_year_weights"]
        statement_scope = coverage["query_statement_scope"]
        vector_top_k = 0
        if actual in {"dense", "hybrid"}:
            vector_top_k = (len(metadata) if report_weights and (cloud or actual == "dense") else
                            _candidate_pool(metadata, slot_top_k, scopes))
        advanced = cloud and actual == "hybrid" and dual_channel
        route_ms = (time.perf_counter() - route_started) * 1000
        rewrite_started = time.perf_counter()
        multiple_topics = coverage.get("follow_up_topics")
        plan = plan_query(query, coverage, kind) if advanced or broad or multiple_topics else None
        sanitized_query = (None if actual in {"dense", "skipped"} else
                           remove_uncovered_years(query, coverage["uncovered_years"]))
        bm25_query = None
        if sanitized_query is not None:
            bm25_query = plan.bm25_query if plan else expand_bm25_query(sanitized_query)
        rewrite_ms = (time.perf_counter() - rewrite_started) * 1000 if sanitized_query is not None else None
        retrieval_started = time.perf_counter()
        # Do not issue a second embedding for subqueries. They add independent
        # lexical candidates without changing the dense model's original input.
        native_scope = ({"filters": {"doc_id": allowed_doc_ids}}
                        if getattr(self, "vector_backend", None) == "qdrant" and allowed_doc_ids is not None else {})
        dense = (self.vector_search(plan.main_rewrite if plan else query, top_k=vector_top_k, **native_scope)
                 if vector_top_k else [])
        if cloud:
            dense = _annotate_hits(dense, self.parent_store)
        blocked = {}
        structure_store = self.parent_store
        if broad:
            with self._graph_parent_lock:
                if self._graph_parent_store is None:
                    self._graph_parent_store = ParentDocumentStore(metadata, structured=True)
                structure_store = self._graph_parent_store

        def structurally_eligible(hits, *, check=advanced or bool(broad)):
            if not check:
                return hits
            kept = []
            for hit in hits:
                if broad:
                    hit = replace(hit, chunk=structure_store.annotate_evidence_scope(
                        structure_store.annotate(hit.chunk)))
                reason = structure_rejection(hit.chunk, statement_scope, query)
                if broad:
                    effective = hit.chunk.get("effective_statement_scope", hit.chunk.get("statement_scope"))
                    if ((statement_scope == "consolidated_default" and effective == "parent")
                            or (statement_scope == "parent_explicit" and is_table_chunk(hit.chunk)
                                and effective != "parent")):
                        reason = reason or "incompatible_broad_statement_scope"
                if reason:
                    blocked.setdefault(result_key(hit.chunk), {
                        "chunk_id": hit.chunk.get("chunk_id"), "doc_id": hit.chunk.get("doc_id"),
                        "pages": hit.chunk.get("pages"), "code": reason,
                        "effective_statement_scope": hit.chunk.get("effective_statement_scope"),
                        "inherited_from_page": hit.chunk.get("inherited_from_page"),
                        "table_granularity": hit.chunk.get("table_granularity")})
                else:
                    kept.append(hit)
            return kept

        if advanced and allowed_doc_ids is not None:
            dense = [hit for hit in dense if hit.chunk.get("doc_id") in allowed_doc_ids]
        targeted_dense = structurally_eligible(dense)
        if report_weights and (cloud or actual == "dense"):
            dense_slots = [_rank_report_candidates(_scoped_results(targeted_dense, len(targeted_dense), scope),
                                                   slot_top_k, report_weights) for scope in scopes]
        else:
            dense_slots = [_scoped_results(targeted_dense, slot_top_k, scope) for scope in scopes]

        prose_slots, table_slots, quotas = [], [], []
        if bm25_query is None:
            sparse_slots = [[] for _ in scopes]
        elif dual_channel:
            sparse_slots = []
            for scope, target in zip(scopes, slot_targets, strict=True):
                prose_pool = len(store.chunks) if report_weights else slot_top_k
                table_target = max(1, target - 1) if grouped and kind == "compare" else target // 2
                table_quota = min(target, route_config.table_channel_top_k, table_target)
                prose = _rank_report_candidates(
                    store.search_prose(bm25_query, top_k=prose_pool, allowed_doc_ids=scope), slot_top_k, report_weights)
                tables = store.search_tables(bm25_query, top_k=len(store.chunks), allowed_doc_ids=scope)
                if broad:
                    prose = structurally_eligible(prose)
                if advanced or broad:
                    tables = structurally_eligible(_annotate_hits(tables, self.parent_store))
                tables = _rank_report_candidates(tables, slot_top_k, report_weights, statement_scope, table_quota)
                quota = min(len(tables), table_quota)
                prose_slots.append(prose)
                table_slots.append(tables)
                quotas.append(quota)
                sparse = _merge_bm25_channels(prose, tables, slot_top_k, quota)
                if grouped and kind == "compare":
                    # In a three-slot prefix, ordinary interleaving gives two
                    # prose hits. Preserve both promised tables before truncation.
                    sparse = _protect_table_prefix(sparse, tables[:quota], target, quota)
                    sparse = [replace(hit, rank=rank) for rank, hit in enumerate(sparse, 1)]
                sparse_slots.append(sparse)
        else:
            bm25_top_k = _candidate_pool(store.chunks if store is not None else metadata, slot_top_k, scopes)
            sparse = self.bm25_search(bm25_query, top_k=bm25_top_k) if bm25_top_k else []
            sparse_slots = [_scoped_results(structurally_eligible(sparse), slot_top_k, scope) for scope in scopes]

        fused_slots = []
        for position, (vector, bm25) in enumerate(zip(dense_slots, sparse_slots, strict=True)):
            if actual == "dense":
                fused_slots.append([HybridSearchResult(hit.score, hit.rank, hit.chunk,
                                                       vector_score=hit.score, vector_rank=hit.rank)
                                    for hit in vector])
                continue
            if actual != "hybrid":
                fused_slots.append([
                    HybridSearchResult(hit.score, hit.rank, hit.chunk, bm25_score=hit.score, bm25_rank=hit.rank)
                    for hit in bm25
                ])
                continue
            quota = quotas[position] if dual_channel else 0
            fusion_top_k = len(vector) + len(bm25) if quota else slot_top_k
            ranked = self.hybrid_search(vector, bm25, top_k=fusion_top_k)
            if quota:
                required_tables = table_slots[position]
                if statement_scope == "both" and quota >= 2:
                    required_tables = required_tables[:quota]
                eligible = {result_key(hit.chunk) for hit in required_tables}
                tables = [hit for hit in ranked if result_key(hit.chunk) in eligible]
                ranked = _protect_table_prefix(ranked, tables, slot_targets[position], quota)
            fused_slots.append(ranked[:slot_top_k])
        targeted_slots = fused_slots
        general_slots = [[] for _ in scopes]
        protected_keys = []
        broad_slots = []
        if (broad or multiple_topics) and bm25_query is not None and store is not None:
            companies = list(groups) if grouped else list(groups) or coverage["matched_companies"]
            for position, scope in enumerate(scopes):
                lexical = [sub for sub in plan.subqueries if sub.company == companies[position]]
                check_request_connected()
                broad_slots.append(_broad_candidates(store, lexical, scope, slot_top_k, report_weights,
                                                     statement_scope, structurally_eligible))
            fused_slots = [_unique_candidates([*expanded, *targeted])
                           for expanded, targeted in zip(broad_slots, targeted_slots, strict=True)]
        elif advanced:
            companies = list(groups) if grouped else [None]
            for index, (company, scope) in enumerate(zip(companies, scopes, strict=True)):
                subqueries = [sub.query for sub in plan.subqueries if sub.company in (None, company)]
                general_slots[index] = _general_candidates(
                    store, dense, scope, [*(expand_bm25_query(sub) for sub in subqueries), bm25_query], self.parent_store)
            for targeted, tables, quota, limit in zip(targeted_slots, table_slots, quotas, slot_targets, strict=True):
                protected_keys.append(_protected_table_keys(targeted, tables, limit, quota))
            fused_slots = [
                _unique_candidates([*targeted[:limit], *structurally_eligible(general), *targeted[limit:]])
                for targeted, general, limit in zip(targeted_slots, general_slots, slot_targets, strict=True)
            ]
        graph = graph_receipt(self.config.graph_mode, "not_configured")
        graph_keys = set()
        if self.config.graph_mode != "off":
            fused_slots, graph, graph_keys, protected_keys = self._expand_graph_slots(
                query, kind, fused_slots, scopes, slot_targets, table_slots, quotas, protected_keys,
                report_weights, statement_scope, structurally_eligible)
        fused = [replace(item, rank=rank) for rank, item in enumerate(_interleave(fused_slots), start=1)]
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
        trace = {"schema": "financial.routed_query_trace.v1", "query": query, "question_type": kind,
                 "sanitized_bm25_query": sanitized_query,
                 "stage_elapsed_ms": {"route": route_ms, "rewrite": rewrite_ms, "retrieval": retrieval_ms},
                 "config": asdict(self.config), "route_config": asdict(route_config),
                 "candidate_top_k": candidate_top_k,
                 "retrieval_mode_requested": self.config.retrieval_mode, "retrieval_mode_actual": actual,
                 "fallback_reason": fallback_reason, "graph_retrieval": graph,
                 "requested_years": coverage["requested_years"],
                 "covered_years": coverage["covered_years"], "uncovered_years": coverage["uncovered_years"],
                 "expanded_bm25_query": bm25_query, "table_quotas": quotas,
                 "excluded_older_doc_ids": coverage["excluded_older_doc_ids"],
                 "query_statement_scope": statement_scope,
                 "report_year_weights": report_weights,
                 "constraints": {"applied": ["company"] if allowed_doc_ids is not None or grouped else [],
                                 "company": sorted(allowed_doc_ids) if allowed_doc_ids is not None else None,
                                 "company_slots": {company: sorted(ids) for company, ids in groups.items()} if grouped else {},
                                 "period": coverage["requested_years"] or None, "split": None,
                                 "corpus_scope": "selected_documents" if allowed_doc_ids is not None or grouped else "entire_loaded_index"},
                 "dense_candidates": trace_results(_interleave(dense_slots)),
                 "bm25_candidates": trace_results(_interleave(sparse_slots)),
                 "dual_channel_enabled": dual_channel,
                 "prose_candidates": trace_results(_interleave(prose_slots)),
                 "table_candidates": trace_results(_interleave(table_slots)),
                 "fused_before_compare": trace_results(fused)}
        trace.update(rewrite_plan=asdict(plan) if plan else None,
                     general_enabled=advanced and not (broad or multiple_topics),
                     targeted_candidates=trace_results(_interleave(targeted_slots)),
                     general_candidates=trace_results(_interleave(general_slots)),
                     structural_rejections=list(blocked.values()))
        if broad:
            trace["broad_query"] = broad
            trace["broad_candidates"] = trace_results(_interleave(broad_slots))
        if graph["elapsed_ms"] > 0:
            trace["stage_elapsed_ms"]["graph"] = graph["elapsed_ms"]
        rerank = []
        if cloud:
            try:
                fused, rerank, rerank_receipt = self._cloud_rerank(
                    plan.main_rewrite if plan else query, actual, fused, fused_slots, slot_targets,
                    quotas or [0] * len(scopes), protected_keys or [set() for _ in scopes], statement_scope)
            except CloudRerankError as exc:
                exc.retrieval_trace = {**trace, "cloud_rerank": exc.receipt}
                raise
            trace["cloud_rerank"] = rerank_receipt
            trace["stage_elapsed_ms"]["rerank"] = rerank_receipt.get("elapsed_ms")
        anchor_keys = set()
        if broad_slots:
            # Preserve one candidate per available aspect at the head of each
            # company slot, even when semantic or graph ranking favors one type.
            anchors = _interleave([hits[:min(target, 4)]
                                   for hits, target in zip(broad_slots, slot_targets, strict=True)])
            anchor_keys = {result_key(hit.chunk) for hit in anchors}
            fused = [replace(hit, rank=rank) for rank, hit in enumerate(
                [*anchors, *(hit for hit in fused if result_key(hit.chunk) not in anchor_keys)], 1)]
        rerank_compare = kind == "compare" and actual == "hybrid" and not grouped and not cloud and not broad
        if rerank_compare and allowed_doc_ids is None:
            expanded_started = time.perf_counter()
            fused = self.expand_compare_candidates(query, fused)
            trace["stage_elapsed_ms"]["retrieval"] += (time.perf_counter() - expanded_started) * 1000
        if rerank_compare and fused:
            rerank_started = time.perf_counter()
            rerank = self.compare_rerank(query, kind, fused)
            trace["stage_elapsed_ms"]["rerank"] = (time.perf_counter() - rerank_started) * 1000
        anchors = anchor_keys | graph_keys | set().union(*protected_keys)
        for hits, tables, quota, limit in zip(fused_slots, table_slots, quotas, slot_targets):
            anchors.update(_protected_table_keys(hits, tables, limit, quota))
            anchors.update(result_key(hit.chunk) for hit in tables[:quota])
        for hits, target in zip(fused_slots, slot_targets, strict=True):
            anchors.update(result_key(hit.chunk) for hit in hits[:2])
            anchors.update(result_key(hit.chunk) for hit in hits[:target] if is_table_chunk(hit.chunk))
        cloud_scores = {result_key(hit.chunk): hit.rerank_score for hit in rerank} if cloud and rerank else {}
        incomparable_keys = {result_key(hit.chunk) for hit in _interleave(broad_slots)}
        # General candidates use a separate RRF lane even with weighted fusion.
        targeted_keys = {result_key(hit.chunk) for hit in _interleave(targeted_slots)}
        incomparable_keys.update(result_key(hit.chunk) for hit in _interleave(general_slots)
                                  if result_key(hit.chunk) not in targeted_keys)
        ranked = rerank if rerank_compare else fused
        anchors.update(result_key(hit.chunk) for hit in ranked if hit.chunk.get("statement_name")
                       and hit.chunk.get("table_granularity") != "entity_detail" and is_table_chunk(hit.chunk))
        kept, trace["dynamic_threshold"] = _prune_ranked_slots(
            ranked, scopes, slot_targets, anchors, self.config,
            actual="local_rerank" if rerank_compare else actual, cloud_scores=cloud_scores,
            incomparable_keys=incomparable_keys | graph_keys)
        if trace["dynamic_threshold"]["applied"]:
            kept = [replace(hit, rank=rank) for rank, hit in enumerate(kept, 1)]
        if rerank_compare:
            rerank = kept
        else:
            fused = kept
        trace.update(hybrid_results=trace_results(fused), rerank_results=trace_results(rerank))
        protected_tables = []
        if not broad and dual_channel and (kind == "summary" or rerank_compare):
            table_keys = (set().union(*protected_keys) if graph_keys else {
                result_key(hit.chunk) for tables, quota in zip(table_slots, quotas, strict=True) for hit in tables[:quota]})
            protected_tables = [hit for hit in fused if result_key(hit.chunk) in table_keys]
        parent_started = time.perf_counter()
        final = route_results(kind, fused, rerank, self.parent_store, route_config,
                              trace=trace, compare_without_rerank=not rerank_compare,
                              protected_tables=protected_tables, graph_keys=graph_keys, bound_children=bool(broad))
        trace["stage_elapsed_ms"]["retrieval"] += (time.perf_counter() - parent_started) * 1000
        if grouped:
            strategy = f"{actual}_company_slots_parent_window{self.route_config.parent_window_pages}"
        elif actual == "hybrid":
            strategy = strategy_name(kind, self.route_config)
        else:
            strategy = strategy_name(kind, self.route_config, mode=actual)
        return RoutedRetrievalOutput(query, kind, strategy, final, fused, rerank, trace)

    def _expand_graph_slots(self, query, kind, slots, scopes, targets, table_slots, quotas, protected,
                            report_weights, statement_scope, structurally_eligible):
        from ..graph.retriever import GraphRetriever

        mode = self.config.graph_mode
        receipt = graph_receipt(mode, "not_configured")
        graph_keys = set()
        started = time.perf_counter()
        try:
            path = self._resolve_graph_db_path()
            if path is None:
                if mode == "on":
                    raise GraphUnavailableError(_MISSING_GRAPH)
                return slots, receipt, graph_keys, protected
            check_request_connected()
            graph = GraphRetriever(path)
            activated, receipt["triggers"] = graph.should_activate(query, question_type=kind, mode=mode)
            receipt["status"] = "skipped_no_trigger"
            if activated:
                slots, graph_keys, protected = self._merge_graph_slots(
                    graph, query, slots, scopes, targets, table_slots, quotas, protected,
                    report_weights, statement_scope, structurally_eligible, receipt)
                receipt["status"] = "applied" if graph_keys else "no_new_candidates"
        except (GraphUnavailableError, OSError, sqlite3.Error) as exc:
            failure = exc if isinstance(exc, GraphUnavailableError) else GraphUnavailableError("无法读取财报知识图谱 graph.sqlite")
            receipt.update(status="unavailable", elapsed_ms=(time.perf_counter() - started) * 1000)
            failure.retrieval_trace = {"graph_retrieval": receipt, "stage_elapsed_ms": {"graph": receipt["elapsed_ms"]}}
            if failure is exc:
                raise
            raise failure from exc
        receipt["elapsed_ms"] = (time.perf_counter() - started) * 1000
        return slots, receipt, graph_keys, protected

    def _merge_graph_slots(self, graph, query, slots, scopes, targets, table_slots, quotas, protected,
                           report_weights, statement_scope, structurally_eligible, receipt):
        with self._graph_parent_lock:
            if self._graph_parent_store is None:
                self._graph_parent_store = ParentDocumentStore(self.metadata, structured=True)
        if not protected and table_slots:
            protected = [
                _protected_table_keys(hits, tables, limit, quota)
                for hits, tables, limit, quota in zip(slots, table_slots, targets, quotas, strict=True)
            ]
        protected = protected or [set() for _ in slots]
        merged, graph_keys = [], set()
        preferred_scope = "parent" if statement_scope == "parent_explicit" else "consolidated"
        for hits, scope, limit, tables in zip(slots, scopes, targets, protected, strict=True):
            check_request_connected()
            seeds = hits[:limit]
            expanded = graph.expand(query, seed_chunks=[hit.chunk for hit in seeds], allowed_doc_ids=scope,
                                    statement_scope=statement_scope, max_hops=2,
                                    max_chunks=min(4, max(2, limit // 2)))
            receipt["hops_traversed"] = max(receipt["hops_traversed"], expanded["hops_traversed"])
            candidates = expanded["candidate_chunks"]
            primary_weight = 0.0
            if report_weights:
                report_ids = scope if scope is not None else {
                    *(hit.chunk.get("doc_id") for hit in seeds),
                    *(candidate["doc_id"] for candidate in candidates),
                }
                primary_weight = max((report_weights.get(doc_id, 0.0) for doc_id in report_ids), default=0.0)
            matched_seed_ids = set(expanded.get("seed_chunk_ids", []))
            primary_table_keys = {
                result_key(hit.chunk) for hit in seeds
                if primary_weight > 0 and report_weights.get(hit.chunk.get("doc_id"), 0.0) == primary_weight
                and hit.chunk.get("chunk_id") in matched_seed_ids and is_table_chunk(hit.chunk)
            }
            keep_head = max(len(tables), 2 if limit >= 4 else 1)
            protected_head = tables | primary_table_keys
            head = _unique_candidates([
                *seeds[:keep_head], *(hit for hit in seeds if result_key(hit.chunk) in protected_head),
            ])
            eligible_keys = {result_key(hit.chunk) for hit in seeds}
            additions = []
            note_detail = "note_detail" in expanded.get("triggers", [])
            added_detail_table = False
            for candidate in sorted(candidates, key=lambda candidate: (
                -report_weights.get(candidate["doc_id"], 0.0),
                "NOTE_DETAIL_CHUNK" not in candidate["edge_types"],
                not is_table_chunk(self._chunks_by_id.get(candidate["chunk_id"], {})),
                -candidate["score"],
            )):
                if len(head) + len(additions) >= limit:
                    break
                if primary_weight > 0 and report_weights.get(candidate["doc_id"], 0.0) < primary_weight:
                    continue
                chunk = self._chunks_by_id.get(candidate["chunk_id"])
                if (chunk is None or (scope is not None and chunk.get("doc_id") not in scope)
                        or chunk.get("doc_id") != candidate["doc_id"]
                        or chunk.get("source_sha256") != candidate.get("source_sha256")
                        or candidate["physical_page"] not in parse_pages(chunk.get("pages"))):
                    continue
                chunk = self._graph_parent_store.annotate(chunk)
                chunk_scope = chunk.get("effective_statement_scope") or chunk.get("statement_scope") or "unspecified"
                if chunk_scope not in {preferred_scope, "unspecified"}:
                    continue
                edge_types = candidate["edge_types"]
                detail = "NOTE_DETAIL_CHUNK" in edge_types
                table = is_table_chunk(chunk)
                if (note_detail and primary_table_keys and not added_detail_table
                        and "CITES_NOTE" in edge_types and not detail and not table):
                    continue
                hit = HybridSearchResult(score=candidate["score"], rank=0, chunk=chunk)
                key = result_key(chunk)
                if key in eligible_keys or not structurally_eligible([hit], check=True):
                    continue
                eligible_keys.add(key)
                additions.append(hit)
                added_detail_table |= detail and table
                if key not in graph_keys:
                    graph_keys.add(key)
                    receipt["added_chunk_ids"].append(candidate["chunk_id"])
                    receipt["paths"].append({name: candidate[name] for name in (
                        "chunk_id", "doc_id", "physical_page", "hop_count", "edge_types", "path_summary")})
            merged.append(_unique_candidates([*head, *additions, *hits]) if additions else hits)
        return merged, graph_keys, protected

    def _cloud_rerank(self, query, actual, fused, slots, targets, quotas, protected, statement_scope):
        mode = self.config.rerank_mode or "off"
        receipt = {"requested_mode": mode, "status": "not_configured", "attempts": 0, "total_tokens": None}
        if mode == "off":
            return fused, [], receipt
        if actual not in {"hybrid", "dense"} or not fused:
            return fused, [], {**receipt, "status": "skipped", "reason": "no_cloud_vector_candidates"}
        candidates = fused[:16]
        # Preserve original evidence separately. The service receives at most
        # 16 short passages; quote/citation assembly still uses the full texts.
        passages = [str(hit.chunk.get("text") or "")[:1400] for hit in candidates]
        started = time.perf_counter()
        try:
            scores, usage = CloudReranker().score(query, passages)
        except CloudRerankError as exc:
            elapsed = (time.perf_counter() - started) * 1000
            exc.receipt.update(requested_mode=mode, elapsed_ms=elapsed, status="error", reason=str(exc),
                               input_ids=[result_key(hit.chunk) for hit in candidates])
            if mode == "cloud":
                raise
            return fused, [], {**exc.receipt, "status": "fallback"}
        raw_results = sorted(zip(candidates, scores, strict=True), key=lambda item: -item[1])
        semantic_ranks = {result_key(hit.chunk): rank for rank, (hit, _) in enumerate(raw_results)}
        guarded = _semantic_slots(slots, quotas, targets, semantic_ranks, protected, statement_scope)
        ordered = [replace(hit, rank=rank) for rank, hit in enumerate(_interleave(guarded), 1)]
        rerank = [RerankResult(score, rank, hit.chunk, hit.score, hit.rank, score)
                  for rank, (hit, score) in enumerate(raw_results, 1)]
        receipt.update(usage, status="completed", elapsed_ms=(time.perf_counter() - started) * 1000,
                       input_ids=[result_key(hit.chunk) for hit in candidates],
                       guarded_ids=[result_key(hit.chunk) for hit in ordered[:sum(targets)]])
        return ordered, rerank, receipt

    def _is_cloud_index(self) -> bool:
        manifest = getattr(self, "manifest", {})
        embedding = manifest.get("embedding") or {}
        if embedding.get("backend") == "deterministic":
            return False
        return (manifest.get("schema") == HYBRID_INDEX_SCHEMA or is_cloud_embedding(
            embedding.get("backend") if isinstance(embedding, dict) and "backend" in embedding
            else manifest.get("backend")))

    def vector_search(self, query: str, top_k: int, filters=None) -> list[SearchResult]:
        """Load only the declared backend after a query passes scope checks."""
        if self.manifest.get("index_mode") == "bm25":
            raise EmbeddingUnavailableError("BM25-only index has no dense vectors")
        try:
            cloud = self._is_cloud_index()
            offline = self.manifest.get("embedding", {}).get("backend") == "deterministic"
            dimension = (self._embedding_config().dimension if cloud else
                         self.manifest["embedding"]["dimension"] if offline else None)
            if dimension is not None:
                self._open_vector_store(dimension)
            if self.embedder is None:
                with self._embedder_lock:
                    if self.embedder is None:
                        self.embedder = self._load_embedder()
            embedder = self.embedder
            local_model = isinstance(embedder, FlagEmbeddingModel) and embedder.model is not None
            with self._local_encode_lock if local_model else nullcontext():
                query_vector = embedder.encode_queries([query])
            check_request_connected()
            if dimension is not None and query_vector.shape != (1, dimension):
                raise CloudEmbeddingError("查询向量维度与索引登记不一致")
            if dimension is None:  # Legacy undeclared dimensions open after their encoder.
                self._open_vector_store(None)
            return self.vector_store.search(query_vector, top_k, filters)
        except (VectorStoreUnavailableError, RequestDisconnected):
            raise
        except (Exception, SystemExit) as exc:
            raise EmbeddingUnavailableError(f"{self._embedding_backend_label()}: {retrieval_error_detail(exc)}") from None

    def _open_vector_store(self, dimension):
        if self.vector_store is None:
            with self._vector_lock:
                if self.vector_store is None:
                    store = open_vector_store(self.index_dir, self.manifest, chunks=self.metadata,
                                              index_type=self.config.index_type)
                    try:
                        self._validate_vector_store(store, dimension)
                    except BaseException:
                        store.close()
                        raise
                    immutable_local = (self.manifest.get("vector_store") or {}).get("storage_mode") != "remote"
                    if immutable_local:
                        self._validated_vector_dimension = dimension
                    self.vector_store = store
                    return
        if dimension is not None and dimension != self._validated_vector_dimension:
            self._validate_vector_store(self.vector_store, dimension)

    def _validate_vector_store(self, store, dimension):
        if dimension is not None and (store.dimension != dimension or store.count() != len(self.metadata)):
            raise CloudEmbeddingError(f"{self.vector_backend.upper()} 维度或行数与索引登记不一致")

    def close(self):
        if self.vector_store is not None:
            self.vector_store.close()
            self.vector_store = None
            self._validated_vector_dimension = None

    def _embedding_backend_label(self) -> str:
        try:
            config = self._embedding_config()
            if is_cloud_embedding(config.backend):
                return f"云端 Embedding {urlsplit(cloud_endpoint(config)).hostname}"
            if config.backend != "ollama":
                return "Local embedding backend"
            url = urlsplit(config.endpoint)
            host = url.hostname
            if not host or not re.fullmatch(r"[a-zA-Z0-9.:-]+", host):
                return "Ollama embedding endpoint"
            host = f"[{host}]" if ":" in host else host
            port = f":{url.port}" if url.port is not None else ""
            return f"Ollama embedding endpoint {host}{port}"
        except (ValueError, TypeError, AttributeError):
            return "Embedding backend"

    def bm25_search(self, query: str, top_k: int) -> list[SearchResult]:
        """执行单条 query 的 BM25 检索。"""
        return self.bm25_store.search(query, top_k=top_k)

    def hybrid_search(
        self,
        vector_results: list[SearchResult],
        bm25_results: list[SearchResult],
        top_k: int,
    ) -> list[HybridSearchResult]:
        """融合向量与 BM25 候选。"""
        return fuse_results(
            vector_results,
            bm25_results,
            top_k=top_k,
            vector_weight=self.config.vector_weight,
            bm25_weight=self.config.bm25_weight,
            method=self.config.fusion,
            vector_higher_is_better=self.config.vector_higher_is_better,
            rrf_k=self.config.rrf_k,
        )

    def compare_rerank(
        self,
        query: str,
        question_type: str,
        hybrid_results: list[HybridSearchResult],
    ) -> list[RerankResult]:
        """仅对 compare 问题执行二阶段 rerank。"""
        if normalize_question_type(question_type) != "compare":
            return []
        with self._local_rerank_lock:
            return self.reranker.rerank(query, hybrid_results, top_k=self.route_config.compare_top_k)

    def expand_compare_candidates(
        self,
        query: str,
        hybrid_results: list[HybridSearchResult],
    ) -> list[HybridSearchResult]:
        """为 compare 题按两个对比对象补充候选，避免只召回其中一方。"""
        base_results = hybrid_results[: self.route_config.compare_candidate_top_k]
        entities = extract_compare_entities(query)
        if len(entities) < 2:
            return base_results

        supplemental: list[HybridSearchResult] = []
        for entity in entities[:2]:
            subquery = build_compare_entity_query(query, entity, entities)
            vector_results = self.vector_search(subquery, top_k=self.route_config.compare_entity_top_k)
            bm25_results = self.bm25_search(expand_bm25_query(subquery), top_k=self.route_config.compare_entity_top_k)
            supplemental.extend(
                self.hybrid_search(
                    vector_results,
                    bm25_results,
                    top_k=self.route_config.compare_entity_top_k,
                )
            )
        return merge_compare_candidates(base_results, supplemental)

    @property
    def reranker(self) -> CrossEncoderReranker:
        """懒加载 reranker，避免 fact/summary 查询无谓加载大模型。"""
        if self._is_cloud_index():
            raise EmbeddingUnavailableError("云端混合索引不启用本地重排")
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(
                RerankConfig(
                    model_name=self._resolve_model_name(self.config.reranker_model),
                    backend=self.config.reranker_backend,
                    batch_size=self.config.reranker_batch_size,
                    max_length=self.config.reranker_max_length,
                    use_fp16=self.config.use_fp16,
                    score_activation=self.config.score_activation,
                )
            )
        return self._reranker

    def _load_embedder(self):
        """根据索引 manifest 优先恢复 embedding 配置。"""
        config = self._embedding_config()
        if not is_cloud_embedding(config.backend):
            config.model_name = self._resolve_model_name(str(config.model_name))
        if self.manifest.get("embedding", {}).get("backend") == "deterministic":
            from .deterministic_vectors import DeterministicVectors

            return DeterministicVectors(self.manifest["embedding"]["dimension"])
        return FlagEmbeddingModel(config)

    def _embedding_config(self) -> EmbeddingConfig:
        if self._is_cloud_index():
            return hybrid_embedding_config(self.manifest)
        if is_cloud_embedding(self.config.embedding_backend):
            raise CloudEmbeddingError("云端后端须使用明确登记的混合索引")
        return embedding_config_from_manifest(self.manifest, EmbeddingConfig(
            model_name=self.config.embedding_model,
            backend=self.config.embedding_backend,
            batch_size=self.config.embedding_batch_size,
            max_length=self.config.embedding_max_length,
            normalize=self.config.normalize_embeddings,
            use_fp16=self.config.use_fp16,
        ))

    def _resolve_path(self, path_text: str) -> Path:
        """把项目相对路径转成绝对路径。"""
        path = Path(path_text)
        if path.is_absolute():
            return path
        return self.base_dir / path

    def _resolve_model_name(self, model_name: str) -> str:
        """本地模型路径转绝对路径，Hub 模型名保持不变。"""
        path = Path(model_name).expanduser()
        if path.is_absolute() or model_name.startswith((".", "~", "models/")):
            return str(self._resolve_path(str(path)))
        candidate = self.base_dir / model_name
        if candidate.exists():
            return str(candidate)
        return model_name


def route_results(
    question_type: str,
    hybrid_results: list[HybridSearchResult],
    rerank_results: list[RerankResult],
    parent_store: ParentDocumentStore,
    config: RoutedRetrievalConfig,
    trace: dict | None = None,
    *,
    compare_without_rerank: bool = False,
    protected_tables: list[HybridSearchResult] | None = None,
    graph_keys: set | None = None,
    bound_children: bool = False,
) -> list[SearchLikeResult]:
    """根据问题类型返回最终检索结果。"""
    question_type = normalize_question_type(question_type)
    if question_type == "compare":
        selected: list[SearchLikeResult] = (hybrid_results if compare_without_rerank else rerank_results)[: config.compare_top_k]
    elif question_type == "summary":
        selected = hybrid_results[:config.summary_top_k] if bound_children else select_source_diverse(
            hybrid_results[: config.summary_candidate_top_k],
            top_k=config.summary_top_k,
            per_source=config.summary_per_source,
        )
    else:
        selected = hybrid_results[: config.fact_top_k]

    if protected_tables:
        limit = config.summary_top_k if question_type == "summary" else config.compare_top_k
        selected = _protect_table_prefix(selected, protected_tables, limit, len(protected_tables))[:limit]
        selected = [replace(hit, rank=rank) for rank, hit in enumerate(selected, start=1)]
    if trace is not None:
        trace["selected_child_results"] = trace_results(selected)
    if bound_children:
        # Page/window joins can reintroduce excluded same-page tables and can
        # consume another company's evidence budget with unranked neighbors.
        if trace is not None:
            trace["parent_results"] = trace_results(selected)
        return selected
    graph_children = []
    if graph_keys:
        # A graph edge authorizes one pinned chunk. A page/window join could
        # bring in same-page material outside its validated statement scope.
        graph_children = [hit for hit in selected if result_key(hit.chunk) in graph_keys]
        selected = [hit for hit in selected if result_key(hit.chunk) not in graph_keys]
    expanded = expand_results_to_parents(
        selected,
        parent_store=parent_store,
        mode="window" if config.parent_window_pages > 0 else "page",
        window_pages=config.parent_window_pages,
        max_chars=config.parent_max_chars,
        top_k=None,
    )
    if graph_children:
        for hit in graph_children:
            child = replace(hit)
            child._context_input_rank = hit.rank
            expanded.append(child)
        expanded.sort(key=lambda hit: hit._context_input_rank)
        for rank, hit in enumerate(expanded, 1):
            hit.rank = rank
    if trace is not None:
        trace["parent_results"] = trace_results(expanded)
    return expanded


def select_source_diverse(
    results: list[HybridSearchResult],
    top_k: int,
    per_source: int = 1,
) -> list[HybridSearchResult]:
    """优先保留更多来源文档，适合汇总型多文档问题。"""
    selected: list[HybridSearchResult] = []
    source_counts: dict[str, int] = {}
    used_chunks: set[str] = set()

    for result in results:
        source = result_source(result)
        chunk_id = str(result.chunk.get("chunk_id") or "")
        if chunk_id and chunk_id in used_chunks:
            continue
        if source_counts.get(source, 0) >= per_source:
            continue
        selected.append(result)
        source_counts[source] = source_counts.get(source, 0) + 1
        if chunk_id:
            used_chunks.add(chunk_id)
        if len(selected) >= top_k:
            break

    if len(selected) < top_k:
        for result in results:
            chunk_id = str(result.chunk.get("chunk_id") or "")
            if chunk_id and chunk_id in used_chunks:
                continue
            selected.append(result)
            if chunk_id:
                used_chunks.add(chunk_id)
            if len(selected) >= top_k:
                break

    return selected


def result_source(result: SearchLikeResult) -> str:
    """提取结果来源，用于 source-level 去重。"""
    return str(result.chunk.get("source") or result.chunk.get("doc_id") or "")


def max_candidate_top_k(config: RoutedRetrievalConfig) -> int:
    """计算 routed 第一阶段混合召回需要的最大候选数。"""
    return max(config.fact_top_k, config.compare_candidate_top_k, config.summary_candidate_top_k)


def normalize_question_type(question_type: str) -> str:
    """规范化问题类型，未知类型默认按 fact 处理。"""
    normalized = (question_type or "").strip().lower()
    if normalized in {"fact", "compare", "summary"}:
        return normalized
    return "fact"


def strategy_name(question_type: str, config: RoutedRetrievalConfig, mode: str = "hybrid") -> str:
    """给问题类型返回实际采用的 routed 策略名。"""
    question_type = normalize_question_type(question_type)
    if question_type == "compare" and mode != "hybrid":
        return f"{mode}_top{config.compare_top_k}_parent_window{config.parent_window_pages}"
    if question_type == "compare":
        return (
            f"hybrid_top{config.compare_candidate_top_k}"
            f"_entity_top{config.compare_entity_top_k}"
            f"_rerank_top{config.compare_top_k}_parent_window{config.parent_window_pages}"
        )
    if question_type == "summary":
        return f"{mode}_top{config.summary_candidate_top_k}_source_diverse_top{config.summary_top_k}_parent_window{config.parent_window_pages}"
    return f"{mode}_top{config.fact_top_k}_parent_window{config.parent_window_pages}"


def load_index_manifest(index_dir: Path) -> dict:
    """读取索引构建登记信息。"""
    manifest_path = index_dir / "index_manifest.json"
    if not manifest_path.exists():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def extract_compare_entities(query: str) -> list[str]:
    """从 compare 问题中抽取两个对比对象。"""
    match = re.search(r"(.+?)\s+(?:vs|VS|Vs|v\.s\.)\s+(.+)", query)
    if match:
        left = cleanup_entity(match.group(1))
        right = cleanup_entity(split_at_question_boundary(match.group(2))[0])
        return [entity for entity in (left, right) if entity]

    match = re.search(r"(.+?)\d{4}.*?[和与](.+?)\d{4}.*?(?:相比|比较)", query)
    if match:
        left = cleanup_entity(match.group(1))
        right = cleanup_entity(match.group(2))
        return [entity for entity in (left, right) if entity]
    return []


def split_at_question_boundary(text: str) -> tuple[str, str]:
    """按中文问题常见分隔符切出实体名。"""
    parts = re.split(r"[，,。?？]", text, maxsplit=1)
    head = parts[0].strip()
    tail = parts[1].strip() if len(parts) > 1 else ""
    return head, tail


def cleanup_entity(text: str) -> str:
    """清理实体名两侧的连接词和标点。"""
    text = text.strip(" \t\r\n，,。?？：:；;、")
    text = re.sub(r"^(?:预计|根据|其中|以及|和|与)", "", text)
    text = re.sub(r"(?:哪家|哪个|的).*$", "", text)
    return text.strip(" \t\r\n，,。?？：:；;、")


def build_compare_entity_query(query: str, entity: str, entities: list[str]) -> str:
    """用单个对比对象和原问题指标构造补召回查询。"""
    text = query
    for other in entities:
        if other != entity:
            text = text.replace(other, " ")
    text = re.sub(r"\b(?:vs|VS|Vs|v\.s\.)\b", " ", text)
    text = re.sub(r"(哪家|哪个|公司|相比|比较|更高|更多|预计|实现|的)", " ", text)
    text = " ".join(text.split())
    return f"{entity} {text}".strip()


def merge_compare_candidates(
    base_results: list[HybridSearchResult],
    supplemental_results: list[HybridSearchResult],
) -> list[HybridSearchResult]:
    """合并原始 compare 候选和实体补召回候选，按顺序去重。"""
    merged: list[HybridSearchResult] = []
    seen: set[str] = set()
    for result in [*base_results, *supplemental_results]:
        key = result_key(result.chunk)
        if key in seen:
            continue
        seen.add(key)
        merged.append(result)
    for rank, result in enumerate(merged, start=1):
        result.rank = rank
    return merged
