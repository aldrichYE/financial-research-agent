"""按问题类型选择检索策略。"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field, replace
from itertools import zip_longest
from pathlib import Path
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

from .bm25_store import BM25Store
from .embeddings import EmbeddingConfig, FlagEmbeddingModel, embedding_config_from_manifest
from .evidence import assess_query_coverage, registered_documents
from .hybrid_retriever import HybridSearchResult
from .hybrid_retriever import FusionMethod, fuse_results
from .hybrid_retriever import result_key
from .parent_document import ParentDocumentStore, SearchLikeResult, expand_results_to_parents
from .reranker import CrossEncoderReranker, RerankConfig, RerankResult
from .vector_store import SearchResult, load_chunk_metadata, load_faiss_index, search_index


@dataclass
class RoutedRetrievalConfig:
    """保存当前实验采用的任务路由策略。"""

    parent_window_pages: int = 1
    parent_max_chars: int = 0
    fact_top_k: int = 5
    compare_candidate_top_k: int = 20
    compare_entity_top_k: int = 8
    compare_top_k: int = 5
    summary_candidate_top_k: int = 50
    summary_top_k: int = 8
    summary_per_source: int = 2


@dataclass
class RoutedRetrieverConfig:
    """保存默认 routed 检索入口需要加载的资源和参数。"""

    index_dir: str = "data/processed/indexes/bge_large_zh_v15"
    index_type: str = "flat"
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
    retrieval_mode: Literal["bm25", "auto", "hybrid"] = "bm25"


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


def retrieval_error_detail(exc: BaseException) -> str:
    """Describe known failures without exporting raw exception text or credentials."""
    if isinstance(exc, EmbeddingUnavailableError):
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


def _legacy_table_matches(chunk: dict, query: str, year: str) -> bool:
    if chunk.get("kind") != "table_rows":
        return False
    rows = [line.strip("|").split("|") for line in (chunk.get("bm25_text") or "").splitlines()
            if line.startswith("|")]
    if len(rows) < 3 or f"{year}年" not in {cell.strip() for cell in rows[0][1:]}:
        return False
    return any((label := row[0].strip()) and len(label) >= 4 and label in query for row in rows[2:])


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
        if self.config.retrieval_mode not in {"bm25", "auto", "hybrid"}:
            raise ValueError("retrieval_mode must be bm25, auto or hybrid")
        self.base_dir = Path(base_dir) if base_dir else Path.cwd()
        self.index_dir = self._resolve_path(self.config.index_dir)
        self.bm25_path = self._resolve_path(self.config.bm25_path) if self.config.bm25_path else self.index_dir / "bm25.pkl"
        self.manifest = load_index_manifest(self.index_dir)
        self.metadata = load_chunk_metadata(self.index_dir / "chunks_meta.jsonl")
        self.documents = registered_documents(self.metadata)
        self.embedder = None
        self.index = None
        self.bm25_store = BM25Store.load(self.bm25_path)
        self.parent_store = ParentDocumentStore(self.metadata)
        self._reranker: CrossEncoderReranker | None = None

    def retrieve(self, query: str, question_type: str = "fact", *,
                 allowed_doc_ids: set[str] | None = None,
                 company_doc_ids: dict[str, set[str]] | None = None) -> RoutedRetrievalOutput:
        kind = normalize_question_type(question_type)
        if company_doc_ids is None and kind == "compare":
            scope = assess_query_coverage(query, self.metadata, inventory=self.documents)
            if allowed_doc_ids is None and "matched_doc_ids" in scope:
                allowed_doc_ids = set(scope["matched_doc_ids"])
            company_doc_ids = scope.get("matched_company_doc_ids", {})
        groups = {company: set(ids) if allowed_doc_ids is None else set(ids) & allowed_doc_ids
                  for company, ids in (company_doc_ids or {}).items()}
        groups = {company: ids for company, ids in groups.items() if ids}
        mode = self.config.retrieval_mode
        if mode == "bm25" or allowed_doc_ids == set():
            return self._retrieve(query, kind, allowed_doc_ids, groups, "bm25" if mode == "bm25" else "skipped")
        try:
            return self._retrieve(query, kind, allowed_doc_ids, groups, "hybrid")
        except EmbeddingUnavailableError as exc:
            if mode == "hybrid":
                raise
            return self._retrieve(query, kind, allowed_doc_ids, groups, "bm25_fallback", str(exc))

    def _retrieve(self, query, kind, allowed_doc_ids, groups, actual, fallback_reason=None):
        grouped = len(groups) >= 2
        scopes = list(groups.values()) if grouped else [allowed_doc_ids]
        candidate_top_k = max_candidate_top_k(self.route_config)
        slot_top_k = self.route_config.compare_entity_top_k if grouped else candidate_top_k
        if scopes == [None]:
            bm25_top_k = vector_top_k = slot_top_k
        else:
            bm25_top_k = _candidate_pool(self.bm25_store.chunks, slot_top_k, scopes)
            vector_top_k = _candidate_pool(self.metadata, slot_top_k, scopes) if actual == "hybrid" else 0
        years = set(re.findall(r"(?<!\d)(20\d{2})\s*年", query))
        annual_fact = (actual in {"bm25", "bm25_fallback"} and kind == "fact" and allowed_doc_ids and not grouped
                       and len(years) == 1 and not re.search(r"季[度报]|[qQ]\s*[1-4]", query))
        dense = self.vector_search(query, top_k=vector_top_k) if actual == "hybrid" and vector_top_k else []
        # A literal row label can outrank the same words scattered through prose.
        # Look for it across the issuer's ranked results before truncating the lane.
        sparse = self.bm25_search(query, top_k=len(self.bm25_store.chunks) if annual_fact else bm25_top_k) if bm25_top_k else []
        dense_slots = [_scoped_results(dense, slot_top_k, scope) for scope in scopes]
        sparse_slots = [_scoped_results(sparse, slot_top_k, scope) for scope in scopes]
        fused_slots = [
            self.hybrid_search(vector, bm25, top_k=slot_top_k) if actual == "hybrid" else
            [HybridSearchResult(hit.score, hit.rank, hit.chunk, bm25_score=hit.score, bm25_rank=hit.rank) for hit in bm25]
            for vector, bm25 in zip(dense_slots, sparse_slots)
        ]
        fused = _interleave(fused_slots)
        promotion = None
        if annual_fact and self.route_config.fact_top_k > 0:
            year = next(iter(years))
            match = next((hit for hit in sparse if hit.chunk.get("doc_id") in allowed_doc_ids
                          and _legacy_table_matches(hit.chunk, query, year)), None)
            if match and all(item.chunk["chunk_id"] != match.chunk["chunk_id"]
                             for item in fused[:self.route_config.fact_top_k]):
                key = match.chunk["chunk_id"]
                fused = [item for item in fused if item.chunk["chunk_id"] != key]
                position = self.route_config.fact_top_k - 1
                fused.insert(position, HybridSearchResult(match.score, match.rank, match.chunk,
                                                          bm25_score=match.score, bm25_rank=match.rank))
                fused = fused[:slot_top_k]
                promotion = {"chunk_id": key, "original_corpus_rank": match.rank, "year": year,
                             "reason": "literal_table_row_and_year_column"}
        fused = [replace(item, rank=rank) for rank, item in enumerate(fused, start=1)]
        trace = {"schema": "financial.routed_query_trace.v1", "query": query, "question_type": kind,
                 "config": asdict(self.config), "route_config": asdict(self.route_config),
                 "candidate_top_k": candidate_top_k,
                 "retrieval_mode_requested": self.config.retrieval_mode, "retrieval_mode_actual": actual,
                 "fallback_reason": fallback_reason,
                 "constraints": {"applied": ["company"] if allowed_doc_ids is not None or grouped else [],
                                 "company": sorted(allowed_doc_ids) if allowed_doc_ids is not None else None,
                                 "company_slots": {company: sorted(ids) for company, ids in groups.items()} if grouped else {},
                                 "period": None, "split": None,
                                 "corpus_scope": "selected_documents" if allowed_doc_ids is not None or grouped else "entire_loaded_index"},
                 "dense_candidates": trace_results(_interleave(dense_slots)),
                 "bm25_candidates": trace_results(_interleave(sparse_slots)),
                 "fused_before_compare": trace_results(fused)}
        if promotion:
            trace["legacy_table_promotion"] = promotion
        rerank = []
        rerank_compare = kind == "compare" and actual == "hybrid" and not grouped
        if rerank_compare and allowed_doc_ids is None:
            fused = self.expand_compare_candidates(query, fused)
        if rerank_compare and fused:
            rerank = self.compare_rerank(query, kind, fused)
        trace.update(hybrid_results=trace_results(fused), rerank_results=trace_results(rerank))
        final = route_results(kind, fused, rerank, self.parent_store, self.route_config,
                              trace=trace, compare_without_rerank=not rerank_compare)
        if grouped:
            strategy = f"{actual}_company_slots_parent_window{self.route_config.parent_window_pages}"
        elif actual == "hybrid":
            strategy = strategy_name(kind, self.route_config)
        else:
            strategy = strategy_name(kind, self.route_config, mode=actual)
        return RoutedRetrievalOutput(query, kind, strategy, final, fused, rerank, trace)

    def vector_search(self, query: str, top_k: int) -> list[SearchResult]:
        """Load dense resources only after a query passes scope checks."""
        try:
            if self.embedder is None:
                self.embedder = self._load_embedder()
            query_vector = self.embedder.encode_queries([query])
        except (Exception, SystemExit) as exc:
            # Backend exceptions may include the complete request URL.
            raise EmbeddingUnavailableError(f"{self._embedding_backend_label()}: {retrieval_error_detail(exc)}") from None
        if self.index is None:
            self.index = load_faiss_index(self.index_dir / f"faiss_{self.config.index_type}.index")
        return search_index(self.index, self.metadata, query_vector, top_k=top_k)

    def _embedding_backend_label(self) -> str:
        try:
            config = self._embedding_config()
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
        return self.reranker.rerank(
            query,
            hybrid_results,
            top_k=self.route_config.compare_top_k,
        )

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
            bm25_results = self.bm25_search(subquery, top_k=self.route_config.compare_entity_top_k)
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
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(
                RerankConfig(
                    model_name=self._resolve_model_name(self.config.reranker_model),
                    backend=self.config.reranker_backend,
                    batch_size=self.config.reranker_batch_size,
                    max_length=self.config.reranker_max_length,
                    use_fp16=self.config.use_fp16,
                    score_activation=self.config.score_activation,
                    score_threshold=self.config.score_threshold,
                    relative_drop_threshold=self.config.relative_drop_threshold,
                )
            )
        return self._reranker

    def _load_embedder(self) -> FlagEmbeddingModel:
        """根据索引 manifest 优先恢复 embedding 配置。"""
        config = self._embedding_config()
        config.model_name = self._resolve_model_name(str(config.model_name))
        return FlagEmbeddingModel(config)

    def _embedding_config(self) -> EmbeddingConfig:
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
) -> list[SearchLikeResult]:
    """根据问题类型返回最终检索结果。"""
    question_type = normalize_question_type(question_type)
    if question_type == "compare":
        selected: list[SearchLikeResult] = (hybrid_results if compare_without_rerank else rerank_results)[: config.compare_top_k]
    elif question_type == "summary":
        selected = select_source_diverse(
            hybrid_results[: config.summary_candidate_top_k],
            top_k=config.summary_top_k,
            per_source=config.summary_per_source,
        )
    else:
        selected = hybrid_results[: config.fact_top_k]

    if trace is not None:
        trace["selected_child_results"] = trace_results(selected)
    expanded = expand_results_to_parents(
        selected,
        parent_store=parent_store,
        mode="window",
        window_pages=config.parent_window_pages,
        max_chars=config.parent_max_chars,
        top_k=None,
    )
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
