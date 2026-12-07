"""QAnything 风格的二阶段 rerank 精排。"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener

import numpy as np

from ..request_context import check_request_connected, request_id_headers, wait_before_retry

from .embeddings import (CloudEmbeddingError, EmbeddingConfig, _NoEmbeddingRedirect, _retry_after,
                         _transient_network_error, _usage_token, cloud_endpoint)
from .hybrid_retriever import HybridSearchResult
from .vector_store import SearchResult

RerankerBackend = Literal["flagembedding", "transformers"]
ScoreActivation = Literal["none", "sigmoid"]


@dataclass
class RerankConfig:
    """保存 reranker 模型和过滤参数。"""

    model_name: str = "BAAI/bge-reranker-v2-m3"
    backend: RerankerBackend = "flagembedding"
    batch_size: int = 8
    max_length: int = 512
    use_fp16: bool = False
    score_activation: ScoreActivation = "none"
    score_threshold: float | None = None
    relative_drop_threshold: float | None = None


@dataclass
class RerankResult:
    """保存 rerank 后的结果和原始召回信息。"""

    score: float
    rank: int
    chunk: dict
    retrieval_score: float
    retrieval_rank: int
    rerank_score: float


_RERANK_PATH = "/api/v1/services/rerank/text-rerank/text-rerank"
DEFAULT_RERANK_MODEL = "qwen3-rerank"


class CloudRerankError(RuntimeError):
    """A sanitized rerank failure and its request receipt."""

    def __init__(self, reason, receipt):
        super().__init__(reason)
        self.receipt = dict(receipt)


class CloudReranker:
    """Score a bounded batch with DashScope. All receipts exclude credentials."""

    def __init__(self, *, base_url="", model="", timeout=15, max_retries=2):
        self.base_url = base_url
        self.model = model or os.getenv("DASHSCOPE_RERANK_MODEL") or DEFAULT_RERANK_MODEL
        self.timeout = timeout
        self.max_retries = max(0, min(3, max_retries))

    def _endpoint(self):
        explicit = self.base_url or os.getenv("DASHSCOPE_RERANK_BASE_URL")
        base = explicit or os.getenv("DASHSCOPE_BASE_URL") or "https://dashscope.aliyuncs.com"
        parsed = urlsplit(cloud_endpoint(EmbeddingConfig(endpoint=base)))
        if explicit and parsed.path not in ("", "/"):
            return parsed.geturl()
        return f"{parsed.scheme}://{parsed.netloc}{_RERANK_PATH}"

    def _request(self, endpoint, key, payload):
        request = Request(endpoint, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                          headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}",
                                   **request_id_headers()})
        with build_opener(_NoEmbeddingRedirect()).open(request, timeout=self.timeout) as response:
            return json.load(response)

    def score(self, query: str, documents: list[str]) -> tuple[list[float], dict]:
        receipt = {"model": self.model, "documents": len(documents), "attempts": 0, "total_tokens": None}
        key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
        if not key:
            raise CloudRerankError("云端精排缺少 DASHSCOPE_API_KEY", receipt)
        try:
            endpoint = self._endpoint()
        except (CloudEmbeddingError, ValueError):
            raise CloudRerankError("云端精排地址须为无凭据和查询参数的 HTTPS URL", receipt) from None
        payload = {"model": self.model, "input": {"query": query, "documents": documents},
                   "parameters": {"top_n": len(documents), "return_documents": False}}
        for attempt in range(self.max_retries + 1):
            check_request_connected()
            receipt["attempts"] = attempt + 1
            delay = .5 * 2 ** attempt
            try:
                response = self._request(endpoint, key, payload)
            except HTTPError as exc:
                try:
                    reason = f"云端精排 HTTP {exc.code}"
                    retry = exc.code == 429 or 500 <= exc.code < 600
                    delay = _retry_after(exc.headers, delay) if retry else delay
                finally:
                    exc.close()
            except (OSError, URLError) as exc:
                reason = "云端精排网络请求失败或超时"
                retry = _transient_network_error(exc)
            except (ValueError, UnicodeError):
                raise CloudRerankError("云端精排响应不是有效 JSON", receipt) from None
            else:
                return self._parse(response, len(documents), receipt), receipt
            if not retry or attempt == self.max_retries or delay > 10:
                raise CloudRerankError(reason, receipt) from None
            wait_before_retry(delay, time.sleep)

    @staticmethod
    def _parse(response, count, receipt):
        try:
            receipt["total_tokens"] = _usage_token(response.get("usage"), "total_tokens")
            rows = response["output"]["results"]
            scores = {}
            for row in rows:
                index, score = row["index"], row["relevance_score"]
                if (type(index) is not int or index in scores or not 0 <= index < count
                        or type(score) not in (int, float) or not math.isfinite(score)):
                    raise ValueError
                scores[index] = float(score)
            if len(scores) != count:
                raise ValueError
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            raise CloudRerankError("云端精排响应缺少唯一候选序号或有效分数", receipt) from None
        return [scores[index] for index in range(count)]


class CrossEncoderReranker:
    """用 cross-encoder 对 query 与候选 chunk 做相关性精排。"""

    def __init__(self, config: RerankConfig):
        """按配置加载 reranker 后端。"""
        self.config = config
        if config.backend == "flagembedding":
            self.model = self._load_flag_reranker(config)
            self.tokenizer = None
        elif config.backend == "transformers":
            self.model, self.tokenizer = self._load_transformers_reranker(config)
        else:
            raise ValueError(f"不支持的 reranker backend：{config.backend}")

    def rerank(self, query: str, candidates: list[SearchResult | HybridSearchResult], top_k: int) -> list[RerankResult]:
        """对候选 chunk 精排，并返回 TopK。"""
        if not candidates:
            return []
        passages = [str(candidate.chunk.get("text") or "") for candidate in candidates]
        scores = self.score(query, passages)
        results = [
            RerankResult(
                score=float(score),
                rank=0,
                chunk=candidate.chunk,
                retrieval_score=float(candidate.score),
                retrieval_rank=int(candidate.rank),
                rerank_score=float(score),
            )
            for candidate, score in zip(candidates, scores)
        ]
        results.sort(key=lambda item: item.rerank_score, reverse=True)
        results = self._apply_qanything_filters(results)
        trimmed = results[:top_k]
        for rank, result in enumerate(trimmed, start=1):
            result.rank = rank
        return trimmed

    def score(self, query: str, passages: list[str]) -> list[float]:
        """批量计算 query-passage 相关性分数。"""
        if self.config.backend == "flagembedding":
            return self._score_with_flagembedding(query, passages)
        return self._score_with_transformers(query, passages)

    def _load_flag_reranker(self, config: RerankConfig):
        """加载 FlagEmbedding reranker。"""
        try:
            from FlagEmbedding import FlagReranker
        except ImportError as exc:
            raise RuntimeError("未安装 FlagEmbedding，请先运行 `pip install -r requirements.txt`。") from exc
        return FlagReranker(config.model_name, use_fp16=config.use_fp16)

    def _load_transformers_reranker(self, config: RerankConfig):
        """加载 transformers sequence-classification reranker。"""
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("未安装 torch/transformers，请先运行 `pip install -r requirements.txt`。") from exc

        tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(config.model_name)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        if config.use_fp16 and device.type == "cuda":
            model.half()
        model.eval()
        return model, tokenizer

    def _score_with_flagembedding(self, query: str, passages: list[str]) -> list[float]:
        """使用 FlagEmbedding 的 compute_score 计算相关性。"""
        pairs = [[query, passage] for passage in passages]
        try:
            scores = self.model.compute_score(
                pairs,
                batch_size=self.config.batch_size,
                max_length=self.config.max_length,
            )
        except TypeError:
            scores = self.model.compute_score(pairs, batch_size=self.config.batch_size)
        return [self._activate_score(float(score)) for score in _as_list(scores)]

    def _score_with_transformers(self, query: str, passages: list[str]) -> list[float]:
        """使用 transformers 直接计算相关性。"""
        import torch

        scores: list[float] = []
        device = next(self.model.parameters()).device
        for start in range(0, len(passages), self.config.batch_size):
            batch_passages = passages[start : start + self.config.batch_size]
            encoded = self.tokenizer(
                [query] * len(batch_passages),
                batch_passages,
                padding=True,
                truncation=True,
                max_length=self.config.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            with torch.no_grad():
                logits = self.model(**encoded, return_dict=True).logits
            batch_scores = _logits_to_scores(logits.detach().cpu().numpy())
            scores.extend(self._activate_score(float(score)) for score in batch_scores)
        return scores

    def _activate_score(self, score: float) -> float:
        """按需把原始分数映射到 0-1。"""
        if self.config.score_activation == "sigmoid":
            return 1.0 / (1.0 + math.exp(-score))
        return score

    def _apply_qanything_filters(self, results: list[RerankResult]) -> list[RerankResult]:
        """复刻 QAnything 的绝对阈值和相对分差过滤。"""
        if not results:
            return []

        filtered = results
        if self.config.score_threshold is not None:
            thresholded = [result for result in filtered if result.rerank_score >= self.config.score_threshold]
            if thresholded:
                filtered = thresholded

        if self.config.relative_drop_threshold is not None and len(filtered) > 1:
            best_score = filtered[0].rerank_score
            if best_score != 0:
                kept = [filtered[0]]
                for result in filtered[1:]:
                    relative_drop = (best_score - result.rerank_score) / abs(best_score)
                    if relative_drop > self.config.relative_drop_threshold:
                        break
                    kept.append(result)
                filtered = kept

        return filtered


def _as_list(scores: object) -> list[float]:
    """把不同后端返回的分数统一成 list。"""
    if isinstance(scores, np.ndarray):
        return scores.reshape(-1).astype(float).tolist()
    if isinstance(scores, list):
        return [float(score) for score in scores]
    if isinstance(scores, tuple):
        return [float(score) for score in scores]
    return [float(scores)]


def _logits_to_scores(logits: np.ndarray) -> list[float]:
    """把 sequence-classification logits 转成排序分数。"""
    if logits.ndim == 1:
        return logits.astype(float).tolist()
    if logits.shape[1] == 1:
        return logits[:, 0].astype(float).tolist()
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp / exp.sum(axis=1, keepdims=True)
    return probs[:, -1].astype(float).tolist()
