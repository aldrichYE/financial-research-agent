"""向量检索 baseline 使用的 Embedding 封装。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List
import json
import time
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np


@dataclass
class EmbeddingConfig:
    model_name: str = "BAAI/bge-large-zh-v1.5"
    backend: str = "sentence-transformers"
    batch_size: int = 16
    max_length: int = 512
    normalize: bool = True
    use_fp16: bool = False
    query_instruction: str = "为这个句子生成表示以用于检索相关文章："
    endpoint: str = "http://127.0.0.1:11434"
    expected_digest: str = ""


class FlagEmbeddingModel:
    """FlagEmbedding 的轻量适配层，隔离不同版本的 API 差异。"""

    def __init__(self, config: EmbeddingConfig):
        """初始化 embedding 模型。"""
        self.config = config
        self.backend = _normalize_backend(config.backend)
        self.requests = []
        self.model_digest = ""
        if self.backend == "ollama":
            self.model_digest = self._ollama_digest()
            if config.expected_digest and config.expected_digest != self.model_digest:
                raise ValueError("Embedding model digest differs from index identity")
            self.model = None
            return
        self.model = self._load_model(config)

    def _http_json(self, route, payload=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(self.config.endpoint.rstrip("/") + route, data=data,
                          headers={"Content-Type": "application/json"})
        with build_opener(ProxyHandler({})).open(request, timeout=180) as response:
            value = json.load(response)
        if not isinstance(value, dict) or value.get("error"):
            raise RuntimeError("Embedding service returned an invalid response")
        return value

    def _ollama_digest(self):
        for model in self._http_json("/api/tags").get("models", []):
            if self.config.model_name in (model.get("name"), model.get("model")) and model.get("digest"):
                return model["digest"]
        raise RuntimeError("Configured embedding model is not installed in Ollama")

    def _load_model(self, config: EmbeddingConfig):
        """按后端加载 embedding 模型实例。"""
        if self.backend == "sentence-transformers":
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "未安装 sentence-transformers，请先运行 `pip install -r requirements.txt`。"
                ) from exc
            return SentenceTransformer(config.model_name)

        try:
            from FlagEmbedding import FlagModel
        except ImportError as exc:
            raise RuntimeError(
                "未安装 FlagEmbedding，请先运行 `pip install -r requirements.txt`。"
            ) from exc

        try:
            return FlagModel(
                config.model_name,
                query_instruction_for_retrieval=config.query_instruction,
                use_fp16=config.use_fp16,
            )
        except TypeError:
            return FlagModel(config.model_name, use_fp16=config.use_fp16)

    def encode_passages(self, texts: Iterable[str]) -> np.ndarray:
        """编码文档 chunk 文本。"""
        return self._encode(list(texts), is_query=False)

    def encode_queries(self, texts: Iterable[str]) -> np.ndarray:
        """编码用户查询文本。"""
        return self._encode(list(texts), is_query=True)

    def _encode(self, texts: List[str], is_query: bool) -> np.ndarray:
        """根据文本类型调用合适的编码接口。"""
        if not texts:
            return np.zeros((0, 0), dtype="float32")

        if self.backend == "ollama":
            prepared = [self.config.query_instruction + text if is_query else text for text in texts]
            batches = []
            for first in range(0, len(prepared), self.config.batch_size):
                batch = prepared[first:first + self.config.batch_size]
                start = time.perf_counter()
                receipt = {"kind": "query" if is_query else "passage", "texts": len(batch),
                           "status": "attempted", "prompt_eval_count": None, "truncate": False}
                self.requests.append(receipt)
                try:
                    response = self._http_json("/api/embed", {"model": self.config.model_name, "input": batch, "truncate": False})
                except Exception:
                    receipt.update(status="failed", elapsed_seconds=time.perf_counter() - start)
                    raise
                receipt.update(status="response_received", prompt_eval_count=response.get("prompt_eval_count"),
                               elapsed_seconds=time.perf_counter() - start)
                vectors = np.asarray(response.get("embeddings"), dtype="float32")
                if vectors.ndim != 2 or vectors.shape[0] != len(batch) or not vectors.shape[1] or not np.isfinite(vectors).all():
                    raise ValueError("Invalid embedding response shape or nonfinite values")
                if (np.linalg.norm(vectors.astype("float64"), axis=1) <= 0).any():
                    raise ValueError("Embedding service returned a zero vector")
                batches.append(_normalize(vectors) if self.config.normalize else vectors)
                receipt["status"] = "completed"
            if self._ollama_digest() != self.model_digest:
                raise ValueError("Embedding model changed during encoding")
            return np.concatenate(batches)

        if self.backend == "sentence-transformers":
            encoded_texts = texts
            if is_query and self.config.query_instruction:
                encoded_texts = [self.config.query_instruction + text for text in texts]
            vectors = self.model.encode(
                encoded_texts,
                batch_size=self.config.batch_size,
                normalize_embeddings=self.config.normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return np.asarray(vectors, dtype="float32")

        method_names = ["encode_queries", "encode"] if is_query else ["encode_corpus", "encode"]
        last_error = None
        for method_name in method_names:
            method = getattr(self.model, method_name, None)
            if method is None:
                continue
            try:
                vectors = method(
                    texts,
                    batch_size=self.config.batch_size,
                    max_length=self.config.max_length,
                    normalize_embeddings=self.config.normalize,
                )
                return np.asarray(vectors, dtype="float32")
            except TypeError as exc:
                last_error = exc
                try:
                    vectors = method(texts, batch_size=self.config.batch_size)
                    vectors = np.asarray(vectors, dtype="float32")
                    if self.config.normalize:
                        vectors = _normalize(vectors)
                    return vectors
                except TypeError as fallback_exc:
                    last_error = fallback_exc

        raise RuntimeError("当前 FlagEmbedding 版本无法完成文本编码。") from last_error


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """对向量做 L2 归一化。"""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def _normalize_backend(backend: str) -> str:
    """规范化 embedding 后端名称。"""
    normalized = backend.lower().replace("_", "-")
    if normalized in {"sentence-transformers", "sentence-transformer", "st"}:
        return "sentence-transformers"
    if normalized in {"flagembedding", "flag-embedding", "flag"}:
        return "flagembedding"
    if normalized == "ollama":
        return "ollama"
    raise ValueError(f"不支持的 embedding backend：{backend}")


def embedding_config_from_manifest(manifest: dict, defaults: EmbeddingConfig | None = None) -> EmbeddingConfig:
    """Restore both legacy flat and current nested embedding identities.

    Query instruction, endpoint and model digest must follow the index that was
    built; restoring only the model name can silently use a different query.
    """
    from dataclasses import replace
    defaults = defaults or EmbeddingConfig()
    nested = manifest.get("embedding") or {}
    if not isinstance(nested, dict):
        raise ValueError("Index embedding configuration must be an object")
    def value(key, fallback):
        return nested.get(key, manifest.get(key, fallback))
    normalize = value("normalize", defaults.normalize)
    if "normalization" in nested:
        mode = nested["normalization"]
        if mode not in ("explicit_l2_float32", "none"):
            raise ValueError("Unsupported index embedding normalization")
        normalize = mode == "explicit_l2_float32"
    return replace(
        defaults,
        model_name=value("model", defaults.model_name),
        backend=value("backend", defaults.backend),
        max_length=value("max_length", defaults.max_length),
        normalize=normalize,
        use_fp16=value("use_fp16", defaults.use_fp16),
        query_instruction=value("query_instruction", defaults.query_instruction),
        endpoint=value("endpoint", manifest.get("embedding_endpoint", defaults.endpoint)),
        expected_digest=value("model_digest", manifest.get("expected_digest", manifest.get("ollama_tag_digest", defaults.expected_digest))),
    )
