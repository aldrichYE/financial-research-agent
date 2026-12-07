"""向量检索 baseline 使用的 Embedding 封装。"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Iterable, List
import errno
import json
import math
import os
import re
import time
import socket
from threading import local
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import numpy as np

from ..request_context import check_request_connected, request_id_headers, wait_before_retry


CLOUD_BACKEND = "openai-compatible"
CLOUD_MODEL = "text-embedding-v4"
CLOUD_ENDPOINT = "https://dashscope.aliyuncs.com/compatible-mode/v1"
CLOUD_DIMENSION = 1024
TEXT_VERSION = "v3_clean_search_text.v1"
TRUNCATION_POLICY = "prefix_max_chars_and_utf8_bytes.v1"
L2_NORMALIZATION = "explicit_l2_float32"
_OLLAMA_DEFAULT = "http://127.0.0.1:11434"
_LOCAL_MODEL = "BAAI/bge-large-zh-v1.5"
_LOCAL_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："
_QUERY_RECEIPTS = ContextVar("embedding_query_receipts", default=None)


@contextmanager
def capture_embedding_requests():
    """Collect only calls made during this evidence retrieval."""
    receipts = []
    token = _QUERY_RECEIPTS.set(receipts)
    try:
        yield receipts
    finally:
        _QUERY_RECEIPTS.reset(token)


class CloudEmbeddingError(ValueError):
    """A cloud failure carrying only a locally authored diagnostic."""


class MissingEmbeddingAPIKeyError(CloudEmbeddingError):
    pass


@dataclass
class EmbeddingConfig:
    model_name: str | None = None
    backend: str = "sentence-transformers"
    batch_size: int = 16
    max_length: int = 512
    normalize: bool = True
    use_fp16: bool = False
    query_instruction: str | None = None
    endpoint: str = ""
    expected_digest: str = ""
    dimension: int | None = None
    api_key_env: str = "DASHSCOPE_API_KEY"
    encoding_format: str = "float"
    max_input_tokens: int | None = None
    max_input_chars: int | None = None
    timeout: float = 60.0
    max_retries: int = 3
    retry_backoff_seconds: float = 1.0
    text_version: str = ""
    truncation_policy: str = ""
    provider: str = ""
    base_url: str = ""

    def __post_init__(self):
        if is_cloud_embedding(self.backend):
            if self.model_name is None:
                self.model_name = CLOUD_MODEL
            if self.query_instruction is None:
                self.query_instruction = ""
        else:
            if self.model_name is None:
                self.model_name = _LOCAL_MODEL
            if self.query_instruction is None:
                self.query_instruction = _LOCAL_INSTRUCTION
            if not self.endpoint:
                self.endpoint = _OLLAMA_DEFAULT


def is_cloud_embedding(backend) -> bool:
    return isinstance(backend, str) and backend.lower().replace("_", "-") in {
        "openai-compatible", "openai", "dashscope",
    }


def cloud_endpoint(config: EmbeddingConfig) -> str:
    endpoint = (config.endpoint or config.base_url or os.getenv("DASHSCOPE_EMBEDDING_BASE_URL")
                or os.getenv("DASHSCOPE_BASE_URL") or CLOUD_ENDPOINT)
    try:
        url = urlsplit(endpoint.rstrip("/"))
        if (url.scheme != "https" or not url.hostname or "@" in url.netloc
                or not re.fullmatch(r"[a-zA-Z0-9.-]+(?::[0-9]+)?", url.netloc)
                or url.port == 0 or "?" in endpoint or "#" in endpoint or "\\" in endpoint
                or any(char.isspace() or ord(char) < 32 for char in endpoint)):
            raise ValueError
    except (AttributeError, ValueError):
        raise CloudEmbeddingError("云端 Embedding 地址须为无凭据和查询参数的 HTTPS URL") from None
    return url.geturl().removesuffix("/embeddings").rstrip("/")


def cloud_embedding_config(config: EmbeddingConfig) -> EmbeddingConfig:
    limits = (config.dimension, config.max_input_tokens, config.max_input_chars)
    if (any(n is not None and (type(n) is not int or n <= 0) for n in limits)
            or type(config.batch_size) is not int or config.batch_size <= 0
            or type(config.max_retries) is not int or config.max_retries < 0
            or not math.isfinite(config.timeout) or config.timeout <= 0
            or not math.isfinite(config.retry_backoff_seconds) or config.retry_backoff_seconds < 0
            or config.encoding_format != "float" or not config.normalize
            or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", config.api_key_env)):
        raise CloudEmbeddingError("云端 Embedding 配置无效：检查维度、长度、批次和重试参数")
    if (config.text_version not in ("", TEXT_VERSION)
            or config.truncation_policy not in ("", TRUNCATION_POLICY)):
        raise CloudEmbeddingError("云端 Embedding 文本预处理版本不受支持")
    return replace(config, backend=CLOUD_BACKEND, dimension=config.dimension or CLOUD_DIMENSION,
                   endpoint=cloud_endpoint(config), base_url="", provider=config.provider or "bailian",
                   batch_size=min(config.batch_size, 10),
                   max_input_tokens=min(config.max_input_tokens or 8192, 8192),
                   max_input_chars=config.max_input_chars or 2048, text_version=TEXT_VERSION,
                   truncation_policy=TRUNCATION_POLICY)


def prepare_embedding_text(text: str, config: EmbeddingConfig) -> tuple[str, dict | None]:
    """Flatten Markdown table layout and bound the input without a tokenizer."""
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line or re.fullmatch(r"[| :\-]+", line):
            continue
        if line.startswith("|") and line.endswith("|"):
            line = " ".join(cell.strip() for cell in line[1:-1].split("|") if cell.strip())
        if line:
            lines.append(line)
    cleaned = "\n".join(lines)
    prepared = cleaned[:config.max_input_chars]
    encoded = prepared.encode("utf-8")
    # Byte fallback gives a conservative ceiling for a byte-level tokenizer.
    prepared = encoded[:config.max_input_tokens].decode("utf-8", errors="ignore")
    if not prepared:
        raise CloudEmbeddingError("云端 Embedding 输入为空")
    truncation = None
    if len(prepared) != len(cleaned):
        truncation = {"original_length": len(text), "cleaned_length": len(cleaned),
                      "truncated_length": len(prepared), "reason": config.truncation_policy}
    return prepared, truncation


class _NoEmbeddingRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Keep the Authorization header bound to the configured endpoint.
        return None


def _retry_after(headers, delay):
    value = headers.get("Retry-After") if headers else None
    if not value:
        return delay
    try:
        seconds = float(value)
        return max(delay, seconds) if math.isfinite(seconds) else delay
    except ValueError:
        try:
            until = parsedate_to_datetime(value)
            return max(delay, (until - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return delay


def _transient_network_error(exc):
    reason = exc.reason if isinstance(exc, URLError) else exc
    return isinstance(reason, (TimeoutError, ConnectionError)) or getattr(reason, "errno", None) in {
        socket.EAI_AGAIN, errno.EAGAIN, errno.ECONNABORTED, errno.ECONNRESET, errno.ECONNREFUSED, errno.ETIMEDOUT,
        errno.EHOSTUNREACH, errno.ENETUNREACH, errno.EPIPE,
    }


def _cloud_vectors(response, model, rows, dimension):
    if not isinstance(response, dict) or response.get("error"):
        raise CloudEmbeddingError("云端 Embedding 响应无效")
    if response.get("model", model) != model:
        raise CloudEmbeddingError("云端 Embedding 响应模型与索引登记不一致")
    data = response.get("data")
    if not isinstance(data, list) or len(data) != rows:
        raise CloudEmbeddingError("云端 Embedding 返回条数不匹配")
    ordered = [None] * rows
    for item in data:
        index = item.get("index") if isinstance(item, dict) else None
        if type(index) is not int or not 0 <= index < rows or ordered[index] is not None:
            raise CloudEmbeddingError("云端 Embedding 响应 index 重复或无效")
        vector = item.get("embedding")
        if (not isinstance(vector, list) or len(vector) != dimension
                or any(type(x) not in (int, float) for x in vector)):
            raise CloudEmbeddingError("云端 Embedding 向量维度或格式不匹配")
        ordered[index] = vector
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            vectors = np.asarray(ordered, dtype="float32")
    except (OverflowError, ValueError):
        raise CloudEmbeddingError("云端 Embedding 向量包含非有限值") from None
    if not np.isfinite(vectors).all():
        raise CloudEmbeddingError("云端 Embedding 向量包含非有限值")
    norms = np.linalg.norm(vectors.astype("float64"), axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise CloudEmbeddingError("云端 Embedding 返回零向量")
    return (vectors / norms).astype("float32")


def _usage_token(usage, name):
    value = usage.get(name) if isinstance(usage, dict) else None
    return value if type(value) is int and value >= 0 else None



class FlagEmbeddingModel:
    """FlagEmbedding 的轻量适配层，隔离不同版本的 API 差异。"""

    def __init__(self, config: EmbeddingConfig):
        """初始化 embedding 模型。"""
        self.config = config
        self.backend = _normalize_backend(config.backend)
        self._request_log = local()
        self.model_digest = ""
        if self.backend == CLOUD_BACKEND:
            self.config = cloud_embedding_config(config)
            self._api_key = os.getenv(self.config.api_key_env, "").strip()
            if not self._api_key:
                raise MissingEmbeddingAPIKeyError(f"请设置 {self.config.api_key_env} 以调用云端 Embedding")
            self.model = None
            return
        if self.backend == "ollama":
            self.model_digest = self._ollama_digest()
            if config.expected_digest and config.expected_digest != self.model_digest:
                raise ValueError("Embedding model digest differs from index identity")
            self.model = None
            return
        self.model = self._load_model(config)

    @property
    def requests(self):
        if (receipts := _QUERY_RECEIPTS.get()) is not None:
            return receipts
        # One-off callers (index builds, diagnostics) still own their history.
        if not hasattr(self._request_log, "receipts"):
            self._request_log.receipts = []
        return self._request_log.receipts

    def _cloud_request(self, payload):
        request = Request(self.config.endpoint + "/embeddings",
                          data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                          headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}",
                                   **request_id_headers()})
        with build_opener(_NoEmbeddingRedirect()).open(request, timeout=self.config.timeout) as response:
            return json.load(response)

    def _encode_cloud(self, texts, is_query):
        config = self.config
        prepared = [prepare_embedding_text((config.query_instruction if is_query else "") + t, config)[0]
                    for t in texts]
        batches = []
        for start in range(0, len(prepared), config.batch_size):
            batch = prepared[start:start + config.batch_size]
            payload = {"model": config.model_name, "input": batch, "dimensions": config.dimension,
                       "encoding_format": config.encoding_format}
            receipt = {"kind": "query" if is_query else "passage", "texts": len(batch), "status": "failed",
                       "prompt_eval_count": None, "total_tokens": None, "model": config.model_name,
                       "dimension": config.dimension}
            self.requests.append(receipt)
            started = time.perf_counter()
            try:
                for attempt in range(config.max_retries + 1):
                    check_request_connected()
                    receipt["attempts"] = attempt + 1
                    delay = config.retry_backoff_seconds * 2 ** attempt
                    try:
                        response = self._cloud_request(payload)
                    except HTTPError as exc:
                        try:
                            retry = exc.code in {429, 500, 502, 503, 504}
                            error = CloudEmbeddingError(f"云端 Embedding HTTP {exc.code}")
                            delay = _retry_after(exc.headers, delay) if retry else delay
                        finally:
                            exc.close()
                    except (OSError, URLError) as exc:
                        retry = _transient_network_error(exc)
                        error = CloudEmbeddingError("云端 Embedding 网络请求失败或超时")
                    except (ValueError, UnicodeError):
                        raise CloudEmbeddingError("云端 Embedding 响应不是有效 JSON") from None
                    else:
                        usage = response.get("usage") if isinstance(response, dict) else {}
                        total = _usage_token(usage, "total_tokens")
                        tokens = _usage_token(usage, "prompt_tokens")
                        receipt.update(total_tokens=total, prompt_eval_count=total if tokens is None else tokens)
                        vectors = _cloud_vectors(response, config.model_name, len(batch), config.dimension)
                        batches.append(vectors)
                        receipt["status"] = "completed"
                        break
                    if not retry or attempt == config.max_retries:
                        raise error from None
                    wait_before_retry(delay, time.sleep)
            finally:
                receipt["elapsed_seconds"] = time.perf_counter() - started
        return np.concatenate(batches)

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

        if self.backend == CLOUD_BACKEND:
            return self._encode_cloud(texts, is_query)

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
    if is_cloud_embedding(normalized):
        return CLOUD_BACKEND
    if normalized == "ollama":
        return "ollama"
    raise ValueError(f"不支持的 embedding backend：{backend}")


def embedding_config_from_manifest(manifest: dict, defaults: EmbeddingConfig | None = None) -> EmbeddingConfig:
    """Restore both legacy flat and current nested embedding identities.

    Query instruction, endpoint and model digest must follow the index that was
    built; restoring only the model name can silently use a different query.
    """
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
    backend = value("backend", defaults.backend)
    cloud = is_cloud_embedding(backend)
    return replace(
        defaults,
        model_name=value("model", CLOUD_MODEL if cloud else defaults.model_name),
        backend=CLOUD_BACKEND if cloud else backend,
        max_length=value("max_length", defaults.max_length),
        normalize=normalize,
        use_fp16=value("use_fp16", defaults.use_fp16),
        query_instruction=value("query_instruction", "" if cloud else defaults.query_instruction),
        endpoint=value("endpoint", value("base_url", "" if cloud else
                                         manifest.get("embedding_endpoint", defaults.endpoint))),
        base_url=value("base_url", defaults.base_url),
        batch_size=value("batch_size", 10 if cloud else defaults.batch_size),
        **{key: value(key, getattr(defaults, key)) for key in (
            "dimension", "api_key_env", "encoding_format", "max_input_tokens", "max_input_chars",
            "timeout", "max_retries", "retry_backoff_seconds", "text_version", "truncation_policy", "provider",
        )},
        expected_digest=value("model_digest", manifest.get("expected_digest", manifest.get("ollama_tag_digest", defaults.expected_digest))),
    )
