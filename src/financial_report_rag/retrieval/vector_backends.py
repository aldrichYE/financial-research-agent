"""Dense search adapters for an immutable index snapshot."""
from __future__ import annotations

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from weakref import finalize

import numpy as np

from .vector_store import (SearchResult, VectorStore, load_chunk_metadata, load_faiss, load_faiss_index,
                           save_faiss_index, search_index)


class VectorStoreUnavailableError(RuntimeError):
    """An explicitly selected vector backend cannot be loaded."""


def _ordinal_ids(chunks, expected):
    actual = [chunk.get("chunk_id") for chunk in chunks]
    if (actual != list(expected) or len(actual) != len(set(actual))
            or any(not isinstance(key, str) or not key for key in actual)):
        raise ValueError("向量 chunk_id 顺序或唯一性与元数据不一致")


def _payload(chunk, version):
    period = chunk.get("report_period") or {}
    year = str(period.get("end") or period.get("start") or "")[:4]
    pages = chunk.get("pages") or []
    return {
        "chunk_id": chunk["chunk_id"], "doc_id": chunk["doc_id"], "company": chunk.get("company"),
        "report_year": int(year) if year.isdecimal() else None,
        "statement_scope": chunk.get("statement_scope") or "unspecified",
        "table_kind": chunk.get("table_kind"), "content_kind": chunk.get("chunk_type") or "text",
        "page_number": pages[0] if pages else None, "kb_version_id": version,
    }


def _filter_values(filters):
    values = {}
    for field, value in (filters or {}).items():
        if field not in {"doc_id", "company", "statement_scope", "report_year", "content_kind", "table_kind", "page_number"}:
            raise ValueError(f"不支持的向量过滤字段：{field}")
        values[field] = sorted(value) if isinstance(value, (set, frozenset, list, tuple)) else [value]
    return values


class FaissVectorStore:
    backend_name = "faiss"

    def __init__(self, directory, filename, chunks, *, managed=False):
        self.index = load_faiss_index(directory / filename)
        self.dimension = self.index.d
        self.chunks = chunks
        self.directory = directory
        self.managed = managed

    def count(self):
        return self.index.ntotal

    def search(self, query_vector, top_k, filters=None):
        if not filters:
            return search_index(self.index, self.chunks, query_vector, top_k)
        values = _filter_values(filters)
        hits = search_index(self.index, self.chunks, query_vector, self.count())
        return [hit for hit in hits if all(
            _payload(hit.chunk, None)[key] in allowed for key, allowed in values.items())][:top_k]

    def vectors(self):
        return self.index.reconstruct_n(0, self.count())

    def verify_integrity(self, expected_chunk_ids):
        _ordinal_ids(self.chunks, expected_chunk_ids)
        if self.count() != len(expected_chunk_ids):
            raise ValueError("FAISS 向量数量与元数据不一致")
        if self.managed:
            import json

            if (not isinstance(self.index, load_faiss().IndexFlatIP)
                    or json.loads((self.directory / "vector_chunk_ids.json").read_text(encoding="utf-8"))
                    != list(expected_chunk_ids)):
                raise ValueError("FAISS 类型或向量行映射与登记不一致")

    def close(self):
        pass


def _qdrant():
    try:
        from qdrant_client import QdrantClient, models
    except ImportError:
        raise VectorStoreUnavailableError("Qdrant 后端需要 qdrant-client，请执行 python -m pip install 'qdrant-client>=1.12,<2'") from None
    return QdrantClient, models


def qdrant_settings(spec):
    import os

    mode = spec.get("storage_mode", "local")
    if mode == "local" and spec.get("storage_path") == "qdrant" and not spec.get("url"):
        return {"force_disable_check_same_thread": True}
    if mode != "remote" or not isinstance(spec.get("url"), str):
        raise ValueError("Qdrant 须登记 local storage_path=qdrant 或 remote URL")
    url = urlsplit(spec["url"])
    if (url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password
            or url.query or url.fragment):
        raise ValueError("远端 Qdrant URL 须为无凭据的 HTTP(S) 地址")
    return {"url": spec["url"], "api_key": os.getenv("QDRANT_API_KEY") or None, "timeout": 30}


class QdrantVectorStore:
    backend_name = "qdrant"

    def __init__(self, directory, spec, chunks):
        client, self.models = _qdrant()
        self.chunks = chunks
        self.collection = spec["collection_name"]
        self.version = spec.get("kb_version_id")
        self._scratch = None
        self._cleanup = None
        options = qdrant_settings(spec)
        if spec.get("storage_mode") == "local":
            storage = directory / spec["storage_path"]
            if not (storage / "meta.json").is_file():
                raise ValueError("缺少 Qdrant 本机快照")
            # The embedded client takes an exclusive lock even for queries.
            # Published data is immutable, so each handle opens a private copy.
            self._scratch = TemporaryDirectory(prefix="financial-qdrant-reader-")
            options["path"] = self._scratch.name
        try:
            if self._scratch is not None:
                shutil.copytree(storage, self._scratch.name, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".lock"))
            self.client = client(**options)
            self._cleanup = finalize(self, self._close_client, self.client, self._scratch)
            params = self.client.get_collection(self.collection).config.params.vectors
            if not isinstance(params, self.models.VectorParams) or params.distance != self.models.Distance.DOT:
                raise ValueError("Qdrant 快照要求单向量及 DOT 度量")
            self.dimension = params.size
        except BaseException:
            self.close()
            raise

    def count(self):
        return self.client.count(self.collection, exact=True).count

    def search(self, query_vector, top_k, filters=None):
        if top_k <= 0:
            return []
        values = _filter_values(filters)
        if any(not items for items in values.values()):
            return []
        must = [self.models.FieldCondition(key=key, match=(self.models.MatchValue(value=items[0])
                if len(items) == 1 else self.models.MatchAny(any=items))) for key, items in values.items()]
        vector = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if vector.shape != (self.dimension,) or not np.isfinite(vector).all():
            raise ValueError("Qdrant 查询向量维度或数值无效")
        points = self.client.query_points(self.collection, query=vector.tolist(), limit=top_k,
                                          query_filter=self.models.Filter(must=must) if must else None,
                                          with_payload=["chunk_id"]).points
        hits = []
        for rank, point in enumerate(points, 1):
            if (type(point.id) is not int or not 0 <= point.id < len(self.chunks)
                    or (point.payload or {}).get("chunk_id") != self.chunks[point.id]["chunk_id"]):
                raise ValueError("Qdrant 返回的向量映射与快照元数据不一致")
            hits.append(SearchResult(score=float(point.score), rank=rank, chunk=self.chunks[point.id]))
        return hits

    def _points(self, *, with_vectors=False):
        offset = None
        while True:
            points, offset = self.client.scroll(self.collection, offset=offset, limit=128, with_payload=True,
                                                with_vectors=with_vectors)
            yield from points
            if offset is None:
                break

    def vectors(self):
        return np.asarray([point.vector for point in sorted(self._points(with_vectors=True), key=lambda p: p.id)],
                          dtype=np.float32).reshape(-1, self.dimension)

    def verify_integrity(self, expected_chunk_ids):
        _ordinal_ids(self.chunks, expected_chunk_ids)
        ids = set()
        for point in self._points():
            if (type(point.id) is not int or not 0 <= point.id < len(self.chunks) or point.id in ids
                    or point.payload != _payload(self.chunks[point.id], self.version)):
                raise ValueError("Qdrant 点 ID 或 payload 与快照元数据不一致")
            ids.add(point.id)
        if len(ids) != len(expected_chunk_ids) or self.count() != len(ids):
            raise ValueError("Qdrant 向量数量与元数据不一致")

    @staticmethod
    def _close_client(client, scratch):
        try:
            client.close()
        finally:
            if scratch is not None:
                scratch.cleanup()

    def close(self):
        if self._cleanup is not None:
            self._cleanup()
        elif self._scratch is not None:
            self._scratch.cleanup()
        self.client = self._scratch = self._cleanup = None


def open_vector_store(index_dir, manifest, *, chunks=None, index_type="flat") -> VectorStore:
    directory = Path(index_dir)
    spec = manifest.get("vector_store") or {}
    backend = spec.get("backend", "faiss")
    if chunks is None:
        chunks = load_chunk_metadata(directory / "chunks_meta.jsonl")
    if backend == "faiss":
        return FaissVectorStore(directory, spec.get("index_file", f"faiss_{index_type}.index"), chunks,
                                managed=bool(manifest.get("kb_version_id")))
    if backend == "qdrant":
        return QdrantVectorStore(directory, spec, chunks)
    raise ValueError(f"未登记可用的向量后端：{backend}")


def build_vector_store(directory, spec, chunks, vectors, *, dimension):
    import json

    directory = Path(directory)
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.shape != (len(chunks), dimension) or not np.isfinite(vectors).all():
        raise ValueError("向量矩阵和快照块数量或维度不一致")
    if len(vectors) and not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5):
        raise ValueError("快照向量必须经过 L2 归一化")
    if spec["backend"] == "faiss":
        index = load_faiss().IndexFlatIP(dimension)
        index.add(vectors)
        save_faiss_index(index, directory / spec["index_file"])
        (directory / "vector_chunk_ids.json").write_text(
            json.dumps([row["chunk_id"] for row in chunks], ensure_ascii=False), encoding="utf-8")
        return
    if spec["backend"] != "qdrant":
        raise ValueError("向量后端必须为 faiss 或 qdrant")
    client, models = _qdrant()
    options = qdrant_settings(spec)
    local = spec["storage_mode"] == "local"
    if local:
        options["path"] = str(directory / spec["storage_path"])
    collection = spec["collection_name"]
    build = client(**options)
    try:
        if not build.collection_exists(collection):
            build.create_collection(collection, vectors_config=models.VectorParams(size=dimension, distance=models.Distance.DOT))
            if not local:
                for field in ("doc_id", "company", "statement_scope"):
                    build.create_payload_index(collection, field_name=field, field_schema=models.PayloadSchemaType.KEYWORD)
        for start in range(0, len(chunks), 128):
            end = min(start + 128, len(chunks))
            build.upsert(collection, points=models.Batch(ids=list(range(start, end)), vectors=vectors[start:end].tolist(),
                         payloads=[_payload(row, spec["kb_version_id"]) for row in chunks[start:end]]), wait=True)
    finally:
        build.close()
