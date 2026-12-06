"""Discover the default index and verify the identity of each explicit selection."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


BM25_INDEX_SCHEMA = "financial.bm25_index.v1"
HYBRID_INDEX_SCHEMA = "financial.hybrid_index.v1"


_PROCESSED = Path("data/processed")
_PREFERRED = _PROCESSED / "bm25_auto_2023_2025_stage5a_v3/index"
_PREFERRED_HYBRID = _PROCESSED / "hybrid_auto_2023_2025_v3_bailian_v4_1024/index"
_LEGACY = _PROCESSED / "indexes/bge_large_zh_v15"


def _shared_checkout(root: Path) -> Path | None:
    """Locate the primary checkout from a standard Git linked worktree."""
    try:
        marker = root / ".git"
        if not marker.is_file():
            return None
        prefix, separator, admin = marker.read_text(encoding="utf-8").strip().partition(":")
        if prefix != "gitdir" or not separator or not admin.strip():
            return None
        gitdir = (root / admin.strip()).resolve()
        common = (gitdir / (gitdir / "commondir").read_text(encoding="utf-8").strip()).resolve()
    except (OSError, UnicodeError):
        return None
    return common.parent if common.name == ".git" and common.is_dir() else None


def _preferred_index(roots, preferred, pattern, schema, mode, files):
    def completed(directory):
        entry = directory / "index_manifest.json"
        try:
            manifest = json.loads(entry.read_text(encoding="utf-8"))
            if (isinstance(manifest, dict) and manifest.get("schema") == schema
                    and manifest.get("index_mode") == mode and manifest.get("status") == "complete"
                    and all((directory / name).is_file() for name in files)):
                return entry.stat().st_mtime_ns
        except (OSError, ValueError):
            pass
        return None

    for root in roots:
        candidate = root / preferred
        if completed(candidate) is not None:
            return candidate
    indexed = [(stamp, str(path), path) for root in roots for path in (root / _PROCESSED).glob(pattern)
               if (stamp := completed(path)) is not None]
    return max(indexed)[2] if indexed else None


def _checkout_roots(base_dir):
    root = Path(base_dir).expanduser().resolve()
    shared = _shared_checkout(root)
    return (root, shared) if shared and shared != root else (root,)


def default_bm25_index_dir(base_dir: str | Path) -> Path:
    """Discover the BM25 source without considering a cloud index or override."""
    roots = _checkout_roots(base_dir)
    return (_preferred_index(roots, _PREFERRED, "bm25_*/index", BM25_INDEX_SCHEMA, "bm25",
                             ("bm25.pkl", "chunks_meta.jsonl"))
            or next((root / _LEGACY for root in roots if (root / _LEGACY / "index_manifest.json").is_file()),
                    roots[0] / _PREFERRED))


def default_index_dir(base_dir: str | Path) -> Path:
    """Pick a portable default; leave explicit choices for normal validation."""
    configured = os.getenv("FINANCIAL_RAG_INDEX_DIR", "").strip()
    if configured:
        return Path(base_dir).expanduser().resolve() / Path(configured).expanduser()
    return (_preferred_index(_checkout_roots(base_dir), _PREFERRED_HYBRID, "hybrid_*/index",
                             HYBRID_INDEX_SCHEMA, "hybrid", ("faiss_flat.index", "bm25.pkl", "chunks_meta.jsonl"))
            or default_bm25_index_dir(base_dir))


def hybrid_embedding_config(receipt):
    """Require a complete, cloud-declared vector identity before loading a model."""
    from .embeddings import cloud_embedding_config, embedding_config_from_manifest, is_cloud_embedding
    import re

    embedding = receipt.get("embedding")
    if (receipt.get("status") != "complete" or receipt.get("index_mode") != "hybrid"
            or not isinstance(embedding, dict) or not is_cloud_embedding(embedding.get("backend"))
            or not isinstance(embedding.get("model"), str)
            or not re.fullmatch(r"[A-Za-z0-9_.:/-]{1,128}", embedding["model"])
            or type(embedding.get("dimension")) is not int or embedding["dimension"] <= 0):
        raise ValueError("云端混合索引未完整登记 Embedding model/backend/dimension")
    if embedding["model"] == "text-embedding-v4" and embedding["dimension"] != 1024:
        raise ValueError("百炼 text-embedding-v4 索引须登记 1024 维")
    return cloud_embedding_config(embedding_config_from_manifest(receipt))


def _file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_index_identity(index_dir: str | Path, *, index_type: str = "flat", bm25_path: str | Path | None = None) -> dict:
    """Return verified on-disk identity, or raise without choosing another index."""
    directory = Path(index_dir).expanduser().resolve()
    receipt_path = directory / "index_manifest.json"
    if not receipt_path.is_file():
        raise ValueError(f"所选索引缺少 index_manifest.json：{directory}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict):
        raise ValueError("索引 manifest 必须为对象")
    if receipt.get("status") not in (None, "complete"):
        raise ValueError(f"所选索引尚未完成：{receipt.get('status')}")
    bm25_only = receipt.get("schema") == BM25_INDEX_SCHEMA
    hybrid = receipt.get("schema") == HYBRID_INDEX_SCHEMA
    cloud = hybrid_embedding_config(receipt) if hybrid else None
    if hybrid:
        faiss = receipt.get("faiss")
        if (index_type != "flat" or not isinstance(faiss, dict) or faiss.get("type") != "flat"
                or faiss.get("metric") != "ip" or faiss.get("dimension") != cloud.dimension
                or type(receipt.get("chunk_count")) is not int or receipt["chunk_count"] < 1
                or faiss.get("ntotal") != receipt["chunk_count"]):
            raise ValueError("云端混合索引的 FAISS 类型、维度或数量与登记不匹配")
    if bm25_only:
        if receipt.get("index_mode") != "bm25" or receipt.get("status") != "complete":
            raise ValueError("纯 BM25 索引必须登记 index_mode=bm25 和 status=complete")
        counts = tuple(receipt.get(key) for key in ("chunk_count", "table_chunk_count", "prose_chunk_count"))
        if any(type(count) is not int or count < 0 for count in counts) or counts[0] != sum(counts[1:]):
            raise ValueError("纯 BM25 索引的正文和表格块计数无效")
    embedding = {} if bm25_only else receipt.get("embedding") or {}
    model = "bm25_only" if bm25_only else embedding.get("model", receipt.get("model"))
    backend = "none" if bm25_only else embedding.get("backend", receipt.get("backend"))
    if not model or not backend:
        raise ValueError("所选索引未登记 embedding model/backend，不能使用默认模型替代")
    if index_type not in ("flat", "ivf", "hnsw"):
        raise ValueError("不支持的索引类型")
    artifacts = {
        "chunks_meta.jsonl": directory / "chunks_meta.jsonl",
        "bm25.pkl": Path(bm25_path).expanduser().resolve() if bm25_path else directory / "bm25.pkl",
    }
    if not bm25_only:
        artifacts = {f"faiss_{index_type}.index": directory / f"faiss_{index_type}.index", **artifacts}
    recorded_hashes = receipt.get("artifact_sha256") or {}
    require_hashes = bm25_only or hybrid or receipt.get("schema") == "financial.mainline_index.v1"
    if require_hashes and not set(artifacts) <= set(recorded_hashes):
        raise ValueError("正式索引缺少必要的 artifact 哈希登记")
    actual_hashes = {}
    for name, path in artifacts.items():
        if not path.is_file():
            raise ValueError(f"所选索引缺少文件：{path}")
        actual_hashes[name] = _file_hash(path)
        if name in recorded_hashes and recorded_hashes[name] != actual_hashes[name]:
            raise ValueError(f"所选索引文件与登记哈希不一致：{name}")
    registry_path, registry_hash = None, None
    if not bm25_only and (receipt.get("evidence_manifest_sha256") or receipt.get("fact_chunk_count", 0)):
        registry = directory / "evidence_manifest.json"
        if not registry.is_file() and receipt.get("evidence_manifest"):
            registry = Path(receipt["evidence_manifest"])
            if not registry.is_absolute():
                registry = directory / registry
        if not registry.is_file():
            raise ValueError("所选事实索引缺少可信证据登记文件")
        registry_hash = _file_hash(registry)
        if registry_hash != receipt.get("evidence_manifest_sha256"):
            raise ValueError("所选索引证据登记与构建身份不一致")
        registry_path = str(registry.resolve())
    identity = {
        "index_dir": str(directory), "index_type": index_type,
        "manifest_path": str(receipt_path), "manifest_sha256": _file_hash(receipt_path),
        "schema": receipt.get("schema", "legacy_index_manifest"),
        "status": receipt.get("status", "legacy_manifest_without_status"),
        "model": model, "backend": backend,
        "model_digest": embedding.get("model_digest", receipt.get("model_digest")),
        "dimension": embedding.get("dimension", receipt.get("dimension")),
        "chunk_count": receipt.get("chunk_count"), "fact_chunk_count": receipt.get("fact_chunk_count", 0),
        "bm25_path": str(artifacts["bm25.pkl"]), "artifact_sha256": actual_hashes,
        "recorded_artifacts_verified": set(artifacts) <= set(recorded_hashes),
        "evidence_manifest_path": registry_path, "evidence_manifest_sha256": registry_hash,
    }
    if cloud:
        from urllib.parse import urlsplit
        identity.update(index_mode="hybrid", backend=cloud.backend, endpoint_host=urlsplit(cloud.endpoint).hostname,
                        text_version=cloud.text_version, source_index_identity=receipt.get("source_index_identity"),
                        table_chunk_count=receipt.get("table_chunk_count"), prose_chunk_count=receipt.get("prose_chunk_count"))
    if bm25_only:
        identity.update(index_mode="bm25", fact_chunk_count=0, model_digest=None, dimension=None,
                        table_chunk_count=receipt["table_chunk_count"], prose_chunk_count=receipt["prose_chunk_count"])
    identity["identity_id"] = hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return identity
