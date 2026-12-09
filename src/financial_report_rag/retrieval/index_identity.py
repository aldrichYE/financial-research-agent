"""Discover the default index and verify the identity of each explicit selection."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from ..graph.schema import GRAPH_MANIFEST_SCHEMA, GRAPH_STORE_NAME


BM25_INDEX_SCHEMA = "financial.bm25_index.v1"
HYBRID_INDEX_SCHEMA = "financial.hybrid_index.v1"
KB_VERSION_RE = re.compile(r"kb_v[0-9]{4,}_[0-9a-f]{12}")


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


def index_identity_digest(identity):
    payload = {key: value for key, value in identity.items() if key != "identity_id"}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def read_kb_history(root):
    """Read committed JSONL records while allowing an interrupted final append."""
    path = root / "history.jsonl"
    if not path.is_file():
        return []
    data = path.read_bytes()
    return [json.loads(line) for line in data[:data.rfind(b"\n") + 1].splitlines()]


def resolve_snapshot(index_dir, kb_version=None):
    """Pin a managed snapshot using one atomic pointer read."""
    root = Path(index_dir).expanduser().resolve()
    if kb_version is None and root.parent.name == "snapshots" and KB_VERSION_RE.fullmatch(root.name):
        if (root / "catalog.json").is_file():
            return root, root.parent.parent, root.name
    pointer = root / "current.json"
    if not pointer.is_file() and kb_version is None:
        return root, None, None
    current = json.loads(pointer.read_text(encoding="utf-8"))["kb_version_id"] if pointer.is_file() else None
    version = kb_version if kb_version is not None else current
    if not isinstance(version, str) or not KB_VERSION_RE.fullmatch(version):
        raise ValueError("无效的 kb_version_id")
    if version != current and version not in {row["kb_version_id"] for row in read_kb_history(root)}:
        raise ValueError(f"所选 KB 快照尚未发布或不存在：{version}")
    directory = root / "snapshots" / version
    if directory.resolve() != directory or not (directory / "catalog.json").is_file():
        raise ValueError(f"所选 KB 快照不存在：{version}")
    return directory, root, version


def snapshot_trace_fields(identity):
    return {
        "kb_root": identity.get("kb_root"), "kb_version_id": identity.get("kb_version_id"),
        "snapshot_dir": identity.get("snapshot_dir"),
        "vector_backend": identity.get("vector_backend") or (
            "bm25" if identity.get("index_mode") == "bm25" else "faiss" if identity.get("index_dir") else None),
    }


def read_index_identity(index_dir: str | Path, *, index_type: str = "flat", bm25_path: str | Path | None = None,
                        kb_version: str | None = None, _resolved=None) -> dict:
    """Return verified on-disk identity, or raise without choosing another index."""
    directory, kb_root, version = _resolved if _resolved is not None else resolve_snapshot(index_dir, kb_version)
    if version and bm25_path and Path(bm25_path).expanduser().resolve() != directory / "bm25.pkl":
        raise ValueError("受管 KB 必须使用同一快照中的 BM25")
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
    vector = receipt.get("vector_store") or {}
    vector_backend = "bm25" if bm25_only else vector.get("backend", "faiss")
    managed = bool(version or receipt.get("kb_version_id"))
    if version and receipt.get("kb_version_id") != version:
        raise ValueError("KB 快照版本与 manifest 不一致")
    offline = managed and receipt.get("embedding", {}).get("backend") == "deterministic"
    cloud = hybrid_embedding_config(receipt) if hybrid and not offline else None
    if hybrid:
        dimension = receipt.get("embedding", {}).get("dimension")
        count = receipt.get("chunk_count")
        if (index_type != "flat" or type(dimension) is not int or dimension <= 0
                or type(count) is not int or count < (0 if managed else 1)):
            raise ValueError("混合索引维度或数量无效")
        if vector_backend == "faiss":
            faiss = receipt.get("faiss") or {}
            if (faiss.get("type") != "flat" or faiss.get("metric") != "ip"
                    or faiss.get("dimension") != dimension or faiss.get("ntotal") != count):
                raise ValueError("云端混合索引的 FAISS 类型、维度或数量与登记不匹配")
        elif vector_backend == "qdrant":
            from .vector_backends import qdrant_settings

            qdrant_settings(vector)
            if (vector.get("dimension") != dimension or vector.get("count") != count
                    or not re.fullmatch(r"kb_[A-Za-z0-9_]+", vector.get("collection_name", ""))
                    or (managed and (vector.get("kb_version_id") != receipt.get("kb_version_id")
                                     or vector["collection_name"] != f"kb_{receipt['kb_version_id']}"))):
                raise ValueError("Qdrant 集合、维度或点数与登记不一致")
        else:
            raise ValueError(f"未知向量后端：{vector_backend}")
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
    if vector_backend == "faiss":
        name = vector.get("index_file", f"faiss_{index_type}.index")
        if name != f"faiss_{index_type}.index":
            raise ValueError("FAISS 索引文件名无效")
        artifacts = {name: directory / name, **artifacts}
    if managed:
        artifacts["catalog.json"] = directory / "catalog.json"
        if vector_backend == "faiss":
            artifacts["vector_chunk_ids.json"] = directory / "vector_chunk_ids.json"
    if vector_backend == "qdrant" and vector["storage_mode"] == "local":
        storage = directory / "qdrant"
        local_files = {str(file.relative_to(directory)): file for file in storage.rglob("*")
                       if file.is_file() and file.name != ".lock"}
        if "qdrant/meta.json" not in local_files:
            raise ValueError("Qdrant 本机索引缺少 meta.json")
        artifacts.update(local_files)
    recorded_hashes = receipt.get("artifact_sha256") or {}
    fact_store = receipt.get("financial_facts")
    if fact_store is not None:
        if (not managed or not isinstance(fact_store, dict) or fact_store.get("schema") != "financial.fact_store.v1"
                or not isinstance(fact_store.get("counts"), dict) or "facts.sqlite" not in recorded_hashes):
            raise ValueError("财务事实库的格式、计数或 SHA-256 登记无效")
        artifacts["facts.sqlite"] = directory / "facts.sqlite"
    elif managed and ("facts.sqlite" in recorded_hashes or (directory / "facts.sqlite").exists()):
        raise ValueError("受管快照有未经登记的财务事实库")
    graph_store = receipt.get("financial_graph")
    if graph_store is not None:
        if (not managed or not isinstance(graph_store, dict) or graph_store.get("schema") != GRAPH_MANIFEST_SCHEMA
                or not isinstance(graph_store.get("counts"), dict) or GRAPH_STORE_NAME not in recorded_hashes):
            raise ValueError("财报知识图谱的格式、计数或 SHA-256 登记无效")
        artifacts[GRAPH_STORE_NAME] = directory / GRAPH_STORE_NAME
    elif managed and (GRAPH_STORE_NAME in recorded_hashes or (directory / GRAPH_STORE_NAME).exists()):
        raise ValueError("受管快照有未经登记的财报知识图谱")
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
    if hybrid and offline:
        identity.update(index_mode="hybrid", table_chunk_count=receipt.get("table_chunk_count"),
                        prose_chunk_count=receipt.get("prose_chunk_count"))
    if kb_root is not None:
        identity.update(kb_root=str(kb_root), kb_version_id=version, snapshot_dir=str(directory),
                        vector_backend=vector_backend, is_managed_kb=True)
    elif vector_backend == "qdrant":
        identity["vector_backend"] = vector_backend
    if fact_store is not None:
        identity.update(financial_facts_path=str(artifacts["facts.sqlite"]), financial_facts=fact_store)
    if graph_store is not None:
        identity.update(financial_graph_path=str(artifacts[GRAPH_STORE_NAME]), financial_graph=graph_store)
    identity["identity_id"] = index_identity_digest(identity)
    return identity
