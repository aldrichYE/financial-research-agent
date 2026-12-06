"""Discover the default index and verify the identity of each explicit selection."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


BM25_INDEX_SCHEMA = "financial.bm25_index.v1"


_PROCESSED = Path("data/processed")
_PREFERRED = _PROCESSED / "bm25_auto_2023_2025_stage5a_v3/index"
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


def _complete_bm25(directory: Path) -> bool:
    try:
        manifest = json.loads((directory / "index_manifest.json").read_text(encoding="utf-8"))
        return (isinstance(manifest, dict)
                and manifest.get("schema") == BM25_INDEX_SCHEMA
                and manifest.get("index_mode") == "bm25" and manifest.get("status") == "complete"
                and all((directory / name).is_file() for name in ("bm25.pkl", "chunks_meta.jsonl")))
    except (OSError, ValueError):
        return False


def default_index_dir(base_dir: str | Path) -> Path:
    """Pick a portable default; leave explicit choices for normal validation."""
    root = Path(base_dir).expanduser().resolve()
    configured = os.getenv("FINANCIAL_RAG_INDEX_DIR")
    if configured and configured.strip():
        return root / Path(configured).expanduser()

    shared = _shared_checkout(root)
    roots = (root, shared) if shared and shared != root else (root,)
    for base in roots:
        candidate = base / _PREFERRED
        if _complete_bm25(candidate):
            return candidate

    candidates = (child for base in roots for child in (base / _PROCESSED).glob("bm25_*/index")
                  if _complete_bm25(child))
    newest = max(candidates, default=None, key=lambda p: ((p / "index_manifest.json").stat().st_mtime_ns, str(p)))
    if newest is not None:
        return newest

    return next((base / _LEGACY for base in roots if (base / _LEGACY / "index_manifest.json").is_file()),
                root / _PREFERRED)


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
    require_hashes = bm25_only or receipt.get("schema") == "financial.mainline_index.v1"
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
    if bm25_only:
        identity.update(index_mode="bm25", fact_chunk_count=0, model_digest=None, dimension=None,
                        table_chunk_count=receipt["table_chunk_count"], prose_chunk_count=receipt["prose_chunk_count"])
    identity["identity_id"] = hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return identity
