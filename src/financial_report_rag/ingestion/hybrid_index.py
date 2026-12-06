"""Build a resumable cloud vector companion to an immutable BM25 index."""

from contextlib import closing
from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import time

import numpy as np

from financial_report_rag.retrieval.embeddings import (
    CLOUD_BACKEND, CLOUD_DIMENSION, CLOUD_MODEL, L2_NORMALIZATION,
    CloudEmbeddingError, EmbeddingConfig, FlagEmbeddingModel,
    cloud_embedding_config, prepare_embedding_text,
)
from financial_report_rag.retrieval.index_identity import BM25_INDEX_SCHEMA, HYBRID_INDEX_SCHEMA, _file_hash, read_index_identity
from financial_report_rag.retrieval.vector_store import load_chunk_metadata, load_faiss


def _atomic_json(path, document):
    # Temporary files are siblings so a replace is atomic even with a separate cache volume.
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(document, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def _registered_embedding(config):
    data = asdict(config)
    data["model"] = data.pop("model_name")
    data["normalization"] = L2_NORMALIZATION
    for field in ("expected_digest", "use_fp16", "max_length", "base_url"):
        del data[field]
    return data


def _cache_key(config, text):
    values = (config.model_name, config.dimension, config.text_version, config.encoding_format,
              L2_NORMALIZATION, config.provider, config.endpoint, text)
    return sha256(json.dumps(values, ensure_ascii=False).encode("utf-8")).hexdigest()


def _cached_vector(db, key, dimension):
    row = db.execute("SELECT vector FROM vectors WHERE key = ?", (key,)).fetchone()
    if row and isinstance(row[0], bytes) and len(row[0]) == dimension * 4:
        vector = np.frombuffer(row[0], dtype="<f4")
        if np.isfinite(vector).all() and np.isclose(np.linalg.norm(vector), 1.0, atol=1e-5):
            return vector
    return None


def _fill_vectors(db, jobs, config, report, *, model_factory=None):
    vectors = {}
    missing = []
    for key in jobs:
        vector = _cached_vector(db, key, config.dimension)
        if vector is None:
            missing.append(key)
        else:
            vectors[key] = vector
            report["cached_chunks"] += len(jobs[key][1])
    if not missing:
        return vectors

    model = (model_factory or FlagEmbeddingModel)(config)
    try:
        for start in range(0, len(missing), config.batch_size):
            keys = missing[start:start + config.batch_size]
            batch = model.encode_passages(jobs[key][0] for key in keys)
            with db:
                db.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?)", [
                    (key, vector.astype("<f4").tobytes()) for key, vector in zip(keys, batch, strict=True)
                ])
            for key, vector in zip(keys, batch, strict=True):
                vectors[key] = vector
                report["embedded_chunks"] += 1
                report["cached_chunks"] += len(jobs[key][1]) - 1
    finally:
        receipts = model.requests
        report["request_count"] = sum(item["attempts"] for item in receipts)
        report["logical_batches"] = len(receipts)
        known = [item["prompt_eval_count"] for item in receipts if item["prompt_eval_count"] is not None]
        report["total_input_tokens"] = sum(known) if len(known) == len(receipts) else None
    return vectors


def _publish(directory, source, identity, embedding, chunks, matrix):
    faiss = load_faiss()
    index = faiss.IndexFlatIP(embedding["dimension"])
    index.add(np.ascontiguousarray(matrix, dtype=np.float32))
    if index.ntotal != len(chunks):
        raise ValueError("FAISS 行数与 BM25 元数据不一致")
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as handle:
        vector_temp = Path(handle.name)
    faiss.write_index(index, str(vector_temp))
    vector_temp.replace(directory / "faiss_flat.index")
    for name in ("bm25.pkl", "chunks_meta.jsonl"):
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as handle:
            temporary = Path(handle.name)
        shutil.copyfile(source / name, temporary)
        if _file_hash(temporary) != identity["artifact_sha256"][name]:
            raise ValueError("构建期间源 BM25 索引文件发生变化")
        temporary.replace(directory / name)
    source_manifest = json.loads((source / "index_manifest.json").read_text(encoding="utf-8"))
    if _file_hash(source / "index_manifest.json") != identity["manifest_sha256"]:
        raise ValueError("构建期间源 BM25 索引登记发生变化")
    return {
        "schema": HYBRID_INDEX_SCHEMA, "status": "complete", "index_mode": "hybrid",
        "source_index_identity": identity["identity_id"], "source_manifest_sha256": identity["manifest_sha256"],
        "documents": source_manifest["documents"], "chunk_count": len(chunks),
        "table_chunk_count": identity["table_chunk_count"], "prose_chunk_count": identity["prose_chunk_count"],
        "embedding": embedding, "faiss": {"type": "flat", "metric": "ip", "dimension": index.d, "ntotal": index.ntotal},
        "artifact_sha256": {name: _file_hash(directory / name)
                            for name in ("faiss_flat.index", "bm25.pkl", "chunks_meta.jsonl")},
    }


def _check_build_paths(source, output, cache):
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("输出目录须与源索引独立")
    for path in (output, cache):
        if any((parent / "index_manifest.json").is_file() for parent in path.parents if parent != output):
            raise ValueError("构建产物与缓存须位于现有索引之外")
    if cache != output and (cache / "index_manifest.json").is_file():
        raise ValueError("不能将现有索引作为向量缓存目录")


def build_cloud_vector_index(source_dir, output_dir, *, cache_dir=None, resume=False, config=None):
    """Resume a matching build, or start a fresh one without touching the source index."""
    started = time.perf_counter()
    source = Path(source_dir).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    cache = Path(cache_dir).expanduser().resolve() if cache_dir else output / ".embedding_cache"
    _check_build_paths(source, output, cache)
    identity = read_index_identity(source)
    if identity["schema"] != BM25_INDEX_SCHEMA:
        raise ValueError("源索引必须是已验证的纯 BM25 索引")
    requested = config or EmbeddingConfig(backend=CLOUD_BACKEND, model_name=CLOUD_MODEL, batch_size=10)
    config = cloud_embedding_config(requested)
    if config.model_name != CLOUD_MODEL or config.dimension != CLOUD_DIMENSION:
        raise ValueError("Stage-7 建库需要 text-embedding-v4 和 1024 维向量")
    embedding = _registered_embedding(config)

    statefile = output / ".cloud-build.json"
    manifest_path = output / "index_manifest.json"
    job = {"source_identity": identity["identity_id"], "embedding": embedding, "cache_dir": str(cache)}
    if output.exists():
        if (not resume or not statefile.is_file() or manifest_path.exists()
                or json.loads(statefile.read_text(encoding="utf-8")) != job):
            raise ValueError("输出目录已存在或构建配置不同。请选择新目录，或 --resume 恢复匹配的未完成构建")
    else:
        output.mkdir(parents=True, exist_ok=False)
        _atomic_json(statefile, job)

    with (output / ".cloud-build.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("已有进程正在构建此索引") from None
        if manifest_path.exists():
            raise ValueError("该索引已完成，不能覆写")
        chunks = load_chunk_metadata(source / "chunks_meta.jsonl")
        if not chunks or len(chunks) != identity["chunk_count"]:
            raise ValueError("源 BM25 块数与登记不一致")
        report = {
            "status": "incomplete", "total_chunks": len(chunks), "embedded_chunks": 0, "cached_chunks": 0,
            "truncated_chunks": 0, "truncations": [], "failed_chunks": len(chunks),
            "total_input_tokens": 0, "request_count": 0, "logical_batches": 0, "accounting_scope": "this_run",
            "model": config.model_name, "dimension": config.dimension, "base_url": config.endpoint,
            "text_version": config.text_version, "preprocessing": {
                "policy": config.truncation_policy, "max_input_tokens": config.max_input_tokens,
                "max_input_chars": config.max_input_chars, "normalization": L2_NORMALIZATION,
            },
        }
        try:
            jobs, keys = {}, []
            for chunk in chunks:
                text, truncation = prepare_embedding_text(chunk["text"], config)
                if truncation:
                    report["truncations"].append({"chunk_id": chunk["chunk_id"], **truncation})
                key = _cache_key(config, text)
                jobs.setdefault(key, (text, []))[1].append(chunk["chunk_id"])
                keys.append(key)
            cache.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(cache / "cloud_embeddings.sqlite3", timeout=30)) as db:
                db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB NOT NULL)")
                vectors = _fill_vectors(db, jobs, config, report)
            matrix = np.stack([vectors[key] for key in keys])
            manifest = _publish(output, source, identity, embedding, chunks, matrix)
        except (Exception, KeyboardInterrupt) as exc:
            report["error"] = str(exc) if isinstance(exc, CloudEmbeddingError) else type(exc).__name__
            raise
        else:
            report["status"] = "complete"
        finally:
            report.update(truncated_chunks=len(report["truncations"]),
                          failed_chunks=len(chunks) - report["embedded_chunks"] - report["cached_chunks"],
                          elapsed_seconds=round(time.perf_counter() - started, 3))
            _atomic_json(output / "build_report.json", report)
        # This is the publication marker; readers never select a partial build.
        _atomic_json(manifest_path, manifest)
    return report
