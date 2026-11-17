"""One index writer for explicit embedding text and immutable source references."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .bm25_store import BM25Store
from .vector_store import build_flat_index, save_faiss_index, load_faiss_index
from ..utils import read_jsonl


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def embedding_text(chunk):
    return chunk.get("embedding_text", chunk.get("text", ""))


def validate_chunks(chunks):
    from .evidence import is_native_evidence
    from ..parsing.mineru import validate_indexable_chunk
    if not chunks or len({c["chunk_id"] for c in chunks}) != len(chunks):
        raise ValueError("Empty corpus or duplicate chunk IDs")
    for chunk in chunks:
        validate_indexable_chunk(chunk)
        if not isinstance(embedding_text(chunk), str) or not embedding_text(chunk).strip():
            raise ValueError("Empty embedding text")
        if chunk.get("status", "accepted") != "accepted" or chunk.get("known_error"):
            raise ValueError("Pending or known-error evidence cannot enter the index")
        if (chunk.get("validation") or {}).get("known_error"):
            raise ValueError("Known-error evidence cannot enter the index")
        if is_native_evidence(chunk):
            if not chunk.get("facts") or not chunk.get("fact_ids") or not chunk.get("source_chunk_ref"):
                raise ValueError("Fact chunk lacks immutable fact/source mapping")
            if chunk["fact_ids"] != [f["fact_id"] for f in chunk["facts"]]:
                raise ValueError("Fact ID order differs from source facts")
            if any(f.get("semantic_status") != "complete" or f.get("missing_fields") for f in chunk["facts"]):
                raise ValueError("Incomplete fact cannot enter the index")


def read_reuse_index(path, config, digest):
    """Verify historical corpus bytes and model identity before vector reuse."""
    path = Path(path)
    manifest_path = path / "index_manifest.json"
    if not manifest_path.exists():
        manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete" and manifest.get("build_state") != "complete":
        raise ValueError("Reuse index is not a completed build")
    base = (path / manifest.get("attempt", "")).resolve()
    if not base.is_relative_to(path.resolve()):
        raise ValueError("Reuse artifact escapes index directory")
    hashes = manifest["artifact_sha256"]
    matrix_name = "embeddings.npy" if "embeddings.npy" in hashes else "vectors.npy"
    required = {"chunks_meta.jsonl", "faiss_flat.index", "bm25.pkl", matrix_name}
    if not required <= set(hashes):
        raise ValueError("Reuse manifest lacks required artifact hashes")
    for name, expected in hashes.items():
        if Path(name).name != name or file_hash(base / name) != expected:
            raise ValueError("Reuse artifact changed: " + name)
    identity = manifest.get("embedding") or manifest.get("identity", {}).get("frozen_retrieval", {})
    for field, value in (("model", config.model_name), ("model_digest", digest), ("query_instruction", config.query_instruction)):
        if identity.get(field) != value:
            raise ValueError("Reuse embedding identity mismatch: " + field)
    if identity.get("normalization") not in ("explicit_l2_float32",):
        raise ValueError("Reuse normalization mismatch")
    chunks = list(read_jsonl(base / "chunks_meta.jsonl"))
    matrix = np.load(base / matrix_name, allow_pickle=False)
    if (matrix.ndim != 2 or len(matrix) != len(chunks) or not np.isfinite(matrix).all()
            or matrix.shape[1] != identity.get("dimension") or len(chunks) != manifest.get("chunk_count")
            or not np.allclose(np.linalg.norm(matrix.astype("float64"), axis=1), 1, atol=2e-5)):
        raise ValueError("Invalid reuse matrix")
    if "ordered_ids_sha256" in manifest and manifest["ordered_ids_sha256"] != object_hash([c["chunk_id"] for c in chunks]):
        raise ValueError("Reuse metadata order differs from manifest")
    index = load_faiss_index(base / "faiss_flat.index")
    if index.ntotal != len(chunks) or not np.array_equal(index.reconstruct_n(0, len(chunks)), matrix):
        raise ValueError("Reuse FAISS vectors differ from stored matrix")
    return chunks, matrix, {"manifest": str(manifest_path.resolve()), "sha256": file_hash(manifest_path)}


def build_index(chunks, output_dir, embedder, *, reuse_index=None, tokenizer="jieba", evidence_manifest=None):
    """Embed accepted facts, preserve ordered metadata, and verify FAISS readback.

    The caller supplies a fresh output directory. Existing artifacts are never
    overwritten. A failed attempt is preserved and cannot appear complete.
    """
    started = time.perf_counter()
    validate_chunks(chunks)
    from .evidence import is_native_evidence
    native_chunks = [chunk for chunk in chunks if is_native_evidence(chunk)]
    if native_chunks:
        if not evidence_manifest:
            raise ValueError("Native facts require a trusted evidence manifest before embedding")
        if embedder.config.backend != "ollama" or embedder.config.model_name != "qwen3-embedding:0.6b":
            raise ValueError("Native fact embedding requires verified qwen3-embedding:0.6b via non-truncating ollama")
        from .evidence import load_evidence_resolver, resolve_chunk_evidence
        resolver = load_evidence_resolver(evidence_manifest)
        for chunk in native_chunks:
            record = resolver.records.get(chunk["source_chunk_ref"]["doc_id"])
            if not record:
                raise ValueError("Unregistered native source")
            scope = {"doc_ids": [record["doc_id"]], "allowed_pages": record["allowed_pages"],
                     "split": record["split"], "mode": "rows"}
            verified = resolve_chunk_evidence(chunk, resolver, scope, 512)
            if not verified["ok"]:
                raise ValueError("Native fact failed before embedding: " + str(verified["failure"]))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    names = ("embeddings.npy", "chunks_meta.jsonl", "faiss_flat.index", "bm25.pkl", "index_manifest.json")
    if any((output / name).exists() for name in names):
        raise FileExistsError("Index output already contains artifacts; choose a fresh directory")
    config = embedder.config
    reused, reuse_lineage = 0, None
    prior = {}
    if reuse_index:
        old_chunks, old_vectors, reuse_lineage = read_reuse_index(reuse_index, config, embedder.model_digest)
        prior = {c["chunk_id"]: (c, old_vectors[i]) for i, c in enumerate(old_chunks)}
    vectors, new_positions, new_texts = [None] * len(chunks), [], []
    for i, chunk in enumerate(chunks):
        previous = prior.get(chunk["chunk_id"])
        if previous and previous[0] == chunk:
            vectors[i] = previous[1]
            reused += 1
        else:
            new_positions.append(i)
            new_texts.append(embedding_text(chunk))
    if new_texts:
        encoded = embedder.encode_passages(new_texts)
        if len(encoded) != len(new_texts):
            raise ValueError("Embedding row count mismatch")
        for i, vector in zip(new_positions, encoded):
            vectors[i] = vector
    matrix = np.ascontiguousarray(np.asarray(vectors, dtype="float32"))
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Invalid final embedding matrix")
    if config.normalize and not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5):
        raise ValueError("Vectors are not normalized")
    with (output / "embeddings.npy").open("xb") as handle:
        np.save(handle, matrix, allow_pickle=False)
    with (output / "chunks_meta.jsonl").open("x", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False, allow_nan=False) + "\n")
    save_faiss_index(build_flat_index(matrix), output / "faiss_flat.index")
    BM25Store.from_chunks(chunks, tokenizer=tokenizer).save(output / "bm25.pkl")
    stored = list(read_jsonl(output / "chunks_meta.jsonl"))
    restored = load_faiss_index(output / "faiss_flat.index")
    if stored != chunks or BM25Store.load(output / "bm25.pkl").chunks != chunks:
        raise ValueError("Index metadata readback differs")
    if not np.array_equal(restored.reconstruct_n(0, len(chunks)), matrix):
        raise ValueError("FAISS vector readback differs")
    requests = getattr(embedder, "requests", [])
    payload = {"schema": "financial.mainline_index.v1", "status": "complete", "model": config.model_name,
               "backend": config.backend, "normalize": config.normalize, "max_length": config.max_length,
               "embedding": {"model": config.model_name, "model_digest": embedder.model_digest,
                             "dimension": matrix.shape[1], "query_instruction": config.query_instruction,
                             "normalization": "explicit_l2_float32" if config.normalize else "none", "truncate": False,
                             "endpoint": config.endpoint}, "chunk_count": len(chunks),
               "fact_chunk_count": sum(c.get("chunk_type") == "table_fact" for c in chunks),
               "ordered_ids_sha256": object_hash([c["chunk_id"] for c in chunks]),
               "actual_embedding_text_sha256": object_hash([embedding_text(c) for c in chunks]),
               "artifact_sha256": {name: file_hash(output / name) for name in names[:-1]},
               "reuse": {"vectors": reused, "source": reuse_lineage},
               "usage": {"new_embedding_texts": len(new_texts), "embedding_requests": len(requests),
                         "embedding_prompt_tokens": sum(r["prompt_eval_count"] for r in requests) if all(r.get("prompt_eval_count") is not None for r in requests) else None,
                         "generation_requests": 0, "requests": requests},
               "elapsed_seconds": time.perf_counter() - started, "verified_order_and_vectors": True}
    if evidence_manifest:
        payload["evidence_manifest"] = str(Path(evidence_manifest).resolve())
        payload["evidence_manifest_sha256"] = file_hash(evidence_manifest)
    with (output / "index_manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return payload
