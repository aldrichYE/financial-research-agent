#!/usr/bin/env python
"""用完整 chunks 顺序重建 FAISS 和 BM25 索引。"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path


def find_project_root() -> Path:
    """从脚本位置向上查找项目根目录。"""
    for parent in Path(__file__).resolve().parents:
        if (parent / "src" / "financial_report_rag").exists():
            return parent
    raise RuntimeError("无法定位项目根目录")


ROOT = find_project_root()
DEFAULT_OUTPUT_DIR = "data/processed/indexes/bge_large_zh_v15"


def parse_args() -> argparse.Namespace:
    """读取完整索引重建参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chunks",
        help="完整 chunk 文件。当前 sample 文件不适合正式评测，请传完整 chunks。",
    )
    parser.add_argument(
        "--output-dir",
        help="完整索引输出目录。",
    )
    parser.add_argument("--model")
    parser.add_argument(
        "--backend",
        choices=["sentence-transformers", "flagembedding", "ollama"],
        help="Mac 本地推荐 sentence-transformers，服务器可改为 flagembedding。",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--limit", type=int, default=0, help="调试时只索引前 N 个 chunk；正式重建保持 0。")
    parser.add_argument("--force-embeddings", action="store_true", help="重新编码 embeddings.npy。")
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--use-fp16", action="store_true")
    parser.add_argument("--index-types", nargs="+", choices=["flat", "ivf", "hnsw"])
    parser.add_argument("--metric", choices=["ip", "l2"], default="ip")
    parser.add_argument("--ivf-nlist", type=int, default=64)
    parser.add_argument("--ivf-nprobe", type=int, default=8)
    parser.add_argument("--hnsw-m", type=int, default=32)
    parser.add_argument("--hnsw-ef-construction", type=int, default=200)
    parser.add_argument("--hnsw-ef-search", type=int, default=64)
    parser.add_argument("--tokenizer", choices=["jieba", "fallback"], default="jieba")
    parser.add_argument("--include-source", action="store_true", help="把 source 文件名加入 BM25 检索文本。")
    parser.add_argument("--dry-run", action="store_true", help="只打印将要执行的命令，不真正构建索引。")
    parser.add_argument("--table-strategy", choices=["legacy", "native_facts"], default="legacy")
    parser.add_argument("--native-manifest", type=Path)
    parser.add_argument("--native-python", default=sys.executable)
    parser.add_argument("--include-native-prose", action="store_true")
    parser.add_argument("--mineru-chunks", type=Path, help="严格模式解析的 MinerU JSONL，作为现有正式索引的表格增量。")
    parser.add_argument("--register-pdf", action="append", default=None, metavar="DOC_ID=PDF",
                        help="为已有 base chunk 的其他公司年报登记 PDF 身份和页面几何；只与 --mineru-chunks 同用。")
    parser.add_argument("--reuse-index", type=Path)
    parser.add_argument("--embedding-endpoint")
    parser.add_argument("--query-instruction", default=None)
    args = parser.parse_args()
    if args.mineru_chunks:
        if not args.output_dir or not args.reuse_index:
            parser.error("--mineru-chunks requires explicit --reuse-index and --output-dir")
        if args.chunks is not None or args.table_strategy != "legacy" or args.native_manifest or args.include_native_prose:
            parser.error("--mineru-chunks uses the base chunks in --reuse-index, without legacy or native ingestion")
        if (args.limit or args.force_embeddings or args.no_normalize or args.metric != "ip"
                or args.index_types not in (None, ["flat"]) or args.tokenizer != "jieba"
                or args.include_source or args.use_fp16 or args.batch_size < 1):
            parser.error("--mineru-chunks requires full normalized flat/IP, jieba and a positive batch size")
        return args
    if args.register_pdf:
        parser.error("--register-pdf requires --mineru-chunks")
    args.chunks = "data/processed/chunks/chunks_boundary.jsonl" if args.chunks is None else args.chunks
    args.output_dir = DEFAULT_OUTPUT_DIR if args.output_dir is None else args.output_dir
    args.model = "models/bge-large-zh-v1.5" if args.model is None else args.model
    args.backend = args.backend or "sentence-transformers"
    args.max_length = 512 if args.max_length is None else args.max_length
    args.index_types = args.index_types or ["flat", "ivf", "hnsw"]
    if args.embedding_endpoint is None:
        args.embedding_endpoint = "http://127.0.0.1:11434"
    return args


def resolve_path(path_text: str | Path) -> Path:
    """把项目相对路径解析成绝对路径。"""
    path = Path(path_text)
    if path.is_absolute():
        return path
    return ROOT / path


def display_path(path: Path) -> str:
    """优先用项目相对路径展示文件。"""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def build_faiss_command(args: argparse.Namespace) -> list[str]:
    """生成 FAISS 重建命令。"""
    command = [
        sys.executable,
        str(ROOT / "scripts" / "retrieval" / "build_faiss_index.py"),
        "--chunks",
        args.chunks,
        "--output-dir",
        args.output_dir,
        "--model",
        args.model,
        "--backend",
        args.backend,
        "--batch-size",
        str(args.batch_size),
        "--max-length",
        str(args.max_length),
        "--limit",
        str(args.limit),
        "--metric",
        args.metric,
        "--ivf-nlist",
        str(args.ivf_nlist),
        "--ivf-nprobe",
        str(args.ivf_nprobe),
        "--hnsw-m",
        str(args.hnsw_m),
        "--hnsw-ef-construction",
        str(args.hnsw_ef_construction),
        "--hnsw-ef-search",
        str(args.hnsw_ef_search),
        "--index-types",
        *args.index_types,
    ]
    if args.force_embeddings:
        command.append("--force-embeddings")
    if args.no_normalize:
        command.append("--no-normalize")
    if args.use_fp16:
        command.append("--use-fp16")
    return command


def build_bm25_command(args: argparse.Namespace) -> list[str]:
    """生成 BM25 重建命令，使用 FAISS 阶段写出的 chunks_meta.jsonl。"""
    chunks_meta = str(Path(args.output_dir) / "chunks_meta.jsonl")
    command = [
        sys.executable,
        str(ROOT / "scripts" / "retrieval" / "build_bm25_index.py"),
        "--chunks-meta",
        chunks_meta,
        "--output-dir",
        args.output_dir,
        "--tokenizer",
        args.tokenizer,
        "--limit",
        str(args.limit),
    ]
    if args.include_source:
        command.append("--include-source")
    return command


def run_command(command: list[str], dry_run: bool) -> None:
    """打印并按需执行一条命令。"""
    print(shlex.join(command))
    if dry_run:
        return
    subprocess.run(command, cwd=ROOT, check=True)


def write_rebuild_manifest(args: argparse.Namespace, faiss_command: list[str], bm25_command: list[str]) -> Path:
    """保存完整索引重建的编排记录。"""
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "rebuild_manifest.json"
    payload = {
        "rebuilt_at": datetime.now().isoformat(timespec="seconds"),
        "chunks": args.chunks,
        "output_dir": args.output_dir,
        "faiss_command": faiss_command,
        "bm25_command": bm25_command,
        "dry_run": args.dry_run,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main() -> None:
    """顺序执行 FAISS 与 BM25 索引重建。"""
    args = parse_args()
    if args.mineru_chunks:
        build_mineru_candidate(args)
        return
    if args.table_strategy == "native_facts":
        build_native_indexes(args)
        return
    chunks_path = resolve_path(args.chunks)
    if not chunks_path.exists() and not args.dry_run:
        raise SystemExit(f"完整 chunks 文件不存在：{display_path(chunks_path)}")

    faiss_command = build_faiss_command(args)
    bm25_command = build_bm25_command(args)

    print("# FAISS")
    run_command(faiss_command, dry_run=args.dry_run)
    print("# BM25")
    run_command(bm25_command, dry_run=args.dry_run)

    if args.dry_run:
        print("dry-run: 没有写入索引。")
        return

    manifest_path = write_rebuild_manifest(args, faiss_command, bm25_command)
    print(f"rebuild_manifest: {display_path(manifest_path)}")


def build_mineru_candidate(args: argparse.Namespace) -> None:
    """Append only MinerU tables to the verified base corpus and reuse its vectors."""
    output = resolve_path(args.output_dir).resolve()
    baseline = resolve_path(args.reuse_index).resolve()
    if (output.is_relative_to(resolve_path(DEFAULT_OUTPUT_DIR).resolve())
            or output.is_relative_to(baseline) or output.exists()):
        raise FileExistsError("Choose a fresh candidate directory outside the default and reuse indexes")

    sys.path.insert(0, str(ROOT / "src"))
    import faiss
    from financial_report_rag.retrieval.bm25_store import BM25Store
    from financial_report_rag.retrieval.embeddings import EmbeddingConfig, FlagEmbeddingModel
    from financial_report_rag.retrieval.index_builder import build_index, file_hash, read_reuse_index, validate_chunks
    from financial_report_rag.retrieval.index_identity import read_index_identity
    from financial_report_rag.retrieval.vector_store import load_faiss_index
    from financial_report_rag.utils import read_jsonl

    identity = read_index_identity(baseline)
    if (identity["schema"] != "financial.mainline_index.v1" or identity["status"] != "complete"
            or identity["backend"] != "ollama" or identity["model"] != "qwen3-embedding:0.6b"
            or not identity["model_digest"] or not identity["evidence_manifest_path"]):
        raise ValueError("MinerU requires a completed official Ollama qwen3-embedding index with source registry")
    baseline_receipt = json.loads(Path(identity["manifest_path"]).read_text(encoding="utf-8"))
    embedding = baseline_receipt["embedding"]
    if (baseline_receipt.get("attempt") or baseline_receipt.get("normalize") is not True
            or embedding.get("truncate") is not False or not isinstance(embedding.get("query_instruction"), str)):
        raise ValueError("MinerU requires a full normalized, non-truncating base index")
    expected_options = {"model": identity["model"], "backend": identity["backend"],
                        "max_length": baseline_receipt["max_length"], "query_instruction": embedding["query_instruction"]}
    for option, expected in expected_options.items():
        if getattr(args, option) not in (None, expected):
            raise ValueError(f"--{option.replace('_', '-')} differs from the reuse index")
    config = EmbeddingConfig(model_name=identity["model"], backend=identity["backend"], batch_size=args.batch_size,
                             max_length=baseline_receipt["max_length"], query_instruction=embedding["query_instruction"],
                             endpoint=args.embedding_endpoint or embedding["endpoint"], expected_digest=identity["model_digest"])
    base_chunks, _, _ = read_reuse_index(baseline, config, config.expected_digest)
    dense = load_faiss_index(baseline / "faiss_flat.index")
    sparse = BM25Store.load(baseline / "bm25.pkl")
    if (not isinstance(dense, faiss.IndexFlatIP) or sparse.tokenizer != "jieba"
            or sparse.include_source or sparse.chunks != base_chunks):
        raise ValueError("Reuse index FAISS/BM25 must match the normalized Flat/IP and jieba corpus")

    registry_path = Path(identity["evidence_manifest_path"])
    registry_bytes = registry_path.read_bytes()
    registry = json.loads(registry_bytes)
    registry_paths = [registry["tokenizer_path"]]
    native_python = registry.get("native_python") or registry.get("python_executable")
    if native_python:
        registry_paths.append(native_python)
    registry_paths.extend(record[key] for record in registry["documents"] for key in ("pdf_path", "json_path"))
    copy_registry = all(Path(path).is_absolute() for path in registry_paths)
    chunk_path = resolve_path(args.mineru_chunks).resolve()
    mineru_chunks = list(read_jsonl(chunk_path))
    source_registry, registered = build_mineru_source_registry(args.register_pdf, mineru_chunks, base_chunks)
    additions, ignored_prose = mineru_table_additions(
        mineru_chunks, base_chunks, registry, registry_path.parent, source_registry)
    chunks = base_chunks + additions
    validate_chunks(chunks)
    source_registry_path = output / "mineru_source_registry.json" if source_registry is not None else None
    receipt = {
        "strategy": "mineru_tables_additive",
        "base_index": str(baseline),
        "base_manifest_sha256": identity["manifest_sha256"],
        "base_chunk_count": len(base_chunks),
        "base_evidence_manifest_sha256": identity["evidence_manifest_sha256"],
        "mineru_chunks": str(chunk_path),
        "mineru_chunks_sha256": file_hash(chunk_path),
        "added_table_chunks": len(additions),
        "ignored_prose_chunks": ignored_prose,
        "output_dir": str(output),
        "dry_run": args.dry_run,
        "registered_documents": registered,
        "mineru_source_registry": str(source_registry_path) if source_registry_path else None,
    }
    if args.dry_run:
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
        return

    output.mkdir(parents=True, exist_ok=False)
    if source_registry is not None:
        source_registry_path = output / "mineru_source_registry.json"
        source_registry_path.write_text(
            json.dumps(source_registry, ensure_ascii=False, indent=2), encoding="utf-8")
    evidence = registry_path
    if copy_registry:
        evidence = output / "evidence_manifest.json"
        with evidence.open("xb") as handle:
            handle.write(registry_bytes)
    with (output / "rebuild_manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, ensure_ascii=False, indent=2)
    embedder = None
    try:
        embedder = FlagEmbeddingModel(config)
        result = build_index(chunks, output, embedder, reuse_index=baseline, tokenizer="jieba", evidence_manifest=evidence)
    except Exception as exc:
        with (output / "build_failure.json").open("x", encoding="utf-8") as handle:
            json.dump({"status": "failed", "error": str(exc), "embedding_requests": getattr(embedder, "requests", [])},
                      handle, ensure_ascii=False, indent=2)
        raise
    print(json.dumps(result, ensure_ascii=False, indent=2))


def build_mineru_source_registry(specs, mineru_chunks, base_chunks):
    """Register MinerU-only source PDFs in a separate, auditable registry.

    The native evidence registry is left byte-identical so the candidate keeps
    the baseline's registered facts and the formal comparison identity.
    """
    if not specs:
        return None, []
    from financial_report_rag.parsing.mineru_source import append_source, new_source_registry
    from financial_report_rag.retrieval.index_builder import file_hash

    base_sources = {(chunk["doc_id"], chunk.get("source")) for chunk in base_chunks}
    registry = new_source_registry()
    records = []
    for spec in specs:
        doc_id, separator, pdf_text = spec.partition("=")
        if not separator or not doc_id or not pdf_text:
            raise ValueError(f"--register-pdf expects DOC_ID=PDF, got {spec}")
        pdf = Path(pdf_text).expanduser().resolve()
        source = next((source for owner, source in base_sources if owner == doc_id), None)
        if not source or resolve_path(source).resolve() != pdf:
            raise ValueError(f"{doc_id} PDF must equal the corpus source registered in the reuse index")
        doc_chunks = [chunk for chunk in mineru_chunks if chunk["doc_id"] == doc_id]
        if not doc_chunks:
            raise ValueError(f"{doc_id} has no MinerU chunks to register")
        metadata = doc_chunks[0].get("metadata") or {}
        middle = Path(metadata.get("mineru_middle_json") or "")
        if not middle.is_file() or file_hash(middle) != metadata.get("mineru_sha256"):
            raise ValueError(f"{doc_id} MinerU middle JSON is missing or changed")
        registry = append_source(
            registry, doc_id=doc_id, pdf_path=pdf, middle_json=middle,
            source_manifest=metadata.get("mineru_source_manifest"),
            company=str(metadata.get("company") or ""),
            split=str(metadata.get("proposed_split") or ""),
            report_year=metadata.get("report_year"),
            document_version=str(metadata.get("mineru_version") or ""),
        )
        records.append({"doc_id": doc_id, "pdf": str(pdf),
                        "pdf_sha256": file_hash(pdf), "middle_json": str(middle)})
    return registry, records


def mineru_table_additions(input_chunks: Iterable[dict], base_chunks: list[dict], registry: dict,
                           registry_directory: Path, source_registry: dict | None = None) -> tuple[list[dict], int]:
    from financial_report_rag.parsing.mineru_source import (
        MineruSourceError, load_manifest, require_local_parse_receipt, verify_manifest,
    )
    from financial_report_rag.retrieval.evidence import is_native_evidence
    from financial_report_rag.retrieval.index_builder import file_hash

    base_sources = {(chunk["doc_id"], chunk.get("source")) for chunk in base_chunks}
    records = {document["doc_id"]: document for document in registry["documents"]}
    for document in (source_registry or {}).get("documents", []):
        records.setdefault(document["doc_id"], document)
    checked_pdfs = set()
    provenance_by_path = {}
    additions, ignored_prose = [], 0
    for chunk in input_chunks:
        metadata = chunk.get("metadata") or {}
        if metadata.get("parser") != "mineru":
            raise ValueError("--mineru-chunks expects output from parse_mineru.py")
        if metadata.get("mineru_schema") != "mineru4":
            raise ValueError("--mineru-chunks requires MinerU 4.x output; reparse the original PDF")
        if is_native_evidence(chunk):
            raise ValueError("MinerU candidate table evidence cannot carry synthesized facts")
        if chunk.get("chunk_type") != "table":
            if chunk.get("has_table") or chunk.get("table"):
                raise ValueError("MinerU table chunk is missing chunk_type='table'")
            ignored_prose += 1
            continue
        if (chunk.get("table") or {}).get("source") != "mineru_html":
            raise ValueError("MinerU table chunk is missing its parser provenance")
        if any(field in chunk and chunk[field] != chunk.get("text")
               for field in ("embedding_text", "bm25_text", "evidence_text", "raw_text")):
            raise ValueError(f"MinerU table {chunk['chunk_id']} has conflicting explicit evidence text")
        doc_id, source = chunk["doc_id"], chunk.get("source")
        record = records.get(doc_id)
        if not record or not source or (doc_id, source) not in base_sources:
            raise ValueError(f"MinerU table {chunk['chunk_id']} must use the reuse index's document ID and PDF path")
        registered_pdf = (registry_directory / record["pdf_path"]).resolve()
        if resolve_path(source).resolve() != registered_pdf:
            raise ValueError(f"MinerU table {chunk['chunk_id']} differs from the registered PDF path")
        if metadata.get("mineru_pdf_sha256") != record["pdf_sha256"]:
            raise ValueError(f"MinerU table {chunk['chunk_id']} PDF hash differs from the registered PDF hash")
        pages = chunk.get("pages") or []
        if not pages or any(type(page) is not int or str(page) not in record["page_coordinates"] for page in pages):
            raise ValueError(f"MinerU table {chunk['chunk_id']} refers to an unregistered physical page")
        manifest_path = metadata.get("mineru_source_manifest")
        if not manifest_path:
            raise ValueError(f"MinerU table {chunk['chunk_id']} lacks a local source manifest")
        if manifest_path not in provenance_by_path:
            try:
                provenance = load_manifest(manifest_path)
                require_local_parse_receipt(provenance)
                provenance_by_path[manifest_path] = verify_manifest(provenance)
            except (OSError, ValueError, MineruSourceError) as exc:
                raise ValueError(f"Invalid MinerU source manifest: {exc}") from exc
        provenance = provenance_by_path[manifest_path]
        if (provenance["manifest_sha256"] != metadata.get("mineru_source_manifest_sha256")
                or provenance["middle_json_sha256"] != metadata.get("mineru_sha256")
                or provenance["parent_sha256"] != record["pdf_sha256"]
                or Path(provenance["parent_pdf"]).resolve() != registered_pdf
                or not set(pages).issubset(provenance["pages"])):
            raise ValueError(f"MinerU table {chunk['chunk_id']} differs from its local source manifest")
        if doc_id not in checked_pdfs:
            if file_hash(registered_pdf) != record["pdf_sha256"]:
                raise ValueError(f"MinerU source PDF does not match the reuse index: {source}")
            checked_pdfs.add(doc_id)
        additions.append(chunk)
    if not additions:
        raise ValueError("--mineru-chunks contains no MinerU tables")
    return additions, ignored_prose


def build_native_indexes(args):
    """Use the same production chunks, embedding and index contracts for facts."""
    if not args.native_manifest:
        raise SystemExit("native_facts requires --native-manifest")
    if args.backend != "ollama" or args.model != "qwen3-embedding:0.6b":
        raise SystemExit("native_facts currently requires verified qwen3-embedding:0.6b via ollama; legacy model options remain available")
    if args.limit or args.no_normalize or args.metric != "ip" or args.index_types != ["flat"] or args.include_source:
        raise SystemExit("native_facts currently requires full normalized flat/IP indexes without --include-source")
    output = resolve_path(args.output_dir)
    command = [args.native_python, str(ROOT / "scripts/processing/build_chunks.py"),
               "--table-strategy", "native_facts", "--native-manifest", str(args.native_manifest.resolve()),
               "--output", str(output / "ingestion/chunks.jsonl")]
    if args.chunks:
        command.extend(["--base-chunks", str(resolve_path(args.chunks))])
    if args.include_native_prose:
        command.append("--include-native-prose")
    if args.dry_run:
        run_command(command, True)
        print("Then embed accepted chunks and build FAISS/BM25 with immutable metadata")
        return
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose a fresh output directory; historical indexes are preserved")
    run_command(command, False)
    sys.path.insert(0, str(ROOT / "src"))
    from financial_report_rag.retrieval.embeddings import EmbeddingConfig, FlagEmbeddingModel
    from financial_report_rag.retrieval.index_builder import build_index
    from financial_report_rag.utils import read_jsonl
    instruction = args.query_instruction
    if instruction is None:
        instruction = ("Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
                       if args.backend == "ollama" else EmbeddingConfig().query_instruction)
    config = EmbeddingConfig(model_name=args.model, backend=args.backend, batch_size=args.batch_size,
                             max_length=args.max_length, normalize=True, use_fp16=args.use_fp16,
                             endpoint=args.embedding_endpoint, query_instruction=instruction)
    evidence = output / "evidence_manifest.json"
    manifest = json.loads((output / "ingestion/evidence_manifest.json").read_text())
    manifest["native_python"] = str(Path(args.native_python).absolute())
    with evidence.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    embedder = FlagEmbeddingModel(config)
    try:
        result = build_index(list(read_jsonl(output / "ingestion/chunks.jsonl")), output, embedder,
                             reuse_index=args.reuse_index, tokenizer=args.tokenizer, evidence_manifest=evidence)
    except Exception as exc:
        with (output / "build_failure.json").open("x", encoding="utf-8") as handle:
            json.dump({"status": "failed", "error": str(exc), "embedding_requests": embedder.requests},
                      handle, ensure_ascii=False, indent=2)
        raise
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
