"""Extract a portable, read-only BM25 projection of a managed snapshot."""
import argparse
import json
from pathlib import Path
import shutil
import sqlite3

from financial_report_rag.parsing.mineru_source import file_sha256
from financial_report_rag.retrieval.bm25_store import BM25Store
from financial_report_rag.retrieval.index_identity import BM25_INDEX_SCHEMA, read_index_identity


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"


def counts(rows):
    tables = sum(row["chunk_type"] == "table" for row in rows)
    return dict(chunk_count=len(rows), table_chunk_count=tables, prose_chunk_count=len(rows)-tables)


def build(source, target):
    manifest = json.loads((source / "index_manifest.json").read_text())
    version = manifest["kb_version_id"]
    directory = target / "snapshots" / version
    directory.mkdir(parents=True, exist_ok=False)
    for name in ("facts.sqlite", "chunks_meta.jsonl"):
        if file_sha256(source / name) != manifest["artifact_sha256"][name]:
            raise ValueError(name)
    shutil.copyfile(source / "facts.sqlite", directory / "facts.sqlite")
    with sqlite3.connect(f"file:{directory}/facts.sqlite?mode=ro", uri=True) as db:
        ids = {r[0] for r in db.execute("SELECT DISTINCT chunk_id FROM fact_observations")}
    chunks = []
    with (source / "chunks_meta.jsonl").open() as stream:
        for row in map(json.loads, stream):
            pages = set(row["pages"])
            doc = row["doc_id"]
            if (row["chunk_id"] in ids or (doc.startswith("saic_2025_") and pages & {72, 73, 74})
                    or (doc.startswith("byd_2024_") and 184 in pages)
                    or (row["chunk_type"] == "text" and pages & {1, 10, 15})):
                row["source"] = Path(row["source"]).name
                row["source_file"] = row["source"]
                chunks.append(row)
    if ids - {r["chunk_id"] for r in chunks}:
        raise ValueError("Missing evidence")
    catalog = {}
    for doc in manifest["documents"]:
        rows = [r for r in chunks if r["doc_id"] == doc["doc_id"]]
        doc.pop("stored_pdf", None)
        doc.update(source=Path(doc["source"]).name, **counts(rows),
                   indexed_pages=sorted({p for row in rows for p in row["pages"]}))
        catalog[doc["doc_id"]] = doc
    (directory / "catalog.json").write_text(encode(catalog))
    (directory / "chunks_meta.jsonl").write_text("".join(map(encode, chunks)))
    BM25Store.from_chunks(chunks, tokenizer=manifest["tokenizer"]).save(directory / "bm25.pkl")
    for key in ("vector_store", "embedding", "financial_graph", "version_metadata"):
        manifest.pop(key, None)
    hashes = {p.name: file_sha256(p) for p in sorted(directory.iterdir())}
    manifest.update(vector_store={"backend": "bm25"}, schema=BM25_INDEX_SCHEMA, index_mode="bm25", artifact_sha256=hashes, **counts(chunks))
    (directory / "index_manifest.json").write_text(encode(manifest))
    (target / "current.json").write_text(encode(dict(kb_version_id=version, vector_backend="bm25",
        published_at=manifest["published_at"], doc_count=len(catalog), chunk_count=len(chunks))))
    read_index_identity(target)
    for path in directory.iterdir():
        if b"/Users/" in path.read_bytes():
            raise ValueError(path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    build(args.snapshot, args.target)
