"""Inspect a candidate snapshot, native objects, graph neighbours and original PDF."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path

import pypdfium2 as pdfium

from .ingestion import CATEGORIES, SCHEMA, canonical, digest


def check_snapshot(directory):
    """Check a local receipt and all published members before use."""
    receipt = json.loads((directory / "receipt.json").read_bytes())
    if receipt["schema"] != SCHEMA or receipt["status"] != "complete":
        raise ValueError("unsupported or incomplete snapshot")
    keys = ("schema", "document_id", "pdf_sha256", "native_sha256", "native_schema",
            "parser_config_sha256", "registered_metadata", "rules_sha256")
    identity = {key: receipt[key] for key in keys}
    if hashlib.sha256(canonical(identity).encode()).hexdigest() != receipt["snapshot_id"]:
        raise ValueError("snapshot identity mismatch")
    expected = {kind + ".jsonl" for kind in CATEGORIES} | {"graph_example.json"}
    if set(receipt["outputs"]) != expected:
        raise ValueError("missing or unexpected artifact in receipt")
    for name, expected_hash in receipt["outputs"].items():
        if digest(directory / name) != expected_hash:
            raise ValueError(f"changed snapshot artifact: {name}")
    return receipt


def read_rows(directory, category):
    with (directory / (category + ".jsonl")).open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def browse(directory, page, node=None):
    receipt = check_snapshot(directory)
    for name in ("pdf", "native"):
        if digest(receipt[name + "_path"]) != receipt[name + "_sha256"]:
            raise ValueError("registered " + name + " bytes have changed")
    located = next((r for r in read_rows(directory, "pages") if r["page"] == page), None)
    if located is None:
        raise ValueError("page outside registered physical PDF")
    content = {}
    for name in ("elements", "rows", "cells", "units", "chunks"):
        content[name] = [r for r in read_rows(directory, name) if page in r["pages"]]
    ids = {r["id"] for records in content.values() for r in records}
    if node and node not in ids:
        raise ValueError("node is not located on this physical page")
    selected = {node} if node else ids
    edges = [e for e in read_rows(directory, "edges")
             if e["source"] in selected or e["target"] in selected]
    if node:
        adjacent = {n for e in edges for n in (e["source"], e["target"])} | selected
        for key, records in content.items():
            content[key] = [r for r in records if r["id"] in adjacent]
    return {"snapshot": receipt["snapshot_id"], "pdf": receipt["pdf_path"],
            "native": receipt["native_path"], "page": located, **content, "edges": edges}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--page", required=True, type=int)
    parser.add_argument("--node", help="native ID, row, unit or chunk on this page")
    parser.add_argument("--render", type=Path, help="write the original physical page as a new PNG")
    args = parser.parse_args()
    record = browse(args.snapshot, args.page, args.node)
    if args.render:
        with pdfium.PdfDocument(record["pdf"]) as pdf, closing(pdf[args.page - 1]) as page:
            with closing(page.render(scale=1.5)) as bitmap, args.render.open("xb") as output:
                bitmap.to_pil().save(output, format="PNG")
    print(json.dumps(record, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
