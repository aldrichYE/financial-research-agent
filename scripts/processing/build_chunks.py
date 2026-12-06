#!/usr/bin/env python
"""Build chunk-level JSONL records from parsed pages."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

def find_project_root() -> Path:
    """从脚本位置向上查找项目根目录。"""
    for parent in Path(__file__).resolve().parents:
        if (parent / "src" / "financial_report_rag").exists():
            return parent
    raise RuntimeError("无法定位项目根目录")


ROOT = find_project_root()
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from financial_report_rag.processing.chunker import chunk_pages  # noqa: E402
from financial_report_rag.utils import read_jsonl, write_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/processed/pages/pages.jsonl")
    parser.add_argument("--output", default="data/processed/chunks/chunks.jsonl")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=100)
    parser.add_argument("--table-strategy", choices=["legacy", "native_facts"], default="legacy")
    parser.add_argument("--native-manifest", type=Path)
    parser.add_argument("--base-chunks", type=Path, help="An existing accepted corpus to retain unchanged")
    parser.add_argument("--include-native-prose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = ROOT / args.input
    output_path = ROOT / args.output

    if args.table_strategy == "native_facts":
        if not args.native_manifest:
            raise SystemExit("native_facts requires --native-manifest")
        from financial_report_rag.processing.table_pipeline import ingest_manifest
        result = ingest_manifest(args.native_manifest,
                                 base_chunks=read_jsonl(args.base_chunks) if args.base_chunks else (),
                                 include_prose=args.include_native_prose or not args.base_chunks,
                                 chunk_size=args.chunk_size, overlap=args.overlap)
        chunks = result["chunks"]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            raise FileExistsError(output_path)
        for name, value in (("facts.json", result["facts"]), ("table_reviews.json", result["reviews"]),
                            ("evidence_manifest.json", result["manifest"])):
            with (output_path.parent / name).open("x", encoding="utf-8") as handle:
                json.dump(value, handle, ensure_ascii=False, indent=2)
    else:
        pages = read_jsonl(input_path)
        chunks = chunk_pages(pages, args.chunk_size, args.overlap)
    count = write_jsonl(output_path, chunks)
    print(f"chunks: {count}")
    print(f"output: {output_path}")


if __name__ == "__main__":
    main()
