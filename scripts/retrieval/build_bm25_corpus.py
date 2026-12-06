#!/usr/bin/env python3
"""Build an independently selectable pure BM25 index from financial report PDFs."""

import argparse
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from financial_report_rag.ingestion.bm25_corpus import build_corpus


def parse_pages(value):
    pages = set()
    for item in value.split(","):
        match = re.fullmatch(r"([1-9]\d*)(?:\s*-\s*([1-9]\d*))?", item.strip())
        if not match:
            raise ValueError("页码须为以逗号分隔的 1-based 页或范围，例如 1,3-5")
        first = int(match[1])
        last = int(match[2]) if match[2] else first
        if last < first:
            raise ValueError("页码范围终点须不小于起点")
        pages.update(range(first, last + 1))
    return sorted(pages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--pdf", action="append", type=Path)
    inputs.add_argument("--pdf-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pages", help="单份 PDF 的 1-based 物理页，例如 1,3-5")
    parser.add_argument("--company", help="覆写公司名称")
    parser.add_argument("--prose-chunk-size", type=int, default=800)
    parser.add_argument("--table-chunk-size", type=int, default=1200)
    parser.add_argument("--tokenizer", choices=("jieba", "fallback"), default="jieba")
    args = parser.parse_args()
    sources = args.pdf or [path for path in args.pdf_dir.expanduser().rglob("*")
                           if path.is_file() and path.suffix.lower() == ".pdf"]
    if any(not source.expanduser().is_file() or source.suffix.lower() != ".pdf" for source in sources):
        parser.error("--pdf 须指定实际存在的 PDF 文件")
    started = time.perf_counter()
    try:
        identity = build_corpus(
            sources, args.output_dir, pages=parse_pages(args.pages) if args.pages else None, company=args.company,
            prose_chunk_size=args.prose_chunk_size, table_chunk_size=args.table_chunk_size, tokenizer=args.tokenizer,
            on_document=lambda report: print(json.dumps({
                key: value for key, value in report.items() if key != "indexed_pages"
            }, ensure_ascii=False), flush=True),
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({"elapsed_seconds": round(time.perf_counter() - started, 3), "identity": identity},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
