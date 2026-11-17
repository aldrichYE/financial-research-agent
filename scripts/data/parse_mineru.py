#!/usr/bin/env python
"""Convert a saved MinerU middle.json into project page records.

This is the MinerU parser entry point. Its output ``pages.jsonl`` can be
consumed by the existing ``build_chunks.py`` or chunked here with the same
implementation. Pending tables are saved in the review receipt.

Example:
    python scripts/data/parse_mineru.py \
      --middle-json /path/MinerU.json \
      --pdf data/raw/byd_2025_annual.pdf \
      --receipt /path/MinerU.json.receipt.json \
      --doc-id byd_2025_mineru \
      --pages 25-31 \
      --out-dir work/mineru_ingest
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

def find_project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "src" / "financial_report_rag").exists():
            return parent
    raise RuntimeError("无法定位项目根目录")


ROOT = find_project_root()
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from financial_report_rag.parsing import mineru  # noqa: E402
from financial_report_rag.parsing.mineru_receipt import (  # noqa: E402
    MineruReceiptError,
    find_receipt,
    verify_receipt,
)
from financial_report_rag.processing.chunker import chunk_pages  # noqa: E402
from financial_report_rag.utils import write_jsonl  # noqa: E402


def parse_pages(value: str | None) -> list[int] | None:
    if not value:
        return None
    pages: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-", 1)
            pages.update(range(int(start), int(end) + 1))
        elif part:
            pages.add(int(part))
    return sorted(pages)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--middle-json", required=True)
    parser.add_argument("--pdf", default="")
    parser.add_argument("--receipt", type=Path,
                        help="Verified full-PDF receipt; defaults to a receipt next to middle.json")
    parser.add_argument("--doc-id", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--pages", help="1-based physical pages, e.g. 25-31 or 25,27,31")
    parser.add_argument("--chunks-out", help="optional chunks.jsonl to write with the project chunker")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=100)
    parser.add_argument("--strict-tables", action="store_true",
                        help="compatibility flag; pending tables are always excluded")
    args = parser.parse_args()

    if args.receipt and not args.pdf:
        parser.error("--receipt requires --pdf")
    output = Path(args.out_dir)
    if (output / "pages.jsonl").exists():
        raise SystemExit(f"refusing to overwrite {output / 'pages.jsonl'}")

    pdf = str(Path(args.pdf).resolve(strict=True)) if args.pdf else ""
    receipt = None
    if pdf:
        import pymupdf

        with pymupdf.open(pdf) as source:
            pdf_pages = source.page_count
        middle = Path(args.middle_json)
        try:
            receipt_path = args.receipt or find_receipt(middle)
            receipt = verify_receipt(middle, receipt_path, pdf_sha256=mineru.file_sha256(pdf),
                                     pdf_pages=pdf_pages, require_full=True)
        except MineruReceiptError as exc:
            parser.error(f"MinerU source receipt verification failed: {exc}")

    document = mineru.load_document(args.middle_json)
    if receipt and receipt["middle_json_sha256"] != document.sha256:
        parser.error("middle.json changed after receipt verification")
    pages = parse_pages(args.pages)
    records, reviews = mineru.build_pages(
        document, doc_id=args.doc_id, source=pdf or str(document.path), pages=pages, source_pdf=pdf or None,
        metadata={"mineru_pdf_sha256": receipt["pdf_sha256"]} if receipt else None,
    )
    if receipt and receipt["pdf_sha256"] != mineru.file_sha256(pdf):
        parser.error("PDF changed after receipt verification")

    reviews_by_id = {review["table_id"]: review for review in reviews}
    for record in records:
        kept = []
        for table in record["tables"]:
            reasons = mineru.index_review_reasons(table)
            review = reviews_by_id[table["table_id"]]
            review.update(reasons=reasons, index_status="needs_review" if reasons else "eligible")
            if not reasons:
                kept.append(table)
        record["tables"] = kept

    output.mkdir(parents=True, exist_ok=True)
    count = write_jsonl(output / "pages.jsonl", records)
    chunk_count = 0
    if args.chunks_out:
        chunks = list(chunk_pages(records, args.chunk_size, args.overlap))
        chunk_count = write_jsonl(Path(args.chunks_out), chunks)
    payload = mineru.manifest(
        document=document, doc_id=args.doc_id, source_pdf=pdf,
        pages=pages, records=records, reviews=reviews,
        generated_at=datetime.now(timezone.utc).isoformat(),
    )
    payload["strict_tables"] = True
    payload["parsed_table_count"] = len(reviews)
    payload["dropped_tables"] = sum(bool(review["reasons"]) for review in reviews)
    if args.chunks_out:
        payload["chunks"] = str(Path(args.chunks_out).resolve())
        payload["chunk_count"] = chunk_count
    (output / "mineru_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "table_reviews.json").write_text(
        json.dumps(reviews, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"pages: {count}")
    print(f"tables: {sum(len(record['tables']) for record in records)}")
    print(f"reviews: {sum(1 for review in reviews if review['reasons'])}")
    if args.chunks_out:
        print(f"chunks: {chunk_count}")
    print(f"output: {output}")


if __name__ == "__main__":
    main()
