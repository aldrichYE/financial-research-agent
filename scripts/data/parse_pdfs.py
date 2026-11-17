#!/usr/bin/env python
"""Parse PDFs into page-level JSONL records."""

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

from financial_report_rag.data.manifest import load_documents  # noqa: E402
from financial_report_rag.utils import write_jsonl  # noqa: E402


def write_native_pages(path: Path, pages) -> int:
    """Publish new native page records without replacing earlier parse results."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("x", encoding="utf-8") as handle:
        for page in pages:
            handle.write(json.dumps(page, ensure_ascii=False) + "\n")
            count += 1
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="docs/data_collection/pdf_manifest.csv")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--output", default="data/processed/pages/pages.jsonl")
    parser.add_argument("--limit", type=int, default=0, help="Parse only the first N documents.")
    parser.add_argument("--parser", choices=["legacy", "docling"], default="legacy")
    parser.add_argument("--native-manifest", type=Path, help="Read a previously registered native parse, rechecking the PDF identity")
    parser.add_argument("--native-output-dir", type=Path)
    parser.add_argument("--docling-artifacts", type=Path)
    parser.add_argument("--tokenizer-path", type=Path)
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Only parse PDFs listed in the manifest.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = ROOT / args.manifest
    raw_dir = ROOT / args.raw_dir
    output_path = ROOT / args.output

    if (args.native_manifest or args.parser == "docling") and output_path.exists():
        raise FileExistsError(output_path)

    if args.native_manifest:
        from financial_report_rag.processing.table_pipeline import load_manifest, native_pages
        manifest = load_manifest(args.native_manifest)
        count = write_native_pages(output_path, (page for record in manifest["documents"] for page in native_pages(record)))
        print(f"native cached pages: {count}; PDF and native JSON identities verified")
        return

    records = load_documents(
        manifest_path=manifest_path,
        raw_dir=raw_dir,
        project_root=ROOT,
        include_unlisted=not args.manifest_only,
    )
    if args.limit:
        records = records[: args.limit]

    print(f"documents: {len(records)}")
    for record in records:
        print(f"parse: {record.doc_id} -> {record.file_path}")

    if args.parser == "docling":
        if not all((args.native_output_dir, args.docling_artifacts, args.tokenizer_path)):
            raise SystemExit("docling requires --native-output-dir --docling-artifacts --tokenizer-path")
        from financial_report_rag.parsing.docling_parser import parse_native_pdf
        from financial_report_rag.processing.table_pipeline import native_pages
        args.native_output_dir.mkdir(parents=True, exist_ok=True)
        for target in [args.native_output_dir / "native_manifest.json"] + [
                args.native_output_dir / f"{record.doc_id}.json" for record in records]:
            if target.exists():
                raise FileExistsError(target)
        native_records = [parse_native_pdf(ROOT / record.file_path, args.native_output_dir / f"{record.doc_id}.json",
                                          record.doc_id, artifacts_path=args.docling_artifacts,
                                          company=record.extra.get("company", "").strip()) for record in records]
        with (args.native_output_dir / "native_manifest.json").open("x", encoding="utf-8") as handle:
            json.dump({"schema": "financial.native_ingestion.v1", "documents": native_records,
                       "associations": {}, "tokenizer_path": str(args.tokenizer_path.resolve()),
                       "max_tokens": 512, "semantic_review_status": "needs_review",
                       "source_association_policy": "No semantic associations are approved by parsing"},
                      handle, ensure_ascii=False, indent=2)
        count = write_native_pages(output_path, (page for record in native_records for page in native_pages(record)))
    else:
        from financial_report_rag.parsing.pdf_parser import parse_documents
        count = write_jsonl(output_path, parse_documents(records, ROOT))
    print(f"pages: {count}")
    print(f"output: {output_path}")


if __name__ == "__main__":
    main()
