#!/usr/bin/env python
"""Convert a MinerU 4.x middle_json.json into project page records.

This is the MinerU parser entry point.  It imports an existing native JSON or,
with ``--run-local``, runs the verified local ``mineru-kit`` Standard tier on an
explicit page range and then imports the saved result.  Output ``pages.jsonl``
feeds the existing ``chunk_pages`` implementation; pending tables are saved in
``table_reviews.json``.

Examples:
    # 4.2.3 local Standard on physical pages 28-32 of a report
    python scripts/data/parse_mineru.py --run-local \
      --parent-pdf data/raw/report.pdf --page-range 28-32 \
      --mineru-kit /path/to/mineru-kit --mineru-home /path/to/home \
      --doc-id byd_2025_710d8b2e08e3 --out-dir work/mineru4_ingest

    # import an already saved 4.x result with its source manifest
    python scripts/data/parse_mineru.py --middle-json .../middle_json.json \
      --source-manifest .../source_manifest.json \
      --doc-id byd_2025_710d8b2e08e3 --out-dir work/mineru4_import
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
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
from financial_report_rag.parsing.mineru_source import (  # noqa: E402
    MineruSourceError,
    build_manifest,
    extract_pages,
    load_manifest,
    parse_page_range,
    require_local_parse_receipt,
    verify_manifest,
    write_manifest,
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


def _run_local(args: argparse.Namespace, output: Path) -> tuple[Path, dict]:
    """Run mineru-kit Standard on the requested parent pages and return middle_json."""
    if not args.parent_pdf:
        raise SystemExit("--run-local requires --parent-pdf")
    if not (args.page_range or args.pages):
        raise SystemExit("--run-local requires --page-range (physical parent pages)")
    pages = parse_page_range(args.page_range or args.pages)
    kit = Path(args.mineru_kit).expanduser()
    if not kit.is_file():
        raise SystemExit(f"mineru-kit not found: {kit}")
    home = Path(args.mineru_home).expanduser().resolve()
    if not (home / "config.yaml").is_file():
        raise SystemExit(f"MINERU_HOME has no config.yaml: {home}")

    # Use bytes from the parent PDF itself. Even a visually similar external
    # extract can contain different signs, hidden text or scanned pages.
    import pymupdf

    parent_pdf = Path(args.parent_pdf).expanduser().resolve()
    with pymupdf.open(parent_pdf) as document:
        full_report = pages == list(range(1, document.page_count + 1))
    native_dir = output / "native"
    native_dir.mkdir(parents=True, exist_ok=False)
    sub_pdf = parent_pdf if full_report else extract_pages(
        parent_pdf, pages, output / "source" / f"{parent_pdf.stem}_p{pages[0]}-{pages[-1]}.pdf")
    zip_path = native_dir / "result.zip"
    command = [str(kit), "parse", str(sub_pdf), "-o", str(zip_path),
               "--tier", args.tier, "--pages", f"1-{len(pages)}", "--format", "zip", "-v"]
    env = dict(os.environ)
    env.update({
        "MINERU_HOME": str(home),
        "HF_HOME": str(home / "hf"),
        "HF_HUB_DISABLE_XET": "1",
        # Local-only model source: missing weights must fail instead of downloading
        # or falling back to a remote service.
        "MINERU_MODEL_SOURCE": "local",
    })
    started = time.perf_counter()
    completed = subprocess.run(command, env=env, capture_output=True, text=True)
    elapsed = round(time.perf_counter() - started, 3)
    (native_dir / "parse.stdout.log").write_text(completed.stdout, encoding="utf-8")
    (native_dir / "parse.stderr.log").write_text(completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        raise SystemExit(f"mineru-kit parse failed ({completed.returncode}); see {native_dir / 'parse.stderr.log'}")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(native_dir / "bundle")
    middles = list((native_dir / "bundle").rglob("middle_json.json"))
    if len(middles) != 1:
        raise SystemExit("mineru-kit output must contain exactly one middle_json.json")
    middle = middles[0]
    manifest = build_manifest(sub_pdf=sub_pdf, parent_pdf=args.parent_pdf, pages=pages,
                              middle_json=middle)
    manifest["local_parse"] = {
        "command": command,
        "tier": args.tier,
        "mineru_kit": str(kit),
        "mineru_home": str(home),
        "seconds": elapsed,
        "returncode": completed.returncode,
        "model_source": "local",
        "input_origin": "parent_pdf",
    }
    return middle, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--middle-json")
    parser.add_argument("--parent-pdf", default="", help="original report PDF for a partial 4.x parse")
    parser.add_argument("--sub-pdf", default="", help="deprecated; local parsing extracts directly from --parent-pdf")
    parser.add_argument("--page-range", help="physical parent pages covered by the 4.x parse, e.g. 28-32")
    parser.add_argument("--source-manifest", type=Path,
                        help="source manifest saved by a successful --run-local parse")
    parser.add_argument("--run-local", action="store_true",
                        help="run local mineru-kit on --parent-pdf/--page-range before importing")
    parser.add_argument("--mineru-kit",
                        default=os.environ.get("MINERU_KIT", "mineru-kit"))
    parser.add_argument("--mineru-home", default=os.environ.get("MINERU_HOME", ""))
    parser.add_argument("--tier", default="standard")
    parser.add_argument("--doc-id", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--pages", help="1-based physical pages, e.g. 25-31 or 25,27,31")
    parser.add_argument("--chunks-out", help="optional chunks.jsonl to write with the project chunker")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=100)
    parser.add_argument("--strict-tables", action="store_true",
                        help="compatibility flag; pending tables are always excluded")
    args = parser.parse_args()

    output = Path(args.out_dir)
    if (output / "pages.jsonl").exists():
        raise SystemExit(f"refusing to overwrite {output / 'pages.jsonl'}")
    output.mkdir(parents=True, exist_ok=True)

    source_manifest = None
    page_map = None
    middle_path = Path(args.middle_json) if args.middle_json else None
    if args.run_local:
        if args.sub_pdf or args.source_manifest or args.middle_json:
            parser.error("--run-local extracts from --parent-pdf; omit --sub-pdf, --source-manifest and --middle-json")
        middle_path, manifest = _run_local(args, output)
        source_manifest = write_manifest(output / "source_manifest.json", manifest)
    elif args.source_manifest:
        try:
            source_manifest = load_manifest(args.source_manifest)
            require_local_parse_receipt(source_manifest)
            source_manifest = verify_manifest(source_manifest, middle_json=middle_path)
        except MineruSourceError as exc:
            parser.error(str(exc))
        middle_path = middle_path or Path(source_manifest["middle_json"])
    elif args.parent_pdf or args.sub_pdf or args.page_range:
        if args.parent_pdf and not (args.page_range or args.pages):
            parser.error("--parent-pdf requires --page-range")
        parser.error("PDF binding requires --run-local or its --source-manifest; "
                     "use --middle-json alone for preview")

    if middle_path is None:
        parser.error("Provide a MinerU 4.x --middle-json, --source-manifest, or --run-local")
    document = mineru.load_document(middle_path)
    if document.schema != "mineru4" or not document.version.startswith("4."):
        parser.error("New imports require MinerU 4.x. Reparse the original PDF with --run-local.")

    pages = parse_pages(args.pages)
    pdf = ""
    if source_manifest is not None:
        if source_manifest["middle_json_sha256"] != document.sha256:
            parser.error("middle JSON changed after source verification")
        page_map = {int(key): int(value) for key, value in source_manifest["page_map"].items()}
        pdf = source_manifest["parent_pdf"]
        pages = source_manifest["pages"]
    records, reviews = mineru.build_pages(
        document, doc_id=args.doc_id, source=pdf or str(document.path), pages=pages,
        source_pdf=pdf or None,
        page_map=page_map, source_manifest=source_manifest,
    )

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

    count = write_jsonl(output / "pages.jsonl", records)
    chunk_count = 0
    if args.chunks_out:
        chunks = list(chunk_pages(records, args.chunk_size, args.overlap))
        chunk_count = write_jsonl(Path(args.chunks_out), chunks)
    payload = mineru.manifest(
        document=document, doc_id=args.doc_id, source_pdf=pdf,
        pages=pages, records=records, reviews=reviews,
        generated_at=datetime.now(timezone.utc).isoformat(),
        page_map=page_map, source_manifest=source_manifest,
    )
    payload["strict_tables"] = True
    payload["parsed_table_count"] = len(reviews)
    payload["dropped_tables"] = sum(bool(review["reasons"]) for review in reviews)
    payload["coverage"] = {
        "pages": sorted({record["page"] for record in records}),
        "page_count": len({record["page"] for record in records}),
        "full_document": bool(source_manifest and len(records) == source_manifest["parent_page_count"]),
        "parent_pdf": source_manifest["parent_pdf"] if source_manifest else pdf,
        "parent_sha256": source_manifest["parent_sha256"] if source_manifest else payload["pdf_sha256"],
    }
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
    try:
        main()
    except MineruSourceError as exc:
        sys.exit(f"MinerU source verification failed: {exc}")
