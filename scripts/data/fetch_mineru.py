#!/usr/bin/env python
"""Fetch a parsed PDF through the MinerU cloud API, with a content-addressed cache.

Requires ``MINERU_API_TOKEN`` for uploads. Existing results are reused only
when their receipt verifies the PDF, requested pages, model, language and
result bytes. ``--force`` explicitly regenerates the result.

Examples:
    # full document (cache hit skips the API)
    MINERU_API_TOKEN=*** python scripts/data/fetch_mineru.py \
      --pdf data/raw/byd_2024_annual.pdf --out-dir work/mineru_api/byd_2024

    # this account rejects PDFs over 200 pages: extract only the missing tail,
    # then merge it back into the existing partial middle.json
    MINERU_API_TOKEN=*** python scripts/data/fetch_mineru.py \
      --pdf data/raw/byd_2025_annual.pdf --out-dir work/mineru_api/byd_2025_tail \
      --extract-pages 201-268 --merge-into /path/to/existing/middle.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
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

from financial_report_rag.parsing.mineru_api import MineruApiClient  # noqa: E402
from financial_report_rag.parsing.mineru_merge import merge_middle  # noqa: E402
from financial_report_rag.parsing.mineru_receipt import (  # noqa: E402
    RECEIPT_SCHEMA,
    MineruReceiptError,
    find_receipt,
    read_middle,
    requested_pages,
    verify_receipt,
)

DEFAULT_CACHE = ROOT / "data" / "processed" / "mineru_cache"


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def pdf_page_count(path: Path) -> int:
    try:
        import pymupdf
    except ImportError:  # older local environments
        import fitz as pymupdf
    with pymupdf.open(path) as document:
        return document.page_count


def _extract_pdf(source: Path, destination: Path, start: int, end: int) -> None:
    try:
        import pymupdf
    except ImportError:  # older local environments
        import fitz as pymupdf
    with pymupdf.open(source) as document:
        if not 1 <= start <= end <= document.page_count:
            raise SystemExit(f"invalid page range {start}-{end} for {document.page_count} pages")
        extracted = pymupdf.open()
        extracted.insert_pdf(document, from_page=start - 1, to_page=end - 1)
        extracted.save(destination, garbage=4, deflate=True)
        extracted.close()


def cache_key(pdf_sha: str, model_version: str, language: str,
              page_ranges: str | None, extract_pages: str | None) -> str:
    selection = ("pages-" + page_ranges.replace(",", "_") if page_ranges else extract_pages) or "full"
    language_suffix = "" if language == "ch" else "__lang_" + hashlib.sha256(language.encode()).hexdigest()[:16]
    return f"{pdf_sha}__{model_version}__{selection}{language_suffix}"


def make_receipt(content: bytes, source: dict, request: dict, physical_pages: list[int], **extra) -> dict:
    read_middle(content, physical_pages, allow_physical_indices=request["page_ranges"] is not None)
    return {
        "schema": RECEIPT_SCHEMA,
        **source,
        **request,
        "middle_json_sha256": hashlib.sha256(content).hexdigest(),
        "middle_page_count": len(physical_pages),
        "physical_pages": physical_pages,
        "complete_for_request": True,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        **extra,
    }


def atomic_write(path: Path, content: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".mineru-", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(content)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def store_result(middle: Path, receipt_path: Path, content: bytes, receipt: dict) -> None:
    middle.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(middle, content)
    payload = {**receipt, "middle_json": str(middle.resolve())}
    atomic_write(receipt_path, json.dumps(payload, ensure_ascii=False, indent=2).encode())


def load_verified(middle: Path, receipt_path: Path, source: dict, request: dict | None = None) -> tuple[bytes, dict]:
    try:
        content = middle.read_bytes()
        receipt = verify_receipt(middle, receipt_path, pdf_sha256=source["pdf_sha256"],
                                 pdf_pages=source["pdf_pages"], middle_bytes=content)
        if request is not None and any(receipt.get(key) != value for key, value in request.items()):
            raise MineruReceiptError(f"Receipt model, language or page selection differs: {receipt_path}")
    except (OSError, MineruReceiptError) as error:
        raise SystemExit(f"Cannot verify MinerU receipt: {error}. Choose a fresh location or regenerate with --force.") from error
    return content, receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-version", default="vlm", choices=["pipeline", "vlm"])
    parser.add_argument("--language", default="ch")
    parser.add_argument("--data-id", default="")
    parser.add_argument("--page-ranges", default=None, help="MinerU page_ranges, e.g. 201-268")
    parser.add_argument("--extract-pages", default=None,
                        help="extract this 1-based page range into a <=200-page upload PDF, e.g. 201-268")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    parser.add_argument("--force", action="store_true", help="ignore cache and existing output")
    parser.add_argument("--merge-into", default=None, help="existing middle.json to merge the range into")
    parser.add_argument("--merge-output", default=None)
    parser.add_argument("--merge-receipt", type=Path, help="Explicit verified receipt for the merge base")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--interval", type=float, default=5)
    args = parser.parse_args()

    pdf = Path(args.pdf).resolve()
    output = Path(args.out_dir).resolve()
    page_count = pdf_page_count(pdf)
    source = {"pdf": str(pdf), "pdf_sha256": sha256(pdf), "pdf_pages": page_count}
    request = {
        "page_ranges": ",".join(part.strip() for part in args.page_ranges.split(",")) if args.page_ranges else None,
        "extract_pages": args.extract_pages.strip() if args.extract_pages else None,
        "model_version": args.model_version,
        "language": args.language,
    }
    try:
        physical_pages = requested_pages(request["page_ranges"], request["extract_pages"], page_count)
    except MineruReceiptError as error:
        parser.error(str(error))
    if not request["language"].strip():
        parser.error("--language must not be empty")
    key = cache_key(source["pdf_sha256"], args.model_version, args.language,
                    request["page_ranges"], request["extract_pages"])
    cache_dir = Path(args.cache_dir).resolve()
    cached = cache_dir / key / "middle.json"
    target = output / "middle.json"
    target_receipt = output / "api_receipt.json"

    base_content, base_receipt, merge_output, merge_receipt = None, None, None, None
    if args.merge_into:
        if (request["page_ranges"] is None and request["extract_pages"] is None
                or physical_pages != list(range(physical_pages[0], physical_pages[-1] + 1))):
            parser.error("--merge-into requires one explicit contiguous range")
        base = Path(args.merge_into).resolve()
        merge_output = Path(args.merge_output).resolve() if args.merge_output else output / "middle_merged.json"
        merge_receipt = merge_output.with_name(merge_output.name + ".receipt.json")
        if (base == target or merge_output in (base, target, target_receipt)
                or merge_receipt in (base, target, target_receipt)):
            parser.error("Merge base, extracted result and merged output must have distinct paths")
        try:
            base_receipt_path = args.merge_receipt or find_receipt(base)
        except MineruReceiptError as error:
            parser.error(str(error))
        base_content, base_receipt = load_verified(base, base_receipt_path, source)
        base_pages = base_receipt["physical_pages"]
        if base_pages != list(range(1, len(base_pages) + 1)) or physical_pages[0] > base_pages[-1] + 1:
            parser.error("The merge base must be a verified prefix and the added range cannot leave gaps")
    elif args.merge_output or args.merge_receipt:
        parser.error("--merge-output and --merge-receipt require --merge-into")

    if target.exists() and not args.force:
        content, receipt = load_verified(target, target_receipt, source, request)
        print(f"Verified existing output: {target}")
    elif cached.exists() and not args.force:
        content, receipt = load_verified(cached, cached.with_name("receipt.json"), source, request)
        store_result(target, target_receipt, content, {**receipt, "cache_hit": True})
        print(f"Verified cache hit: {cached}")
    else:
        upload_pages = len(physical_pages) if request["extract_pages"] else page_count
        if upload_pages > 200:
            parser.error(
                f"{pdf.name} has {upload_pages} pages for this upload; the MinerU account rejects files over "
                "200 pages. Use --extract-pages and --merge-into."
            )
        # An isolated download directory prevents a previous result from being selected on rerun.
        with tempfile.TemporaryDirectory(prefix="mineru-fetch-") as attempt:
            attempt = Path(attempt)
            upload = pdf
            if request["extract_pages"]:
                upload = attempt / f"source_pages_{physical_pages[0]}-{physical_pages[-1]}.pdf"
                _extract_pdf(pdf, upload, physical_pages[0], physical_pages[-1])
            client = MineruApiClient()
            batch_id = client.submit_file(upload, model_version=args.model_version, language=args.language,
                                          data_id=args.data_id or pdf.stem, page_ranges=request["page_ranges"])
            results = client.wait(batch_id, timeout=args.timeout, interval=args.interval)
            done = [item for item in results if item.state == "done" and item.full_zip_url]
            if len(done) != 1:
                raise SystemExit("Expected exactly one completed result in the single-file batch")
            content = client.download(done[0].full_zip_url, attempt / "result").read_bytes()
        if sha256(pdf) != source["pdf_sha256"]:
            raise SystemExit("The source PDF changed while MinerU was processing it")
        try:
            receipt = make_receipt(content, source, request, physical_pages, batch_id=batch_id, cache_hit=False)
        except MineruReceiptError as error:
            parser.error(str(error))
        store_result(cached, cached.with_name("receipt.json"), content, receipt)
        store_result(target, target_receipt, content, receipt)
        print(f"Fetched verified result: {target}")

    if base_content is not None:
        merged = merge_middle(json.loads(base_content), json.loads(content), start_page=physical_pages[0])
        combined_pages = list(range(1, len(merged["pdf_info"]) + 1))
        combined_bytes = json.dumps(merged, ensure_ascii=False).encode()
        full = len(combined_pages) == page_count
        same_settings = all(base_receipt[key] == request[key] for key in ("model_version", "language"))
        combined_request = {
            "model_version": args.model_version if base_receipt["model_version"] == args.model_version else "mixed",
            "language": args.language if base_receipt["language"] == args.language else "mixed",
            "page_ranges": None if full else f"1-{len(combined_pages)}",
            "extract_pages": None,
        }
        combined = make_receipt(
            combined_bytes, source, combined_request, combined_pages, cache_hit=False,
            merged_from=[
                {"middle_json_sha256": part["middle_json_sha256"], "physical_pages": part["physical_pages"],
                 "model_version": part["model_version"], "language": part["language"]}
                for part in (base_receipt, receipt)
            ],
        )
        if merge_output.exists() and not args.force and merge_output.read_bytes() != combined_bytes:
            raise SystemExit("Merged output already contains a different result; choose a fresh location or use --force")
        store_result(merge_output, merge_receipt, combined_bytes, combined)
        # A complete mixed-model result can be used explicitly but does not satisfy a single-model request.
        if full and same_settings:
            full_key = cache_key(source["pdf_sha256"], args.model_version, args.language, None, None)
            full_middle = cache_dir / full_key / "middle.json"
            if not full_middle.exists() or args.force:
                store_result(full_middle, full_middle.with_name("receipt.json"), combined_bytes, combined)
        print(f"Verified merge: {merge_output} ({len(combined_pages)} pages)")

    print(f"pages: {len(physical_pages)}/{len(physical_pages)}")
    print(f"sha256: {receipt['middle_json_sha256']}")


if __name__ == "__main__":
    main()
