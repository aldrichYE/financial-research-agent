"""Bind MinerU results to the source PDF and the pages requested from it."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re


RECEIPT_SCHEMA = "financial.mineru_api_receipt.v2"


class MineruReceiptError(ValueError):
    """The parsing receipt cannot establish the result's source identity."""


def requested_pages(page_ranges: str | None, extract_pages: str | None, pdf_pages: int) -> list[int]:
    """Return the exact 1-based source pages, rejecting ambiguous requests."""
    if page_ranges is None and extract_pages is None:
        return list(range(1, pdf_pages + 1))
    if page_ranges is not None and extract_pages is not None:
        raise MineruReceiptError("Specify either --page-ranges or --extract-pages")

    selection = extract_pages if extract_pages is not None else page_ranges
    result = []
    for item in selection.split(","):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", item.strip())
        if not match:
            raise MineruReceiptError(f"Invalid page selection: {selection}")
        first = int(match[1])
        last = int(match[2] or match[1])
        if not 1 <= first <= last <= pdf_pages or (result and first <= result[-1]):
            raise MineruReceiptError(f"Page selection must be ordered, distinct and within 1-{pdf_pages}")
        result.extend(range(first, last + 1))
    if extract_pages is not None and "," in selection:
        raise MineruReceiptError("--extract-pages requires one contiguous range")
    return result


def read_middle(content: bytes, physical_pages: list[int], *, allow_physical_indices: bool) -> dict:
    """Validate page identity on the same bytes used for the receipt hash."""
    try:
        result = json.loads(content)
        indices = [page["page_idx"] for page in result["pdf_info"]]
    except (TypeError, KeyError, ValueError) as error:
        raise MineruReceiptError("Invalid MinerU middle JSON or missing page_idx") from error
    allowed = [list(range(len(physical_pages)))]
    if allow_physical_indices:
        allowed.append([page - 1 for page in physical_pages])
    if any(type(index) is not int for index in indices) or indices not in allowed:
        raise MineruReceiptError("MinerU middle JSON page indices do not match the requested physical pages")
    return result


def find_receipt(middle_path: str | Path) -> Path:
    path = Path(middle_path)
    candidates = (path.with_name(path.name + ".receipt.json"),
                  path.with_name("api_receipt.json"), path.with_name("receipt.json"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise MineruReceiptError(f"No receipt found for {path}")


def verify_receipt(middle_path: str | Path, receipt_path: str | Path, *, pdf_sha256: str, pdf_pages: int,
                   require_full: bool = False, middle_bytes: bytes | None = None) -> dict:
    """Check a current receipt against the supplied PDF identity and result bytes."""
    try:
        receipt = json.loads(Path(receipt_path).read_bytes())
        content = middle_bytes if middle_bytes is not None else Path(middle_path).read_bytes()
    except (OSError, ValueError) as error:
        raise MineruReceiptError(f"Cannot read receipt or middle JSON: {error}") from error
    if not isinstance(receipt, dict) or receipt.get("schema") != RECEIPT_SCHEMA:
        raise MineruReceiptError(f"Unsupported receipt schema in {receipt_path}")
    if receipt.get("pdf_sha256") != pdf_sha256 or receipt.get("pdf_pages") != pdf_pages:
        raise MineruReceiptError(f"Receipt PDF identity does not match the requested PDF: {receipt_path}")
    if receipt.get("middle_json_sha256") != sha256(content).hexdigest():
        raise MineruReceiptError(f"Receipt middle JSON hash does not match the file: {middle_path}")
    for key in ("model_version", "language"):
        if not isinstance(receipt.get(key), str) or not receipt[key].strip():
            raise MineruReceiptError(f"Receipt lacks {key}: {receipt_path}")
    page_ranges, extract_pages = receipt.get("page_ranges"), receipt.get("extract_pages")
    if any(value is not None and not isinstance(value, str) for value in (page_ranges, extract_pages)):
        raise MineruReceiptError(f"Receipt has invalid page selection: {receipt_path}")
    physical = requested_pages(page_ranges, extract_pages, pdf_pages)
    declared = receipt.get("physical_pages")
    count = receipt.get("middle_page_count")
    if (not isinstance(declared, list) or any(type(page) is not int for page in declared)
            or declared != physical or type(count) is not int or count != len(physical)
            or receipt.get("complete_for_request") is not True):
        raise MineruReceiptError(f"Receipt does not describe a complete result for the page selection: {receipt_path}")
    if require_full and (page_ranges is not None or extract_pages is not None):
        raise MineruReceiptError(f"Full PDF receipt required; received a partial request: {receipt_path}")
    read_middle(content, physical, allow_physical_indices=page_ranges is not None)
    return receipt
