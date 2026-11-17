"""Merge a page-range MinerU result into an existing middle.json.

Used when a document already has a partial parse and only the missing page
range is generated again.  Pages are keyed by their zero-based ``page_idx``;
an overlapping page from the new result replaces the old one.  Export metadata
keeps both source versions instead of silently claiming a single parse.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path


class MergeError(ValueError):
    pass


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def merge_middle(base: dict, extra: dict, *, start_page: int | None = None) -> dict:
    """Return a merged middle.json; ``start_page`` is 1-based."""
    base_pages = base.get("pdf_info")
    extra_pages = extra.get("pdf_info")
    if not isinstance(base_pages, list) or not base_pages:
        raise MergeError("base middle.json has no pdf_info")
    if not isinstance(extra_pages, list) or not extra_pages:
        raise MergeError("extra middle.json has no pdf_info")

    extra = copy.deepcopy(extra)
    first = extra["pdf_info"][0].get("page_idx")
    if not isinstance(first, int):
        raise MergeError("extra middle.json has no page_idx on its first page")
    if start_page is None:
        if first >= len(base_pages):
            offset = 0
        else:
            offset = len(base_pages) - first
    else:
        offset = (start_page - 1) - first
    for page in extra["pdf_info"]:
        if isinstance(page.get("page_idx"), int):
            page["page_idx"] += offset

    by_index = {page["page_idx"]: page for page in copy.deepcopy(base_pages)}
    for page in extra["pdf_info"]:
        by_index[page["page_idx"]] = page
    indices = sorted(by_index)
    if indices != list(range(len(indices))):
        raise MergeError(f"merged pages are not contiguous: {indices[:3]}...{indices[-3:]}")
    if len(indices) < max(len(base_pages), len(extra["pdf_info"])):
        raise MergeError("merged page count shrank")

    merged = {key: copy.deepcopy(value) for key, value in base.items() if key != "pdf_info"}
    merged["pdf_info"] = [by_index[index] for index in indices]
    merged["_merge"] = {
        "base_version": base.get("_version_name"),
        "extra_version": extra.get("_version_name"),
        "base_pages": len(base_pages),
        "extra_pages": len(extra["pdf_info"]),
        "offset": offset,
        "page_count": len(indices),
    }
    return merged


def merge_files(base_path: str | Path, extra_path: str | Path, output_path: str | Path,
                *, start_page: int | None = None) -> dict:
    base_path, extra_path, output_path = Path(base_path), Path(extra_path), Path(output_path)
    base = json.loads(base_path.read_text(encoding="utf-8"))
    extra = json.loads(extra_path.read_text(encoding="utf-8"))
    merged = merge_middle(base, extra, start_page=start_page)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
    return {
        "base": str(base_path.resolve()),
        "base_sha256": _sha256(base_path),
        "extra": str(extra_path.resolve()),
        "extra_sha256": _sha256(extra_path),
        "output": str(output_path.resolve()),
        "output_sha256": _sha256(output_path),
        "page_count": len(merged["pdf_info"]),
        "merge": merged["_merge"],
    }
