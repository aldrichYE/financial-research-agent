"""Source identity and page mapping for partial MinerU parses.

A five-page parse of a 268-page annual report may only be used as evidence for
those five physical pages.  This module builds and verifies the binding between
the parsed sub-PDF, the original report PDF, the explicit page map and the
saved native middle JSON.  It never guesses a page offset: the map is written
down and re-checked on import.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from . import mineru4

SCHEMA = "financial.mineru_source.v1"


class MineruSourceError(RuntimeError):
    """Raised when a partial parse cannot be bound to its source PDF."""


def file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def parse_page_range(value: str) -> list[int]:
    """Parse ``28-32`` / ``28,29,31`` into ascending physical pages."""
    pages: list[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            pages.extend(range(int(start), int(end) + 1))
        else:
            pages.append(int(part))
    if not pages or pages[0] < 1 or pages != sorted(set(pages)):
        raise MineruSourceError(f"page range must be ascending and unique: {value}")
    return pages


def _identity_text(text: str) -> str:
    """Keep letters/digits only: extraction can remap symbol glyphs, text cannot change."""
    return "".join(ch for ch in text if unicodedata.category(ch)[0] in ("L", "N"))


def _page_texts(pdf_path: Path) -> list[str]:
    import pymupdf

    with pymupdf.open(pdf_path) as document:
        return [_identity_text(page.get_text("text")) for page in document]


def _page_count(path: Path) -> int:
    import pymupdf

    with pymupdf.open(path) as document:
        return document.page_count


def _validate_page_binding(middle_json: Path, pages: list[int], sub_count: int,
                           parent_count: int) -> None:
    if not pages or pages[0] < 1 or pages[-1] > parent_count or pages != sorted(set(pages)):
        raise MineruSourceError("page map must contain ordered, unique physical parent pages")
    if len(pages) != sub_count:
        raise MineruSourceError("page map length differs from the sub-PDF page count")
    try:
        document = mineru4.load_document(middle_json)
    except (OSError, ValueError) as exc:
        raise MineruSourceError(f"invalid source middle JSON: {exc}") from exc
    if not document.version.startswith("4.") or document.page_count != sub_count:
        raise MineruSourceError("MinerU 4.x middle JSON page count must equal the sub-PDF page count")


def require_local_parse_receipt(manifest: dict) -> None:
    """Only reuse source manifests recorded by the local parse entry point."""
    receipt = manifest.get("local_parse") or {}
    command = receipt.get("command") or []
    if (receipt.get("input_origin") != "parent_pdf" or receipt.get("model_source") != "local"
            or receipt.get("returncode") != 0
            or len(command) < 3 or command[1] != "parse"
            or Path(command[2]).resolve() != Path(manifest["sub_pdf"]).resolve()):
        raise MineruSourceError("source-manifest must come from a successful --run-local parse")


def build_manifest(*, sub_pdf: str | Path, parent_pdf: str | Path, pages: list[int],
                   middle_json: str | Path, generated_at: str | None = None) -> dict:
    """Bind a sub-PDF covering ``pages`` of ``parent_pdf`` to a saved middle JSON."""
    sub_pdf, parent_pdf = Path(sub_pdf).resolve(), Path(parent_pdf).resolve()
    middle_json = Path(middle_json).resolve()
    if not sub_pdf.is_file():
        raise MineruSourceError(f"sub-PDF not found: {sub_pdf}")
    if not parent_pdf.is_file():
        raise MineruSourceError(f"parent PDF not found: {parent_pdf}")
    sub_count, parent_count = _page_count(sub_pdf), _page_count(parent_pdf)
    _validate_page_binding(middle_json, pages, sub_count, parent_count)
    sub_texts, parent_texts = _page_texts(sub_pdf), _page_texts(parent_pdf)
    for index, physical in enumerate(pages, start=1):
        if sub_texts[index - 1] != parent_texts[physical - 1]:
            raise MineruSourceError(
                f"sub-PDF page {index} is not parent page {physical}; refusing a silent page offset")
    payload = {
        "schema": SCHEMA,
        "sub_pdf": str(sub_pdf),
        "sub_sha256": file_sha256(sub_pdf),
        "sub_page_count": sub_count,
        "parent_pdf": str(parent_pdf),
        "parent_sha256": file_sha256(parent_pdf),
        "parent_page_count": parent_count,
        "pages": pages,
        "page_map": {str(index): physical for index, physical in enumerate(pages, start=1)},
        "middle_json": str(middle_json),
        "middle_json_sha256": file_sha256(middle_json),
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(),
    }
    return payload


def write_manifest(path: str | Path, payload: dict) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    payload = dict(payload)
    payload["path"] = str(path.resolve())
    payload["manifest_sha256"] = file_sha256(path)
    return payload


def load_manifest(path: str | Path) -> dict:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != SCHEMA:
        raise MineruSourceError(f"unsupported source manifest schema: {payload.get('schema')}")
    payload["path"] = str(path.resolve())
    payload["manifest_sha256"] = file_sha256(path)
    return payload


def verify_manifest(manifest: dict, *, middle_json: str | Path | None = None) -> dict:
    """Re-check hashes, page map and page identity before using a saved parse."""
    if manifest.get("schema") != SCHEMA:
        raise MineruSourceError("unsupported source manifest")
    sub_pdf, parent_pdf = Path(manifest["sub_pdf"]), Path(manifest["parent_pdf"])
    pages = [int(value) for value in manifest["pages"]]
    mapping = {int(key): int(value) for key, value in manifest["page_map"].items()}
    if sorted(mapping) != list(range(1, len(pages) + 1)):
        raise MineruSourceError("page map keys must be 1..N")
    if [mapping[key] for key in sorted(mapping)] != pages:
        raise MineruSourceError("page map order differs from pages")
    if not sub_pdf.is_file() or not parent_pdf.is_file():
        raise MineruSourceError("source PDFs referenced by the manifest are missing")
    if file_sha256(sub_pdf) != manifest["sub_sha256"]:
        raise MineruSourceError("sub-PDF changed after the source manifest")
    if file_sha256(parent_pdf) != manifest["parent_sha256"]:
        raise MineruSourceError("parent PDF changed after the source manifest")
    middle_json = Path(middle_json or manifest["middle_json"])
    if file_sha256(middle_json) != manifest["middle_json_sha256"]:
        raise MineruSourceError("middle JSON changed after the source manifest")
    _validate_page_binding(middle_json, pages, _page_count(sub_pdf), _page_count(parent_pdf))
    sub_texts, parent_texts = _page_texts(sub_pdf), _page_texts(parent_pdf)
    for index, physical in enumerate(pages, start=1):
        if sub_texts[index - 1] != parent_texts[physical - 1]:
            raise MineruSourceError(f"sub-PDF page {index} no longer matches parent page {physical}")
    return manifest


def extract_pages(parent_pdf: str | Path, pages: list[int], output: str | Path) -> Path:
    """Copy exactly ``pages`` from the parent report into a fresh sub-PDF."""
    import pymupdf

    parent_pdf, output = Path(parent_pdf).resolve(), Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(parent_pdf) as source:
        if max(pages) > source.page_count:
            raise MineruSourceError("page range exceeds the parent PDF")
        extract = pymupdf.open()
        for number in pages:
            extract.insert_pdf(source, from_page=number - 1, to_page=number - 1)
        extract.save(output, garbage=4, deflate=True)
        extract.close()
    return output


def identity_pages(page_count: int) -> list[int]:
    return list(range(1, page_count + 1))


_PAGE_RANGE_RE = re.compile(r"^\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*$")


def require_page_range(value: str) -> str:
    if not _PAGE_RANGE_RE.match(value.strip()):
        raise MineruSourceError(f"invalid page range: {value}")
    return value.strip()


def page_coordinates(pdf_path: str | Path) -> dict:
    """Describe every physical page the same way the native source registry does."""
    import pymupdf

    coordinates = {}
    with pymupdf.open(pdf_path) as document:
        for number, page in enumerate(document, start=1):
            width = round(float(page.rect.width), 4)
            height = round(float(page.rect.height), 4)
            coordinates[str(number)] = {
                "pdf_size_points": [width, height],
                "native_page_size": [width, height],
                "rotation_degrees_from_pdf": int(page.rotation),
                "coordinate_units": "pdf_points_size_matched",
                "precision": "pdf page geometry read by PyMuPDF; no additional accuracy claim",
            }
    return coordinates


SOURCE_REGISTRY_SCHEMA = "financial.mineru_sources.v1"


def new_source_registry() -> dict:
    return {"schema": SOURCE_REGISTRY_SCHEMA, "documents": []}


def append_source(registry: dict, *, doc_id: str, pdf_path: str | Path,
                  middle_json: str | Path, source_manifest: str | Path | None = None,
                  company: str = "", split: str = "", report_year: int | None = None,
                  document_version: str = "") -> dict:
    """Register a MinerU-only source PDF next to (not inside) the native registry.

    The document must already own chunks in the base corpus.  The record carries
    only identity and page geometry; it never claims Docling objects.
    """
    if registry.get("schema") != SOURCE_REGISTRY_SCHEMA:
        raise MineruSourceError("unsupported MinerU source registry schema")
    pdf_path = Path(pdf_path).resolve()
    middle_json = Path(middle_json).resolve()
    if not pdf_path.is_file():
        raise MineruSourceError(f"registered PDF not found: {pdf_path}")
    sha = file_sha256(pdf_path)
    documents = registry.setdefault("documents", [])
    existing = next((record for record in documents if record.get("doc_id") == doc_id), None)
    if existing is not None:
        if existing.get("pdf_sha256") != sha:
            raise MineruSourceError(f"{doc_id} is already registered with a different PDF hash")
        return registry
    coordinates = page_coordinates(pdf_path)
    documents.append({
        "doc_id": doc_id,
        "pdf_sha256": sha,
        "pdf_path": str(pdf_path),
        "middle_json": str(middle_json),
        "middle_json_sha256": file_sha256(middle_json),
        "document_version": document_version or "4.2.3",
        "source_schema": "docvortex.middle/2.0",
        "company": company,
        "split": split,
        "report_year": report_year,
        "allowed_pages": list(range(1, len(coordinates) + 1)),
        "page_coordinates": coordinates,
        "source_manifest": str(source_manifest) if source_manifest else None,
    })
    return registry


def load_source_registry(path: str | Path) -> dict:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != SOURCE_REGISTRY_SCHEMA:
        raise MineruSourceError("unsupported MinerU source registry schema")
    for record in payload.get("documents", []):
        record["pdf_path"] = str(Path(record["pdf_path"]).resolve())
    return payload
