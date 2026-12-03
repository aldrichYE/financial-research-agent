"""Project actual B0 legacy chunks and frozen B1 D artifacts into comparable views."""
from __future__ import annotations

from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import re
import unicodedata
from typing import Iterable


# Defaults of scripts/processing/build_chunks.py's legacy strategy, in characters.
B0_CHUNK_SIZE = 512
B0_OVERLAP = 100
FROZEN_D_FILES = (
    "documents.json", "tables.json", "titles.json", "table_sources.json",
    "D.raw_chunks.json", "adapter_failures.json", "native.json",
)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _case_id(case: dict) -> str:
    return case.get("case_id") or case["id"]


def _pages(case: dict) -> list[int]:
    pages = case.get("pages") or case.get("physical_pages")
    if not isinstance(pages, (list, tuple)) or not pages or any(type(p) is not int or p < 1 for p in pages):
        raise ValueError(f"{_case_id(case)}: positive 1-based physical pages required")
    return sorted(set(pages))


def _view(case: dict, arm: str, *, status: str, reason: str | None = None, **values) -> dict:
    return {
        "case_id": _case_id(case), "arm": arm, "status": status, "reason": reason,
        "requested_pages": _pages(case), "physical_pages": [], "texts": [], "tables": [],
        "relation_records_observable": False, **values,
    }


def _report_id(case: dict) -> str:
    return case.get("report_id") or case.get("document_id") or case.get("doc_id") or Path(case["pdf_path"]).stem


def _official_b0_documents(cases: list[dict], project_root: Path) -> dict:
    from financial_report_rag.data.manifest import DocumentRecord
    from financial_report_rag.parsing.pdf_parser import parse_pdf

    requested = {}
    for case in cases:
        key = (Path(case["pdf_path"]).resolve(), _report_id(case))
        requested.setdefault(key, set()).update(_pages(case))
    parsed = {}
    for case in cases:
        path = Path(case["pdf_path"]).resolve()
        key = (path, _report_id(case))
        if key in parsed:
            continue
        try:
            sha256 = _digest(path)
            record = DocumentRecord(doc_id=key[1], file_path=path, title=case.get("report", ""), doc_type="pdf")
            pages = parse_pdf(record, project_root)
            parsed[key] = {"pages": [page for page in pages if page["page"] in requested[key]],
                           "parsed_pages": len(pages), "pdf_sha256": sha256}
        except (OSError, ValueError, RuntimeError, TypeError) as exc:
            parsed[key] = {"error": f"{type(exc).__name__}: {exc}"}
    return parsed


def _b0(case: dict, parsed: dict, identity: dict) -> dict:
    from financial_report_rag.processing.chunker import chunk_pages

    if "error" in parsed:
        return _view(case, "B0", status="technical_error", reason=parsed["error"], source=identity)
    if case.get("pdf_sha256") and case["pdf_sha256"] != parsed["pdf_sha256"]:
        return _view(case, "B0", status="technical_error", reason="pdf_sha256_mismatch", source=identity)
    requested = set(_pages(case))
    pages = [page for page in parsed["pages"] if page["page"] in requested]
    covered = sorted(page["page"] for page in pages)
    chunks = []
    for chunk in chunk_pages(pages, B0_CHUNK_SIZE, B0_OVERLAP):
        metadata = chunk.get("table") or chunk.get("section") or {}
        table_refs = [metadata["table_id"]] if metadata.get("table_id") else []
        # The baseline owns its original table IDs and coordinates, independent of Docling IDs.
        chunks.append({"chunk_id": chunk["chunk_id"], "text": chunk["text"], "pages": chunk["pages"],
                       "table_refs": table_refs, "chunk_type": chunk["chunk_type"],
                       "metadata": {key: value for key, value in metadata.items()
                                    if key not in ("html", "cells", "protected_rows")}})
    tables = [table for page in pages for table in page["tables"]]
    status = "observed" if requested == set(covered) else "coverage_gap"
    return _view(case, "B0", status=status, physical_pages=covered, texts=chunks, tables=tables,
                 source={**identity, "pdf_sha256": parsed["pdf_sha256"], "parsed_pages": parsed["parsed_pages"]},
                 observable_structure=["page", "table_grid", "bbox", "caption_text", "chunk_membership"])


def _b1(case: dict) -> dict:
    location = case.get("b1_dir")
    if not location:
        return _view(case, "B1", status="baseline_unavailable", reason="no_frozen_D_artifact_for_case")
    directory = Path(location)
    try:
        paths = {name: directory / name for name in FROZEN_D_FILES}
        identities = {name: _digest(path) for name, path in paths.items()}
        expected = case.get("b1_file_sha256") or {}
        for name, checksum in expected.items():
            if name in identities and checksum != identities[name]:
                raise ValueError(f"frozen_D_hash_mismatch:{name}")
        native = _read(paths["native.json"])
        if case.get("native_path") and _digest(Path(case["native_path"])) != identities["native.json"]:
            raise ValueError("D_native_differs_from_case_native")
        pages = sorted(int(page) for page in native["pages"])
        requested = set(_pages(case))
        covered = sorted(requested.intersection(pages))
        tables = _read(paths["tables.json"])
        titles = _read(paths["titles.json"])
        sources = _read(paths["table_sources.json"])
        documents = _read(paths["documents.json"])
        failures = _read(paths["adapter_failures.json"])
        raw = _read(paths["D.raw_chunks.json"])
        if "D" not in documents:
            return _view(case, "B1", status="technical_error", reason="frozen_D_adapter_has_no_output",
                         physical_pages=covered, source={"directory": str(directory), "sha256": identities},
                         adapter_failure=failures.get("D"))
        texts = []
        for document in documents["D"]:
            metadata = document["meta"]
            chunk_pages = metadata["physical_pages"]
            if set(chunk_pages) <= requested:
                texts.append({"chunk_id": document["id"], "text": document["content"], "pages": chunk_pages,
                              "table_refs": metadata["table_refs"], "metadata": metadata})
        observed = [
            {"table_ref": ref, "physical_pages": sources[ref]["physical_pages"], **table,
             "title_candidate": titles[ref], "source": sources[ref],
             "emitted_title_refs": sorted({chunk["metadata"]["title_ref"] for chunk in texts
                                           if ref in chunk["table_refs"] and chunk["metadata"].get("title_ref")})}
            for ref, table in tables.items() if set(sources[ref]["physical_pages"]) <= requested
        ]
        status = "observed" if set(covered) == requested else "coverage_gap"
        return _view(case, "B1", status=status, physical_pages=covered, texts=texts, tables=observed,
                     source={"directory": str(directory), "sha256": identities, "historical_raw_D_chunks": len(raw)},
                     observable_structure=["page", "native_grid", "native_provenance", "explicit_emitted_title_ref",
                                           "chunk_membership", "raw_title_candidate"],
                     unavailable_structure=["logical_continuation", "verified_unit_scope", "complete_fragment_cell_binding"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return _view(case, "B1", status="technical_error", reason=f"{type(exc).__name__}: {exc}",
                     source={"directory": str(directory)})


def baseline_structures(cases: Iterable[dict], *, project_root: str | Path) -> dict[str, list[dict]]:
    """Run the existing formal parser and chunker, and copy frozen D observations.

    No index is opened. B0 parses the original complete PDF once per report, and
    runs the page-local official chunker only for requested physical pages.
    """
    cases = list(cases)
    root = Path(project_root).resolve()
    modules = ("parsing/pdf_parser.py", "parsing/table_structure.py", "processing/chunker.py")
    identity = {"parser": "deepdoc_style_local", "chunk_size": B0_CHUNK_SIZE, "overlap": B0_OVERLAP,
                "size_unit": "characters", "entry_point": "pdf_parser.parse_pdf -> chunker.chunk_pages",
                "package_versions": {package: version(package) for package in ("PyMuPDF", "pdfplumber")},
                "source_code_sha256": {module: _digest(root / "src/financial_report_rag" / module)
                                       for module in modules}}
    parsed = _official_b0_documents(cases, root)
    return {
        "B0": [_b0(case, parsed[(Path(case["pdf_path"]).resolve(), _report_id(case))], identity) for case in cases],
        "B1": [_b1(case) for case in cases],
    }


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def _contains(chunk_text: str, literal: str) -> bool:
    if re.fullmatch(r"[+\-−]?[\d,]+(?:\.\d+)?%?", literal):
        return re.search(r"(?<![\d.,+\-−])" + re.escape(literal) + r"(?![\d.,%])", chunk_text) is not None
    return literal in chunk_text


def same_chunk_evidence(texts: Iterable[dict], anchors: Iterable[dict]) -> dict:
    """Measure literal co-occurrence with numeric boundaries and physical page scope.

    Every anchor needs literal text and may specify physical_page, pages or
    table_ref. Use table_ref only where the comparator exposes that identity.
    This metric measures textual visibility and cannot confirm binding roles.
    """
    anchors = list(anchors)
    anchor_hits = [set() for _ in anchors]
    if not anchors:
        raise ValueError("an evidence bundle needs at least one source anchor")
    for chunk in texts:
        content = _compact(chunk["text"])
        pages = set(chunk.get("pages") or ())
        refs = set(chunk.get("table_refs") or ())
        for anchor, matches in zip(anchors, anchor_hits, strict=True):
            raw = anchor.get("text") or anchor.get("literal") or anchor.get("quote") or ""
            literal = _compact(raw)
            source_pages = set(anchor.get("pages") or ([anchor["physical_page"]] if anchor.get("physical_page") else []))
            table_ref = anchor.get("table_ref")
            if literal and (not source_pages or pages.intersection(source_pages)) and (not table_ref or table_ref in refs):
                if _contains(content, literal):
                    matches.add(chunk["chunk_id"])
    common = set.intersection(*anchor_hits)
    return {"matched_chunk_ids": sorted(common), "same_chunk": bool(common),
            "all_anchors_observed": all(anchor_hits), "anchor_chunk_ids": [sorted(hits) for hits in anchor_hits]}
