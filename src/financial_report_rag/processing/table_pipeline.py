"""Native table ingestion with an explicit reviewed registry and quarantine.

This module never imports experimental scripts. Paths belong to the operator's
manifest; neither retrieved chunks nor table text may choose a source file.
"""
from __future__ import annotations

import json
from pathlib import Path


def load_manifest(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "financial.native_ingestion.v1":
        raise ValueError("Unsupported native ingestion manifest")
    for record in manifest["documents"]:
        for key in ("pdf_path", "json_path"):
            record[key] = str((path.parent / record[key]).resolve())
    manifest["tokenizer_path"] = str((path.parent / manifest["tokenizer_path"]).resolve())
    return manifest


def build_native_tables(manifest):
    from docling_core.types.doc.document import DoclingDocument
    from ..parsing import native_tables as native
    from . import table_facts as facts

    tokenizer = native.load_tokenizer(manifest["tokenizer_path"])
    chunks, all_facts, reviews = [], [], []
    aliases = manifest.get("source_chunk_aliases", {})
    for record in manifest["documents"]:
        native._check_registry(record)
        doc = DoclingDocument.load_from_json(record["json_path"], allow_local_images=False)
        native.require(native.object_hash(doc.export_to_dict()) == record["document_object_sha256"],
                       "native_document_changed", record["doc_id"])
        for table in doc.tables:
            pages = native._pages(table)
            if pages and not set(pages).intersection(record["allowed_pages"]):
                continue
            associations = manifest.get("associations", {}).get(record["doc_id"], {}).get(table.self_ref, [])
            if not associations:
                try:
                    native._shape_rows(table)
                    reason = {"code": "source_associations_required", "detail": "Reviewed table scope and metric period are missing"}
                except native.D2Error as exc:
                    reason = {"code": exc.code, "detail": exc.detail}
                reviews.append({"doc_id": record["doc_id"], "table_ref": table.self_ref,
                                "pages": pages, "status": "needs_review", "reasons": [reason]})
                continue
            result = native.adapt_table(doc, table, record, associations, tokenizer,
                                               max_tokens=manifest.get("max_tokens", 512))
            if result["status"] != "accepted":
                reviews.append({"doc_id": record["doc_id"], "table_ref": table.self_ref,
                                "pages": pages, "status": "needs_review", "reasons": result["review_reasons"]})
                continue
            try:
                report = next((a for a in associations if a["kind"] == "report_period"), None)
                proof = facts.company_proof_from_association(doc, record, report) if report else None
                table_facts = facts.build_facts(doc, table, record, associations, company_proof=proof)
                facts.require_releasable(table_facts)
                table_chunks = []
                for source_chunk in result["chunks"]:
                    source_chunk["source"] = record["pdf_path"]
                    made = facts.make_fact_chunks(table_facts, source_chunk, tokenizer,
                                                 max_tokens=manifest.get("max_tokens", 512))
                    for chunk in made:
                        chunk.update(source=record["pdf_path"], chunk_type="table_fact", has_table=True)
                        chunk.setdefault("metadata", {}).update(table_strategy="native_facts")
                        old_id = aliases.get(record["doc_id"], {}).get(table.self_ref)
                        if old_id:
                            chunk["source_chunk_id"] = old_id
                    table_chunks.extend(made)
                all_facts.extend(table_facts)
                chunks.extend(table_chunks)
            except native.D2Error as exc:
                reviews.append({"doc_id": record["doc_id"], "table_ref": table.self_ref,
                                "pages": pages, "status": "needs_review",
                                "reasons": [{"code": exc.code, "detail": exc.detail}]})
    return {"chunks": chunks, "facts": facts._json_ready(all_facts), "reviews": reviews,
            "table_strategy": "native_facts", "tokenizer": tokenizer.identity}


def native_pages(record):
    """Read ordinary prose from native text items, never flatten tables to prose."""
    from docling_core.types.doc.document import DoclingDocument
    from ..parsing import native_tables as native
    native._check_registry(record)
    doc = DoclingDocument.load_from_json(record["json_path"], allow_local_images=False)
    native.require(native.object_hash(doc.export_to_dict()) == record["document_object_sha256"],
                   "native_document_changed", record["doc_id"])
    for page in record["allowed_pages"]:
        sections = [{"section_id": f"{record['doc_id']}:{item.self_ref}", "text": item.text,
                     "layout_type": "text"} for item in doc.texts if page in native._pages(item)]
        yield {"doc_id": record["doc_id"], "source": record["pdf_path"], "page": page,
               "text": "\n".join(s["text"] for s in sections), "sections": sections, "tables": [],
               "metadata": {"parser": "docling_native", "document_version": record["document_version"]}}


def ingest_manifest(path, *, base_chunks=(), include_prose=False, chunk_size=512, overlap=100):
    from .chunker import chunk_pages
    manifest = load_manifest(path)
    result = build_native_tables(manifest)
    chunks = list(base_chunks)
    if include_prose:
        for record in manifest["documents"]:
            chunks.extend(chunk_pages(native_pages(record), chunk_size, overlap))
    # Prior accepted corpus remains a regression baseline; freshly parsed tables
    # enter only through build_native_tables, and rejected tables never emit text.
    chunks.extend(result["chunks"])
    ids = [chunk["chunk_id"] for chunk in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk identities in ingestion")
    return {**result, "chunks": chunks, "manifest": manifest}
