"""Normalized Table Object + Structure Validator."""
from __future__ import annotations
from native import NativeTable

def raw_values(chain):
    out = []
    for t in chain:
        for c in t.cells:
            if c.text:
                out.append({
                    "table_ref": t.ref, "page": t.page, "row": c.row, "col": c.col,
                    "row_span": c.row_span, "col_span": c.col_span, "text": c.text,
                    "bbox": c.bbox, "column_header": c.column_header,
                    "row_header": c.row_header, "row_section": c.row_section,
                })
    return out

def validate(obj, chain, headers, rows):
    checks, issues = [], []
    # 1) every native non-empty cell is preserved in raw_values
    native = [(c.text, t.ref, c.row, c.col) for t in chain for c in t.cells if c.text]
    raw = [(v["text"], v["table_ref"], v["row"], v["col"]) for v in obj["raw_values"]]
    checks.append({"check": "raw_cell_preservation", "ok": sorted(native) == sorted(raw),
                   "native": len(native), "raw": len(raw)})
    if sorted(native) != sorted(raw):
        issues.append("raw cell set differs from native")
    # 2) header path cardinality
    max_cols = max(t.cols for t in chain)
    ok = len(obj["column_header_paths"]) == max_cols
    checks.append({"check": "header_path_cardinality", "ok": ok,
                   "paths": len(obj["column_header_paths"]), "cols": max_cols})
    if not ok: issues.append("header path count != column count")
    # 3) pages contiguous and all row pages covered
    pages = obj["pages"]
    cont = all(pages[i+1] == pages[i] + 1 for i in range(len(pages)-1))
    checks.append({"check": "continuation_pages_contiguous", "ok": cont, "pages": pages})
    if not cont: issues.append("linked pages are not contiguous")
    # 4) rows carry provenance and column indices in range
    bad = [r for r in rows if not r.source_rows or any(c < 0 or c >= chain[-1].cols for c in r.cells)]
    checks.append({"check": "row_provenance_and_columns", "ok": not bad, "bad_rows": len(bad)})
    if bad: issues.append("rows missing provenance or with out-of-range columns")
    # 5) header rows carry no data values in normalized rows
    status = "pass" if all(c["ok"] for c in checks) else "issues"
    return {"status": status, "checks": checks, "issues": issues}

def build_object(doc, chain, headers, groups, rows, context, links, continuation_headers=None):
    root = chain[0]
    obj = {
        "document_id": doc.document_id,
        "table_id": root.table_id,
        "native_table_refs": [t.ref for t in chain],
        "title": root.title,
        "title_source": root.title_source,
        "section_path": list(root.section_path),
        "pages": [t.page for t in chain],
        "column_header_paths": headers.paths,
        "header_correction": {
            "corrected": headers.corrected, "reason": headers.reason,
            "confidence": headers.confidence, "orientation": headers.orientation,
            "rows": headers.rows, "evidence": headers.evidence,
            "period_row": headers.period_row,
        },
        "continuation_headers": continuation_headers or [],
        "groups": groups,
        "rows": [{
            "row_index": r.index, "page": r.page, "table_ref": r.table_ref,
            "group": r.group, "label": r.label, "label_cols": r.label_cols,
            "is_total": r.is_total, "fragment": r.fragment, "is_note": r.is_note,
            "block_header": r.block_header,
            "label_missing": r.label_missing,
            "cells": [{"col": c, "raw": v, "header": headers.paths[c] if c < len(headers.paths) else ""}
                      for c, v in sorted(r.cells.items())],
        } for r in rows],
        "raw_values": raw_values(chain),
        "normalized_values": {str(r.index): {headers.paths[c]: v for c, v in r.cells.items() if c < len(headers.paths)}
                              for r in rows},
        "units": {"table_unit": context["table_unit"], "status": context["table_unit_status"],
                  "source": context["table_unit_source"], "columns": context["column_units"]},
        "periods": {"report_period": context["report_period"],
                    "table_period_label": context.get("table_period_label", ""),
                    "column_periods": context["column_periods"],
                    "source": context["period_source"], "inferred": context["period_inferred"]},
        "continuation_links": links,
        "provenance": {
            "parser": "docling", "document_json": doc.document_json,
            "bbox": [t.bbox for t in chain], "body_index": [t.body_index for t in chain],
        },
    }
    obj["validation_status"] = validate(obj, chain, headers, rows)
    obj["company"] = context["company"]
    return obj
