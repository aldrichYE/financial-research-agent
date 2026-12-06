"""Local, document-scoped structural edges. Semantic/financial admission is separate."""
from __future__ import annotations

from collections import defaultdict
import re


# Match an entire parenthetical unit, or a percentage suffix on a numeric literal.
# A source label mentioning one unit does not assign it to all values in the row.
UNIT = re.compile(r"[（(](人民币元|亿元|万元|千元|百万元|美元|港元|元|人|辆|股|吨|%|％|百分点)[)）]|(?<=\d)([%％])\s*$")


def edge(source, target, kind, basis, status="native"):
    return dict(source=source, target=target, type=kind, basis=basis, status=status)


def table_structure(element, item):
    """Keep every native cell, including malformed spans, and quarantine ambiguous bindings."""
    table = element["id"]
    data = item["data"]
    nr, nc = data["num_rows"], data["num_cols"]
    cells, units, rows, chunks, edges = [], [], [], [], []
    issues = set()
    row_members = defaultdict(list)
    occupied = {}
    for i, raw in enumerate(data["table_cells"]):
        cid = f"{table}/data/table_cells/{i}"
        cell = dict(id=cid, table_id=table, pages=element["pages"], text=raw["text"],
                    row_start=raw["start_row_offset_idx"], row_end=raw["end_row_offset_idx"],
                    col_start=raw["start_col_offset_idx"], col_end=raw["end_col_offset_idx"],
                    bbox=raw.get("bbox"), row_span=raw["row_span"], col_span=raw["col_span"],
                    column_header=raw.get("column_header", False), row_header=raw.get("row_header", False),
                    row_section=raw.get("row_section", False))
        cells.append(cell)
        a, b, c, d = cell["row_start"], cell["row_end"], cell["col_start"], cell["col_end"]
        if not (0 <= a < b <= nr and 0 <= c < d <= nc):
            issues.add("invalid_cell_extent")
        else:
            if (b - a, d - c) != (cell["row_span"], cell["col_span"]):
                issues.add("span_extent_mismatch")
            for r in range(a, b):
                row_members[r].append(cell)
                for col in range(c, d):
                    if (r, col) in occupied:
                        issues.add("overlapping_native_cells")
                    occupied[r, col] = cell
        for match in UNIT.finditer(cell["text"]):
            n = 1 if match.group(1) else 2
            unit = dict(id=f"unit:{cid}:{match.start(n)}", cell_id=cid, table_id=table,
                        pages=cell["pages"], text=match.group(n), charspan=list(match.span(n)),
                        scope="literal_in_this_cell_only")
            units.append(unit)
            edges.append(edge(cid, unit["id"], "HAS_UNIT", "literal_source_span", "derived_structure"))
    grid = data.get("grid")
    if grid is not None:  # Some Docling serializers omit the computed grid.
        if len(grid) != nr or any(len(row) != nc for row in grid):
            issues.add("grid_shape_mismatch")
        for r, row in enumerate(grid):
            for col, slot in enumerate(row):
                declared = occupied.get((r, col), {})
                if slot.get("text", "") != declared.get("text", ""):
                    issues.add("grid_cell_text_mismatch")
    header_cells = []
    leading_headers = True
    for r in range(nr):
        members = sorted(row_members[r], key=lambda x: x["col_start"])
        nonempty = [x for x in members if x["text"].strip()]
        is_header = bool(nonempty) and all(x["column_header"] for x in nonempty)
        if not is_header:
            leading_headers = False
        # A later header/section row can redefine the meaning of subsequent rows.
        # Stop attaching the first band until the table ends.
        if not leading_headers and (is_header or any(c["row_section"] for c in nonempty)):
            header_cells = []
        if leading_headers and not issues:
            header_cells.extend(c for c in nonempty if c["row_start"] == r)
        row_id = f"{table}/rows/{r}"
        cid = f"chunk:{row_id}"
        cell_ids = [c["id"] for c in members]
        rows.append(dict(id=row_id, table_id=table, pages=element["pages"], row=r,
                         cell_ids=cell_ids, is_header=is_header, issues=sorted(issues)))
        edges.append(edge(row_id, table, "BELONGS_TO", "native_row_extent"))
        header_ids = []
        for c in members:
            edges.append(edge(row_id, c["id"], "HAS_CELL", "native_row_membership"))
            if is_header or c["column_header"] or issues:
                continue
            for header in header_cells:
                if header["col_start"] <= c["col_start"] and c["col_end"] <= header["col_end"]:
                    edges.append(edge(c["id"], header["id"], "HAS_HEADER",
                                      "leading_native_column_header_span", "derived_structure"))
                    if header["id"] not in header_ids:
                        header_ids.append(header["id"])
        # Empty rows retain a row record, without an empty search document.
        if not nonempty or not element["pages"] or element["status"] in ("failed", "pending_review"):
            continue
        raw_text = " | ".join(c["text"] for c in members)
        headers = [c for c in header_cells if c["id"] in header_ids]
        header_line = " | ".join(c["text"] for c in headers)
        indexed_text = (header_line + "\n" if header_line else "") + raw_text
        chunks.append(dict(id=cid, kind="table_header" if is_header else "table_row",
                           parent_id=row_id, pages=element["pages"], section_path=element["section_path"],
                           source_text=raw_text, indexed_text=indexed_text, source_refs=cell_ids,
                           header_refs=header_ids, quality="raw_structure_only" if not issues else "quarantined",
                           verified_facts=[], llm_annotations=[]))
        edges.append(edge(cid, row_id, "BELONGS_TO", "whole_row_packaging", "derived_structure"))
    return dict(cells=cells, rows=rows, units=units, chunks=chunks, edges=edges), sorted(issues)
