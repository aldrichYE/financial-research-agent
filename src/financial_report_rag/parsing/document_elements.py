"""Immutable observations for document-relation experiments.

Store parser-native locations and identity alongside the normalized reading view.
The adapters do not promote parser labels or derived structure to verified relations.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
import hashlib
import json
import math
from pathlib import Path
import re
from types import MappingProxyType

import pypdfium2


UNIT_DECLARATION = re.compile(r"(?<![\w])单位\s*[：:]\s*\S|^\s*[（(]人民币[^）)]+[）)]\s*$")
BBox = tuple[float, float, float, float]


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _json_value(value):
    if isinstance(value, Mapping):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    return value


def _hash_bytes(contents):
    return hashlib.sha256(contents).hexdigest()


def _hash_object(value):
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return _hash_bytes(canonical.encode("utf-8"))


@dataclass(frozen=True, slots=True)
class SourceRef:
    document_id: str
    parser_id: str
    pdf_path: str
    native_path: str
    pdf_sha256: str
    native_sha256: str
    object_ref: str
    text_sha256: str
    object_sha256: str
    physical_pages: tuple[int, ...] = ()
    provenance: tuple[Mapping, ...] = ()
    cell_index: int | None = None
    cell_sha256: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "physical_pages", tuple(self.physical_pages))
        object.__setattr__(self, "provenance", _freeze(self.provenance))

    def to_dict(self) -> dict:
        return {ref_field.name: _json_value(getattr(self, ref_field.name)) for ref_field in fields(self)}


@dataclass(frozen=True, slots=True)
class Element:
    element_id: str
    document_id: str
    element_type: str
    raw_text: str
    physical_page: int | None
    bbox: BBox | None
    reading_order: int
    source_ref: SourceRef
    parser_id: str
    parser_native_id: str
    row_index: int | None = None
    column_index: int | None = None
    row_span: int | None = None
    column_span: int | None = None
    parent_id: str | None = None
    flags: Mapping = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "bbox", tuple(self.bbox) if self.bbox is not None else None)
        object.__setattr__(self, "flags", _freeze(self.flags))

    def to_dict(self) -> dict:
        result = {item.name: _json_value(getattr(self, item.name)) for item in fields(self)}
        result["source_ref"] = self.source_ref.to_dict()
        return result


def _load_sources(pdf_path, native_path, expected_pdf, expected_native):
    pdf_path, native_path = Path(pdf_path).resolve(strict=True), Path(native_path).resolve(strict=True)
    with pdf_path.open("rb") as stream:
        pdf_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    raw_bytes = native_path.read_bytes()
    native_hash = _hash_bytes(raw_bytes)
    if (expected_pdf is not None and expected_pdf != pdf_hash) or (
        expected_native is not None and expected_native != native_hash
    ):
        raise ValueError("Registered PDF or native JSON SHA-256 differs from the source file")
    raw = json.loads(raw_bytes)
    if not isinstance(raw, dict):
        raise ValueError("Native parse must be a JSON object")
    return pdf_path, native_path, pdf_hash, native_hash, raw


def _pdf_geometry(pdf_path, pages):
    pdf = pypdfium2.PdfDocument(str(pdf_path))
    try:
        page_count = len(pdf)
        if any(type(page) is not int or not 1 <= page <= page_count for page in pages):
            raise ValueError("A physical page is absent from the original PDF")
        sizes = {}
        for page in pages:
            page_object = pdf[page - 1]
            try:
                sizes[page] = page_object.get_size()
            finally:
                page_object.close()
        return page_count, sizes
    finally:
        pdf.close()


def _requested_pages(pages):
    pages = tuple(pages)
    if not pages or any(type(page) is not int or page < 1 for page in pages):
        raise ValueError("Specify positive integer physical pages")
    if len(set(pages)) != len(pages):
        raise ValueError("Duplicate physical page selection")
    return tuple(sorted(pages))


def _size_equal(first, second):
    return len(first) == len(second) == 2 and all(
        type(a) in (int, float) and type(b) in (int, float) and a > 0 and b > 0 and abs(a - b) < 0.05
        for a, b in zip(first, second)
    )


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _valid_bbox(values):
    if len(values) == 4 and all(_number(value) for value in values):
        x0, y0, x1, y1 = values
        if x0 <= x1 and y0 <= y1:
            return tuple(values)
    return None


def _docling_bbox(bbox, height):
    if not isinstance(bbox, dict) or height is None:
        return None
    left, top, right, bottom = (bbox.get(key) for key in ("l", "t", "r", "b"))
    if not all(_number(value) for value in (left, top, right, bottom)):
        return None
    if bbox.get("coord_origin") == "BOTTOMLEFT":
        top, bottom = height - top, height - bottom
    elif bbox.get("coord_origin") != "TOPLEFT":
        return None
    return _valid_bbox((left, top, right, bottom))


def _docling_refs(items):
    return tuple(item["$ref"] for item in items if isinstance(item, dict) and isinstance(item.get("$ref"), str))


def _native_text(item):
    value = item.get("text", "")
    if not isinstance(value, str):
        raise ValueError("Expected native text to be a string")
    return value


class _Elements:
    def __init__(self, document_id, parser_id, pdf_path, native_path, pdf_hash, native_hash, *, binding=()):
        self.document_id = document_id
        self.parser_id = parser_id
        self.pdf_path = str(pdf_path)
        self.native_path = str(native_path)
        self.pdf_hash = pdf_hash
        self.native_hash = native_hash
        self.items = []
        self.binding = binding

    def id_for(self, kind, locator):
        identity = (self.document_id, self.parser_id, self.native_hash, kind, locator)
        return "el_" + _hash_object((*identity, self.binding) if self.binding else identity)[:32]

    def source(self, locator, text, native_object, *, pages=(), provenance=()):
        return SourceRef(
            document_id=self.document_id,
            parser_id=self.parser_id,
            pdf_path=self.pdf_path,
            native_path=self.native_path,
            pdf_sha256=self.pdf_hash,
            native_sha256=self.native_hash,
            object_ref=locator,
            text_sha256=_hash_bytes(text.encode("utf-8")),
            object_sha256=_hash_object(native_object),
            physical_pages=tuple(pages),
            provenance=tuple(provenance),
        )

    def add(self, kind, locator, text, source, page=None, *, bbox=None, parent_id=None, flags=None, **grid):
        element = Element(
            element_id=self.id_for(kind, locator), document_id=self.document_id, element_type=kind,
            raw_text=text, physical_page=page, bbox=bbox, reading_order=len(self.items),
            source_ref=source, parser_id=self.parser_id, parser_native_id=locator, parent_id=parent_id,
            flags={"physical_pages": source.physical_pages, **(flags or {})}, **grid,
        )
        self.items.append(element)
        return element


def _docling_items(raw):
    items = {}
    for key in ("groups", "texts", "tables", "pictures", "key_value_items", "form_items", "fields"):
        for item in raw.get(key, ()):
            locator = item.get("self_ref")
            if not isinstance(locator, str) or locator in items:
                raise ValueError("Native object ID missing or duplicated")
            items[locator] = item

    order = {}
    visiting = set()

    def visit(locator):
        if locator in visiting:
            raise ValueError("Native document reading order contains a cycle")
        if locator not in items or locator in order:
            return
        visiting.add(locator)
        order[locator] = len(order)
        for child in _docling_refs(items[locator].get("children", ())):
            visit(child)
        visiting.remove(locator)

    for root in ("body", "furniture"):
        for child in _docling_refs(raw.get(root, {}).get("children", ())):
            visit(child)
    return items, order


def _docling_location(item, actual_heights):
    provenance = tuple(item.get("prov") or ())
    native_pages = tuple(entry.get("page_no") for entry in provenance)
    if any(value is not None and type(value) is not int for value in native_pages):
        raise ValueError("Native Docling page number has an invalid type")
    pages = tuple(sorted({value for value in native_pages if value is not None}))
    page = pages[0] if len(pages) == 1 and None not in native_pages else None
    boxes = tuple(_docling_bbox(entry.get("bbox"), actual_heights.get(page)) for entry in provenance)
    bbox = boxes[0] if len(boxes) == 1 else None
    return pages, page, provenance, bbox


def _native_nonnegative(value):
    return value if type(value) is int and value >= 0 else None


def _native_span(value):
    return value if type(value) is int and value > 0 else None


def _emit_docling_table(elements, locator, item, position, parent_id, flags, height):
    pages, page, provenance, bbox = position
    data = item["data"]
    cells = data.get("table_cells", ())
    # A table/row is a container. Its text is sourced through its cells.
    source = elements.source(locator, "", item, pages=pages, provenance=provenance)
    nrows, ncols = (_native_nonnegative(data.get(key)) for key in ("num_rows", "num_cols"))
    table = elements.add(
        "TableFragment", locator, "", source, page, bbox=bbox, parent_id=parent_id,
        flags={**flags, "nrows": nrows, "ncols": ncols, "orientation": data.get("orientation")},
    )
    occupied_rows = set()
    for index, cell in enumerate(cells):
        row = _native_nonnegative(cell.get("start_row_offset_idx"))
        if row is not None and row not in occupied_rows:
            occupied_rows.add(row)
            elements.add("TableRow", f"{locator}/rows/{row}", "", source, page,
                         parent_id=table.element_id, row_index=row, flags={"derived": True})
        text = _native_text(cell)
        cell_source = replace(source, text_sha256=_hash_bytes(text.encode("utf-8")),
                              cell_index=index, cell_sha256=_hash_object(cell))
        elements.add(
            "TableCell", f"{locator}/data/table_cells/{index}", text, cell_source, page,
            bbox=_docling_bbox(cell.get("bbox"), height), parent_id=table.element_id,
            row_index=row, column_index=_native_nonnegative(cell.get("start_col_offset_idx")),
            row_span=_native_span(cell.get("row_span")), column_span=_native_span(cell.get("col_span")),
            flags={**{key: cell.get(key) for key in ("column_header", "row_header", "row_section", "fillable")},
                   "end_row_offset_idx": cell.get("end_row_offset_idx"),
                   "end_col_offset_idx": cell.get("end_col_offset_idx"),
                   "native_bbox": cell.get("bbox")},
        )
    for row in sorted(set(range(nrows or 0)) - occupied_rows):
        elements.add("TableRow", f"{locator}/rows/{row}", "", source, page,
                     parent_id=table.element_id, row_index=row, flags={"derived": True})


def _docling_text_kind(label, text, native_associations):
    if label in {"title", "section_header"}:
        return "Heading"
    if label == "footnote" or "footnotes" in native_associations:
        return "Footnote"
    if UNIT_DECLARATION.search(text):
        return "UnitDeclaration"
    if label == "caption" or "captions" in native_associations:
        return "Caption"
    return "Paragraph"


def load_docling(pdf_path, native_path, document_id, pages, *, pdf_sha256=None, native_sha256=None) -> tuple[Element, ...]:
    """Read selected physical pages from an untouched Docling JSON document."""
    pages = _requested_pages(pages)
    pdf, native, pdf_hash, native_hash, raw = _load_sources(pdf_path, native_path, pdf_sha256, native_sha256)
    if raw.get("schema_name") != "DoclingDocument":
        raise ValueError("Not a Docling native document")
    origin = raw.get("origin") or {}
    origin_hash = origin.get("binary_hash")
    if origin_hash is None and (pdf_sha256 is None or native_sha256 is None):
        raise ValueError("Docling origin is missing; paired PDF and native hashes are required")
    if origin_hash is not None and (type(origin_hash) is not int or origin_hash != int(pdf_hash[-16:], 16)):
        raise ValueError("Docling origin binary hash differs from the original PDF")
    page_count, pdf_sizes = _pdf_geometry(pdf, pages)
    raw_pages = raw.get("pages", {})
    heights = {}
    for page in pages:
        page_item = raw_pages.get(str(page))
        if not isinstance(page_item, dict) or page_item.get("page_no") != page:
            raise ValueError(f"Docling native physical page {page} is absent or inconsistent")
        size = page_item.get("size") or {}
        if _size_equal((size.get("width"), size.get("height")), pdf_sizes[page]):
            heights[page] = pdf_sizes[page][1]

    items, order = _docling_items(raw)
    associated = defaultdict(dict)
    positioned = defaultdict(list)
    nontext_observations = []
    for locator, item in items.items():
        for kind in ("captions", "footnotes"):
            for ref in _docling_refs(item.get(kind, ())):
                associated[ref].setdefault(kind, []).append(locator)
        where = _docling_location(item, heights)
        if not (locator.startswith("#/texts/") or locator.startswith("#/tables/")):
            if set(where[0]).intersection(pages):
                nontext_observations.append({
                    "object_ref": locator, "native_label": item.get("label"), "physical_pages": where[0],
                    "bbox": where[3], "captions": _docling_refs(item.get("captions", ())),
                })
            continue
        if where[0] and any(type(page) is not int or not 1 <= page <= page_count for page in where[0]):
            raise ValueError(f"Invalid native page in {locator}")
        selected = set(where[0]).intersection(pages)
        if selected:
            positioned[min(selected)].append((locator, item, where))
        elif not where[0]:
            positioned[None].append((locator, item, where))

    elements = _Elements(document_id, "docling", pdf, native, pdf_hash, native_hash)
    doc_source = elements.source("#", "", raw, pages=pages)
    document = elements.add("Document", "#", "", doc_source, flags={
        "native_name": raw.get("name"), "schema_version": raw.get("version"),
        "native_origin": origin, "pdf_page_count": page_count,
        "native_nontext_observations": nontext_observations,
    })
    sections = []
    last_page = None
    for page in (*pages, None):
        if page is None or last_page is None or page != last_page + 1:
            sections.clear()
        last_page = page
        parent = document
        if page is not None:
            page_ref = f"#/pages/{page}"
            page_source = elements.source(page_ref, "", raw_pages[str(page)], pages=(page,))
            parent = elements.add("Page", page_ref, "", page_source, page, parent_id=document.element_id, flags={
                "native_size": raw_pages[str(page)].get("size"), "pdf_size_points": pdf_sizes[page],
                "bbox_units": "pdf_points_top_left" if page in heights else None,
            })
        for locator, item, where in sorted(positioned[page], key=lambda entry: order.get(entry[0], len(order))):
            item_pages, item_page, provenance, bbox = where
            label = item.get("label")
            native_parent = (item.get("parent") or {}).get("$ref")
            furniture = item.get("content_layer") == "furniture" or label in {"page_header", "page_footer"}
            flags = {
                "native_label": label, "native_parent": native_parent, "furniture": furniture,
                "native_reading_order": order.get(locator), "captions": _docling_refs(item.get("captions", ())),
                "footnotes": _docling_refs(item.get("footnotes", ())),
                "references": _docling_refs(item.get("references", ())), "native_associations": associated[locator],
            }
            enclosing = sections[-1][1] if sections and not furniture else parent.element_id
            if locator.startswith("#/tables/"):
                _emit_docling_table(elements, locator, item, where, enclosing, flags, heights.get(item_page))
                continue

            text = _native_text(item)
            source = elements.source(locator, text, item, pages=item_pages, provenance=provenance)
            kind = _docling_text_kind(label, text, associated[locator])
            if kind == "Heading" and item_page is not None:
                native_level = item.get("level")
                level = native_level if type(native_level) is int and native_level >= 0 else 0
                while sections and sections[-1][0] >= level:
                    sections.pop()
                section_ref = locator + "/section"
                section = elements.add(
                    "Section", section_ref, text, source, item_page, bbox=bbox,
                    parent_id=sections[-1][1] if sections else parent.element_id,
                    flags={"derived": True, "native_heading_ref": locator, "native_heading_level": native_level},
                )
                sections.append((level, section.element_id))
                enclosing = section.element_id
                flags["native_heading_level"] = native_level
            if kind == "UnitDeclaration":
                flags["derived"] = True
            elements.add(kind, locator, text, source, item_page, bbox=bbox, parent_id=enclosing, flags=flags)
    return tuple(elements.items)


def _mineru_page_map(native_pages, physical_page_map, selected):
    if not isinstance(physical_page_map, Mapping) or not physical_page_map:
        raise ValueError("An explicit MinerU page map is required (1-based local keys)")
    indexing = {}
    for local, physical in physical_page_map.items():
        if isinstance(local, str) and re.fullmatch(r"[1-9][0-9]*", local):
            local = int(local)
        if type(local) is not int or type(physical) is not int or local in indexing:
            raise ValueError("Invalid or duplicate MinerU page map key or target")
        indexing[local] = physical
    if sorted(indexing) != list(range(1, len(native_pages) + 1)):
        raise ValueError("MinerU page map does not cover the entire native artifact")
    ordered = tuple(indexing[index] for index in sorted(indexing))
    if ordered != tuple(sorted(set(ordered))) or min(ordered) < 1 or not set(selected) <= set(ordered):
        raise ValueError("MinerU page map must preserve order and include all selected physical pages")
    return ordered


def _mineru_content(item):
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        return _mineru_content(item.get("content"))
    if isinstance(item, list):
        return "".join(_mineru_content(part) for part in item)
    return ""


def _mineru3_lines(item):
    lines = item.get("lines", ())
    if lines:
        return "\n".join("".join(_mineru_content(span) for span in line.get("spans", ())) for line in lines)
    return "\n".join(_mineru3_lines(child) for child in item.get("blocks", ()))


def _mineru3_html(item, locator):
    for index, child in enumerate(item.get("blocks", ())):
        yield from _mineru3_html(child, f"{locator}/blocks/{index}")
    for line_index, line in enumerate(item.get("lines", ())):
        for span_index, span in enumerate(line.get("spans", ())):
            if isinstance(span.get("html"), str):
                yield f"{locator}/lines/{line_index}/spans/{span_index}", span, span["html"]


def _mineru_parts(block, locator, is_v4):
    if is_v4:
        for index, item in enumerate(block.get("content", ())):
            if not isinstance(item, dict):
                continue
            kind = item.get("type")
            if kind in {"table_body", "table_caption", "table_footnote"}:
                yield kind, f"{locator}/content/{index}", item, _mineru_content(item)
        return

    for index, item in enumerate(block.get("blocks", ())):
        kind = item.get("type")
        if kind in {"table_caption", "table_footnote"}:
            yield kind, f"{locator}/blocks/{index}", item, _mineru3_lines(item)
    for ref, item, html in _mineru3_html(block, locator):
        yield "table_body", ref, item, html


def _mineru_raw_cells(html):
    from .mineru import _TableHTMLParser

    class RawTableParser(_TableHTMLParser):
        def __init__(self):
            super().__init__()
            self.raw_texts = []

        def handle_starttag(self, tag, attrs):
            if tag.lower() == "br" and self._cell is not None:
                self._cell["text"].append("\n")
            else:
                super().handle_starttag(tag, attrs)

        def handle_endtag(self, tag):
            if tag.lower() in ("td", "th") and self._cell is not None and self._row is not None:
                self.raw_texts.append("".join(self._cell["text"]))
            super().handle_endtag(tag)

        def close(self):
            if self._cell is not None and self._row is not None:
                self.raw_texts.append("".join(self._cell["text"]))
            super().close()

    parser = RawTableParser()
    parser.feed(html)
    parser.close()
    return parser.raw_texts


def _mineru_bbox(bbox, native_size, pdf_size, *, normalized):
    if not isinstance(bbox, (list, tuple)) or _valid_bbox(bbox) is None:
        return None
    if normalized and _size_equal(native_size, pdf_size):
        return _valid_bbox(tuple(value * pdf_size[index % 2] for index, value in enumerate(bbox)))
    if not normalized and _size_equal(native_size, pdf_size):
        return tuple(bbox)
    if not normalized and len(native_size) == 2 and all(type(value) is int for value in native_size):
        # The 3.x format may report page-point sizes rounded to integers.
        if all(abs(native - pdf) <= 0.5 and native > 0 for native, pdf in zip(native_size, pdf_size)):
            return tuple(bbox)
    return None


def _mineru_flags(item, page, native_page, coordinate_units):
    return {
        "native_label": item.get("type"),
        "native_bbox": item.get("bbox"),
        "native_block_index": item.get("index"),
        "native_page_idx": native_page,
        "physical_page_mapping": (native_page + 1, page),
        "coordinate_units": coordinate_units,
    }


def _mineru_cell_record(cell, text):
    return {
        "text": text, "row": cell.row, "column": cell.col,
        "row_span": cell.rowspan, "column_span": cell.colspan, "is_th": cell.is_header,
    }


def _emit_mineru_table(elements, block, parts, locator, position, parent_id, get_bbox, flag, *, unmerged):
    from .mineru import parse_table_html

    page, native_page = position
    native_caps = tuple(ref for kind, ref, _, _ in parts if kind == "table_caption")
    native_notes = tuple(ref for kind, ref, _, _ in parts if kind == "table_footnote")
    bodies = [(ref, item, html) for kind, ref, item, html in parts if kind == "table_body"]
    if not bodies:
        bodies = [(locator, block, "")]
    output = []
    for body_ref, body, html in bodies:
        source = elements.source(body_ref, "", body, pages=(page,))
        grid = parse_table_html(html)
        texts = _mineru_raw_cells(html) if grid else []
        aligned = grid is not None and len(texts) == len(grid.cells)
        bbox = get_bbox(body.get("bbox"))
        if bbox is None:
            bbox = get_bbox(block.get("bbox"))
        table = elements.add(
            "TableFragment", body_ref, "", source, page, parent_id=parent_id, bbox=bbox,
            flags={
                **flag, "native_container_ref": locator, "continues_prev": block.get("continues_prev"),
                "captions": native_caps, "footnotes": native_notes, "grid_is_derived": True,
                "grid_status": "available" if aligned else "table_grid_unavailable",
                "grid_page_binding": "native_fragment" if unmerged else "postprocessed_unknown",
                "nrows": grid.row_count if aligned else None,
                "ncols": max((c.col + c.colspan for c in grid.cells), default=0) if aligned else None,
            },
        )
        output.append(table.element_id)
        if not aligned:
            continue
        grid_page = page if unmerged else None
        grid_source = source if unmerged else replace(source, physical_pages=())
        for row in range(grid.row_count):
            elements.add(
                "TableRow", f"{body_ref}/rows/{row}", "", grid_source, grid_page,
                parent_id=table.element_id, row_index=row, flags={"derived": True},
            )
        for index, (cell, text) in enumerate(zip(grid.cells, texts, strict=True)):
            cell_source = replace(grid_source, text_sha256=_hash_bytes(text.encode("utf-8")),
                                  cell_index=index, cell_sha256=_hash_object(_mineru_cell_record(cell, text)))
            elements.add(
                "TableCell", f"{body_ref}/html/cells/{index}", text, cell_source, grid_page,
                parent_id=table.element_id, row_index=cell.row, column_index=cell.col,
                row_span=cell.rowspan, column_span=cell.colspan,
                flags={"column_header": True if cell.is_header else None, "row_header": None,
                       "html_th": cell.is_header, "grid_is_derived": True, "native_page_idx": native_page},
            )
    return output


def load_mineru(
    pdf_path, native_path, document_id, pages, *, physical_page_map=None, pdf_sha256=None, native_sha256=None
) -> tuple[Element, ...]:
    """Read declared MinerU pages without promoting inferred headers or borrowing cells."""
    from .mineru4 import is_mineru4

    selected = _requested_pages(pages)
    pdf, native, pdf_hash, native_hash, raw = _load_sources(pdf_path, native_path, pdf_sha256, native_sha256)
    is_v4 = is_mineru4(raw)
    page_key = "pages" if is_v4 else "pdf_info"
    native_pages = raw.get(page_key)
    if not isinstance(native_pages, list) or not native_pages:
        raise ValueError("Not a supported MinerU middle JSON")
    actual_pages = _mineru_page_map(native_pages, physical_page_map, selected)
    page_count, sizes = _pdf_geometry(pdf, actual_pages)
    if any(type(item.get("page_idx")) is not int or item["page_idx"] != index for index, item in enumerate(native_pages)):
        raise ValueError("MinerU native page_idx is missing or conflicts with array order")
    layout = ((raw.get("extensions") or {}).get("docvortex_layout") or {}).get("pages") or []
    version = ((raw.get("metadata") or {}).get("producer") or {}).get("version") if is_v4 else raw.get("_version_name")
    elements = _Elements(document_id, "mineru", pdf, native, pdf_hash, native_hash,
                         binding=(pdf_hash, actual_pages))
    doc_source = elements.source("#", "", raw, pages=selected)
    document = elements.add("Document", "#", "", doc_source, flags={
        "schema_version": raw.get("schema_version"), "native_parser_version": version,
        "native_schema_major": 4 if is_v4 else 3,
        "physical_page_map": dict(enumerate(actual_pages, start=1)), "pdf_page_count": page_count,
    })
    section_id = None
    previous_page = None
    for index, (item, page) in enumerate(zip(native_pages, actual_pages, strict=True)):
        if page not in selected:
            continue
        if previous_page is None or page != previous_page + 1:
            section_id = None
        previous_page = page
        page_ref = f"#/{page_key}/{index}"
        size = layout[index] if is_v4 and index < len(layout) else {}
        if is_v4 and size.get("page_idx", index) != index:
            size = {}
        native_size = (size.get("width_pt"), size.get("height_pt")) if is_v4 else item.get("page_size") or ()
        units = "normalized_top_left" if is_v4 else "native_top_left"
        pdf_size = sizes[page]

        def get_bbox(bbox):
            return _mineru_bbox(bbox, native_size, pdf_size, normalized=is_v4)

        page_source = elements.source(page_ref, "", item, pages=(page,))
        page_element = elements.add("Page", page_ref, "", page_source, page, parent_id=document.element_id, flags={
            "native_size": native_size, "pdf_size_points": pdf_size, "native_page_idx": index,
            "coordinate_units": units,
        })
        # MinerU 3 postprocessing moves table cells and prose across pages.
        # The preprocessed layer retains the physical fragments and their anchors.
        block_key = "blocks" if is_v4 else ("preproc_blocks" if "preproc_blocks" in item else "para_blocks")
        unmerged = block_key != "para_blocks"
        for block_index, block in enumerate(item.get(block_key, ())):
            locator = f"{page_ref}/{block_key}/{block_index}"
            kind = block.get("type")
            flags = {**_mineru_flags(block, page, index, units), "native_block_layer": block_key}
            bbox = get_bbox(block.get("bbox"))
            parent_id = section_id or page_element.element_id
            if kind == "table":
                parts = tuple(_mineru_parts(block, locator, is_v4))
                table_ids = _emit_mineru_table(
                    elements, block, parts, locator, (page, index), parent_id, get_bbox, flags, unmerged=unmerged,
                )
                for part_kind, ref, part, text in parts:
                    if part_kind == "table_body":
                        continue
                    is_unit = part_kind == "table_caption" and bool(UNIT_DECLARATION.search(text))
                    part_type = "UnitDeclaration" if is_unit else ("Caption" if part_kind == "table_caption" else "Footnote")
                    source = elements.source(ref, text, part, pages=(page,))
                    elements.add(
                        part_type, ref, text, source, page, bbox=get_bbox(part.get("bbox")), parent_id=parent_id,
                        flags={**_mineru_flags(part, page, index, units), "derived": is_unit,
                               "native_associated_tables": table_ids, "native_container_ref": locator},
                    )
                continue

            text = _mineru_content(block.get("content")) if is_v4 else _mineru3_lines(block)
            if not text:
                continue
            moved_prose = not unmerged and any(
                span.get("cross_page")
                for line in block.get("lines", ()) for span in line.get("spans", ())
            )
            text_page = None if moved_prose else page
            source = elements.source(locator, text, block, pages=() if moved_prose else (page,))
            native_kind = {"title": "section_header", "table_caption": "caption", "table_footnote": "footnote"}.get(kind, kind)
            element_type = _docling_text_kind(native_kind, text, {})
            if element_type == "Heading" and text_page is not None:
                section = elements.add(
                    "Section", locator + "/section", text, source, page, parent_id=page_element.element_id,
                    bbox=bbox, flags={"derived": True, "native_heading_ref": locator},
                )
                section_id = section.element_id
                parent_id = section_id
            if element_type == "UnitDeclaration":
                flags["derived"] = True
            elements.add(element_type, locator, text, source, text_page, parent_id=parent_id,
                         bbox=None if moved_prose else bbox, flags=flags)
    return tuple(elements.items)


def _locate_native(raw, locator):
    if locator == "#":
        return raw
    if not isinstance(locator, str) or not locator.startswith("#/"):
        raise ValueError("Invalid native source pointer")
    try:
        for component in locator[2:].split("/"):
            if isinstance(raw, list):
                if not component.isascii() or not component.isdecimal():
                    raise ValueError("Invalid native source array index")
                raw = raw[int(component)]
            else:
                raw = raw[component]
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError(f"Native source pointer is absent: {locator}") from exc
    return raw


def read_source_ref(source: SourceRef) -> str:
    """Read an observation back from its registered PDF/native artifact pair."""
    _, _, _, _, raw = _load_sources(
        source.pdf_path, source.native_path, source.pdf_sha256, source.native_sha256,
    )
    native_object = _locate_native(raw, source.object_ref)
    if _hash_object(native_object) != source.object_sha256:
        raise ValueError(f"Native source object changed: {source.object_ref}")
    index = source.cell_index
    empty = _hash_bytes(b"")
    if index is None and source.text_sha256 == empty:
        return ""
    if index is not None and _native_nonnegative(index) is None:
        raise ValueError("Invalid native source cell index")
    if source.parser_id == "docling":
        cells = native_object.get("data", {}).get("table_cells", ())
        if index is not None and index >= len(cells):
            raise ValueError(f"Native source cell is absent: {source.object_ref}:{index}")
        cell = cells[index] if index is not None else None
        text = _native_text(cell if cell is not None else native_object)
    elif source.parser_id == "mineru":
        if index is None:
            text = (_mineru3_lines(native_object) if "pdf_info" in raw
                    else _mineru_content(native_object.get("content")))
            cell = None
        else:
            from .mineru import parse_table_html

            html = native_object.get("html") or _mineru_content(native_object.get("content"))
            grid = parse_table_html(html)
            texts = _mineru_raw_cells(html)
            if grid is None or len(grid.cells) != len(texts) or index >= len(texts):
                raise ValueError(f"Native HTML source cell is absent: {source.object_ref}:{index}")
            text = texts[index]
            cell = _mineru_cell_record(grid.cells[index], text)
    else:
        raise ValueError("Unsupported native source parser")
    if source.text_sha256 != _hash_bytes(text.encode("utf-8")) or (
        cell is not None and source.cell_sha256 != _hash_object(cell)
    ):
        raise ValueError(f"Native source value changed: {source.object_ref}:{index}")
    return text
