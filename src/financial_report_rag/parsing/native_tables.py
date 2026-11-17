"""Source-bound Docling table adaptation and native evidence readback.

Reviewed single-page key/value tables and flat annual comparison segments are supported.
Unknown structures or incomplete provenance enter needs_review. The trusted
registry owns filesystem paths; untrusted retrieval references cannot select
files. Numeric, whole-unit, compound-unit and period checks are conservative.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
from pathlib import Path

from docling_core.types.doc.document import DoclingDocument, RefItem, TableItem
from docling_core.transforms.serializer.base import BaseTableSerializer
from docling_core.transforms.serializer.common import create_ser_result
from docling_core.transforms.chunker.hierarchical_chunker import ChunkingDocSerializer
from tokenizers import Tokenizer

SCHEMA = "financial.native_table_source.v1"
ANNUAL_SCHEMA = "financial.native_table_source.annual.v1"
ANNUAL_FAMILY = "single_header_annual_comparison_native_segment"
STRATEGY = "native_reviewed_table_facts_v1"
TOKENIZER_HASHES = {
    "tokenizer.json": "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
    "tokenizer_config.json": "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
    "config.json": "b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9",
}
KINDS = {"table_scope", "title", "report_period", "report_date", "metric_period", "row_unit", "row_denominator"}
UNITS = ("人民币亿元", "人民币万元", "人民币千元", "人民币百万元", "人民币元", "亿元", "万元", "千元", "百万元", "元", "万股", "股", "万人", "人", "万台", "台", "吨", "户", "百分比", "百分点", "%", "％")
# Commas must delimit groups of exactly three digits; mixed comma styles fail.
NUMBER = re.compile(r"^\s*[+\-−－]?(?:(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,3}(?:，[0-9]{3})+)(?:\.[0-9]+)?|\.[0-9]+)\s*[%％]?\s*$")
MULTIYEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)\s*年?.*?(?<!\d)(?:19|20)\d{2}(?!\d)\s*年?")
UNIT_TOKEN = re.compile(r"(?<![万亿千百十人民币美元港日欧澳加新])(?:" + "|".join(re.escape(unit) for unit in sorted(UNITS, key=len, reverse=True)) + ")")
CONTINUATION = re.compile(r"(?:续表|接上表|下表续|continued|continuation)", re.I)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def object_hash(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def text_hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class NativeTableError(ValueError):
    def __init__(self, code, detail):
        self.code, self.detail = code, detail
        super().__init__(f"{code}: {detail}")


# Compatibility alias for migrated callers and validation tests.
D2Error = NativeTableError


def require(condition, code, detail):
    if not condition:
        raise NativeTableError(code, detail)


def _unit_token_is_compound(text, token):
    """A slash-connected unit is one unsupported expression, never components.

    Examine the full native source, not the possibly carved review quote.
    Spaces and either slash glyph do not create a unit boundary.
    """
    return bool(re.search(r"[/／]\s*$", text[:token.start()]) or
                re.match(r"\s*[/／]", text[token.end():]))


class LocalTokenizer:
    """Frozen local Qwen tokenizer; no transformer/model import or network."""
    def __init__(self, path):
        actual = {name: file_hash(Path(path) / name) for name in TOKENIZER_HASHES}
        require(actual == TOKENIZER_HASHES, "tokenizer_identity", "Frozen local assets differ")
        self.backend = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
        self.backend.no_truncation()
        self.backend.no_padding()
        self.identity = {"repo": "Qwen/Qwen3-Embedding-0.6B", "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", "asset_sha256": actual}

    def encode(self, text, add_special_tokens=True, truncation=False):
        require(truncation is False, "truncation_forbidden", "Whole rows only")
        return self.backend.encode(text, add_special_tokens=add_special_tokens).ids


def load_tokenizer(path):
    return LocalTokenizer(path)


def count_tokens(text, tokenizer):
    encoded = tokenizer.encode(text, add_special_tokens=True, truncation=False)
    return len(encoded.ids if hasattr(encoded, "ids") else encoded)


def _dump(item):
    return item.model_dump(mode="json")


def _pages(item):
    return sorted({p.page_no for p in getattr(item, "prov", [])})


def _resolve(doc, ref):
    require(isinstance(ref, str) and re.fullmatch(r"#/(?:tables|texts)/\d+", ref) is not None,
            "invalid_object_ref", "Only native table/text refs are allowed")
    try:
        item = RefItem(cref=ref).resolve(doc)
    except (KeyError, ValueError, IndexError, AttributeError, RuntimeError) as exc:
        raise NativeTableError("object_ref_missing", ref) from exc
    require(item.self_ref == ref, "object_ref_mismatch", ref)
    return item


def _source_text(item, cell_index=None):
    if cell_index is not None:
        require(isinstance(item, TableItem) and type(cell_index) is int and 0 <= cell_index < len(item.data.table_cells),
                "invalid_cell_ref", str(cell_index))
        return item.data.table_cells[cell_index].text
    if isinstance(item, TableItem):
        return "\n".join(cell.text for cell in item.data.table_cells)
    return item.text


def make_document_record(pdf_path, json_path, doc_id, *, company="", split="development", allowed_pages=None):
    """Register trusted paths once; chunks contain only their immutable identity.

    Coordinate metadata reports what is measurable. Native bbox numbers are kept
    unchanged. Matching page sizes supports a PDF-point mapping; otherwise units
    remain unknown. Rotation is read from the original PDF, never assumed zero.
    """
    import pypdfium2
    pdf_path, json_path = Path(pdf_path).resolve(), Path(json_path).resolve()
    require(bool(doc_id) and bool(split), "registry_identity", "doc_id and split required")
    doc = DoclingDocument.load_from_json(json_path, allow_local_images=False)
    pdf_sha, parse_sha = file_hash(pdf_path), file_hash(json_path)
    native_schema = json.loads(json_path.read_text(encoding="utf-8")).get("version")
    pdf = pypdfium2.PdfDocument(str(pdf_path))
    page_coordinates = {}
    try:
        for page_no, page_item in doc.pages.items():
            require(1 <= int(page_no) <= len(pdf), "invalid_physical_page", str(page_no))
            page = pdf[int(page_no) - 1]
            try:
                size = list(page.get_size())
                native_size = [page_item.size.width, page_item.size.height]
                matches = all(abs(float(a) - float(b)) < 0.01 for a, b in zip(size, native_size))
                page_coordinates[str(page_no)] = {
                    "pdf_size_points": size, "native_page_size": native_size,
                    "rotation_degrees_from_pdf": page.get_rotation(),
                    "coordinate_units": "pdf_points_size_matched" if matches else "native_page_units_mapping_unknown",
                    "precision": "native_JSON_numeric_values_preserved; no additional_accuracy_claim",
                }
            finally:
                page.close()
    finally:
        pdf.close()
    packages = {n: importlib.metadata.version(n) for n in ("docling", "docling-core")}
    identity = {"doc_id": doc_id, "pdf_sha256": pdf_sha, "parse_json_sha256": parse_sha,
                "native_schema_version": native_schema, "package_versions": packages}
    return {**identity, "document_version": object_hash(identity), "pdf_path": str(pdf_path),
            "json_path": str(json_path), "document_object_sha256": object_hash(doc.export_to_dict()),
            "company": company, "split": split, "allowed_pages": sorted(set(allowed_pages or doc.pages)),
            "page_coordinates": page_coordinates}


def _identity(record):
    return {k: record[k] for k in ("doc_id", "pdf_sha256", "parse_json_sha256", "native_schema_version", "document_version")}


def _check_registry(record):
    require(file_hash(record["pdf_path"]) == record["pdf_sha256"], "pdf_sha256_mismatch", record["doc_id"])
    require(file_hash(record["json_path"]) == record["parse_json_sha256"], "parse_json_sha256_mismatch", record["doc_id"])
    native = json.loads(Path(record["json_path"]).read_text(encoding="utf-8"))
    require(native.get("version") == record["native_schema_version"], "native_schema_version_mismatch", record["doc_id"])
    computed = object_hash({k: record[k] for k in ("doc_id", "pdf_sha256", "parse_json_sha256", "native_schema_version", "package_versions")})
    require(computed == record["document_version"], "document_version_mismatch", record["doc_id"])


def build_source_ref(doc, record, ref, cell_index=None):
    item = _resolve(doc, ref)
    text = _source_text(item, cell_index)
    result = {**_identity(record), "object_ref": ref, "text": text, "text_sha256": text_hash(text),
              "object_sha256": object_hash(_dump(item)), "physical_pages": _pages(item),
              "provenance": [_dump(p) for p in getattr(item, "prov", [])]}
    if cell_index is not None:
        result.update(cell_index=cell_index, cell_sha256=object_hash(_dump(item.data.table_cells[cell_index])))
    return result


def make_association(doc, record, table_ref, *, association_id, kind, value, source_ref,
                     source_quote, reviewer, note, target_rows=None, cell_index=None):
    result = {"id": association_id, "kind": kind, "target_table_ref": table_ref, "value": value,
              "source": build_source_ref(doc, record, source_ref, cell_index), "source_quote": source_quote,
              "review": {"status": "reviewed", "reviewer": reviewer, "note": note}}
    if target_rows is not None:
        result["target_rows"] = list(target_rows)
    return result


def _validate_associations(doc, table, record, associations, *, annual=False):
    seen, kinds = set(), {}
    for association in associations:
        require(association.get("id") and association["id"] not in seen, "association_id", "Missing/duplicate id")
        seen.add(association["id"])
        kind = association.get("kind")
        allowed_kinds = KINDS | ({"current_period", "prior_period", "change_header", "empty_header_corner"} if annual else set())
        require(kind in allowed_kinds, "association_kind", str(kind))
        require(association.get("target_table_ref") == table.self_ref, "association_wrong_target", association["id"])
        review = association.get("review", {})
        require(review.get("status") == "reviewed" and bool(review.get("reviewer")) and bool(review.get("note")),
                "association_not_reviewed", association["id"])
        require(isinstance(association.get("value"), str) and bool(association["value"]), "association_value", association["id"])
        source = association.get("source", {})
        for key, value in _identity(record).items():
            require(source.get(key) == value, "association_source_identity", f"{association['id']}:{key}")
        actual = build_source_ref(doc, record, source.get("object_ref"), source.get("cell_index"))
        require(source == actual, "association_source_changed", association["id"])
        quote = association.get("source_quote")
        require(isinstance(quote, str) and bool(quote) and quote in actual["text"], "association_quote_missing", association["id"])
        require(actual["physical_pages"] and set(actual["physical_pages"]) <= set(record["allowed_pages"]),
                "association_page_scope", association["id"])
        if kind in ("row_unit", "row_denominator"):
            rows = association.get("target_rows")
            require(isinstance(rows, list) and rows and all(type(r) is int and 0 <= r < table.data.num_rows for r in rows),
                    "unit_row_scope", association["id"])
            if kind == "row_unit":
                # Longest complete token prevents 元 from matching inside 万元/亿元.
                tokens = [match.group(0) for match in UNIT_TOKEN.finditer(quote)]
                canonical_unit = lambda value: value.replace("％", "%").replace("百分比", "%")
                require(association["value"] in UNITS and tokens and
                        {canonical_unit(token) for token in tokens} == {canonical_unit(association["value"])},
                        "unit_not_explicit", association["id"])
                # A quote consisting only of 元 must not be carved from 万元.
                positions = [match.span() for match in re.finditer(re.escape(quote), actual["text"])]
                complete_source_tokens = [token for token in UNIT_TOKEN.finditer(actual["text"])
                                          if not _unit_token_is_compound(actual["text"], token)]
                require(any(start <= token.start() and token.end() <= end and
                            canonical_unit(token.group(0)) == canonical_unit(association["value"])
                            for start, end in positions for token in complete_source_tokens),
                        "unit_quote_is_substring", association["id"])
            else:
                require(association["value"] in quote, "denominator_not_explicit", association["id"])
        else:
            require(kind not in kinds, "association_conflict", kind)
            kinds[kind] = association
    require("table_scope" in kinds and kinds["table_scope"]["value"] == (ANNUAL_FAMILY if annual else "standalone_simple_key_value"),
            "standalone_review_required", "Explicit non-continuation/key-value relationship review required")
    if not annual:
        require("metric_period" in kinds, "metric_period_review_required", "Single-period metric association with an exact native source required")
    return kinds


def _shape_rows(table):
    require(isinstance(table, TableItem), "not_native_table", "TableItem required")
    require(table.data.num_cols == 2 and table.data.num_rows >= 2, "unsupported_shape", "Only >=2-row, two-column tables")
    require(len(_pages(table)) == 1 and _pages(table)[0] > 0, "crosspage_or_missing_provenance", "Single physical page required")
    coverage = {}
    for index, cell in enumerate(table.data.table_cells):
        require(type(cell).__name__ == "TableCell", "rich_cell_requires_review", "Nested/rich cells not adapted")
        r, c = cell.start_row_offset_idx, cell.start_col_offset_idx
        require(cell.row_span == cell.col_span == 1 and cell.end_row_offset_idx == r + 1 and cell.end_col_offset_idx == c + 1,
                "merged_cell_requires_review", str(index))
        require(0 <= r < table.data.num_rows and c in (0, 1) and (r, c) not in coverage,
                "invalid_cell_grid", str(index))
        coverage[r, c] = (index, cell)
    require(len(coverage) == table.data.num_rows * 2, "missing_native_cells", "No grid-generated blank cells")
    rows = []
    for r in range(table.data.num_rows):
        li, label = coverage[r, 0]
        vi, value = coverage[r, 1]
        require(bool(label.text.strip()), "empty_label", str(r))
        require(not MULTIYEAR.search(label.text), "multiyear_requires_review", str(r))
        require(not CONTINUATION.search(label.text), "continuation_requires_review", str(r))
        require(not value.text.strip() or NUMBER.fullmatch(value.text) is not None,
                "non_numeric_or_header_requires_review", str(r))
        rows.append({"row_index": r, "label": label.text, "value": value.text, "value_is_blank": not value.text.strip(),
                     "label_cell_index": li, "value_cell_index": vi,
                     "cells": [_dump(label), _dump(value)], "native_header_flags": [label.column_header, value.column_header]})
    years = {year for row in rows for year in re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", row["label"])}
    require(len(years) <= 1, "multiyear_requires_review", "Different explicit years across row labels")
    return rows


def _row_unit(row, associations):
    explicit = []
    label = row["label"]
    for match in re.finditer(r"[（(]\s*([^()（）]+)\s*[）)]", label):
        value = match.group(1).strip()
        require(not any(_unit_token_is_compound(value, token) for token in UNIT_TOKEN.finditer(value)),
                "unsupported_compound_row_unit", str(row["row_index"]))
        if value in UNITS:
            explicit.append({"unit": value, "basis": "exact_row_label", "source_quote": match.group(0), "cell_index": row["label_cell_index"]})
    if row["value"].rstrip().endswith(("%", "％")):
        explicit.append({"unit": row["value"].rstrip()[-1], "basis": "exact_value_suffix", "source_quote": row["value"], "cell_index": row["value_cell_index"]})
    for association in associations:
        if association["kind"] == "row_unit" and row["row_index"] in association["target_rows"]:
            explicit.append({"unit": association["value"], "basis": "reviewed_scoped_source", "association_id": association["id"], "source_quote": association["source_quote"]})
    require(bool(explicit), "missing_row_unit", str(row["row_index"]))
    require(len({u["unit"].replace("％", "%").replace("百分比", "%") for u in explicit}) == 1, "conflicting_row_unit", str(row["row_index"]))
    denominator, denominator_evidence = None, []
    if explicit[0]["unit"].replace("％", "%").replace("百分比", "%") == "%":
        found = re.search(r"占\s*(.+?)\s*(?:比例|比重|比率|百分比)", label)
        if found:
            denominator = found.group(1).removesuffix("的").strip()
            denominator_evidence.append({"basis": "explicit_row_label", "denominator": denominator,
                                         "source_quote": found.group(0), "cell_index": row["label_cell_index"]})
        for association in associations:
            if association["kind"] == "row_denominator" and row["row_index"] in association["target_rows"]:
                value = association["value"]
                require(denominator is None or denominator == value, "conflicting_row_denominator", str(row["row_index"]))
                denominator = value
                denominator_evidence.append({"basis": "reviewed_scoped_source", "denominator": value,
                                             "source_quote": association["source_quote"], "association_id": association["id"]})
        require(bool(denominator), "missing_row_denominator", str(row["row_index"]))
    return {"unit": explicit[0]["unit"], "evidence": explicit, "denominator_text": denominator,
            "denominator_evidence": denominator_evidence}


def _context(kinds):
    names = {"title": "表格主题", "report_period": "报告期", "report_date": "报告发布日期", "metric_period": "指标期间"}
    return "\n".join(f"{names[k]}：{kinds[k]['value']}" for k in names if k in kinds)


def _row_text(row):
    value = "[空白；原单元格未提供数值]" if row["value_is_blank"] else row["value"]
    unit = row["unit"]["unit"]
    denominator = row["unit"].get("denominator_text")
    return f"{row['label']}：{value} [单位：{unit}]" + (f" [分母：{denominator}]" if denominator else "")


class SimpleKeyValueTableSerializer(BaseTableSerializer):
    """Native serializer extension retaining the original TableItem span."""
    def serialize(self, *, item, doc_serializer, doc, **kwargs):
        prepared = kwargs.get("native_rows")
        text = "\n".join(_row_text(r) for r in prepared) if prepared is not None else "\n".join(f"{r['label']}：{r['value']}" for r in _shape_rows(item))
        return create_ser_result(text=text, span_source=item)

    def get_header_and_body_lines(self, table_text, **kwargs):
        return [], table_text.splitlines(keepends=True)


def _render(rows, record, kinds, doc, table):
    prefix = f"来源文档：{record['doc_id']}"
    if record.get("company"):
        prefix += f"\n来源公司：{record['company']}"
    context = _context(kinds)
    native = ChunkingDocSerializer(doc=doc, table_serializer=SimpleKeyValueTableSerializer()).serialize(item=table, native_rows=rows)
    require(bool(native.spans) and all(span.item.self_ref == table.self_ref for span in native.spans),
            "serializer_reference_lost", table.self_ref)
    return prefix + ("\n" + context if context else "") + "\n\n" + native.text


def _make_ref(table, rows, record, associations, text):
    page = _pages(table)[0]
    return {"schema": SCHEMA, **_identity(record), "object_ref": table.self_ref,
            "table_sha256": object_hash(_dump(table)), "physical_page": page,
            "row_indices": [r["row_index"] for r in rows],
            "cells": [{"row_index": r["row_index"], "cell_indices": [r["label_cell_index"], r["value_cell_index"]],
                       "cell_sha256": [object_hash(c) for c in r["cells"]], "cells": r["cells"], "unit": r["unit"]} for r in rows],
            "table_provenance": [_dump(p) for p in table.prov],
            "coordinate_metadata": record["page_coordinates"].get(str(page)),
            "cell_page_assignment": "inherited_from_verified_single_page_table; cell_has_no_native_page_field",
            "association_ids": [a["id"] for a in associations], "associations_sha256": object_hash(associations),
            "split": record["split"], "encoding_text_sha256": text_hash(text)}


def _prepare(doc, table, record, associations):
    _check_registry(record)
    require(object_hash(doc.export_to_dict()) == record["document_object_sha256"], "native_document_changed", record["doc_id"])
    actual = _resolve(doc, table.self_ref)
    require(isinstance(actual, TableItem) and _dump(table) == _dump(actual), "table_not_original", table.self_ref)
    rows = _shape_rows(table)
    require(set(_pages(table)) <= set(record["allowed_pages"]), "table_page_scope", table.self_ref)
    kinds = _validate_associations(doc, table, record, associations)
    for kind in ("title", "metric_period"):
        if kind in kinds:
            require(not MULTIYEAR.search(kinds[kind]["value"]), "multiyear_requires_review", kind)
    label_years = {year for row in rows for year in re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", row["label"])}
    metric_years = set(re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", kinds["metric_period"]["value"]))
    require(not (len(label_years) == len(metric_years) == 1 and label_years != metric_years),
            "metric_period_conflicts_with_row", "Explicit row year differs from reviewed metric period")
    for association in associations:
        require(not CONTINUATION.search(association["source_quote"]), "continuation_requires_review", association["id"])
    for row in rows:
        row["unit"] = _row_unit(row, associations)
    return rows, kinds


def cache_identity(chunk):
    """Any actual embedding/BM25 text change changes the cache identity."""
    return object_hash({"schema": SCHEMA, "chunk_ref": chunk["chunk_ref"], "strategy": STRATEGY,
                        "embedding_text_sha256": text_hash(chunk["embedding_text"]),
                        "bm25_text_sha256": text_hash(chunk["bm25_text"]),
                        "tokenizer": TOKENIZER_HASHES, "adapter_sha256": file_hash(__file__)})


def adapt_simple_table(doc, table, record, associations, tokenizer, max_tokens=512):
    """Accept whole small tables or complete row groups; unsupported means review."""
    try:
        require(type(max_tokens) is int and 0 < max_tokens <= 512, "invalid_chunk_budget", "1..512 required")
        rows, kinds = _prepare(doc, table, record, associations)
        groups, current = [], []
        for row in rows:
            require(count_tokens(_render([row], record, kinds, doc, table), tokenizer) <= max_tokens,
                    "single_row_over_budget", str(row["row_index"]))
            if current and count_tokens(_render(current + [row], record, kinds, doc, table), tokenizer) > max_tokens:
                groups.append(current)
                current = []
            current.append(row)
        if current:
            groups.append(current)
        corrections = [{"kind": "native_header_flag_not_used_to_drop_row", "row_index": r["row_index"],
                        "source_flags": r["native_header_flags"], "before_column_header": r["native_header_flags"],
                        "after_derived_column_header": [False, False], "source_object_modified": False,
                        "reason": "Reviewed simple key/value row with raw numeric/blank right cell; preserve this pair as data",
                        "result": "all native cell pairs preserved", "strategy_version": STRATEGY,
                        "derived_version": object_hash({"strategy": STRATEGY, "table": _dump(table), "associations": associations}),
                        "source_refs": [build_source_ref(doc, record, table.self_ref, i) for i in (r["label_cell_index"], r["value_cell_index"])],
                        "table_sha256": object_hash(_dump(table))} for r in rows if any(r["native_header_flags"])]
        default_native = ChunkingDocSerializer(doc=doc).serialize(item=table)
        custom_native = ChunkingDocSerializer(doc=doc, table_serializer=SimpleKeyValueTableSerializer()).serialize(item=table, native_rows=rows)
        chunks = []
        for group in groups:
            text = _render(group, record, kinds, doc, table)
            ref = _make_ref(table, group, record, associations, text)
            raw = "\n".join(r["label"] + "\t" + r["value"] for r in group)
            chunk = {"chunk_id": "native_table_" + object_hash(ref), "status": "accepted", "doc_id": record["doc_id"],
                     "source_sha256": record["pdf_sha256"], "strategy_version": STRATEGY, "company": record.get("company"),
                     "split": record["split"], "body_pages": _pages(table), "pages": _pages(table),
                     "context_pages": sorted({p for a in associations for p in a["source"]["physical_pages"]}),
                     "source_refs": [build_source_ref(doc, record, table.self_ref)], "chunk_ref": ref,
                     "raw_text": raw, "evidence_text": text, "embedding_text": text, "bm25_text": text,
                     "text": raw, "rows": group, "token_count": count_tokens(text, tokenizer),
                     "embedding_text_sha256": text_hash(text), "bm25_text_sha256": text_hash(text),
                     "raw_original": {"native_table": _dump(table), "native_table_sha256": object_hash(_dump(table)),
                                      "native_serialization_format": "Docling TableItem model_dump(mode=json)",
                                      "default_docling_serialization": default_native.text,
                                      "default_serialization_span_refs": [s.item.self_ref for s in default_native.spans],
                                      "derived_native_serializer_text": custom_native.text,
                                      "derived_serialization_span_refs": [s.item.self_ref for s in custom_native.spans],
                                      "row_indices": [r["row_index"] for r in group]},
                     "periods": {k: kinds[k]["value"] if k in kinds else None for k in ("report_period", "report_date", "metric_period")},
                     "associations": associations, "corrections": corrections,
                     "validation": {"known_error": False, "native_structure": "verified", "all_rows_preserved": True,
                                    "relationship_associations": "supplied semantic review + exact source checks; not automatic semantic proof",
                                    "final_local_token_budget": max_tokens},
                     "model_run_ref": {"kind": "deterministic_native_adapter", "generation_calls": 0, "model_request": None}}
            chunk["cache_identity"] = cache_identity(chunk)
            chunks.append(chunk)
        return {"status": "accepted", "chunks": chunks, "review_reasons": [], "corrections": corrections,
                "row_count": len(rows), "table_ref": table.self_ref}
    except NativeTableError as exc:
        return {"status": "needs_review", "chunks": [], "review_reasons": [{"code": exc.code, "detail": exc.detail}],
                "table_ref": getattr(table, "self_ref", None), "corrections": []}


class EvidenceResolver:
    """Resolver paths/associations are registered out of band; refs never select paths."""
    def __init__(self, records, tokenizer, associations_by_table):
        self.records = {r["doc_id"]: r for r in (records.values() if isinstance(records, dict) else records)}
        self.tokenizer = tokenizer
        self.associations_by_table = associations_by_table

    def _associations(self, doc_id, ref):
        if (doc_id, ref) in self.associations_by_table:
            return self.associations_by_table[doc_id, ref]
        return self.associations_by_table.get(doc_id, {}).get(ref, [])

    def resolve_evidence(self, chunk_ref, scope, token_budget):
        """scope={doc_ids:[...], split:'...', allowed_pages:[...], mode:'table'|'rows'}.

        Missing scope is a failure. There is no adjacent-table/page-range expansion.
        Whole requested evidence fails when over budget, without text truncation.
        """
        try:
            require(isinstance(chunk_ref, dict) and chunk_ref.get("schema") in (SCHEMA, ANNUAL_SCHEMA), "unsupported_reference", "Native table reference required")
            annual = chunk_ref['schema'] == ANNUAL_SCHEMA
            prepare, render, make_ref = (_prepare_annual, _render_annual, _make_annual_ref) if annual else (_prepare, _render, _make_ref)
            require(type(token_budget) is int and token_budget > 0, "invalid_evidence_budget", "Positive integer required")
            require(isinstance(scope, dict) and scope.get("mode", "table") in ("table", "rows") and scope.get("split") and scope.get("allowed_pages") and scope.get("doc_ids"),
                    "scope_required", "Explicit doc_ids, split and allowed_pages required")
            doc_id = chunk_ref.get("doc_id")
            require(doc_id in self.records, "unregistered_document", str(doc_id))
            record = self.records[doc_id]
            require(doc_id in scope["doc_ids"], "document_scope", str(doc_id))
            require(scope["split"] == chunk_ref.get("split") == record["split"], "split_scope", str(doc_id))
            for key, value in _identity(record).items():
                require(chunk_ref.get(key) == value, "reference_version_mismatch", key)
            _check_registry(record)
            doc = DoclingDocument.load_from_json(record["json_path"], allow_local_images=False)
            table = _resolve(doc, chunk_ref.get("object_ref"))
            require(isinstance(table, TableItem), "not_native_table", str(chunk_ref.get("object_ref")))
            associations = self._associations(doc_id, table.self_ref)
            rows, kinds = prepare(doc, table, record, associations)
            requested = chunk_ref.get("row_indices")
            require(isinstance(requested, list) and requested and all(type(r) is int for r in requested) and requested == sorted(set(requested))
                    and set(requested) <= {r["row_index"] for r in rows}, "invalid_row_selection", str(requested))
            original_rows = [r for r in rows if r["row_index"] in requested]
            original_text = render(original_rows, record, kinds, doc, table)
            expected = make_ref(table, original_rows, record, associations, original_text)
            require(chunk_ref == expected, "reference_content_mismatch", "Native object/cells/units/provenance/associations/text changed")
            selected = rows if scope.get("mode", "table") == "table" else original_rows
            pages = set(_pages(table)) | {p for a in associations for p in a["source"]["physical_pages"]}
            allowed = scope["allowed_pages"]
            if isinstance(allowed, dict):
                allowed = allowed.get(doc_id, [])
            require(pages <= set(allowed) and pages <= set(record["allowed_pages"]), "expansion_page_scope", str(sorted(pages)))
            text = render(selected, record, kinds, doc, table)
            tokens = count_tokens(text, self.tokenizer)
            require(tokens <= token_budget, "evidence_over_budget", f"{tokens}>{token_budget}; whole evidence skipped")
            evidence_ref = make_ref(table, selected, record, associations, text)
            return {"ok": True, "evidence": {"text": text, "tokens": tokens, "chunk_ref": evidence_ref,
                    "rows": selected, "native_table": _dump(table), "verified_context": associations,
                    "dedup_key": object_hash({"doc_id": doc_id, "version": record["document_version"],
                                             "object_ref": table.self_ref, "rows": evidence_ref["row_indices"]}),
                    "scope": scope, "semantic_review_status": "supplied review; exact sources rechecked"}}
        except NativeTableError as exc:
            return {"ok": False, "failure": {"code": exc.code, "detail": exc.detail, "action": "skip_whole_evidence"}}
        except (OSError, ValueError, KeyError, IndexError, AttributeError, RuntimeError, TypeError) as exc:
            return {"ok": False, "failure": {"code": "native_resolution_failure", "detail": f"{type(exc).__name__}: {exc}", "action": "skip_whole_evidence"}}


def resolve_evidence(chunk_ref, scope, token_budget, *, resolver):
    return resolver.resolve_evidence(chunk_ref, scope, token_budget)



def select_chunk_rows(chunk, row_indices):
    """Derive a complete row subset while retaining a resolvable native reference.

    This is a pure representation operation, not source approval. Readback
    reconstructs the entire reference against the registered native object.
    """
    import copy
    requested = list(row_indices)
    require(requested and requested == sorted(set(requested)), "invalid_row_selection", str(requested))
    ref = chunk["chunk_ref"]
    require(ref.get("schema") in (SCHEMA, ANNUAL_SCHEMA) and set(requested) <= set(ref["row_indices"]),
            "invalid_row_selection", str(requested))
    rows = [row for row in chunk["rows"] if row["row_index"] in requested]
    require([row["row_index"] for row in rows] == requested, "missing_native_rows", str(requested))
    row_text = _annual_row_text if ref['schema'] == ANNUAL_SCHEMA else _row_text
    prefix = chunk["embedding_text"].split("\n\n", 1)[0]
    require(chunk["embedding_text"] == prefix + "\n\n" + "\n".join(row_text(row) for row in chunk["rows"]),
            "native_render_mismatch", chunk.get("chunk_id", ""))
    text = prefix + "\n\n" + "\n".join(row_text(row) for row in rows)
    subset = copy.deepcopy(chunk)
    subset_ref = copy.deepcopy(ref)
    subset_ref.update(row_indices=requested, cells=[cell for cell in ref["cells"] if cell["row_index"] in requested],
                      encoding_text_sha256=text_hash(text))
    subset.update(chunk_id="native_table_" + object_hash(subset_ref), chunk_ref=subset_ref, rows=rows,
                  raw_text="\n".join(row_text(row) if ref['schema'] == ANNUAL_SCHEMA else row["label"] + "\t" + row["value"] for row in rows),
                  embedding_text=text, evidence_text=text, bm25_text=text,
                  embedding_text_sha256=text_hash(text), bm25_text_sha256=text_hash(text))
    subset["text"] = subset["raw_text"]
    subset["raw_original"]["row_indices"] = requested
    subset["cache_identity"] = cache_identity(subset)
    return subset


def _prepare_annual(doc, table, record, associations):
    """A reviewed flat physical segment: two annual values and disclosed change.

    Blank header corners are a separate reviewed observation. No grid repair,
    cross-page join, annual ratio-row interpretation, or change recomputation.
    """
    _check_registry(record)
    require(object_hash(doc.export_to_dict()) == record['document_object_sha256'], 'native_document_changed', record['doc_id'])
    require(isinstance(table, TableItem) and _dump(table) == _dump(_resolve(doc, table.self_ref)), 'table_not_original', table.self_ref)
    require(table.data.num_cols == 4 and table.data.num_rows >= 2, 'unsupported_annual_shape', 'Exactly four columns, one header row and data rows required')
    require(len(_pages(table)) == 1 and set(_pages(table)) <= set(record['allowed_pages']), 'table_page_scope', table.self_ref)
    kinds = _validate_associations(doc, table, record, associations, annual=True)
    require('metric_period' not in kinds, 'annual_metric_period_not_allowed', 'Annual periods must come only from the two native headers')
    require(kinds['table_scope'].get('logical_table_complete') is False, 'native_segment_scope_required', 'No complete logical-table claim')
    grid = {}
    for i, cell in enumerate(table.data.table_cells):
        r, c = cell.start_row_offset_idx, cell.start_col_offset_idx
        require(type(cell).__name__ == 'TableCell', 'rich_cell_requires_review', str(i))
        require(cell.row_span == cell.col_span == 1 and cell.end_row_offset_idx == r+1 and cell.end_col_offset_idx == c+1, 'merged_cell_requires_review', str(i))
        require(0 <= r < table.data.num_rows and 0 <= c < 4 and (r,c) not in grid, 'invalid_cell_grid', str(i))
        grid[r,c] = (i, cell)
    missing = {(r,c) for r in range(table.data.num_rows) for c in range(4)} - set(grid)
    require(not missing or missing == {(0,0)}, 'missing_native_cells', str(sorted(missing)))
    if (0,0) not in grid or not grid[0,0][1].text.strip():
        corner = kinds.get('empty_header_corner', {})
        require(corner.get('value') == 'reviewed_empty' and corner.get('position') == [0,0]
                and corner.get('source',{}).get('object_ref') == table.self_ref, 'empty_header_corner_review_required', table.self_ref)
    else:
        require(grid[0,0][1].text.strip() in ('项目','指标'), 'unsupported_annual_corner', grid[0,0][1].text)
    headers = []
    for c, kind in enumerate(('current_period','prior_period','change_header'), 1):
        index, cell = grid[0,c]
        association = kinds.get(kind, {})
        actual = build_source_ref(doc, record, table.self_ref, index)
        require(association.get('source') == actual and association.get('value') == cell.text
                and association.get('source_quote') == cell.text, 'annual_header_association', kind)
        headers.append({'column_index':c, 'cell_index':index, 'cell':_dump(cell), 'source':actual})
    current, prior, change = [header['source']['text'] for header in headers]
    require(re.fullmatch(r'(?:19|20)\d{2}年', current) is not None and re.fullmatch(r'(?:19|20)\d{2}年', prior) is not None
            and int(current[:4]) == int(prior[:4])+1, 'unsupported_annual_periods', current+' / '+prior)
    require(change in ('变动比例','同比增减'), 'unsupported_change_header', change)
    require(not any(CONTINUATION.search(a['source_quote']) for a in associations), 'continuation_requires_review', table.self_ref)
    rows=[]
    for r in range(1,table.data.num_rows):
        li,label = grid[r,0]
        require(bool(label.text.strip()), 'empty_label', str(r))
        require(not re.search(r'(?<!\d)(?:19|20)\d{2}(?!\d)',label.text) and not CONTINUATION.search(label.text), 'annual_label_period_conflict', label.text)
        values=[]
        for c in (1,2,3):
            vi,value=grid[r,c]
            require(bool(value.text.strip()) and NUMBER.fullmatch(value.text) is not None, 'invalid_annual_numeric_cell', str((r,c)))
            if c < 3:
                unit = _row_unit({'row_index':r,'label':label.text,'value':value.text,'label_cell_index':li,'value_cell_index':vi},associations)
                require(unit['unit'] not in ('%','％','百分比','百分点'), 'annual_ratio_value_requires_review', str(r))
            else:
                require(value.text.rstrip().endswith(('%','％')), 'change_unit_not_explicit', str(r))
                unit={'unit':value.text.rstrip()[-1], 'evidence':[{'basis':'exact_value_suffix','source_quote':value.text,'cell_index':vi}], 'denominator_text':None,'denominator_evidence':[]}
            values.append({'column_index':c,'value':value.text,'value_cell_index':vi,'cell':_dump(value),'unit':unit,'header':headers[c-1]})
        require(values[0]['unit']['unit'] == values[1]['unit']['unit'], 'annual_units_conflict', str(r))
        rows.append({'row_index':r,'label':label.text,'label_cell_index':li,'label_cell':_dump(label),'values':values})
    return rows,kinds


def _annual_row_text(row):
    return row['label']+'：'+'；'.join(v['header']['source']['text']+' '+v['value']+' [单位：'+v['unit']['unit']+']' for v in row['values'])


def _render_annual(rows,record,kinds,doc,table):
    prefix=f"来源文档：{record['doc_id']}\n来源公司：{record.get('company','')}"
    context=_context(kinds)
    prefix += ('\n'+context if context else '')+'\n证据范围：原生表格片段；未声称逻辑整表完整'
    return prefix+'\n\n'+'\n'.join(_annual_row_text(row) for row in rows)


def _make_annual_ref(table,rows,record,associations,text):
    scope=next(a for a in associations if a['kind']=='table_scope')
    page=_pages(table)[0]
    return {'schema':ANNUAL_SCHEMA,**_identity(record),'object_ref':table.self_ref,
            'table_sha256':object_hash(_dump(table)),'physical_page':page,'row_indices':[r['row_index'] for r in rows],
            'cells':[{'row_index':r['row_index'],'cell_indices':[r['label_cell_index']]+[v['value_cell_index'] for v in r['values']],
                      'cells':[r['label_cell']]+[v['cell'] for v in r['values']],
                      'cell_sha256':[object_hash(c) for c in [r['label_cell']]+[v['cell'] for v in r['values']]],
                      'units':[v['unit'] for v in r['values']]} for r in rows],
            'headers':[v['header'] for v in rows[0]['values']],
            'table_provenance':[_dump(p) for p in table.prov], 'coordinate_metadata':record['page_coordinates'].get(str(page)),
            'cell_page_assignment':'inherited_from_verified_single_page_table; cell_has_no_native_page_field',
            'association_ids':[a['id'] for a in associations],'associations_sha256':object_hash(associations),
            'split':record['split'],'encoding_text_sha256':text_hash(text),'evidence_scope':'native_segment',
            'logical_table_complete':False,'excluded_native_refs':scope.get('excluded_native_refs',[])}


def adapt_annual_table(doc,table,record,associations,tokenizer,max_tokens=512):
    try:
        require(type(max_tokens) is int and 0 < max_tokens <= 512,'invalid_chunk_budget','1..512 required')
        rows,kinds=_prepare_annual(doc,table,record,associations)
        groups,current=[],[]
        for row in rows:
            require(count_tokens(_render_annual([row],record,kinds,doc,table),tokenizer)<=max_tokens,'single_row_over_budget',str(row['row_index']))
            if current and count_tokens(_render_annual(current+[row],record,kinds,doc,table),tokenizer)>max_tokens:
                groups.append(current); current=[]
            current.append(row)
        if current:groups.append(current)
        chunks=[]
        for group in groups:
            text=_render_annual(group,record,kinds,doc,table)
            ref=_make_annual_ref(table,group,record,associations,text)
            raw='\n'.join(_annual_row_text(r) for r in group)
            chunks.append({'chunk_id':'native_table_'+object_hash(ref),'status':'accepted','doc_id':record['doc_id'],
                'source_sha256':record['pdf_sha256'],'strategy_version':STRATEGY,'company':record.get('company'),
                'table_family':ANNUAL_FAMILY,'logical_table_complete':False,'evidence_scope':'native_segment',
                'split':record['split'],'body_pages':_pages(table),'pages':_pages(table),'rows':group,'chunk_ref':ref,
                'context_pages':sorted({p for a in associations for p in a['source']['physical_pages']}),
                'source_refs':[build_source_ref(doc,record,table.self_ref)],'raw_text':raw,'text':raw,
                'embedding_text':text,'evidence_text':text,'bm25_text':text,'embedding_text_sha256':text_hash(text),'bm25_text_sha256':text_hash(text),
                'token_count':count_tokens(text,tokenizer),'cache_identity':object_hash(ref),
                'raw_original':{'native_table':_dump(table),'native_table_sha256':object_hash(_dump(table)), 'row_indices':[r['row_index'] for r in group]},
                'associations':associations,'corrections':[],
                'validation':{'known_error':False,'native_structure':'verified','all_rows_preserved':True,'final_local_token_budget':max_tokens},
                'model_run_ref':{'kind':'deterministic_native_adapter','generation_calls':0,'model_request':None}})
        return {'status':'accepted','chunks':chunks,'review_reasons':[],'corrections':[],'row_count':len(rows),'table_ref':table.self_ref}
    except NativeTableError as exc:
        return {'status':'needs_review','chunks':[],'review_reasons':[{'code':exc.code,'detail':exc.detail}],'table_ref':getattr(table,'self_ref',None),'corrections':[]}


def adapt_table(doc,table,record,associations,tokenizer,max_tokens=512):
    annual=any(a.get('kind')=='table_scope' and a.get('value')==ANNUAL_FAMILY for a in associations)
    adapter=adapt_annual_table if annual else adapt_simple_table
    return adapter(doc,table,record,associations,tokenizer,max_tokens)
