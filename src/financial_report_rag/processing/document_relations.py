"""Candidate relations and conservative validation of immutable parser observations."""

from collections import defaultdict
from hashlib import sha256
import re
import unicodedata

VERSION = "financial.document_relations.v1"
VALIDATOR_VERSION = "source_grid_layout_v2"
DECISIONS = frozenset({"positive", "negative", "unknown"})
KINDS = {
    "continues_to": (("TableFragment", "Paragraph"), ("TableFragment", "Paragraph"),
                     "document boundary", "one predecessor and successor", "physical order and continuity cue", "reversal, cycle, reset"),
    "belongs_to": (("TableFragment", "Paragraph", "Heading", "Section", "Caption", "UnitDeclaration", "Footnote"),
                   ("Section",), "document section", "one immediate section", "section heading and boundary", "intervening section, cycle"),
    "caption_of": (("Caption", "Heading", "Paragraph"), ("TableFragment",),
                   "table", "one caption, one table", "explicit title and layout", "competing title, unit or checkbox"),
    "row_label_of": (("TableCell",), ("TableCell",),
                     "table row", "one label per value", "same native row and label position", "different rows"),
    "column_header_of": (("TableCell",), ("TableCell",),
                         "table column", "one leaf header per value", "aligned column, header cue and active row range", "wrong column or reset"),
    "parent_header_of": (("TableCell",), ("TableCell",),
                         "header hierarchy", "one immediate parent", "higher row and inclusive column span", "crossing span, cycle"),
    "unit_applies_to": (("UnitDeclaration", "TableCell", "Footnote", "Paragraph"), ("TableFragment", "TableRow", "TableCell"),
                        "table/row/column/cell", "one unit per explicit scope", "literal unit and applicable scope", "local override, competing declaration"),
    "footnote_applies_to": (("Footnote", "Paragraph"), ("TableFragment", "TableRow", "TableCell"),
                            "table or marked row", "multiple distinct footnotes", "explicit marker or named scope", "marker or scope mismatch"),
    "explains": (("Paragraph", "Footnote"), ("TableFragment", "TableRow", "TableCell"),
                 "disclosure context", "many-to-many", "explicit causal language and referenced metric", "other metric, period or scope"),
    "same_metric_as": (("TableCell", "Paragraph"), ("TableCell", "Paragraph"),
                        "document comparison", "many-to-many", "explicit definition, subject and scope", "different definitions"),
    "related_metric_to": (("TableCell", "Paragraph"), ("TableCell", "Paragraph"),
                           "document comparison", "many-to-many", "explicit shared measure or calculation", "mere textual proximity"),
    "comparable_with": (("TableCell", "Paragraph"), ("TableCell", "Paragraph"),
                         "document comparison", "many-to-many", "verified subject, period, unit and definition", "different scope or basis"),
}
HIGH_RISK = frozenset(KINDS) - {"belongs_to", "caption_of", "related_metric_to"}
EDGE_FIELDS = ("relation_id", "source_id", "target_id", "relation_type", "scope",
               "evidence_refs", "decision", "validation_status", "reason_codes",
               "model_version", "prompt_version")
_UNIT_RE = re.compile(r"(?:单位[:：]\s*(?:人民币)?|[（(])\s*(人民币(?:百万元|万元|千元|元)|亿元|百万元|万元|千元|美元|港元|元/股|元|辆|台|人|股|吨|%|％|百分点)(?=$|[\s）),，;；]|币种)")
_PERIOD = re.compile(r"^(?:20\d\d(?:年(?:度|末|初|底|同期)?|[/-]\d{1,2}(?:[/-]\d{1,2})?)|第[一二三四1234]季(?:度)?|本[报告期年]*(?:期|年|期末)|上(?:期|年|年同期)|期[初末])$")
_NUMERIC = re.compile(r"^(?:人民币|美元|港元)?[+\-−－]?[\d,，]+(?:[.．]\d+)?(?:[%％])?$")
_CAUSAL = re.compile(r"主要(?:是|系|由于)|原因|导致|所致|受.{0,20}影响|由于|系因|主要为|因.{1,20}(?:增长|下降|增加|减少|变化)")
_BARE_UNITS = frozenset({"元", "千元", "万元", "百万元", "亿元", "美元", "港元", "辆", "台", "人", "股", "吨", "%", "百分点"})
_MARKER = re.compile(r"[（(]\s*注\s*([0-9一二三四五六七八九十]*)\s*[）)]|\[(\d+)\]|[＊*†‡]")
_HEADING = re.compile(r"^(?:[一二三四五六七八九十]+[、．.]|[（(][一二三四五六七八九十]+[）)]|\d+[、.)．]|第.{1,8}[章节])")
_CHECKBOX = re.compile(r"[□√☑☒]|[\ue000-\uf8ff]")
_METRIC_END = re.compile(r"(?:损益|收入|利润|成本|销量|资产|负债|采购额|销售额|净额|收益|费用|流量|流出|流入|余额|金额|总计|比例|占比)")


def compact(value):
    return "".join(unicodedata.normalize("NFKC", value or "").split())


def schema():
    return {
        "schema": VERSION, "validator_version": VALIDATOR_VERSION,
        "decisions": sorted(DECISIONS),
        "validation_statuses": ["proposed", "accepted", "rejected", "unresolved"],
        "edge_fields": list(EDGE_FIELDS),
        "relations": {
            kind: {"source_types": src, "target_types": dst, "direction": "source_to_target",
                   "scope": scope, "cardinality": card, "necessary_evidence": evidence,
                   "conflict_conditions": conflicts, "transitive": False,
                   "inheritance": "only through explicit validated scope edges" if kind == "unit_applies_to" else False}
            for kind, (src, dst, scope, card, evidence, conflicts) in KINDS.items()
        },
    }


def candidate_id(kind, source_id, target_id):
    return "r" + sha256(f"{kind}\0{source_id}\0{target_id}".encode()).hexdigest()[:15]


def make_candidate(kind, source, target):
    return {
        "relation_id": candidate_id(kind, source["element_id"], target["element_id"]),
        "relation_type": kind, "source_id": source["element_id"], "target_id": target["element_id"],
        "scope": {"document_ids": sorted({source["document_id"], target["document_id"]}),
                  "physical_pages": sorted({e["physical_page"] for e in (source, target) if e["physical_page"] is not None}),
                  "kind": KINDS[kind][2]},
    }


def _text(element):
    return compact(element.get("raw_text"))


def _col(element):
    return element.get("column_index")


def _row(element):
    return element.get("row_index")


def _span(element, axis):
    key = "column_index" if axis == "column" else "row_index"
    position = element.get(key)
    width = element.get(f"{axis}_span")
    if position is None or width is None:
        return None
    return position, position + width


def _overlap(a, b, axis, *, contains=False):
    one, two = _span(a, axis), _span(b, axis)
    if one is None or two is None:
        return False
    if contains:
        return one[0] <= two[0] and two[1] <= one[1]
    return one[0] < two[1] and two[0] < one[1]


def _raw_unit(element):
    match = _UNIT_RE.search(element.get("raw_text") or "")
    return compact(match.group(1)) if match else (_text(element) if _text(element) in _BARE_UNITS else None)


def _header(element):
    text = _text(element)
    return bool(text and (not _NUMERIC.fullmatch(text) or _PERIOD.fullmatch(text)) and (
        element.get("flags", {}).get("column_header") or _PERIOD.fullmatch(text) or
        _row(element) == 0 and len(text) < 32
        or (element.get("column_span") or 0) > 1 and len(text) < 32))


def _after(source, target):
    a, b = source.get("bbox"), target.get("bbox")
    if source["physical_page"] == target["physical_page"] and a and b and a[1] != b[1]:
        return a[1] < b[1]
    return (source["physical_page"] or 0, source["reading_order"]) < (
        target["physical_page"] or 0, target["reading_order"])


def _vertical_gap(source, target):
    a, b = source.get("bbox"), target.get("bbox")
    return b[1] - a[3] if a and b and source["physical_page"] == target["physical_page"] else None


def _left_close(a, b):
    return bool(a.get("bbox") and b.get("bbox") and abs(a["bbox"][0] - b["bbox"][0]) <= 30)


def _metric(element):
    text = re.sub(r"\([^)]*\)", "", _text(element))
    return text if 2 <= len(text) <= 55 and _METRIC_END.search(text) else ""


def _similar_metric(a, b):
    def bigrams(text):
        return {text[n:n + 2] for n in range(len(text) - 1)}

    if a == b or a in b or b in a or a[-2:] == b[-2:]:
        return True
    pair_a, pair_b = bigrams(a), bigrams(b)
    return len(pair_a & pair_b) >= 2 and len(pair_a & pair_b) / len(pair_a | pair_b) >= .28


def _closest_period(element, elements):
    headers = [e for e in elements.values() if e["element_type"] == "TableCell"
               and _same_table(e, element) and _row(e) is not None and _row(element) is not None
               and _row(e) < _row(element) and _overlap(e, element, "column") and _PERIOD.fullmatch(_text(e))]
    return max(headers, key=_row) if headers else None


def _table(elements, element):
    return element if element["element_type"] == "TableFragment" else elements.get(element.get("parent_id"))


def _same_table(a, b):
    return bool(a.get("parent_id") and a["parent_id"] == b.get("parent_id"))


def _marked(text):
    return set(match.group().strip() for match in _MARKER.finditer(text))


def generate_candidates(elements):
    """Generate context-sensitive but permissive candidates before labels or models."""
    records = list(elements.values())
    by_type, by_page, by_table = defaultdict(list), defaultdict(list), defaultdict(list)
    for e in records:
        by_type[e["element_type"]].append(e)
        if e["physical_page"] is not None:
            by_page[(e["document_id"], e["physical_page"])].append(e)
        if e["element_type"] == "TableCell" and e.get("parent_id"):
            by_table[e["parent_id"]].append(e)
    output = {}

    def add(kind, source, target):
        if source["element_id"] != target["element_id"]:
            record = make_candidate(kind, source, target)
            output[record["relation_id"]] = record

    for cells in by_table.values():
        indexed = [e for e in cells if _row(e) is not None and _col(e) is not None]
        for target in indexed:
            row = _row(target)
            if _col(target) > 0 and _text(target):
                for source in indexed:
                    if _row(source) == row and _col(source) < _col(target):
                        add("row_label_of", source, target)
                        if _raw_unit(source):
                            add("unit_applies_to", source, target)
                    if (_row(source) == row and _col(source) > 0 and _col(source) != _col(target)
                            and _NUMERIC.fullmatch(_text(source)) and _NUMERIC.fullmatch(_text(target))):
                        add("comparable_with", source, target)
                    if (_row(source) < row and _overlap(source, target, "column")
                            and _raw_unit(source) and _header(source)):
                        add("unit_applies_to", source, target)
                    if _row(source) < row and (_row(source) <= 3 or row - _row(source) <= 3 or _header(source)):
                        if _col(source) > 0 and abs(_col(source) - _col(target)) <= 2 or _overlap(source, target, "column"):
                            add("column_header_of", source, target)
                            if _header(source) and _header(target):
                                add("parent_header_of", source, target)

    for source in by_type["TableFragment"]:
        page = source["physical_page"]
        if page is None:
            continue
        for target in by_page[source["document_id"], page + 1]:
            if target["element_type"] != "TableFragment":
                continue
            first, second = source["flags"].get("ncols"), target["flags"].get("ncols")
            if first is None or second is None or abs(first - second) > 2:
                continue
            for head in by_table[source["element_id"]]:
                if not _header(head) or _col(head) in (None, 0):
                    continue
                for value in by_table[target["element_id"]]:
                    if _overlap(head, value, "column"):
                        add("column_header_of", head, value)
                        if _raw_unit(head):
                            add("unit_applies_to", head, value)

    for e in records:
        page = e["physical_page"]
        kind = e["element_type"]
        if page is None:
            continue
        document = e["document_id"]
        local = by_page[document, page]
        adjacent = local + by_page[document, page - 1] + by_page[document, page + 1]
        if kind in KINDS["belongs_to"][0]:
            for section in adjacent:
                if section["element_type"] == "Section":
                    add("belongs_to", e, section)
        if kind in ("TableFragment", "Paragraph"):
            for nxt in local + by_page[document, page + 1]:
                if nxt["element_type"] == kind and _after(e, nxt):
                    add("continues_to", e, nxt)
        if kind in KINDS["caption_of"][0] and len(_text(e)) <= 100:
            for table in local:
                if table["element_type"] == "TableFragment":
                    add("caption_of", e, table)
        raw = _text(e)
        kind_unit = kind in ("UnitDeclaration", "Footnote", "Paragraph") and (bool(_raw_unit(e)) or kind == "UnitDeclaration")
        kind_note = kind == "Footnote" or kind == "Paragraph" and re.match(r"^(?:注[0-9：:]?|说明[：:])", raw)
        # Permit a related paragraph without a causal cue to enter the test set.
        kind_explain = kind in ("Paragraph", "Footnote") and len(raw) >= 4
        if kind_unit or kind_note or kind_explain:
            for item in adjacent:
                t = item["element_type"]
                if t not in ("TableFragment", "TableCell", "TableRow"):
                    continue
                if kind_unit:
                    add("unit_applies_to", e, item)
                if kind_note:
                    add("footnote_applies_to", e, item)
                if kind_explain and (t == "TableFragment" and item["physical_page"] == page or
                                     t == "TableCell" and _col(item) == 0 and _metric(item)):
                    add("explains", e, item)

    # A report-level metric lookup supplements spatial candidates with remote matches.
    metrics = [(e, _metric(e)) for e in records
               if e["element_type"] == "TableCell" and _col(e) == 0 or e["element_type"] == "Paragraph"]
    metrics = [(e, name) for e, name in metrics if name]
    for source, a in metrics:
        for target, b in metrics:
            if source["element_id"] == target["element_id"]:
                continue
            same_document = source["document_id"] == target["document_id"]
            if a == b or same_document and _similar_metric(a, b):
                for relation in ("same_metric_as", "related_metric_to", "comparable_with"):
                    add(relation, source, target)
    return sorted(output.values(), key=lambda item: item["relation_id"])


def _outcome(value, reason):
    return value, reason


def _scope_heading(elements, element):
    table = _table(elements, element) or element
    candidates = [e for e in elements.values()
                  if e["document_id"] == table["document_id"] and e["element_type"] in ("Heading", "Section")
                  and e["physical_page"] in (table["physical_page"], (table["physical_page"] or 0) - 1)
                  and _after(e, table)]
    return _text(max(candidates, key=lambda e: ((e["physical_page"] or 0),
                                               (e.get("bbox") or [0, -1])[1], e["reading_order"]))) if candidates else ""


def _between(elements, start, end, kinds):
    return any(e["document_id"] == start["document_id"]
               and e["element_type"] in kinds and _after(start, e) and _after(e, end)
               and e["physical_page"] in {start["physical_page"], end["physical_page"]}
               for e in elements.values())


def source_proof(relation, elements):
    """Return supported, contradicted or indeterminate from source observations."""
    src, dst = (elements[relation[key]] for key in ("source_id", "target_id"))
    kind = relation["relation_type"]
    a, b = _text(src), _text(dst)
    page_a, page_b = src["physical_page"], dst["physical_page"]
    same_doc = src["document_id"] == dst["document_id"]
    s_types, t_types = KINDS[kind][:2]
    if src["element_type"] not in s_types or dst["element_type"] not in t_types:
        return _outcome(False, "invalid_endpoint_types")
    if not same_doc and kind not in {"same_metric_as", "related_metric_to", "comparable_with"}:
        return _outcome(False, "cross_document_scope")
    if kind in {"row_label_of", "column_header_of", "parent_header_of"}:
        if not _same_table(src, dst) or page_a != page_b:
            return _outcome(None, "no_verified_cross_fragment_binding")
        if kind == "row_label_of":
            if not _overlap(src, dst, "row") or _col(src) is None or _col(dst) is None or _col(src) >= _col(dst):
                return _outcome(False, "not_same_row_or_left_label")
            if a and not _NUMERIC.fullmatch(a) and (_col(src) == 0 or src["flags"].get("row_header")):
                return _outcome(True, "source_row_and_label_position")
            return _outcome(None, "label_identity_unconfirmed")
        if _row(src) is None or _row(dst) is None or _row(src) >= _row(dst):
            return _outcome(False, "header_not_above_target")
        if not _overlap(src, dst, "column", contains=kind == "parent_header_of"):
            return _outcome(False, "header_column_conflict")
        if a and _NUMERIC.fullmatch(a) and not (_PERIOD.fullmatch(a) and src["flags"].get("column_header")):
            return _outcome(False, "numeric_cell_is_not_a_header")
        if kind == "parent_header_of":
            if (_header(src) and _header(dst) and
                    (src.get("column_span") or 0) > (dst.get("column_span") or 0)):
                return _outcome(True, "nested_source_grid_spans")
            return _outcome(None, "header_hierarchy_unverified")
        if not _header(src):
            return _outcome(None, "header_role_unverified")
        for e in elements.values():
            if (e["element_type"] == "TableCell" and _same_table(e, dst) and _row(e) is not None and
                    _row(src) < _row(e) < _row(dst) and _overlap(e, dst, "column") and
                    _PERIOD.fullmatch(_text(e)) and _text(e) != a and
                    (src.get("column_span") or 1) <= (e.get("column_span") or 1)):
                return _outcome(False, "header_superseded_by_later_period")
        # Use a non-leaf header via parent_header_of when a real child is available.
        if (_PERIOD.fullmatch(a) or src["flags"].get("column_header")) and not (
                (src.get("column_span") or 1) > 1 and
                any(e["element_type"] == "TableCell" and _same_table(e, dst) and _row(e) is not None
                    and _row(src) < _row(e) < _row(dst) and _header(e) and _overlap(e, dst, "column")
                    for e in elements.values())):
            return _outcome(True, "aligned_observed_header")
        return _outcome(None, "leaf_header_unverified")

    if kind == "caption_of":
        if _raw_unit(src) or _CHECKBOX.search(a) or not a:
            return _outcome(False, "unit_or_control_not_caption")
        gap = _vertical_gap(src, dst)
        native = src.get("parser_native_id") in dst["flags"].get("captions", ())
        if native and (len(a) <= 100) and (gap is None or -24 <= gap <= 55):
            return _outcome(True, "native_caption_and_literal_scope")
        if (page_a == page_b and gap is not None and 0 <= gap <= 88 and _left_close(src, dst)
                and (src["element_type"] == "Heading" and not re.search("[。!?！？]", a)
                     or len(a) <= 26 and re.search(r"(?:情况|指标|项目|明细|统计|清单|表)$", a))
                and not _between(elements, src, dst, {"TableFragment", "Heading"})):
            return _outcome(True, "adjacent_explicit_title_boundary")
        if page_a != page_b or gap is not None and gap < -14 or _between(elements, src, dst, {"Heading", "TableFragment"}):
            return _outcome(False, "title_scope_separated")
        return _outcome(None, "caption_scope_unverified")

    if kind == "belongs_to":
        if not _after(dst, src):
            return _outcome(False, "section_starts_after_element")
        if _CHECKBOX.search(b) or not b:
            return _outcome(False, "invalid_section_marker")
        if page_a == page_b and not _between(elements, dst, src, {"Section"}):
            return _outcome(True, "active_source_section")
        if _between(elements, dst, src, {"Section"}):
            return _outcome(False, "intervening_section")
        return _outcome(None, "cross_page_section_unverified")

    if kind == "unit_applies_to":
        unit = _raw_unit(src)
        if not unit:
            return _outcome(None, "literal_unit_not_observed")
        if dst["element_type"] == "TableCell":
            if (b.endswith("%") or "%" in b) and unit != "%":
                return _outcome(False, "unit_conflicts_with_literal_percent")
            if re.match(r"^(?:美元|港元)", b) and not b.startswith(unit):
                return _outcome(False, "explicit_currency_override")
        if src["element_type"] == "TableCell":
            if _same_table(src, dst) and _overlap(src, dst, "row") and _col(src) == 0:
                return _outcome(True, "literal_row_label_unit")
            if (_same_table(src, dst) and _row(src) is not None and _row(dst) is not None
                    and _row(src) < _row(dst) and _overlap(src, dst, "column") and _header(src)
                    and bool(_NUMERIC.fullmatch(b))):
                return _outcome(True, "literal_aligned_column_unit")
            if page_a != page_b:
                return _outcome(None, "deferred_cross_fragment_unit_scope")
            return _outcome(False, "row_unit_out_of_scope")
        table = _table(elements, dst)
        if not table:
            return _outcome(None, "target_table_not_observed")
        gap = _vertical_gap(src, table)
        if page_a == page_b and gap is not None and -8 <= gap <= 82:
            if _between(elements, src, table, {"UnitDeclaration", "TableFragment", "Heading"}):
                return _outcome(False, "unit_scope_redefined_or_separated")
            if re.search(r"单位[:：]", a):
                return _outcome(True, "explicit_unit_before_target_table")
        if page_a == page_b and (gap is not None and gap < -12 or
                                 _between(elements, src, table, {"UnitDeclaration", "TableFragment", "Heading"})):
            return _outcome(False, "unit_out_of_source_scope")
        return _outcome(None, "unit_scope_unverified")

    if kind == "footnote_applies_to":
        table = _table(elements, dst)
        native = table and src.get("parser_native_id") in table["flags"].get("footnotes", ())
        marks = _marked(b)
        if dst["element_type"] == "TableCell" and marks and re.match(r"^(?:[（(]注[）)]|注[0-9：:]?|[＊*†‡])", a):
            gap = _vertical_gap(table or dst, src)
            if page_a == page_b and (native or gap is not None and -4 <= gap <= 38):
                return _outcome(True, "observed_marked_row_and_adjacent_note")
        if page_a != page_b or not native and table and _between(elements, table, src, {"TableFragment", "Heading"}):
            return _outcome(False, "footnote_scope_separated")
        return _outcome(None, "explicit_footnote_target_unverified")

    if kind == "explains":
        if not _CAUSAL.search(a):
            return _outcome(None, "explicit_explanation_not_observed")
        metric = _metric(dst)
        if metric and metric in a and page_a == page_b:
            return _outcome(True, "explicit_same_metric_causal_text")
        return _outcome(None, "explained_metric_or_scope_unverified")

    if kind == "continues_to":
        if not _after(src, dst) or src["element_type"] != dst["element_type"]:
            return _outcome(False, "invalid_continuation_order_or_type")
        if page_a is None or page_b is None or page_b - page_a > 1:
            return _outcome(None, "page_boundary_not_verified")
        if _between(elements, src, dst, {"Section", "Heading"}):
            return _outcome(False, "continuation_interrupted_by_heading")
        if src["element_type"] == "TableFragment":
            n, m = src["flags"].get("ncols"), dst["flags"].get("ncols")
            if n and m and n != m:
                return _outcome(False, "continuation_column_grid_conflict")
            if page_b > page_a and n and n == m and "续表" in b and _left_close(src, dst):
                return _outcome(True, "literal_continuation_and_consistent_grid")
            return _outcome(None, "table_continuity_without_explicit_scope")
        if a.endswith(("。", "！", "？", "!", "?")) or _HEADING.match(b):
            return _outcome(False, "closed_paragraph_or_new_heading")
        return _outcome(None, "syntactic_continuity_unverified")

    if (kind == "comparable_with" and same_doc and _same_table(src, dst) and _row(src) == _row(dst)
            and _NUMERIC.fullmatch(a) and _NUMERIC.fullmatch(b) and a.endswith("%") == b.endswith("%")):
        left, right = _closest_period(src, elements), _closest_period(dst, elements)
        if left and right and _text(left) != _text(right) and _row(left) == _row(right):
            return _outcome(True, "same_disclosed_row_parallel_period_headers")
    first, second = _scope_heading(elements, src), _scope_heading(elements, dst)
    different_scopes = ("合并" in first and "母公司" in second or "母公司" in first and "合并" in second)
    if different_scopes and kind != "related_metric_to":
        return _outcome(False, "consolidated_parent_scope_mismatch")
    if kind == "same_metric_as" and a != b and (_metric(src) and _metric(dst)) and same_doc and _same_table(src, dst):
        return _outcome(False, "separately_disclosed_metric_labels")
    return _outcome(None, "metric_definition_and_comparison_basis_unverified")


def prediction(candidate, decision, evidence_refs, reason_codes, *, model=None, prompt=None,
               status="proposed", error=None):
    return {**candidate, "evidence_refs": list(evidence_refs), "decision": decision,
            "validation_status": status, "reason_codes": list(reason_codes),
            "model_version": model, "prompt_version": prompt, "technical_error": error}


def rule_predictions(candidates, elements):
    output = []
    for candidate in candidates:
        proof, reason = source_proof(candidate, elements)
        decision = {True: "positive", False: "negative", None: "unknown"}[proof]
        output.append(prediction(candidate, decision, [candidate["source_id"], candidate["target_id"]],
                                 [reason], prompt=VALIDATOR_VERSION))
    return validate_predictions(output, elements)


def validate_predictions(predictions, elements):
    result = []
    for original in predictions:
        item = {**original, "reason_codes": list(original["reason_codes"])}
        result.append(item)
        if item.get("technical_error"):
            item["validation_status"] = "unresolved"
            continue
        evidence = item["evidence_refs"]
        if any(ref not in elements or not elements[ref].get("source_ref") for ref in evidence):
            item.update(technical_error="evidence_not_found", validation_status="unresolved")
            continue
        if item["decision"] != "positive":
            item["validation_status"] = "unresolved" if item["decision"] == "unknown" else "proposed"
            continue
        if not {item["source_id"], item["target_id"]}.issubset(evidence):
            item["validation_status"] = "unresolved"
            item["reason_codes"].append("endpoint_evidence_required")
            continue
        proof, reason = source_proof(item, elements)
        item["validation_status"] = {True: "accepted", False: "rejected", None: "unresolved"}[proof]
        item["reason_codes"].append(reason)

    exclusive = defaultdict(list)
    exclusive_target = {"belongs_to": "source_id", "caption_of": "target_id", "row_label_of": "target_id",
                        "column_header_of": "target_id", "parent_header_of": "target_id",
                        "unit_applies_to": "target_id"}
    for item in result:
        if item["validation_status"] != "accepted":
            continue
        kind = item["relation_type"]
        if kind in exclusive_target:
            exclusive[kind, item[exclusive_target[kind]]].append(item)
        if kind == "continues_to":
            exclusive[kind, "out", item["source_id"]].append(item)
            exclusive[kind, "in", item["target_id"]].append(item)
    for group in exclusive.values():
        if len(group) > 1:
            units = {_raw_unit(elements[item["source_id"]]) for item in group}
            if group[0]["relation_type"] == "unit_applies_to" and len(units) == 1:
                continue
            for item in group:
                item["validation_status"] = "unresolved"
                item["reason_codes"].append("competing_supported_edges")
    # A verified continuation is strictly forward in physical/source order.
    # The same order check and row precedence make heading/header cycles impossible.
    return result


def build_structures(elements, relations):
    accepted = [edge for edge in relations
                if edge["validation_status"] == "accepted" and edge["decision"] == "positive"]
    by_node = defaultdict(lambda: defaultdict(list))
    successors, predecessors = {}, set()
    for edge in accepted:
        src, dst, kind = edge["source_id"], edge["target_id"], edge["relation_type"]
        node = src if kind in {"belongs_to", "continues_to", "explains"} else dst
        by_node[node][kind].append(edge)
        if kind == "continues_to" and elements[src]["element_type"] == "TableFragment":
            successors[src] = dst
            predecessors.add(dst)

    members = defaultdict(list)
    for e in elements.values():
        if e["element_type"] == "TableCell" and e.get("parent_id"):
            members[e["parent_id"]].append(e)
    tables = []
    for e in elements.values():
        table_id = e["element_id"]
        if e["element_type"] != "TableFragment" or table_id in predecessors:
            continue
        chain = [table_id]
        while chain[-1] in successors and successors[chain[-1]] not in chain:
            chain.append(successors[chain[-1]])
        table = {"logical_table_id": table_id, "fragment_ids": chain, "bindings": [],
                 "physical_pages": sorted({elements[ref]["physical_page"] for ref in chain if elements[ref]["physical_page"] is not None}),
                 "caption_ids": [p["source_id"] for ref in chain for p in by_node[ref]["caption_of"]],
                 "section_ids": [p["target_id"] for ref in chain for p in by_node[ref]["belongs_to"]],
                 "unit_ids": [p["source_id"] for ref in chain for p in by_node[ref]["unit_applies_to"]],
                 "footnote_ids": [p["source_id"] for ref in chain for p in by_node[ref]["footnote_applies_to"]]}
        for fragment in chain:
            for cell in members[fragment]:
                cell_id = cell["element_id"]
                if not _NUMERIC.fullmatch(_text(cell)) or (_col(cell) or 0) == 0:
                    continue
                links = by_node[cell_id]
                row = links["row_label_of"]
                headers = links["column_header_of"]
                path = [headers[0]["source_id"]] if headers else []
                parents = []
                while path and by_node[path[0]]["parent_header_of"]:
                    parent = by_node[path[0]]["parent_header_of"][0]
                    if parent["source_id"] in path:
                        break
                    path.insert(0, parent["source_id"])
                    parents.append(parent)
                local_units = links["unit_applies_to"]
                table_units = by_node[fragment]["unit_applies_to"]
                raw = _text(cell)
                if raw.endswith("%") or raw.startswith(("美元", "港元")):
                    table_units = []
                units = local_units or table_units
                footnotes = links["footnote_applies_to"] + by_node[fragment]["footnote_applies_to"]
                binding = {"cell_id": cell_id, "fragment_id": fragment, "value_raw": cell["raw_text"],
                           "row_label_id": row[0]["source_id"] if row else None, "header_path": path,
                           "unit_ids": [u["source_id"] for u in units],
                           "fact_period_header_ids": [ref for ref in path if _PERIOD.fullmatch(_text(elements[ref]))],
                           "scope_status": "unknown",
                           "footnote_ids": [n["source_id"] for n in footnotes],
                           "source_ref": cell["source_ref"],
                           "relation_ids": [r["relation_id"] for r in row + headers + parents + units + footnotes]}
                binding["field_status"] = {"row_label": "bound" if row else "missing",
                                           "header_path": "bound" if path else "missing",
                                           "unit": "bound" if units else "unknown",
                                           "period": "bound" if binding["fact_period_header_ids"] else "unknown",
                                           "scope": "unknown", "footnote": "bound" if footnotes else "unknown"}
                table["bindings"].append(binding)
        tables.append(table)
    return {
        "logical_tables": tables,
        "header_trees": [e for e in accepted if e["relation_type"] in {"parent_header_of", "column_header_of"}],
        "section_hierarchy": [e for e in accepted if e["relation_type"] == "belongs_to"],
        "paragraph_context": [e for e in accepted if e["relation_type"] in {"continues_to", "explains"}
                              and elements[e["source_id"]]["element_type"] != "TableFragment"],
        "footnote_mapping": [e for e in accepted if e["relation_type"] == "footnote_applies_to"],
    }
