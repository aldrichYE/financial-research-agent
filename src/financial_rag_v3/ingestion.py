"""Build a complete, local Docling structure snapshot from a registered PDF/native pair."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter

import pypdfium2 as pdfium

from .structure import edge, table_structure

SCHEMA = "financial-rag-v3.docling-structure.1"
CATEGORIES = ("pages", "elements", "cells", "rows", "units", "chunks", "edges")
HEADING_PREFIXES = tuple(map(re.compile, (
    r"第[一二三四五六七八九十百\d]+[章节]", r"[一二三四五六七八九十百]+[、.]",
    r"[（(][一二三四五六七八九十百]+[)）]", r"\d+[、.](?!\d)", r"[(（]\d+[）)]")))
TEXT_ROLES = {"text", "paragraph", "list_item", "section_header", "title", "caption", "footnote",
              "checkbox_selected", "checkbox_unselected", "formula", "code"}
HINTS = (
    ("plan_or_forecast", re.compile("预计|计划|目标|预测")),
    ("risk", re.compile("风险|不确定性")),
    ("accounting_policy", re.compile("会计政策|会计估计|确认为|计量")),
    ("management_explanation", re.compile("主要原因|主要系|主要由于|所致")),
    ("financial_measure", re.compile(r"\d[\d,.]*\s*(?:元|万元|亿元|[%％])")),
)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def pdf_inventory(pdf):
    pages = []
    with pdfium.PdfDocument(str(pdf)) as doc:
        for n in range(len(doc)):
            with closing(doc[n]) as page:
                pages.append(dict(page=n+1, pdf_size=list(page.get_size()), rotation=page.get_rotation()))
    return pages


def native_order(doc):
    """Follow explicit reading order, then account for every unvisited native object."""
    by_id = {}
    for name, entries in doc.items():
        if name in ("body", "furniture"):
            entries = [entries]
        elif not isinstance(entries, list):
            continue
        for i, item in enumerate(entries):
            if not isinstance(item, dict) or "self_ref" not in item:
                raise ValueError(f"unsupported native collection {name}: missing object ID")
            ref = item["self_ref"]
            expected = f"#/{name}" if name in ("body", "furniture") else f"#/{name}/{i}"
            if ref != expected or ref in by_id:
                raise ValueError(f"invalid or duplicate native pointer {ref} in {name}")
            by_id[ref] = (name, item)
    seen, ordered = set(), []
    problems = defaultdict(set)
    for root in ("#/body", "#/furniture", *by_id):
        if root in seen:
            continue
        orphan = root not in ("#/body", "#/furniture")
        stack = [(root, None)]
        while stack:
            ref, parent = stack.pop()
            if ref not in by_id:
                problems[parent].add("dangling_native_reference")
                continue
            if ref in seen:
                problems[ref].add("repeated_or_cyclic_reference")
                continue
            seen.add(ref)
            collection, item = by_id[ref]
            if orphan:
                problems[ref].add("not_reachable_from_native_roots")
            declared_parent = item.get("parent", {}).get("$ref")
            if declared_parent != parent:
                problems[ref].add("native_parent_mismatch")
            ordered.append((collection, item))
            for child in reversed(item.get("children", [])):
                stack.append((child["$ref"], ref))
    return ordered, problems


def text_spans(text, limit=700):
    """Long native paragraphs break at punctuation when possible, preserving every character."""
    start = 0
    while start < len(text):
        end = min(start+limit, len(text))
        if end < len(text):
            marks = list(re.finditer(r"[。！？；;！?\n]", text[start:end]))
            if marks and marks[-1].end() >= limit // 3:
                end = start + marks[-1].end()
        yield start, end
        start = end


def heading_rank(text, native_level):
    for i, pattern in enumerate(HEADING_PREFIXES):
        if pattern.match(text.strip()):
            return i + 1, "numbered_heading_candidate"
    return max(1, min(int(native_level or 1), 20)), "native_level"


def describe(collection, item, problems, known_pages):
    pid = item["self_ref"]
    label = item.get("label", collection)
    prov = item.get("prov", [])
    pages = sorted({p["page_no"] for p in prov if p.get("page_no") in known_pages})
    issues = set(problems.get(pid, ()))
    if any(p.get("page_no") not in known_pages for p in prov):
        issues.add("invalid_physical_page")
    if issues:
        status, reason = "failed", sorted(issues)
    elif collection in ("body", "furniture", "groups"):
        status, reason = "normal", ["structural_container"]
    elif not pages:
        status, reason = "pending_review", ["missing_original_locator"]
    elif label in ("page_header", "page_footer") or item.get("content_layer") == "furniture":
        status, reason = "excluded", ["page_furniture_preserved"]
    elif collection == "tables":
        status, reason = "limited", ["native_grid_only_financial_scope_unverified"]
    elif collection == "pictures":
        status, reason = "limited", ["image_anchor_preserved_no_visual_interpretation"]
    elif collection == "texts" and label in TEXT_ROLES:
        status, reason = ("normal", ["native_text"]) if (item.get("orig") or item.get("text")) else ("pending_review", ["empty_text"])
    else:
        status, reason = "pending_review", ["unsupported_native_object_raw_pointer_retained"]
    return dict(id=pid, kind=label, collection=collection, parent_id=item.get("parent", {}).get("$ref"),
                pages=pages, source_text=item.get("orig", item.get("text", "")),
                normalized_native_text=item.get("text", ""), provenance=prov,
                status=status, reason=reason, native_level=item.get("level"),
                section_path=[], content_layer=item.get("content_layer"))


def normalize(doc, pages):
    data = {name: [] for name in CATEGORIES}
    known_pages = {p["page"] for p in pages}
    ordered, problems = native_order(doc)
    known = {item["self_ref"] for _, item in ordered}
    stack = {}
    for order, (collection, item) in enumerate(ordered):
        obj = describe(collection, item, problems, known_pages)
        obj["order"] = order
        ref, kind = obj["id"], obj["kind"]
        if obj["parent_id"] in known:
            data["edges"].append(edge(ref, obj["parent_id"], "BELONGS_TO", "native_parent_pointer"))
        if kind in ("section_header", "title") and obj["status"] == "normal":
            rank, basis = heading_rank(obj["source_text"], item.get("level"))
            stack = {level: node for level, node in stack.items() if level < rank}
            obj.update(heading_rank=rank, heading_basis=basis)
            stack[rank] = ref
        obj["section_path"] = list(stack.values()) if obj["status"] not in ("failed", "excluded") else []
        data["elements"].append(obj)
        for field, link_type in (("captions", "HAS_CAPTION"), ("footnotes", "QUALIFIED_BY"), ("references", "REFERENCES")):
            for link in item.get(field, []):
                if link["$ref"] in known:
                    data["edges"].append(edge(ref, link["$ref"], link_type, f"native_{field}_pointer"))
                else:
                    obj["status"] = "failed"
                    obj["reason"].append(f"missing_{field}_target")
        if collection == "tables":
            obj["native_shape"] = [item["data"]["num_rows"], item["data"]["num_cols"]]
            obj["native_grid_ref"] = ref + "/data"
            records, issues = table_structure(obj, item)
            if issues:
                obj["reason"].extend(issues)
                if obj["status"] != "failed":
                    obj["status"] = "pending_review"
            for key, items in records.items():
                data[key].extend(items)
        elif collection == "texts" and obj["status"] == "normal":
            headings = obj["section_path"]
            if headings and headings[-1] == ref:
                headings = headings[:-1]
            parent = headings[-1] if headings else obj["parent_id"]
            if headings:
                data["edges"].append(edge(ref, parent, "IN_SECTION", "heading_order_candidate", "candidate"))
            for a, b in text_spans(obj["source_text"]):
                text = obj["source_text"][a:b]
                cid = f"chunk:{ref}:{a}-{b}"
                hints = [name for name, regex in HINTS if regex.search(text)]
                data["chunks"].append(dict(id=cid, kind="paragraph", parent_id=parent, native_kind=kind,
                                           pages=obj["pages"], section_path=obj["section_path"],
                                           source_refs=[ref], charspan=[a,b], header_refs=[],
                                           source_text=text, indexed_text=text,
                                           semantic_hints=hints, hint_basis="lexical_candidate_only",
                                           quality="raw_text_only", verified_facts=[], llm_annotations=[]))
                data["edges"].append(edge(cid, ref, "SUPPORTED_BY", "exact_native_character_span"))
    by_page = defaultdict(list)
    for obj in data["elements"]:
        for n in obj["pages"]:
            by_page[n].append(obj)
    chunk_counts = Counter(n for chunk in data["chunks"] for n in chunk["pages"])
    for p in pages:
        n = p["page"]
        native_page = doc["pages"].get(str(n))
        items = by_page[n]
        states = Counter(obj["status"] for obj in items)
        if not native_page:
            status, reason = "failed", "native_page_missing"
        elif not items:
            status, reason = "pending_review", "native_page_without_located_elements"
        elif states["failed"]:
            status, reason = "failed", "contains_failed_native_object"
        elif states["pending_review"]:
            status, reason = "pending_review", "contains_unresolved_native_object"
        elif states["limited"]:
            status, reason = "limited", "contains_items_with_limited_interpretation"
        elif set(states) == {"excluded"}:
            status, reason = "excluded", "only_excluded_elements"
        else:
            status, reason = "normal", "all_located_items_accounted"
        data["pages"].append({**p, "native_size": native_page.get("size") if native_page else None,
                              "status":status, "reason":reason, "element_ids":[x["id"] for x in items],
                              "element_states":dict(states), "chunks":chunk_counts[n]})
    return data


def cell_pdf_text(pdf, page_record, cell):
    """Read only the cell bbox, after validating native and original coordinate systems."""
    box = cell.get("bbox")
    size, native = page_record["pdf_size"], page_record["native_size"]
    if (not box or not native or page_record["rotation"] != 0
            or abs(size[0] - native["width"]) > 0.02 or abs(size[1] - native["height"]) > 0.02):
        return None
    if box.get("coord_origin") == "TOPLEFT":
        top, bottom = size[1] - box["t"], size[1] - box["b"]
    elif box.get("coord_origin") == "BOTTOMLEFT":
        top, bottom = box["t"], box["b"]
    else:
        return None
    if not (0 <= box["l"] < box["r"] <= size[0]+0.02 and 0 <= bottom < top <= size[1]+0.02):
        return None
    with closing(pdf[page_record["page"] - 1]) as page, closing(page.get_textpage()) as text_page:
        return text_page.get_text_bounded(box["l"]-0.5, bottom-0.5, box["r"]+0.5, top+0.5)


def graph_example(pdf_path, data):
    """Traverse recorded edges and seek one physical-PDF-confirmed label/unit/header/value tuple."""
    out = defaultdict(list)
    for e in data["edges"]:
        out[e["source"], e["type"]].append(e["target"])
    cells = {x["id"]:x for x in data["cells"]}
    units = {x["id"]:x for x in data["units"]}
    pages = {x["page"]:x for x in data["pages"]}
    with pdfium.PdfDocument(str(pdf_path)) as pdf:
        for chunk in data["chunks"]:
            if chunk["kind"] != "table_row" or chunk["quality"] == "quarantined" or len(chunk["pages"]) != 1:
                continue
            row_id, = out[chunk["id"], "BELONGS_TO"]
            table_id, = out[row_id, "BELONGS_TO"]
            row = [cells[x] for x in out[row_id, "HAS_CELL"]]
            if not row or row[0]["col_start"] != 0 or not out[row[0]["id"], "HAS_UNIT"]:
                continue
            label = row[0]
            unit_ids = out[label["id"], "HAS_UNIT"]
            if len(unit_ids) != 1:
                continue
            page = pages[chunk["pages"][0]]
            for value in row[1:]:
                if not re.fullmatch(r"[+−-]?[\d,]+(?:\.\d+)?", value["text"].strip()):
                    continue
                for header in out[value["id"], "HAS_HEADER"]:
                    candidates = (label, cells[header], value)
                    texts = {c["id"]:cell_pdf_text(pdf, page, c) for c in candidates}
                    if any(not text or "".join(text.split()) != "".join(c["text"].split())
                           for c in candidates for text in [texts[c["id"]]]):
                        continue
                    return dict(status="pdf_bbox_text_matched", page=page["page"], chunk_id=chunk["id"],
                                row_id=row_id, table_id=table_id, label_cell=label["id"],
                                unit=units[unit_ids[0]], value_cell=value["id"], header_cell=header,
                                paths=[[chunk["id"],row_id,table_id],
                                       [chunk["id"],row_id,value["id"],header],
                                       [chunk["id"],row_id,label["id"],unit_ids[0]]],
                                pdf_bbox_text=texts,
                                scope="literal label unit, structural column header and numeric cell; no FinancialFact admission")
    return {"status":"no_confirmed_example", "reason":"eligible geometry/edges/text did not all match"}


def build_snapshot(pdf, native, output, *, document_id, expected_pdf_sha256,
                   expected_native_sha256, registration=None, parser_config=None):
    """Export a new snapshot. Only the atomically published receipt marks it consumable."""
    start = perf_counter()
    pdf, native, output = Path(pdf).resolve(strict=True), Path(native).resolve(strict=True), Path(output)
    pdf_sha = digest(pdf)
    native_bytes = native.read_bytes()
    native_sha = hashlib.sha256(native_bytes).hexdigest()
    if (pdf_sha, native_sha) != (expected_pdf_sha256, expected_native_sha256):
        raise ValueError("source SHA-256 mismatch")
    doc = json.loads(native_bytes)
    if (not document_id or doc.get("schema_name") != "DoclingDocument" or
            doc.get("origin", {}).get("mimetype") != "application/pdf" or
            doc["origin"].get("binary_hash") != int(pdf_sha[-16:], 16)):
        raise ValueError("Docling origin does not match registered PDF")
    if not re.fullmatch(r"1\.\d+\.\d+", str(doc.get("version", ""))):
        raise ValueError("unsupported Docling document schema")
    physical_pages = pdf_inventory(pdf)
    page_set = {p["page"] for p in physical_pages}
    for n, p in doc["pages"].items():
        if str(p.get("page_no")) != n or p["page_no"] not in page_set:
            raise ValueError("native page outside physical PDF")
    reg = {}
    if registration:
        record = json.loads(Path(registration).read_bytes())
        for actual_sha, keys in ((pdf_sha, ("source_sha256", "pdf_sha256")),
                                 (native_sha, ("document_json_sha256", "parse_json_sha256", "native_sha256"))):
            supplied = {record[key] for key in keys if key in record}
            if supplied != {actual_sha}:
                raise ValueError(f"registration missing or conflicting identity for {keys[0]}")
        if record.get("doc_id", document_id) != document_id:
            raise ValueError("registration document ID mismatch")
        meta = record.get("source_manifest_record", record)
        reg = {k: meta.get(k) for k in ("company","report_period_start","report_period_end",
                                        "publication_date","source_url","announcement_id")}
    parser_sha = digest(parser_config) if parser_config else None
    if registration and record.get("config_sha256") and record["config_sha256"] != parser_sha:
        raise ValueError("parser configuration hash mismatch")
    identity = dict(schema=SCHEMA, document_id=document_id, pdf_sha256=pdf_sha, native_sha256=native_sha,
                    native_schema=doc["version"], parser_config_sha256=parser_sha, registered_metadata=reg,
                    rules_sha256={n:digest(Path(__file__).with_name(n)) for n in ("ingestion.py", "structure.py")})
    snapshot_id = hashlib.sha256(canonical(identity).encode()).hexdigest()
    register_end = perf_counter()
    data = normalize(doc, physical_pages)
    normalize_end = perf_counter()
    sample = graph_example(pdf, data)
    readback_end = perf_counter()
    if digest(pdf) != pdf_sha or digest(native) != native_sha:
        raise ValueError("registered source changed while processing")
    output.mkdir(parents=True, exist_ok=False)
    artifacts = {}
    for name in CATEGORIES:
        path = output / (name+".jsonl")
        with path.open("x", encoding="utf-8") as f:
            for item in data[name]:
                f.write(canonical(item)+"\n")
        artifacts[path.name] = digest(path)
    sample_path = output / "graph_example.json"
    write_json(sample_path, {**sample, "snapshot_id":snapshot_id})
    artifacts[sample_path.name] = digest(sample_path)
    receipt = dict(**identity, snapshot_id=snapshot_id, status="complete",
                   input_mode="registered_native_replay", pdf_path=str(pdf), native_path=str(native),
                   parser_config_path=str(Path(parser_config).resolve()) if parser_config else None,
                   outputs=artifacts, counts={name:len(data[name]) for name in CATEGORIES},
                   stages=[
                       dict(stage="register_and_reopen", inputs=[pdf_sha, native_sha],
                            output=snapshot_id, elapsed_seconds=round(register_end-start, 5)),
                       dict(stage="native_order_normalize_structure_pack", input=snapshot_id,
                            outputs={k:v for k,v in artifacts.items() if k.endswith(".jsonl")}, elapsed_seconds=round(normalize_end-register_end, 5)),
                       dict(stage="verify_graph_path_in_original", input=snapshot_id,
                            output=artifacts[sample_path.name], status=sample["status"],
                            elapsed_seconds=round(readback_end-normalize_end, 5))],
                   page_statuses=dict(Counter(x["status"] for x in data["pages"])),
                   element_statuses=dict(Counter(x["status"] for x in data["elements"])),
                   verified_facts=0, model_calls=0, elapsed_seconds=round(perf_counter()-start,3))
    pending = output / "receipt.pending"
    write_json(pending, receipt)
    pending.rename(output / "receipt.json")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pdf", "native", "output", "document-id", "pdf-sha256", "native-sha256"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--registration")
    parser.add_argument("--parser-config")
    args = parser.parse_args()
    receipt = build_snapshot(args.pdf, args.native, args.output, document_id=args.document_id,
                             expected_pdf_sha256=args.pdf_sha256, expected_native_sha256=args.native_sha256,
                             registration=args.registration, parser_config=args.parser_config)
    print(canonical({"snapshot_id":receipt["snapshot_id"],"counts":receipt["counts"]}))


if __name__ == "__main__":
    main()
