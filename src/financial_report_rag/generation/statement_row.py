"""Read an explicitly requested cash-flow line from a retrieved original statement."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import re

import pymupdf


# A full match keeps adjustments, unit conversions and additional questions out
# of this narrow path. The requested label must itself be on a printed row.
_REQUEST = re.compile(
    r"(?:请问)?(?P<company>[^，,。？?]{2,35}?)(?P<report>20\d{2})年(?:年度报告|年报)"
    r"(?:的)?(?P<title>合并现金流量表|母公司现金流量表)(?:中)?[，,]?"
    r"(?P<year>20\d{2})年(?P<label>[^？?。；;]{2,65}?)(?:是多少|为多少)[？?]?"
)
_UNIT = re.compile(r"[（(]除特[别殊]注明外[，,]金额单位均为(人民币(?:元|千元|万元))[）)]")
_MONEY = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def _text(text):
    return "".join(text.split())


def _named_source(pdf, legal_name, requested_name, year, visible):
    # Both filing identity and short name must come from this exact PDF.
    if 1 not in visible or legal_name + year + "年年度报告" not in _text(pdf[0].get_text()):
        return None
    alias_page = None
    calendar_page = None
    for number in visible:
        lines = [_text(line) for line in pdf[number - 1].get_text().splitlines() if line.strip()]
        if requested_name != legal_name and alias_page is None:
            for i in range(len(lines) - 3):
                if lines[i:i + 4] == ["公司的中文名称", legal_name, "公司的中文简称", requested_name]:
                    alias_page = number
                    break
        if calendar_page is None and legal_name in lines and year + "年度" in lines:
            if any(re.fullmatch(r"自公历1月1日起至12月31日止为一个会计年度[。.]?", line) for line in lines):
                calendar_page = number
        if calendar_page and (alias_page or requested_name == legal_name):
            return sorted({1, calendar_page} | ({alias_page} if alias_page else set()))
    return None


def _original_row(pdf, page_number, request, legal_name):
    page = pdf[page_number - 1]
    tables = page.find_tables(strategy="lines").tables
    if len(tables) != 1:
        return None
    table = tables[0]
    # Intervening headings/paragraphs invalidate the title-to-table association.
    before = page.get_textbox((0, 0, page.rect.width, table.bbox[1]))
    lines = [_text(line) for line in before.splitlines() if line.strip()]
    if len(lines) < 4 or lines[-4:-1] != [legal_name, request["title"], request["report"] + "年度"]:
        return None
    unit = _UNIT.fullmatch(lines[-1])
    if not unit:
        return None
    rows = table.rows
    if not rows:
        return None
    headers = [_text(page.get_textbox(box)) if box else None for box in rows[0].cells]
    year_offset = int(request["report"]) - int(request["year"])
    header = "本期金额" if year_offset == 0 else "上期金额"
    if (year_offset not in (0, 1) or headers[0] != "项目"
            or [h for h in headers[1:] if not (h or "").startswith("附注")] != ["本期金额", "上期金额"]):
        return None
    column = headers.index(header)
    requested_label = request["label"]
    matches = []
    for row in rows[1:]:
        if not row.cells[0] or not row.cells[column]:
            continue
        label = _text(page.get_textbox(row.cells[0]))
        if requested_label not in (label, label.removeprefix("其中：")):
            continue
        value = _text(page.get_textbox(row.cells[column]))
        if value and not _MONEY.fullmatch(value):
            return None
        matches.append((value, label, header, unit[1], list(row.cells[column]), list(row.cells[0]),
                        list(rows[0].cells[column]), lines[-1]))
    return matches[0] if len(matches) == 1 else None


def printed_statement_answer(query, formatted, coverage):
    request = _REQUEST.fullmatch(_text(query))
    if not request:
        return None
    scope = formatted.trace.get("config", {}).get("evidence_scope")
    documents = {doc["doc_id"]: doc for doc in coverage.get("documents", [])}
    selected = {ctx.chunk_id: ctx for ctx in formatted.contexts}
    references = {ref["chunk_id"]: ref for ref in formatted.references}
    candidates = {}
    for event in formatted.trace.get("candidates", ()):
        chunk = event.get("chunk", {})
        ctx = selected.get(chunk.get("chunk_id"))
        document = documents.get(chunk.get("doc_id"))
        if ctx is None or ctx.chunk_id not in references or document is None or ctx.source not in document["sources"]:
            continue
        if not (len(document["companies"]) == 1 and chunk.get("source_sha256")
                and request["title"] in _text(ctx.text) and ctx.source == chunk.get("source")):
            continue
        key = ctx.source, chunk["source_sha256"], document["companies"][0], chunk["doc_id"]
        for page_no in ctx.pages:
            candidates.setdefault(key, {}).setdefault(page_no, ctx)
    found = []
    for (source, digest, legal_name, doc_id), pages in candidates.items():
        if scope and doc_id not in scope.get("doc_ids", ()):
            continue
        try:
            path = Path(__file__).resolve().parents[3] / source
            if path.suffix.lower() != ".pdf":
                continue
            data = path.read_bytes()
            if sha256(data).hexdigest() != digest:
                continue
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                allowed = scope.get("allowed_pages", []) if scope else range(1, len(pdf) + 1)
                if isinstance(allowed, dict):
                    allowed = allowed.get(doc_id, [])
                allowed = sorted(n for n in allowed if type(n) is int and 1 <= n <= len(pdf))
                hits = []
                for n in sorted(set(pages).intersection(allowed)):
                    row = _original_row(pdf, n, request, legal_name)
                    if row is not None:
                        hits.append((n, row))
                if not hits:
                    continue
                support = _named_source(pdf, legal_name, request["company"], request["report"], allowed)
                if support is None:
                    continue
                for n, (value, label, header, unit, value_box, label_box, header_box, unit_text) in hits:
                    original_ref = references[pages[n].chunk_id]
                    found.append((value, label, unit, request["year"], {
                        **original_ref, "pages": [n], "support_pages": support, "pdf_sha256": digest,
                        "original_row": {"physical_page": n, "label": label, "column": header,
                                         "value": value, "label_bbox": label_box, "value_bbox": value_box,
                                         "header_bbox": header_box, "unit_declaration": unit_text},
                    }))
        except (OSError, ValueError, RuntimeError):
            continue
    if len(found) != 1:
        return None
    value, label, unit, year, ref = found[0]
    row = ref["original_row"]
    cite = f"[{ref['ref_id']}]"
    if not value:
        gap = f"原报告第 {row['physical_page']} 物理页「{label}」的{row['column']}格为空，此表未列示该项金额。"
        return {"status": "not_found", "answer": gap + cite, "missing": [gap],
                "facts": [], "references": [ref], "generation_mode": "original_statement_row"}
    fact = {"target": label, "period": year + "年", "value": value, "unit": unit,
            "evidence": [{"ref": int(ref["ref_id"].removeprefix("资料")), "quote": text}
                         for text in (label, row["column"], value, row["unit_declaration"])]}
    return {"status": "answered", "answer": f"{year}年{label}为 {value} {unit}。{cite}",
            "missing": [], "facts": [fact], "references": [ref], "generation_mode": "original_statement_row"}
