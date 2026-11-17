"""MinerU middle.json -> project page records.

MinerU is treated as a *parser*, not a chunker: this module only converts its
layout/table output into the same page schema consumed by
``processing.chunker.chunk_pages``.  Chunking, token budgets and the retrieval
contract stay in the project so table units, headers and page provenance can
be enforced deterministically.

The converter works on the post-processed ``para_blocks`` plus
``preproc_blocks`` (provenance only).  It never rewrites cell values: source
anomalies such as ``0,01%`` are preserved and reported for review.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

from ..utils import normalize_whitespace

NUMERIC_RE = re.compile(r"^[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?$")
UNIT_RE = re.compile(r"单位\s*[:：]\s*([^\s，。；;、]+)")
YEAR_RE = re.compile(r"^(?:19|20)\d{2}\s*年?$")
COMMA_DECIMAL_RE = re.compile(r"\d+,\d+%")
AMOUNT_RE = re.compile(
    r"(?<![\d,.])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d{2}|\d{5,})(?![\d.,%％])"
    r"|(?:\d+(?:\.\d+)?)\s*(?:亿|万)(?:元)?"
)
MONEY_UNIT_RE = re.compile(r"(?:人民币)?(?:千|万|百万|亿)?(?:元|美元|港元|欧元)")

HEADER_KEYWORDS = (
    "项目", "金额", "占比", "比重", "年度", "同比", "增减", "本期", "上期",
    "期末", "期初", "营业收入", "营业成本", "毛利率", "分类", "名称", "序号",
    "客户", "供应商", "数量", "单价", "收入", "成本", "利润", "现金流",
    "余额", "账面", "减值", "折旧", "摊销", "研发", "职工", "人数", "比例",
    "率", "合计", "小计", "其中",
)
BOILERPLATE = (
    "说明", "不适用", "适用", "是 □否", "□适用", "□是", "√", "",
    "相关数据同比发生变动", "公司主营业务数据统计口径",
)


def file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass
class Cell:
    text: str
    row: int = 0
    col: int = 0
    rowspan: int = 1
    colspan: int = 1
    is_header: bool = False
    anchor: tuple[int, int] | None = None
    bbox: list[float] | None = None


@dataclass
class TableGrid:
    cells: list[Cell]
    grid: list[list[Cell | None]]
    ncols: int
    header_rows: int
    header_confidence: str
    th_rows: set[int] = field(default_factory=set)

    @property
    def row_count(self) -> int:
        return len(self.grid)


class _TableHTMLParser(HTMLParser):
    """Minimal table parser: MinerU emits plain ``<tr>/<td>`` plus spans."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[dict]] = []
        self._row: list[dict] | None = None
        self._cell: dict | None = None

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            if self._row is None:
                self._row = []
            values = dict(attrs)
            self._cell = {
                "text": [],
                "rowspan": _span(values.get("rowspan")),
                "colspan": _span(values.get("colspan")),
                "th": tag == "th",
            }
        elif tag == "br" and self._cell is not None:
            self._cell["text"].append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in ("td", "th") and self._cell is not None:
            text = normalize_whitespace("".join(self._cell["text"])).strip()
            self._cell["text"] = text
            if self._row is not None:
                self._row.append(self._cell)
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            self._row = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell["text"].append(data)

    def close(self) -> None:  # tolerate unclosed cells
        super().close()
        if self._cell is not None and self._row is not None:
            text = normalize_whitespace("".join(self._cell["text"])).strip()
            self._cell["text"] = text
            self._row.append(self._cell)
            self._cell = None
        if self._row:
            self.rows.append(self._row)
            self._row = None


def _span(value) -> int:
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return 1


def parse_table_html(html: str) -> TableGrid | None:
    if not html or "<tr" not in html.lower():
        return None
    parser = _TableHTMLParser()
    parser.feed(html)
    parser.close()
    if not parser.rows:
        return None

    raw_rows = parser.rows
    ncols = max((sum(cell["colspan"] for cell in row) for row in raw_rows), default=0)
    grid: list[list[Cell | None]] = [[] for _ in raw_rows]
    cells: list[Cell] = []
    th_rows: set[int] = set()

    for r, row in enumerate(raw_rows):
        c = 0
        while len(grid[r]) < ncols:
            grid[r].append(None)
        for raw in row:
            while c < len(grid[r]) and grid[r][c] is not None:
                c += 1
            cell = Cell(
                text=raw["text"],
                row=r,
                col=c,
                rowspan=raw["rowspan"],
                colspan=raw["colspan"],
                is_header=raw["th"],
            )
            cell.anchor = (r, c)
            cells.append(cell)
            if raw["th"]:
                th_rows.add(r)
            for dr in range(cell.rowspan):
                target = r + dr
                if target >= len(grid):
                    continue
                while len(grid[target]) < c + cell.colspan:
                    grid[target].append(None)
                for dc in range(cell.colspan):
                    if grid[target][c + dc] is None:
                        grid[target][c + dc] = cell
            c += cell.colspan
        while len(grid[r]) < ncols:
            grid[r].append(None)

    header_rows, confidence = _header_row_count(grid, ncols, th_rows)
    return TableGrid(cells=cells, grid=grid, ncols=ncols,
                     header_rows=header_rows, header_confidence=confidence,
                     th_rows=th_rows)


def _visible(row: list[Cell | None]) -> list[Cell]:
    seen: set[int] = set()
    out: list[Cell] = []
    for cell in row:
        if cell is None:
            continue
        key = id(cell)
        if key in seen:
            continue
        seen.add(key)
        out.append(cell)
    return out


def _is_numeric(text: str) -> bool:
    compact = text.strip().replace("\u00a0", " ")
    if not compact or compact in {"-", "—", "–", "/", "不适用", "N/A", "n/a"}:
        return False
    return bool(NUMERIC_RE.match(compact.replace(" ", "")))


def _header_row_count(grid: list[list[Cell | None]], ncols: int,
                      th_rows: set[int]) -> tuple[int, str]:
    if not grid:
        return 0, "empty"

    # Two-column key/value summaries (customers/suppliers, company profile)
    # have no header row, even when the value is text or an ID.
    if ncols <= 2:
        rows = _visible_rows(grid)
        if rows and all(len(row) >= 2 for row in rows):
            if all(_is_numeric(row[-1].text) for row in rows):
                return 0, "key_value"
            first = [cell.text for cell in rows[0] if cell.text]
            if first and not any(_looks_header_text(text) for text in first):
                return 0, "key_value"

    if th_rows:
        count = 0
        for r in range(len(grid)):
            if r in th_rows:
                count = r + 1
            else:
                break
        return count, "explicit"

    count = 0
    confidence = "low"
    for r in range(min(4, len(grid))):
        visible = _visible(grid[r])
        texts = [cell.text for cell in visible if cell.text]
        if not texts or any(_is_numeric(text) for text in texts):
            break
        if r > 0 and any(len(text) > 80 for text in texts):
            break
        if (r > 0 and len(visible) == 1 and visible[0].colspan >= ncols
                and not any(keyword in texts[0] for keyword in HEADER_KEYWORDS)):
            break
        has_span = any(cell.rowspan > 1 or cell.colspan > 1 for cell in visible)
        has_keyword = any(
            keyword in text or YEAR_RE.match(text)
            for text in texts for keyword in HEADER_KEYWORDS
        )
        if r == 0 or has_span or has_keyword:
            count = r + 1
            if has_span or has_keyword:
                confidence = "heuristic"
        else:
            break
    return count, confidence


def _visible_rows(grid: list[list[Cell | None]]) -> list[list[Cell]]:
    return [_visible(row) for row in grid]


def _column_headers(grid: list[list[Cell | None]], header_rows: int) -> dict[int, str]:
    headers: dict[int, str] = {}
    ncols = max((len(row) for row in grid), default=0)
    for c in range(ncols):
        parts: list[str] = []
        for r in range(header_rows):
            cell = grid[r][c] if c < len(grid[r]) else None
            if cell is None or not cell.text:
                continue
            if cell.text not in parts:
                parts.append(cell.text)
        if parts:
            headers[c] = " - ".join(parts)
    return headers


def _row_signature(cells: list[Cell]) -> tuple[str, ...] | None:
    values = tuple(cell.text for cell in cells if cell.text)
    if len(values) < 2 or not any(_is_numeric(value) for value in values):
        return None
    return values


def _looks_header_text(text: str) -> bool:
    return any(keyword in text for keyword in HEADER_KEYWORDS) or bool(YEAR_RE.match(text))


def _unit_from_texts(texts: list[str]) -> str:
    for text in texts:
        match = UNIT_RE.search(text)
        if match:
            return "单位：" + match.group(1)
    return ""


def _money_unit(text: str) -> str:
    match = UNIT_RE.search(text)
    if not match:
        return ""
    value = match.group(1).split("币种", 1)[0]
    return "单位：" + value if MONEY_UNIT_RE.fullmatch(value) else ""


def _amount_value(text: str) -> bool:
    value = text.strip()
    return bool(AMOUNT_RE.search(value) or (NUMERIC_RE.fullmatch(value) and not value.endswith("%")))


def _pdf_unit_labels(source_pdf: str | Path, page_numbers: list[int]) -> dict:
    """Read explicit amount-unit labels from the source PDF, without parsing tables again."""
    import pymupdf

    labels = {}
    with pymupdf.open(source_pdf) as pdf:
        if max(page_numbers, default=0) > len(pdf):
            raise ValueError("MinerU page range exceeds source PDF")
        for number in page_numbers:
            page = pdf[number - 1]
            found = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    text = "".join(span["text"] for span in line["spans"]).strip()
                    unit = _money_unit(text) if text.startswith("单位") else ""
                    if unit:
                        found.append({"page": number, "text": text, "unit": unit, "bbox": list(line["bbox"])})
            labels[number] = (page.rect.height, found)
    return labels


def _nearby_unit(unit_labels, bbox, page_height: float) -> dict | None:
    if not unit_labels or not bbox or not page_height:
        return None
    pdf_height, labels = unit_labels
    top = bbox[1] * pdf_height / page_height
    nearby = [label for label in labels if -4 <= top - label["bbox"][3] <= 26]
    if len({label["unit"] for label in nearby}) == 1:
        return min(nearby, key=lambda label: abs(top - label["bbox"][3]))
    return None


def is_index_table(chunk: dict) -> bool:
    table = chunk.get("table") or {}
    return table.get("source") == "mineru_html" or (
        chunk.get("chunk_type") == "table" and (chunk.get("metadata") or {}).get("parser") == "mineru"
    )


def index_review_reasons(table: dict) -> list[str]:
    """Pending tables are kept in the parser receipt and never become indexed evidence."""
    reasons = table.get("review_reasons")
    if not isinstance(reasons, list):
        return ["missing_table_review"]
    if reasons:
        return reasons
    provenance = table.get("provenance") or {}
    is_amount = provenance.get("amount_like_cells") or any(
        _amount_value(cell.get("text", "")) for cell in table.get("cells", []) if not cell.get("is_header")
    )
    if is_amount:
        anchor = provenance.get("unit_source") or {}
        if (not _money_unit(table.get("unit", "")) or anchor.get("unit") != table["unit"]
                or anchor.get("page") != provenance.get("page")):
            return ["unverified_amount_unit"]
    return []


def table_fragment_pages(table: dict, first_row: int | None, last_row: int | None) -> list[int]:
    """A fragment repeats the first-page header/unit and includes only its own data rows."""
    provenance = table.get("provenance") or {}
    row_pages = provenance.get("row_physical_pages") or {}
    if not row_pages or first_row is None or last_row is None:
        return table.get("pages") or []
    return sorted({provenance["page"], *(page for row, page in row_pages.items() if first_row <= int(row) <= last_row)})


def _validate_indexable_table(chunk: dict) -> None:
    table = chunk.get("table") or {}
    reasons = index_review_reasons(table)
    if reasons:
        raise ValueError(f"MinerU table {chunk['chunk_id']} must be reviewed before indexing: {', '.join(reasons)}")
    provenance = table.get("provenance") or {}
    unit_source = provenance.get("unit_source")
    if unit_source and unit_source["unit"] not in chunk.get("text", ""):
        raise ValueError(f"MinerU table {chunk['chunk_id']} lost its verified amount unit")
    if len(provenance.get("pages", [])) > 1 and (
        not provenance.get("row_physical_pages")
        or chunk.get("pages") != table_fragment_pages(table, table.get("row_start"), table.get("row_end"))
    ):
        raise ValueError(f"MinerU table {chunk['chunk_id']} has no matching physical row pages")


def validate_indexable_chunk(chunk: dict) -> None:
    """Only PDF-bound MinerU results can enter any index writer."""
    metadata = chunk.get("metadata") or {}
    table = is_index_table(chunk)
    if table:
        _validate_indexable_table(chunk)
    if table or metadata.get("parser") == "mineru":
        pdf_sha = metadata.get("mineru_pdf_sha256")
        if not isinstance(pdf_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", pdf_sha):
            raise ValueError(f"MinerU chunk {chunk['chunk_id']} requires verified PDF binding")


def _is_boilerplate(text: str) -> bool:
    compact = normalize_whitespace(text)
    return any(word in compact for word in BOILERPLATE) or len(compact) < 2


def _pick_lead(texts: list[tuple[int, str]]) -> str:
    for _, text in texts:
        compact = normalize_whitespace(text)
        if 2 <= len(compact) <= 100 and not _is_boilerplate(compact) and not UNIT_RE.search(compact):
            return compact
    return ""


def _iter_lines(block: dict):
    if "lines" in block:
        yield from block.get("lines") or []
    for sub in block.get("blocks") or []:
        yield from sub.get("lines") or []


def block_text(block: dict) -> str:
    parts: list[str] = []
    for line in _iter_lines(block):
        for span in line.get("spans") or []:
            if span.get("type") == "table":
                continue
            content = span.get("content") or ""
            if content:
                parts.append(content)
    return normalize_whitespace("".join(parts)).strip()


def table_htmls(block: dict) -> list[str]:
    htmls: list[str] = []
    for line in _iter_lines(block):
        for span in line.get("spans") or []:
            if span.get("type") == "table" and span.get("html"):
                htmls.append(span["html"])
    return htmls


@dataclass
class MineruDocument:
    path: Path
    sha256: str
    version: str
    backend: str
    effort: str
    pdf_info: list[dict]
    page_count: int

    def info(self) -> dict:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "version": self.version,
            "backend": self.backend,
            "effort": self.effort,
            "page_count": self.page_count,
        }


def load_document(path: str | Path) -> MineruDocument:
    path = Path(path)
    contents = path.read_bytes()
    raw = json.loads(contents.decode("utf-8"))
    pdf_info = raw.get("pdf_info")
    if not isinstance(pdf_info, list) or not pdf_info:
        raise ValueError("Not a MinerU middle.json: missing pdf_info")
    return MineruDocument(
        path=path,
        sha256=hashlib.sha256(contents).hexdigest(),
        version=str(raw.get("_version_name") or ""),
        backend=str(raw.get("_backend") or ""),
        effort=str(raw.get("_effort") or ""),
        pdf_info=pdf_info,
        page_count=len(pdf_info),
    )


def _preproc_index(pdf_info: list[dict]) -> tuple[dict[str, set[int]], list[tuple[int, set[tuple[str, ...]]]]]:
    """Line -> pages and page -> preprocessed table row signatures."""
    line_pages: dict[str, set[int]] = {}
    table_rows: list[tuple[int, set[tuple[str, ...]]]] = []
    for page_index, page in enumerate(pdf_info):
        page_no = page_index + 1
        for block in page.get("preproc_blocks") or []:
            for line in _iter_lines(block):
                content = "".join(
                    span.get("content") or "" for span in line.get("spans") or []
                )
                content = normalize_whitespace(content).strip()
                if content:
                    line_pages.setdefault(content, set()).add(page_no)
            if block.get("type") != "table":
                continue
            for html in table_htmls(block):
                parsed = parse_table_html(html)
                if not parsed:
                    continue
                signatures = {
                    signature
                    for row in parsed.grid[parsed.header_rows:]
                    for signature in [_row_signature(_visible(row))]
                    if signature
                }
                if signatures:
                    table_rows.append((page_no, signatures))
    return line_pages, table_rows


def _table_row_pages(page_no: int, grid: TableGrid, preproc_tables) -> tuple[dict[str, int], bool]:
    signatures = {str(index): _row_signature(_visible(row))
                  for index, row in enumerate(grid.grid[grid.header_rows:], start=grid.header_rows)}
    present = {signature for signature in signatures.values() if signature}
    continuations = [(page, rows) for page, rows in preproc_tables
                     if page_no < page <= page_no + 2 and len(present & rows) >= 2]
    row_pages = {}
    ambiguous = False
    for index, signature in signatures.items():
        matches = {page for page, rows in continuations if signature in rows}
        if len(matches) > 1:
            ambiguous = True
        row_pages[index] = min(matches, default=page_no)
    return row_pages, ambiguous


def _table_reasons(grid: TableGrid, unit: str, pages: list[int], page_no: int,
                   page_height: float, bbox: list[float] | None) -> tuple[list[str], list[dict]]:
    reasons: list[str] = []
    anomalies: list[dict] = []
    for cell in grid.cells:
        if cell.text and COMMA_DECIMAL_RE.search(cell.text):
            anomalies.append({"row": cell.row, "col": cell.col, "text": cell.text,
                              "code": "comma_decimal"})
    if anomalies:
        reasons.append("comma_decimal")
    has_amount = any(_amount_value(cell.text) for cell in grid.cells if cell.row >= grid.header_rows)
    if has_amount and not _money_unit(unit):
        reasons.append("missing_unit")
    if grid.header_confidence == "low":
        reasons.append("low_header_confidence")
    if grid.row_count and grid.header_rows == 0 and grid.ncols > 2 and has_amount:
        reasons.append("no_header_rows")
    last_data = [
        cell for row in grid.grid[grid.header_rows:] for cell in _visible(row)
        if cell.text and _is_numeric(cell.text)
    ]
    if last_data and page_no not in pages:
        bbox_bottom = float((bbox or [0, 0, 0, 0])[3] or 0)
        if page_height and bbox_bottom > page_height * 0.9:
            reasons.append("possible_continuation_missing")
    return reasons, anomalies


def _table_record(*, doc_id: str, page_no: int, block_index: int, table_index: int,
                  html: str, grid: TableGrid, lead: str, unit: str,
                  bbox: list[float] | None, pages: list[int],
                  page_height: float, unit_source: dict | None = None,
                  row_physical_pages: dict[str, int], ambiguous_row_pages: bool) -> tuple[dict, dict]:
    headers = _column_headers(grid.grid, grid.header_rows)
    protected_rows: list[dict] = []
    for r, row in enumerate(grid.grid):
        visible = _visible(row)
        if not visible:
            continue
        if r < grid.header_rows:
            text = " | ".join(
                cell.text for cell in visible
                if cell.text and cell.anchor and cell.anchor[0] == r
            )
        elif len(visible) == 1 and visible[0].colspan >= grid.ncols:
            text = visible[0].text
        else:
            parts = []
            for cell in visible:
                if not cell.text:
                    continue
                header = headers.get(cell.col, "")
                parts.append(f"{header}: {cell.text}" if header else cell.text)
            text = "; ".join(parts)
        protected_rows.append({
            "row": r,
            "text": normalize_whitespace(text),
            "is_header": r < grid.header_rows,
            "cell_count": len(visible),
            "cell_ids": [f"r{cell.row}c{cell.col}" for cell in visible],
        })

    caption = " ".join(part for part in (lead, unit) if part and part not in lead)
    matrix = []
    for r, row in enumerate(grid.grid):
        matrix.append([
            cell.text if cell is not None and cell.anchor == (r, c) else ""
            for c, cell in enumerate(row)
        ])
    lines: list[str] = []
    if caption:
        lines.append(caption)
    for r, row in enumerate(matrix):
        if not any(row):
            continue
        lines.append("| " + " | ".join(row) + " |")
        if r == grid.header_rows - 1:
            lines.append("| " + " | ".join(["---"] * grid.ncols) + " |")

    reasons, anomalies = _table_reasons(grid, unit, pages, page_no, page_height, bbox)
    amount_like_cells = any(_amount_value(cell.text) for cell in grid.cells if cell.row >= grid.header_rows)
    if amount_like_cells and not unit_source and "missing_unit" not in reasons:
        reasons.append("unverified_amount_unit")
    if ambiguous_row_pages:
        reasons.append("ambiguous_row_pages")
    table_id = f"{doc_id}:p{page_no:03d}:t{block_index:02d}"
    if table_index:
        table_id += f"-{table_index}"
    table = {
        "table_id": table_id,
        "page": page_no,
        "pages": pages,
        "text": "\n".join(lines),
        "rows": grid.row_count,
        "columns": grid.ncols,
        "bbox": bbox,
        "caption": caption,
        "unit": unit,
        "lead_in": lead,
        "header_rows": grid.header_rows,
        "header_confidence": grid.header_confidence,
        "html": html,
        "source": "mineru_html",
        "cells": [
            {"row": cell.row, "col": cell.col, "text": cell.text,
             "row_span": cell.rowspan, "col_span": cell.colspan,
             "is_header": cell.row < grid.header_rows}
            for cell in grid.cells
        ],
        "protected_rows": protected_rows,
        "anomalies": anomalies,
        "review_reasons": reasons,
        "provenance": {
            "parser": "mineru",
            "page": page_no,
            "block_index": block_index,
            "table_index": table_index,
            "pages": pages,
            "row_physical_pages": row_physical_pages,
            "unit_source": unit_source,
            "amount_like_cells": amount_like_cells,
        },
    }
    review = {
        "doc_id": doc_id,
        "table_id": table_id,
        "page": page_no,
        "pages": pages,
        "row_count": grid.row_count,
        "header_rows": grid.header_rows,
        "header_confidence": grid.header_confidence,
        "unit": unit,
        "unit_source": unit_source,
        "lead_in": lead,
        "reasons": reasons,
        "anomalies": anomalies,
    }
    return table, review


def build_pages(document: MineruDocument | str | Path, *, doc_id: str,
                source: str = "", pages: list[int] | None = None,
                metadata: dict | None = None, source_pdf: str | Path | None = None) -> tuple[list[dict], list[dict]]:
    """Convert a MinerU document into ``pages.jsonl`` records and table reviews."""
    if not isinstance(document, MineruDocument):
        document = load_document(document)
    pdf_info = document.pdf_info
    wanted = {int(page) for page in pages} if pages else None
    pdf_units = _pdf_unit_labels(source_pdf, sorted(wanted) if wanted else list(range(1, len(pdf_info) + 1))) if source_pdf else {}
    line_pages, preproc_tables = _preproc_index(pdf_info)
    doc_metadata = {
        "parser": "mineru",
        "mineru_version": document.version,
        "mineru_backend": document.backend,
        "mineru_effort": document.effort,
        "mineru_sha256": document.sha256,
        "mineru_page_count": document.page_count,
    }
    if metadata:
        doc_metadata.update(metadata)

    records: list[dict] = []
    reviews: list[dict] = []
    seen_table_rows: set[tuple[str, ...]] = set()

    for page_index, page in enumerate(pdf_info):
        page_no = page_index + 1
        if wanted is not None and page_no not in wanted:
            continue
        page_height = float((page.get("page_size") or [0, 0])[1] or 0)
        blocks = page.get("para_blocks") or []
        sections: list[dict] = []
        tables: list[dict] = []

        for block_index, block in enumerate(blocks):
            if block.get("lines_deleted"):
                continue
            block_type = block.get("type") or "text"
            if block_type in {"image", "figure"}:
                continue
            if block_type == "table":
                htmls = [html for html in table_htmls(block) if html]
                own_texts = [block_text(block)] if block_text(block) else []
                unit_context: list[tuple[int, str]] = [(0, text) for text in own_texts]
                lead_context: list[tuple[int, str]] = [(0, text) for text in own_texts]
                distance = 0
                for previous_index in range(block_index - 1, -1, -1):
                    distance += 1
                    if distance > 8:
                        break
                    candidate = blocks[previous_index]
                    text = block_text(candidate)
                    if not text:
                        continue
                    unit_context.append((distance, text))
                    if candidate.get("type") != "table":
                        lead_context.append((distance, text))
                # Unit tokens are page-local here.  A merged cross-page table
                # carries its first-page unit on the same page; borrowing a
                # previous page's unit would attach the wrong table's unit.
                unit_source = _nearby_unit(pdf_units.get(page_no), block.get("bbox"), page_height)
                unit = unit_source["unit"] if unit_source else _unit_from_texts([text for _, text in unit_context])
                lead = _pick_lead(sorted(lead_context))
                for table_index, html in enumerate(htmls):
                    grid = parse_table_html(html)
                    if not grid:
                        continue
                    row_signatures = {
                        signature
                        for row in grid.grid[grid.header_rows:]
                        for signature in [_row_signature(_visible(row))]
                        if signature
                    }
                    if row_signatures and row_signatures <= seen_table_rows:
                        continue
                    seen_table_rows |= row_signatures
                    row_physical_pages, ambiguous_row_pages = _table_row_pages(page_no, grid, preproc_tables)
                    table_pages = sorted({page_no, *row_physical_pages.values()})
                    table, review = _table_record(
                        doc_id=doc_id, page_no=page_no, block_index=block_index,
                        table_index=table_index, html=html, grid=grid, lead=lead,
                        unit=unit, bbox=block.get("bbox"), pages=table_pages,
                        page_height=page_height, unit_source=unit_source,
                        row_physical_pages=row_physical_pages, ambiguous_row_pages=ambiguous_row_pages,
                    )
                    tables.append(table)
                    reviews.append(review)
                continue

            text = block_text(block)
            if not text:
                continue
            section_pages = {page_no}
            for line in _iter_lines(block):
                for span in line.get("spans") or []:
                    if not span.get("cross_page"):
                        continue
                    content = normalize_whitespace(span.get("content") or "").strip()
                    section_pages |= line_pages.get(content, set())
                    if not content:
                        section_pages.add(page_no + 1)
            section = {
                "section_id": f"{doc_id}:p{page_no:03d}:b{block_index:02d}",
                "page": page_no,
                "pages": sorted(section_pages),
                "text": text,
                "layout_type": block_type if block_type in {"title", "text"} else "text",
                "layoutno": str(block.get("index", block_index)),
                "col_id": 0,
                "bbox": block.get("bbox"),
                "box_ids": [],
            }
            sections.append(section)

        page_text = normalize_whitespace("\n".join(section["text"] for section in sections))
        records.append({
            "doc_id": doc_id,
            "source": source or str(document.path),
            "page": page_no,
            "text": page_text,
            "sections": sections,
            "tables": tables,
            "metadata": doc_metadata,
            "parser": {
                "name": "mineru_middle_json",
                "version": document.version,
                "backend": document.backend,
                "page_count": document.page_count,
            },
        })
    return records, reviews


def manifest(*, document: MineruDocument, doc_id: str, source_pdf: str,
             pages: list[int] | None, records: list[dict],
             reviews: list[dict], generated_at: str) -> dict:
    return {
        "schema": "financial.mineru_ingestion.v1",
        "middle_json": str(document.path),
        "middle_json_sha256": document.sha256,
        "pdf": source_pdf,
        "pdf_sha256": file_sha256(source_pdf) if source_pdf and Path(source_pdf).exists() else None,
        "doc_id": doc_id,
        "version": document.version,
        "backend": document.backend,
        "effort": document.effort,
        "page_count": document.page_count,
        "pages": pages,
        "record_count": len(records),
        "table_count": sum(len(record["tables"]) for record in records),
        "review_count": sum(1 for review in reviews if review["reasons"]),
        "reviews": reviews,
        "generated_at": generated_at,
    }
