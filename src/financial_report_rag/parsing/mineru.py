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
from . import mineru4

NUMERIC_RE = re.compile(r"^[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?$")
UNIT_RE = re.compile(r"单位\s*[:：]\s*([^\s，。；;、]+)")
YEAR_RE = re.compile(r"^(?:19|20)\d{2}\s*年?$")
COMMA_DECIMAL_RE = re.compile(r"\d+,\d+%")
AMOUNT_RE = re.compile(
    r"(?<![\d,.])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d{2}|\d{5,})(?![\d.,%％])"
    r"|(?:\d+(?:\.\d+)?)\s*(?:亿|万)(?:元)?"
)
MONEY_UNIT_RE = re.compile(r"(?:人民币)?(?:千|万|百万|亿)?(?:元|美元|港元|欧元)")
UNIT_LABEL_RE = re.compile(r"[（(]\s*([^（）()\s]{0,10}元)\s*[）)]")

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
        header_source = provenance.get("header_source") or {}
        allowed = {provenance.get("page")}
        if header_source.get("page"):
            allowed.add(header_source["page"])
        if provenance.get("continues_prev"):
            allowed.update(
                p for p in (provenance.get("pages") or ())
                if isinstance(p, int) and isinstance(provenance.get("page"), int) and p <= provenance["page"]
            )
        if (not _money_unit(table.get("unit", "")) or anchor.get("unit") != table["unit"]
                or anchor.get("page") not in allowed):
            return ["unverified_amount_unit"]
    return []


def table_fragment_pages(table: dict, first_row: int | None, last_row: int | None) -> list[int]:
    """A fragment repeats the borrowed header/unit and includes only its own data rows.

    A continuation fragment inherits its header from the previous physical page, so
    every fragment of it cites that page as well as its own.
    """
    provenance = table.get("provenance") or {}
    row_pages = provenance.get("row_physical_pages") or {}
    header_source = provenance.get("header_source") or {}
    if row_pages and first_row is not None and last_row is not None:
        pages = {page for row, page in row_pages.items() if first_row <= int(row) <= last_row}
        pages.add(provenance["page"])
    else:
        pages = set(table.get("pages") or [])
    if header_source.get("page"):
        pages.add(header_source["page"])
    unit_source = provenance.get("unit_source") or {}
    if provenance.get("continues_prev") and isinstance(unit_source.get("page"), int):
        pages.add(unit_source["page"])
    return sorted(pages)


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
    schema: str = "mineru3"
    schema_version: str = ""
    tier: str = ""
    parse_mode: str = ""
    pages: list = field(default_factory=list)

    def info(self) -> dict:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "version": self.version,
            "backend": self.backend,
            "effort": self.effort,
            "page_count": self.page_count,
            "schema": self.schema,
            "schema_version": self.schema_version,
            "tier": self.tier,
            "parse_mode": self.parse_mode,
        }


def load_document(path: str | Path) -> MineruDocument:
    """Load either the 3.x ``pdf_info`` schema or the 4.x ``docvortex.middle`` one."""
    path = Path(path)
    contents = path.read_bytes()
    raw = json.loads(contents.decode("utf-8"))
    if mineru4.is_mineru4(raw):
        document = mineru4.load_document(path)
        return MineruDocument(
            path=path,
            sha256=document.sha256,
            version=document.version,
            backend="",
            effort="",
            pdf_info=[],
            page_count=document.page_count,
            schema="mineru4",
            schema_version=document.schema_version,
            tier=document.tier,
            parse_mode=document.parse_mode,
            pages=document.pages,
        )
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


def _iter_page_views(document: MineruDocument):
    """Yield parsed pages with absolute boxes for both supported schemas."""
    if document.schema == "mineru4":
        yield from document.pages
        return
    for page_index, page in enumerate(document.pdf_info):
        height = float((page.get("page_size") or [0, 0])[1] or 0)
        blocks = []
        for position, block in enumerate(page.get("para_blocks") or []):
            if block.get("lines_deleted"):
                continue
            blocks.append(mineru4.BlockView(
                type=str(block.get("type") or "text"),
                index=int(block.get("index", position)),
                position=position,
                bbox=block.get("bbox"),
                text=block_text(block),
                table_htmls=[html for html in table_htmls(block) if html],
                raw=block,
            ))
        yield mineru4.PageView(page_no=page_index + 1, width=0.0, height=height, blocks=blocks)


def _preproc_index(pdf_info: list[dict], page_map: dict[int, int] | None = None
                   ) -> tuple[dict[str, set[int]], list[tuple[int, set[tuple[str, ...]]]]]:
    """Line -> pages and page -> preprocessed table row signatures."""
    line_pages: dict[str, set[int]] = {}
    table_rows: list[tuple[int, set[tuple[str, ...]]]] = []
    mapping = page_map or {}
    for page_index, page in enumerate(pdf_info):
        page_no = mapping.get(page_index + 1, page_index + 1)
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
                  row_physical_pages: dict[str, int], ambiguous_row_pages: bool,
                  header_source: dict | None = None, continues_prev: bool = False,
                  footnotes: list[str] | None = None,
                  extra_reasons: list[str] | None = None,
                  block_declared_index: int | None = None,
                  source_block_index: int | None = None) -> tuple[dict, dict]:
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
    if header_source and header_source.get("page") not in pages:
        reasons.append("continuation_header_page_missing")
    for reason in extra_reasons or []:
        if reason not in reasons:
            reasons.append(reason)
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
            "block_index": block_index if source_block_index is None else source_block_index,
            "block_declared_index": block_declared_index,
            "table_index": table_index,
            "pages": pages,
            "row_physical_pages": row_physical_pages,
            "unit_source": unit_source,
            "amount_like_cells": amount_like_cells,
            "continues_prev": continues_prev,
            "header_source": header_source,
            "footnotes": list(footnotes or []),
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
        "block_index": block_index if source_block_index is None else source_block_index,
        "block_declared_index": block_declared_index,
        "continues_prev": continues_prev,
        "header_source": header_source,
        "reasons": reasons,
        "anomalies": anomalies,
    }
    return table, review


def _with_borrowed_header(previous: TableGrid, current: TableGrid) -> TableGrid:
    """Prepend the previous fragment's header rows so the continuation keeps column meaning."""
    if previous.ncols != current.ncols:
        raise ValueError("continuation column count differs from the previous table")
    header_rows = previous.header_rows
    cells: list[Cell] = []
    for r in range(header_rows):
        for c, cell in enumerate(previous.grid[r]):
            if cell is None or cell.anchor != (r, c):
                continue
            cells.append(Cell(text=cell.text, row=r, col=c, rowspan=cell.rowspan,
                              colspan=cell.colspan, is_header=True,
                              anchor=(r, c), bbox=cell.bbox))
    offset = header_rows
    for cell in current.cells:
        cells.append(Cell(text=cell.text, row=cell.row + offset, col=cell.col,
                          rowspan=cell.rowspan, colspan=cell.colspan, is_header=False,
                          anchor=(cell.row + offset, cell.col), bbox=cell.bbox))
    needed = max((offset + current.row_count,
                  max((cell.row + cell.rowspan for cell in cells), default=0)))
    grid: list[list[Cell | None]] = [[None] * current.ncols for _ in range(needed)]
    for cell in cells:
        for dr in range(cell.rowspan):
            for dc in range(cell.colspan):
                row, col = cell.row + dr, cell.col + dc
                if row < needed and col < current.ncols:
                    grid[row][col] = cell
    return TableGrid(cells=cells, grid=grid, ncols=current.ncols,
                     header_rows=header_rows, header_confidence=previous.header_confidence,
                     th_rows=set())


def _money_units_in_cells(grid: TableGrid) -> set[str]:
    """Collect explicit monetary units printed inside a table."""
    units = set()
    for cell in grid.cells:
        text = cell.text or ""
        for pattern in (UNIT_LABEL_RE, UNIT_RE):
            for match in pattern.finditer(text):
                value = match.group(1)
                if MONEY_UNIT_RE.fullmatch(value):
                    units.add("单位：" + value.removeprefix("人民币"))
    return units


def build_pages(document: MineruDocument | str | Path, *, doc_id: str,
                source: str = "", pages: list[int] | None = None,
                metadata: dict | None = None, source_pdf: str | Path | None = None,
                page_map: dict[int, int] | None = None,
                source_manifest: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Convert a MinerU document into ``pages.jsonl`` records and table reviews.

    ``pages`` and ``page_map`` use the source PDF's 1-based physical pages.  A
    partial parse must pass an explicit ``page_map`` (parsed page -> physical
    page); without it the parsed pages keep their in-file numbering.
    """
    if not isinstance(document, MineruDocument):
        document = load_document(document)
    if source_manifest is not None:
        page_map = {int(key): int(value) for key, value in source_manifest["page_map"].items()}
    mapping = {int(key): int(value) for key, value in (page_map or {}).items()}
    parsed_numbers = list(range(1, document.page_count + 1))
    if document.schema == "mineru4" and page_map is not None:
        physical_pages = [mapping[key] for key in sorted(mapping)]
        if (set(mapping) != set(parsed_numbers) or min(physical_pages, default=0) < 1
                or physical_pages != sorted(set(physical_pages))):
            raise ValueError("MinerU 4.x page map must bind each parsed page to an ordered, unique physical page")
    physical_numbers = [mapping.get(number, number) for number in parsed_numbers]
    wanted = {int(page) for page in pages} if pages else None
    pdf_units = _pdf_unit_labels(source_pdf, physical_numbers) if source_pdf else {}
    if document.schema == "mineru4":
        line_pages: dict[str, set[int]] = {}
        preproc_tables: list[tuple[int, set[tuple[str, ...]]]] = []
    else:
        line_pages, preproc_tables = _preproc_index(document.pdf_info, mapping)

    doc_metadata = {
        "parser": "mineru",
        "mineru_version": document.version,
        "mineru_backend": document.backend,
        "mineru_effort": document.effort,
        "mineru_sha256": document.sha256,
        "mineru_middle_json": str(document.path),
        "mineru_page_count": document.page_count,
        "mineru_schema": document.schema,
        "mineru_schema_version": document.schema_version,
        "mineru_tier": document.tier,
        "mineru_parse_mode": document.parse_mode,
    }
    if source_manifest is not None:
        doc_metadata.update({
            "mineru_pdf_sha256": source_manifest["parent_sha256"],
            "mineru_parent_pdf": source_manifest["parent_pdf"],
            "mineru_sub_pdf": source_manifest["sub_pdf"],
            "mineru_sub_pdf_sha256": source_manifest["sub_sha256"],
            "mineru_page_map": {str(key): value for key, value in source_manifest["page_map"].items()},
            "mineru_pages_covered": list(source_manifest["pages"]),
            "mineru_source_manifest": source_manifest.get("path"),
            "mineru_source_manifest_sha256": source_manifest.get("manifest_sha256"),
        })
    if metadata:
        doc_metadata.update(metadata)

    records: list[dict] = []
    reviews: list[dict] = []
    seen_table_rows: set[tuple[str, ...]] = set()
    last_table: dict | None = None

    for view in _iter_page_views(document):
        page_no = mapping.get(view.page_no, view.page_no)
        if wanted is not None and page_no not in wanted:
            continue
        page_height = float(view.height or 0)
        blocks = view.blocks
        sections: list[dict] = []
        tables: list[dict] = []

        for block_index, block in enumerate(blocks):
            block_type = block.type or "text"
            if block_type in {"image", "figure"}:
                continue
            if block_type == "table":
                htmls = [html for html in block.table_htmls if html]
                own_texts = [block.text] if block.text else []
                unit_texts = list(own_texts)
                lead_context: list[tuple[int, str]] = [(0, text) for text in own_texts]
                distance = 0
                for previous_index in range(block_index - 1, -1, -1):
                    distance += 1
                    if distance > 8:
                        break
                    candidate = blocks[previous_index]
                    if not candidate.text:
                        continue
                    unit_texts.append(candidate.text)
                    if candidate.type != "table":
                        lead_context.append((distance, candidate.text))
                lead = _pick_lead(sorted(lead_context))
                for table_index, html in enumerate(htmls):
                    grid = parse_table_html(html)
                    if not grid:
                        continue
                    unit_source = _nearby_unit(pdf_units.get(page_no), block.bbox, page_height)
                    unit = unit_source["unit"] if unit_source else _unit_from_texts(unit_texts)
                    header_source = None
                    extra_reasons: list[str] = []
                    if document.schema == "mineru4":
                        units = _money_units_in_cells(grid)
                        if unit_source and _money_unit(unit):
                            units.add(unit.replace("人民币", ""))
                        if len(units) > 1:
                            extra_reasons.append("conflicting_amount_units")
                        elif not _money_unit(unit) and units:
                            unit = next(iter(units))
                            unit_source = {"unit": unit, "page": page_no, "bbox": None,
                                           "method": "cell_label"}
                    if block.continues_prev:
                        if (last_table is not None and last_table["page"] == page_no - 1
                                and last_table["grid"].ncols == grid.ncols
                                and last_table["grid"].header_rows > 0
                                and not last_table["conflicting_units"]):
                            grid = _with_borrowed_header(last_table["grid"], grid)
                            header_source = last_table["header_source"] or {
                                "table_id": last_table["table_id"], "page": last_table["page"],
                                "header_rows": last_table["grid"].header_rows,
                            }
                            previous_unit = last_table["unit"]
                            if _money_unit(previous_unit):
                                if unit_source and unit.replace("人民币", "") != previous_unit.replace("人民币", ""):
                                    extra_reasons.append("conflicting_amount_units")
                                elif not unit_source:
                                    unit, unit_source = previous_unit, last_table["unit_source"]
                        else:
                            extra_reasons.append("orphan_continuation")
                    row_signatures = {
                        signature
                        for row in grid.grid[grid.header_rows:]
                        for signature in [_row_signature(_visible(row))]
                        if signature
                    }
                    if row_signatures and row_signatures <= seen_table_rows:
                        continue
                    seen_table_rows |= row_signatures
                    if document.schema == "mineru4":
                        row_physical_pages = {str(row): page_no
                                              for row in range(grid.header_rows, grid.row_count)}
                        ambiguous_row_pages = False
                    else:
                        row_physical_pages, ambiguous_row_pages = _table_row_pages(page_no, grid, preproc_tables)
                    table_pages = sorted({page_no, *row_physical_pages.values(),
                                          *([header_source["page"]] if header_source else []),
                                          *([unit_source["page"]] if block.continues_prev and unit_source and isinstance(unit_source.get("page"), int) else [])})
                    table, review = _table_record(
                        doc_id=doc_id, page_no=page_no,
                        block_index=block_index if document.schema == "mineru4" else block.position,
                        table_index=table_index, html=html, grid=grid, lead=lead,
                        unit=unit, bbox=block.bbox, pages=table_pages,
                        page_height=page_height, unit_source=unit_source,
                        row_physical_pages=row_physical_pages,
                        ambiguous_row_pages=ambiguous_row_pages,
                        header_source=header_source,
                        continues_prev=block.continues_prev,
                        footnotes=block.footnotes,
                        extra_reasons=extra_reasons,
                        block_declared_index=block.index, source_block_index=block.position,
                    )
                    tables.append(table)
                    reviews.append(review)
                    last_table = {"grid": grid, "page": page_no, "table_id": table["table_id"],
                                  "unit": unit, "unit_source": unit_source, "header_source": header_source,
                                  "conflicting_units": "conflicting_amount_units" in extra_reasons}
                continue

            text = block.text
            if not text:
                continue
            section_pages = {page_no}
            if document.schema != "mineru4":
                for line in _iter_lines(block.raw or {}):
                    for span in line.get("spans") or []:
                        if not span.get("cross_page"):
                            continue
                        content = normalize_whitespace(span.get("content") or "").strip()
                        section_pages |= line_pages.get(content, set())
                        if not content:
                            section_pages.add(page_no + 1)
            section_index = block_index if document.schema == "mineru4" else block.position
            section = {
                "section_id": f"{doc_id}:p{page_no:03d}:b{section_index:02d}",
                "page": page_no,
                "pages": sorted(section_pages),
                "text": text,
                "layout_type": block_type if block_type in {"title", "text"} else "text",
                "layoutno": str(block.index),
                "col_id": 0,
                "bbox": block.bbox,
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
                "schema": document.schema,
            },
        })
    return records, reviews


def manifest(*, document: MineruDocument, doc_id: str, source_pdf: str,
             pages: list[int] | None, records: list[dict],
             reviews: list[dict], generated_at: str,
             page_map: dict[int, int] | None = None,
             source_manifest: dict | None = None) -> dict:
    payload = {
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
        "parser_schema": document.schema,
        "parser_schema_version": document.schema_version,
        "tier": document.tier,
        "parse_mode": document.parse_mode,
        "page_map": {str(key): value for key, value in (page_map or {}).items()} or None,
        "pages_covered": sorted({record["page"] for record in records}),
    }
    if source_manifest is not None:
        payload.update({
            "source_manifest": source_manifest.get("path"),
            "source_manifest_sha256": source_manifest.get("manifest_sha256"),
            "parent_pdf": source_manifest["parent_pdf"],
            "parent_pdf_sha256": source_manifest["parent_sha256"],
            "parent_page_count": source_manifest["parent_page_count"],
            "sub_pdf": source_manifest["sub_pdf"],
            "sub_pdf_sha256": source_manifest["sub_sha256"],
            "sub_page_count": source_manifest["sub_page_count"],
        })
    return payload
