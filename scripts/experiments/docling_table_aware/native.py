"""Native Docling table/context model for the B0 parse (read-only)."""
from __future__ import annotations
import json, re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
B0_DIR = ROOT / "data/processed/docling_d2_byd2025"

HEADING_RE = [
    (0, re.compile(r"^第[一二三四五六七八九十百]+节")),
    (1, re.compile(r"^[一二三四五六七八九十]+、")),
    (2, re.compile(r"^（[一二三四五六七八九十]+）")),
    (3, re.compile(r"^\d+、")),
    (4, re.compile(r"^（\d+）")),
]
UNIT_RE = re.compile(r"单位[:：]\s*(人民币)?\s*(亿元|万元|千元|百万元|元|万股|股|人|台|吨)")
DOC_HEADER = re.compile(r"比亚迪股份有限公司\s*2025\s*年年度报告全文")
BOILER_HEADER = re.compile(r"^[\s\uf000-\uf8ff□☑☒√]*(适用|不适用)|^单位[:：]|^比亚迪股份有限公司|年度报告全文|^\d{1,3}$")

def norm(s: str) -> str:
    s = re.sub(r"[ \t\u3000]+", " ", (s or "").replace("\n", " ")).strip()
    # Chinese line-wraps insert spaces between CJK characters; collapse them
    s = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[（(【])|(?<=[）)】])\s+(?=[\u4e00-\u9fff])", "", s)
    return s

def heading_level(text: str):
    for lvl, pat in HEADING_RE:
        if pat.match(text):
            return lvl
    return None

@dataclass
class Cell:
    row: int; col: int; row_span: int; col_span: int
    text: str; bbox: tuple | None
    column_header: bool; row_header: bool; row_section: bool
    page: int

@dataclass
class NativeTable:
    ref: str; index: int; page: int
    bbox: tuple | None  # left, top, right, bottom in Docling top-left coords
    page_w: float; page_h: float
    rows: int; cols: int
    cells: list[Cell]
    captions: list[str]
    section_path: tuple[str, ...]
    title: str
    title_source: str
    unit: str
    unit_source: str
    body_index: int
    grid: list[list[str]] = field(default_factory=list)
    span_text: dict = field(default_factory=dict)
    cell_at: dict = field(default_factory=dict)

    @property
    def table_id(self) -> str:
        return f"p{self.page:03d}:tn{self.index:03d}"

    def row_texts(self, r: int) -> list[str]:
        return [self.grid[r][c] if c < len(self.grid[r]) else "" for c in range(self.cols)]

    def nonempty(self, r: int) -> int:
        return sum(1 for c in range(self.cols) if self.grid[r][c])

    def cell_span_text(self, r: int, c: int) -> str:
        return self.span_text.get((r, c), "")

    def last_data_row(self) -> int:
        return self.rows - 1

@dataclass
class Doc:
    document_id: str
    company: str
    report_year: int
    source_pdf: str
    document_json: str
    page_sizes: dict
    tables: list[NativeTable]
    body_order: list[tuple[str, str, str, int | None]]  # ref, label, text, page

def load(doc_json: Path, document_id: str = "byd_2025_710d8b2e08e3", *, source_pdf: Path | None = None) -> Doc:
    d = json.loads(Path(doc_json).read_text())
    texts = d["texts"]
    pages = {int(k): v for k, v in d["pages"].items()}
    def text_of(ref):
        try: return texts[int(ref.split("/")[-1])].get("text", "")
        except Exception: return ""
    # body order + heading stack
    order = []
    stack: list[tuple[int, str]] = []
    table_ctx = {}
    recent_texts = []
    for bi, child in enumerate(d["body"]["children"]):
        ref = child["$ref"]
        if ref.startswith("#/texts/"):
            t = texts[int(ref.split("/")[-1])]
            label = t.get("label", "")
            txt = norm(t.get("text", ""))
            page = (t.get("prov") or [{}])[0].get("page_no")
            order.append((ref, label, txt, page))
            if label == "section_header" and txt and not DOC_HEADER.search(txt) and not BOILER_HEADER.search(txt) and not ("适用" in txt and "不适用" in txt and len(txt) <= 16) and len(txt) > 2:
                lvl = heading_level(txt)
                if lvl is not None:
                    stack = [s for s in stack if s[0] < lvl]
                    stack.append((lvl, txt))
                else:
                    stack = []
                    stack.append((3, txt))
            if txt and label not in ("page_header", "page_footer"):
                recent_texts.append(txt)
                recent_texts = recent_texts[-6:]
        elif ref.startswith("#/tables/"):
            order.append((ref, "table", "", None))
            table_ctx[ref] = {
                "body_index": bi,
                "section_path": tuple(s[1] for s in stack),
                "title": stack[-1][1] if stack else "",
                "recent_texts": list(recent_texts),
            }
    tables = []
    for i, t in enumerate(d["tables"]):
        if t.get("label") != "table":
            continue
        data = t["data"]
        prov = (t.get("prov") or [{}])[0]
        pno = prov.get("page_no") or 0
        size = pages.get(pno, {}).get("size", {})
        h = size.get("height", 0)
        pb = prov.get("bbox") or {}
        bbox = None
        if pb and h:
            bbox = (pb.get("l", 0), h - pb.get("t", 0), pb.get("r", 0), h - pb.get("b", 0))
        cells, grid = [], [[ "" for _ in range(data["num_cols"]) ] for _ in range(data["num_rows"])]
        span_text = {}
        cell_at = {}
        for c in data["table_cells"]:
            r, col = c["start_row_offset_idx"], c["start_col_offset_idx"]
            cell = Cell(r, col, c.get("row_span", 1), c.get("col_span", 1),
                        norm(c.get("text", "")), tuple(c["bbox"].values()) if c.get("bbox") else None,
                        bool(c.get("column_header")), bool(c.get("row_header")), bool(c.get("row_section")), pno)
            cells.append(cell)
            cell_at[(r, col)] = cell
            if r < data["num_rows"] and col < data["num_cols"]:
                grid[r][col] = cell.text
            for rr in range(r, min(r + cell.row_span, data["num_rows"])):
                for cc in range(col, min(col + cell.col_span, data["num_cols"])):
                    span_text[(rr, cc)] = cell.text
        ctx = table_ctx.get(t["self_ref"], {})
        recent = ctx.get("recent_texts", [])
        unit, unit_src = "", ""
        for txt in reversed(recent):
            m = UNIT_RE.search(txt)
            if m:
                unit, unit_src = m.group(2), f"body_text_before_table:{txt}"
                break
        caps = [text_of(c["$ref"]) for c in t.get("captions", [])]
        for cap in caps:
            m = UNIT_RE.search(cap)
            if m and not unit:
                unit, unit_src = m.group(2), f"caption:{cap}"
        title = ctx.get("title", "")
        title_src = "section_header" if title else ""
        if caps and not title:
            title, title_src = norm(caps[0]), "caption"
        tables.append(NativeTable(
            ref=t["self_ref"], index=i, page=pno,
            bbox=tuple(round(v, 2) for v in bbox) if bbox else None,
            page_w=size.get("width", 0), page_h=h,
            rows=data["num_rows"], cols=data["num_cols"], cells=cells, captions=[norm(c) for c in caps],
            section_path=ctx.get("section_path", ()), title=title, title_source=title_src,
            unit=unit, unit_source=unit_src, body_index=ctx.get("body_index", -1),
            grid=grid, span_text=span_text, cell_at=cell_at,
        ))
    return Doc(document_id, "比亚迪股份有限公司", 2025,
               str(source_pdf or ROOT / "data/raw/auto_financial_2023_2025_20261115_v1/byd_2025_annual_1225045351.pdf"),
               str(doc_json), pages, tables, order)
