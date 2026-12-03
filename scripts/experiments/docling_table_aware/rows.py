"""Row Reconstructor: repeated headers, continuation rows, split-row fragments."""
from __future__ import annotations
from dataclasses import dataclass, field
from native import NativeTable
from header import HeaderInfo

LABEL_PATH = ("项目", "名称", "标题", "简称", "姓名", "品种", "行业", "产品", "地区", "分类", "职务", "对象", "地点", "方式")

@dataclass
class NRow:
    index: int
    page: int
    table_ref: str
    group: list[str] = field(default_factory=list)
    cells: dict[int, str] = field(default_factory=dict)
    label_cols: list[int] = field(default_factory=list)
    fragment: bool = False
    is_total: bool = False
    is_note: bool = False
    label_missing: bool = False
    block_header: list[str] = field(default_factory=list)
    source_rows: list[tuple[str, int]] = field(default_factory=list)

    @property
    def label(self) -> str:
        return "｜".join(self.cells.get(c, "") for c in self.label_cols if self.cells.get(c))

    @property
    def values(self) -> dict[int, str]:
        return {c: v for c, v in self.cells.items() if c not in self.label_cols and v}

def label_columns(t: NativeTable, headers: HeaderInfo) -> list[int]:
    cols = []
    for c in range(t.cols):
        path = headers.paths[c] if c < len(headers.paths) else ""
        if c == 0 or any(k in path for k in LABEL_PATH):
            cols.append(c)
    return cols or [0]

def build_chain(chain: list[tuple[NativeTable, HeaderInfo, dict]], root_cols: list[int] | None = None):
    rows: list[NRow] = []
    label_cols = None
    block_ctx: list[str] = []
    for ti, (t, h, groups) in enumerate(chain):
        if label_cols is None:
            label_cols = root_cols or label_columns(t, h)
        start = max(h.rows) + 1 if h.rows else 0
        for r in range(start, t.rows):
            cells = {c: t.grid[r][c] for c in range(t.cols) if t.grid[r][c]}
            # mid-table block header (e.g. income statement block vs year-end block)
            if r in getattr(h, "block_rows", []):
                block_ctx = [t.grid[r][c] for c in range(t.cols) if t.grid[r][c]]
                continue
            # inherit a vertically merged label cell
            for c in label_cols:
                if c in cells: continue
                for rr in range(r - 1, max(start - 1, r - 6), -1):
                    cell = t.cell_at.get((rr, c))
                    if cell and cell.row_span > 1 and rr + cell.row_span > r and cell.text:
                        cells[c] = cell.text
                        break
            if not cells:
                continue
            # native group rows are structure, not data
            if any(t.cell_at[(r, c)].row_section for c in cells if (r, c) in t.cell_at):
                continue
            if len(cells) == 1 and ti > 0 and r == start:
                pass
            # repeated header row on a continuation page
            if ti > 0 and r == 0 and h.reason == "repeated_header":
                continue
            # split-row fragment: append to the previous row's cell in the same column
            if ti > 0 and r == start and len(cells) == 1 and rows:
                (c, txt), = cells.items()
                prev = rows[-1]
                prev.cells[c] = (prev.cells.get(c, "") + txt).strip()
                prev.fragment = True
                prev.source_rows.append((t.ref, r))
                continue
            row = NRow(index=len(rows), page=t.page, table_ref=t.ref,
                       group=groups.get(r, []), cells=cells, label_cols=list(label_cols),
                       block_header=list(block_ctx))
            if any((k in row.label) for k in ("合计", "小计", "总计")):
                row.is_total = True
            if not row.label and any(c not in label_cols for c in cells):
                row.label_missing = True
            if row.label and any(k in row.label for k in ("说明", "审批", "公告披露日期")) and not row.values:
                row.is_note = True
            row.source_rows = [(t.ref, r)]
            rows.append(row)
    return rows
