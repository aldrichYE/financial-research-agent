"""Group Resolver: native row_section first, conservative inference otherwise."""
from __future__ import annotations
import re
from dataclasses import dataclass
from native import NativeTable

TOTAL_RE = re.compile(r"^(?:合计|小计|总计|total)$", re.I)
SECTION_HINT = re.compile(r"^(分[^，。]{1,6}|其中[：:].*|按[^，。]{1,10}(分类|划分))$")

@dataclass
class Group:
    path: list[str]
    source: str  # native | inferred | none
    row: int

def resolve(t: NativeTable, header_rows: list[int]) -> dict[int, list[str]]:
    """Return row index -> group path."""
    out = {}
    current: list[str] = []
    start = max(header_rows) + 1 if header_rows else 0
    for r in range(start, t.rows):
        texts = [x for x in t.row_texts(r) if x]
        native_sec = any(t.cell_at[(r, c)].row_section for c in range(t.cols) if (r, c) in t.cell_at and t.grid[r][c])
        inferred = False
        if not native_sec and len(texts) == 1 and len(texts[0]) <= 20 and t.rows > r + 1:
            nxt = [x for x in t.row_texts(r + 1) if x]
            if len(nxt) >= 2 and SECTION_HINT.match(texts[0]):
                inferred = True
        if native_sec or inferred:
            current = [texts[0]]
            out[r] = list(current)
        else:
            out[r] = list(current)
    return out

def is_total(label: str) -> bool:
    return bool(TOTAL_RE.match((label or "").strip()))
