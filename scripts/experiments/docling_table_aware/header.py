"""Header Resolver: native flags first, corrections with explicit evidence."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from native import NativeTable

NUM_TOKEN = re.compile(r"\d[\d,，]{3,}(?:\.\d+)?")
DATE_TOKEN = re.compile(r"(?:19|20)\d{2}\s*年(?:\s*\d{1,2}\s*月(?:\s*\d{1,2}\s*日)?)?")
TOTAL_RE = re.compile(r"^(?:合计|小计|总计|total)$", re.I)

@dataclass
class HeaderInfo:
    rows: list[int] = field(default_factory=list)
    paths: list[str] = field(default_factory=list)
    corrected: bool = False
    reason: str = ""
    confidence: str = "native"
    orientation: str = "matrix"
    period_row: int | None = None
    block_rows: list[int] = field(default_factory=list)
    evidence: dict = field(default_factory=dict)

def _row_flags(t: NativeTable, r: int):
    cells = [t.cell_at[(r, c)] for c in range(t.cols) if (r, c) in t.cell_at and t.grid[r][c]]
    if not cells:
        return 0, 0
    return sum(1 for c in cells if c.column_header), len(cells)

def native_header_rows(t: NativeTable):
    out = []
    for r in range(t.rows):
        flagged, total = _row_flags(t, r)
        if total and flagged / total >= 0.5:
            out.append(r)
    return out

def first_row_data_like(t: NativeTable) -> tuple[bool, dict]:
    """Data-row evidence for a flagged first row; never used alone."""
    if not t.rows:
        return False, {}
    texts = [x for x in t.row_texts(0) if x]
    nums = [x for x in texts if NUM_TOKEN.search(x)]
    dates = [x for x in texts if DATE_TOKEN.search(x) and not NUM_TOKEN.search(x)]
    long_text = [x for x in texts if len(x) > 18]
    repeated = []
    for c in range(t.cols):
        v = t.grid[0][c]
        if not v or len(v) < 2: continue
        if any(t.grid[r][c] == v for r in range(1, min(t.rows, 5))):
            repeated.append(v)
    score = len(nums) + len(dates)
    ok = len(texts) >= 2 and (
        (score >= max(1, (len(texts) + 1) // 2) and not long_text)
        or (len(repeated) >= 1 and score >= 1)
    )
    return ok, {"nonempty": len(texts), "numeric": nums, "dates": dates,
                "long_text": long_text, "repeated_labels": repeated}

def looks_key_value(t: NativeTable) -> bool:
    if t.cols != 2:
        return False
    pairs = 0
    for r in range(min(t.rows, 4)):
        a, b = t.grid[r][0], t.grid[r][1]
        if a and b and len(a) >= 4 and (NUM_TOKEN.search(b) or b.endswith("%") or b in ("--", "-", "不适用")):
            pairs += 1
    return pairs >= 2

def infer_header_rows(t: NativeTable):
    """Infer when native flags are empty/short. Returns (rows, period_row, reason)."""
    if not t.rows:
        return [], None, ""
    r0 = [x for x in t.row_texts(0) if x]
    r1 = [x for x in t.row_texts(1)] if t.rows > 1 else []
    # a single date/caption row followed by a multi-column label row
    if len(r0) == 1 and DATE_TOKEN.search(r0[0]) and len([x for x in r1 if x]) >= 3:
        return [1], 0, "single_date_row_then_labels"
    # a short label row directly above data
    def labelish(texts):
        texts = [x for x in texts if x]
        return len(texts) >= 3 and all(len(x) <= 16 for x in texts) and not any(NUM_TOKEN.search(x) for x in texts)
    if labelish(t.row_texts(0)) and t.rows > 1 and not labelish([x for x in t.row_texts(1) if x]):
        return [0], None, "short_label_row_above_data"
    return [], None, ""

def _column_parts(t: NativeTable, rows: list[int], col: int, parent_paths):
    parts = []
    for r in rows:
        txt = t.cell_span_text(r, col)
        if txt and txt not in parts:
            parts.append(txt)
    return parts

def resolve(t: NativeTable, parent: "HeaderInfo | None" = None, is_continuation: bool = False) -> HeaderInfo:
    native = native_header_rows(t)
    info = HeaderInfo(rows=list(native), evidence={"native_rows": native})
    # 1) key-value orientation (p31 #21/#23 pattern): values were flagged as headers
    if looks_key_value(t):
        info.rows, info.orientation = [], "key_value"
        info.paths = ["项目", "金额"]
        info.corrected = bool(native)
        info.reason = "two_column_key_value_orientation"
        info.confidence = "medium"
        return info
    # 2) continuation first row flagged as header but actually data
    if is_continuation and native and native[0] == 0:
        ok, ev = first_row_data_like(t)
        if ok:
            info.rows = [r for r in native if r != 0]
            info.corrected = True
            info.reason = "continuation_first_row_is_data"
            info.confidence = "high"
            info.evidence["first_row"] = ev
    # 3) no native header: infer from geometry/order
    if not info.rows:
        rows, period_row, why = infer_header_rows(t)
        if rows:
            info.rows, info.period_row, info.reason = rows, period_row, why
            info.corrected = True
            info.confidence = "medium"
            info.evidence["inferred"] = why
    # 4) column paths
    parent_paths = parent.paths if parent and parent.paths else None
    paths = []
    for c in range(t.cols):
        parts = _column_parts(t, info.rows, c, parent_paths)
        if parts:
            # avoid "2025年 / 2025年金额" duplicates
            dedup = []
            for p in parts:
                if not dedup or (p not in dedup[-1] and dedup[-1] not in p):
                    dedup.append(p)
                elif len(p) > len(dedup[-1]):
                    dedup[-1] = p
            path = " / ".join(dedup)
        elif parent_paths and c < len(parent_paths):
            path = parent_paths[c]
        else:
            rh = sum(1 for r in range(t.rows) if (r, c) in t.cell_at and t.cell_at[(r, c)].row_header)
            path = "项目" if c == 0 or rh >= max(2, t.rows // 2) else f"列{c+1}"
        paths.append(path)
    info.paths = paths
    # mid-table block headers: year/period rows that start a new measurement block
    start = (max(info.rows) + 1) if info.rows else 0
    for r in range(start, t.rows):
        texts = [x for x in t.row_texts(r) if x]
        if len(texts) >= 3 and not t.grid[r][0]:
            periodish = sum(1 for x in texts if re.search(r"年(末)?$|年(末)?\s*比|增减", x))
            if periodish >= 2 and not any(len(x) > 25 for x in texts):
                info.block_rows.append(r)
    if parent_paths and is_continuation and not info.corrected:
        info.confidence = "native+inherited"
    return info
