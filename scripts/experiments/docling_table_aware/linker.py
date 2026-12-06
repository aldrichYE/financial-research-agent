"""Table Linker: candidate generation + evidence-based continuation judgement."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from native import NativeTable

TOTAL_RE = re.compile(r"^(?:合计|小计|总计|total)$", re.I)

@dataclass
class LinkDecision:
    a: str; b: str; a_page: int; b_page: int
    decision: str  # link | reject | unknown
    confidence: str  # high | medium | low
    reasons: list[str] = field(default_factory=list)
    evidence: dict = field(default_factory=dict)

def candidates(tables: list[NativeTable]) -> list[tuple[NativeTable, NativeTable]]:
    by = {}
    for t in tables:
        by.setdefault(t.page, []).append(t)
    out = []
    for t in tables:
        if not t.bbox or not t.page_h:
            continue
        a_bottom_ratio = t.bbox[3] / t.page_h
        if a_bottom_ratio < 0.86:
            continue
        for u in by.get(t.page + 1, []):
            if not u.bbox or not u.page_h:
                continue
            if u.bbox[1] / u.page_h > 0.15:
                continue
            if abs(t.bbox[0] - u.bbox[0]) > 14 or abs(t.bbox[2] - u.bbox[2]) > 14:
                continue
            out.append((t, u))
    return out

def _sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()

def header_repeat(b: NativeTable, parent_paths: list[str] | None) -> tuple[bool, dict]:
    if not parent_paths:
        return False, {}
    row = [x for x in b.row_texts(0) if x]
    if not row:
        return False, {}
    hits = 0
    for txt in row:
        for p in parent_paths:
            if txt and (txt in p or p in txt or _sim(txt, p) > 0.8):
                hits += 1
                break
    return hits >= max(2, len(row) // 2), {"hits": hits, "row": row[:6]}

def first_row_kind(b: NativeTable, parent_paths: list[str] | None) -> tuple[str, dict]:
    rep, ev = header_repeat(b, parent_paths)
    if rep:
        return "header_repeat", ev
    nonempty = [x for x in b.row_texts(0) if x]
    if len(nonempty) <= 1 and nonempty and len(nonempty[0]) <= 8:
        return "fragment", {"nonempty": nonempty}
    return "data", {"nonempty": nonempty[:6]}

def judge(a: NativeTable, b: NativeTable, parent_paths: list[str] | None = None) -> LinkDecision:
    reasons = []
    ev = {}
    d = LinkDecision(a.ref, b.ref, a.page, b.page, "unknown", "low", reasons, ev)
    # column compatibility
    col_diff = abs(a.cols - b.cols)
    ev["cols"] = [a.cols, b.cols]
    if col_diff > 1:
        d.decision, d.confidence = "reject", "high"
        reasons.append(f"column count differs by {col_diff}")
        return d
    # x alignment
    if a.bbox and b.bbox:
        dx = [round(abs(a.bbox[0] - b.bbox[0]), 1), round(abs(a.bbox[2] - b.bbox[2]), 1)]
        ev["dx"] = dx
        if max(dx) > 14:
            d.decision, d.confidence = "reject", "high"
            reasons.append("left/right edges differ")
            return d
    # section/title continuity
    same_section = bool(a.section_path) and a.section_path == b.section_path
    ev["section"] = [" / ".join(a.section_path[-2:]), " / ".join(b.section_path[-2:])]
    ev["titles"] = [a.title, b.title]
    if b.title and a.title and b.title != a.title:
        long_first = max((len(x) for x in b.row_texts(0) if x), default=0)
        if long_first > 80:
            d.decision, d.confidence = "unknown", "low"
            reasons.append("title differs but the first row looks like a long text continuation")
            return d
        d.decision, d.confidence = "reject", "high"
        reasons.append("next page starts a different titled table")
        return d
    if not same_section and b.title:
        reasons.append("section path differs")
    # first row shape
    kind, kev = first_row_kind(b, parent_paths)
    ev["first_row"] = {"kind": kind, **kev}
    # previous table tail
    last = [x for x in a.row_texts(a.rows - 1) if x]
    ev["a_last_row"] = last[:6]
    # scoring
    score = 0
    if col_diff == 0: score += 2
    else: score += 1
    if same_section: score += 2
    if kind in ("data", "fragment", "header_repeat"): score += 2
    if a.bbox and b.bbox: score += 1
    if b.bbox and b.bbox[1] / b.page_h <= 0.08: score += 1
    if a.bbox and a.bbox[3] / a.page_h >= 0.93: score += 1
    # reject if previous table clearly closed and next starts a header
    if last and TOTAL_RE.match(last[0] or "") and kind == "header_repeat":
        d.decision, d.confidence = "reject", "medium"
        reasons.append("previous table closes with a total row and next starts with a header")
        return d
    if score >= 7:
        d.decision, d.confidence = "link", "high"
        reasons.append("column structure, section and page geometry agree")
    elif score >= 5:
        d.decision, d.confidence = "link", "medium"
        reasons.append("structure mostly agrees; continuation accepted with medium confidence")
    else:
        d.decision, d.confidence = "unknown", "low"
        reasons.append("insufficient agreement; keep separate and mark unknown")
    d.evidence["score"] = score
    return d
