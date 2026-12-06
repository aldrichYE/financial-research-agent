"""Offline three-arm financial RAG retrieval experiment (A/B historic, C Docling bridge).

Pure functions: no IO, no model calls. Only dependency: rank_bm25 (passed in).
Inputs are never mutated; all derived records are fresh objects.
"""

# Accepted C content types; historic rows may spell the kind "row" or "table_row".
_ROW_KINDS = {"row", "table_row"}
_PARA_KINDS = {"paragraph"}


def _require(cond, msg):
    if not cond:
        raise ValueError(msg)


def _field(row, key):
    try:
        return row[key]
    except (KeyError, IndexError, TypeError):
        raise ValueError("missing required field %r" % (key,))


def _n0_arm(rows):
    """Pinned N0 arms A/B: one rankable record per input row, unchanged."""
    out = []
    for row in rows:
        out.append({
            "chunk_id": _field(row, "chunk_id"),
            "tokens": list(_field(row, "tokens")),
            "segments": [{
                "page": _field(row, "physical_page"),
                "text": _field(row, "text"),
                "start": _field(row, "start"),
                "end": _field(row, "end"),
                "source_refs": [],
            }],
        })
    return out


def _normalize_kind(row):
    kind = _field(row, "kind")
    if isinstance(kind, str):
        kind = kind.strip().lower().replace("-", "_").replace(" ", "_")
    _require(kind in _ROW_KINDS or kind in _PARA_KINDS,
             "unsupported C kind %r" % (kind,))
    return kind


def _c_arm(rows, tokenize):
    """One rankable record per archival row, ordered by first physical page then
    upstream order. Ranks carry the historic indexed_text tokens only; sent
    source text comes exclusively from verified page_segments."""
    keyed = []
    for order, row in enumerate(rows):
        base_id = _field(row, "id")
        pages = list(_field(row, "pages") or [])
        segs = [dict(s) for s in _field(row, "page_segments")]
        _require(segs, "C row %r has no segments" % (base_id,))
        for seg in segs:
            _require(isinstance(seg.get("text"), str), "C segment text must be str")
            _require(pages and seg["page"] in pages,
                     "C segment page outside row pages")
            seg["source_refs"] = list(seg.get("source_refs") or [])
        _require(_field(row, "source_text") == "\n".join(s["text"] for s in segs),
                 "source_text is not the newline join of page_segments")
        kind = _normalize_kind(row)
        atoms = [{"page": s["page"], "kind": kind, "text": s["text"],
                  "start": s.get("start"), "end": s.get("end"),
                  "source_refs": list(s["source_refs"])} for s in segs]
        record = {"chunk_id": base_id,
                  "tokens": list(tokenize(_field(row, "indexed_text"))),
                  "segments": atoms}
        keyed.append(((min(pages), order), record))
    keyed.sort(key=lambda pair: pair[0])
    out = [rec for _, rec in keyed]
    ids = [rec["chunk_id"] for rec in out]
    _require(len(set(ids)) == len(ids), "duplicate C chunk ids")
    return out


def build_arms(n0_rows, b_rows, c_rows, tokenize):
    """Build arms A, B (historic N0 rows) and C (Docling bridge rows)."""
    return {"A": _n0_arm(n0_rows), "B": _n0_arm(b_rows), "C": _c_arm(c_rows, tokenize)}
