"""N1a binds a quoted passage to the exact span sent to the model."""
import copy
import re

_WS = re.compile(r"\s+")


def _clean(t):
    return _WS.sub("", t) if isinstance(t, str) else ""


def _bind(c, evs, trs, pages, fi, ci, native):
    a = {"finding": fi, "citation": ci, "bound": False, "start": None,
         "end": None, "page": c.get("physical_page"), "reason": None, "native_pointer": None}
    e = evs.get(c.get("chunk_id"))
    t = trs.get(c.get("chunk_id"))
    q = c.get("quote")
    if not e or not t or not isinstance(q, str):
        a["reason"] = "缺少发送块或定位"
        return a, None
    p, s = c.get("physical_page"), t.get("start")
    n = t.get("sent_chars")
    if p != e.get("physical_page") or p != t.get("physical_page"):
        a["reason"] = "页码不一致"
        return a, None
    if not isinstance(p, int) or not 0 < p <= len(pages) or not isinstance(s, int) or not isinstance(n, int):
        a["reason"] = "页码或跨度非法"
        return a, None
    page = pages[p - 1]
    sent = e.get("text") or ""
    if s < 0 or n <= 0 or len(sent) != n or page[s:s + n] != sent or t.get("end", -1) < s + n:
        a["reason"] = "发送跨度与页面原文不符"
        return a, None
    chars, idx = [], []
    for i in range(s, s + n):
        if not page[i].isspace():
            chars.append(page[i])
            idx.append(i)
    span, target = "".join(chars), _clean(q)
    if not target:
        a["reason"] = "空引用"
        return a, None
    hits = [i for i in range(len(span)) if span.startswith(target, i)]
    if len(hits) != 1:
        a["reason"] = "引用不唯一" if hits else "引用未出现在发送跨度"
        return a, None
    a["bound"] = True
    a["start"], a["end"] = idx[hits[0]], idx[hits[0] + len(target) - 1] + 1
    a["native_pointer"] = None
    if callable(native):
        hits = [r for r in (native(p) or []) if getattr(r, "physical_page", None) == p
                and _clean(getattr(r, "text", "")) == target]
        if len(hits) == 1:
            a["native_pointer"] = getattr(hits[0], "pointer", None)
    return a, page[a["start"]:a["end"]]


def bind_citations(raw, packet, pages, native_texts=None):
    answer = copy.deepcopy(raw)
    evidence = {row["chunk_id"]: row for row in packet["payload"]["evidence"]}
    trace = {row["chunk_id"]: row for row in packet["trace"]}
    audit = []
    for fi, finding in enumerate(answer["findings"]):
        for ci, citation in enumerate(finding["citations"]):
            check, quote = _bind(citation, evidence, trace, pages, fi, ci, native_texts)
            audit.append(check)
            if quote is not None:
                citation["quote"] = quote
    return answer, audit
