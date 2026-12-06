"""Attach native provenance to already-frozen DeepSeek T0/T2 narrative chunks."""

import re
from dataclasses import dataclass


# Heading grammar and whitespace rendering of the frozen native.py / build_base.py.
_LEVELS = tuple(map(re.compile, (
    r"^第[一二三四五六七八九十百]+节", r"^[一二三四五六七八九十]+、",
    r"^（[一二三四五六七八九十]+）", r"^\d+、", r"^（\d+）",
)))


def render_native_text(text):
    """Reproduce whitespace rendering of frozen chunks without losing token boundaries."""
    text = re.sub(r"[ \t\u3000]+", " ", text.replace("\n", " ")).strip()
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
    return re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[（(【])|(?<=[）)】])\s+(?=[\u4e00-\u9fff])", "", text)


@dataclass(frozen=True)
class _Block:
    ref: str
    page: int
    raw: str
    rendered: str
    headings: tuple


def _body_blocks(native, legacy):
    # The frozen builders used direct body children only. Nested lists therefore
    # remain outside the upstream corpus, even when the Docling JSON retains them.
    items = native["texts"]
    seen = set()
    headings = []
    blocks = []
    for child in native["body"]["children"]:
        ref = child["$ref"]
        if not ref.startswith("#/texts/"):
            continue
        if not re.fullmatch(r"#/texts/\d+", ref):
            raise ValueError(f"invalid native text reference {ref}")
        pos = int(ref.rsplit("/", 1)[1])
        if pos >= len(items) or items[pos]["self_ref"] != ref or ref in seen:
            raise ValueError(f"ambiguous or missing native text reference {ref}")
        seen.add(ref)
        item = items[pos]
        raw = item["text"]
        rendered = render_native_text(raw)
        label = item["label"]
        if not rendered or label in ("page_header", "page_footer"):
            continue
        pages = {p.get("page_no") for p in item.get("prov", [])}
        if len(pages) != 1 or not all(type(p) is int and p > 0 for p in pages):
            raise ValueError(f"body text must have an unambiguous physical page: {ref}")
        if label == "section_header":
            level = next((i for i, pattern in enumerate(_LEVELS) if pattern.match(rendered)), None)
            if level is not None:
                headings = [h for h in headings if h[0] < level]
                headings.append((level, ref, rendered))
                continue
            if not legacy:
                if len(rendered) > 2:
                    headings.append((3, ref, rendered))
                continue
        blocks.append(_Block(ref, next(iter(pages)), raw, rendered,
                             tuple(headings[-3:] if legacy else headings)))
    return blocks


def narrative_chunks(rows, native, strategy):
    """Read frozen chunks against their native body in order and fail closed.

    Legacy T0 has no block IDs. Its frozen line boundaries, heading path and pages
    must account for the original body in full. Explicit T0/T2 must also agree
    with every supplied ID. Each page segment retains only one block's native
    text, so neighbouring pages and rendered headings stay outside its evidence.
    """
    if strategy not in ("T0", "T2") or not rows:
        raise ValueError("expected a nonempty frozen T0 or T2 narrative corpus")
    legacy = strategy == "T0" and all(not r.get("block_ids") for r in rows)
    blocks = _body_blocks(native, legacy)
    output = []
    seen_ids = set()
    position = 0
    offset = 0
    for row in rows:
        cid = row["chunk_id"]
        if not cid or cid in seen_ids or row.get("chunk_type") != "text" or position >= len(blocks):
            raise ValueError(f"unexpected or duplicate narrative chunk {cid}")
        seen_ids.add(cid)
        first = blocks[position]
        headings = first.headings
        section = [h[2] for h in headings]
        if (not legacy or row.get("section_path")) and row.get("section_path") != section:
            raise ValueError(f"native heading path differs for {cid}")
        indexed = row["text"]
        prefix = " / ".join(section)
        if prefix and not indexed.startswith(prefix + "\n"):
            raise ValueError(f"frozen heading rendering differs for {cid}")
        body = indexed[len(prefix) + 1:] if prefix else indexed
        split = row.get("split") is True
        whole_blocks = row.get("whole_blocks")
        if type(whole_blocks) is not bool or whole_blocks == split or (split and strategy != "T2"):
            raise ValueError(f"invalid whole/split metadata for {cid}")
        if split:
            # The frozen tokenizer can strip whitespace and merge source objects.
            # Only admit the visible constituent when its exact span is provable.
            if not body or first.raw != first.rendered or not first.raw.startswith(body, offset):
                raise ValueError(f"split span differs from native text for {cid}")
            selected = [first]
            texts = [body]
            offset += len(body)
            if offset == len(first.rendered):
                offset = 0
                position += 1
        else:
            lines = body.split("\n")
            selected = blocks[position:position + len(lines)]
            if offset or lines != [b.rendered for b in selected] or any(
                [h[2] for h in b.headings] != section for b in selected
            ):
                raise ValueError(f"frozen text differs from ordered native body for {cid}")
            texts = [b.raw for b in selected]
            position += len(selected)
        refs = [b.ref for b in selected]
        if not legacy and refs != row.get("block_ids"):
            raise ValueError(f"native block IDs differ for {cid}")
        pages = sorted({b.page for b in selected})
        if pages != row.get("pages"):
            raise ValueError(f"physical pages differ for {cid}")
        segments = [{"page": b.page, "source_refs": [b.ref], "text": text,
                     "section_refs": [h[1] for h in b.headings]}
                    for b, text in zip(selected, texts)]
        output.append({"id": cid, "indexed_text": indexed, "source_text": "\n".join(texts),
                       "pages": pages, "quality": "document_candidate", "source_refs": refs,
                       "page_segments": segments, "section_path": section,
                       "section_refs": list(dict.fromkeys(h[1] for b in selected for h in b.headings))})
    if position != len(blocks) or offset:
        raise ValueError("frozen narrative omitted native body blocks or a split suffix")
    return output
