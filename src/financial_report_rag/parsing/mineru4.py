"""MinerU 4.x (``docvortex.middle`` 2.0) native middle JSON adapter.

MinerU 4.x keeps the same "parser" role as 3.x but changes the document
shape: ``pages[].blocks[]`` instead of ``pdf_info[].para_blocks[]``,
normalised block boxes, table bodies inside ``content[]`` and an explicit
``continues_prev`` marker on continuation tables.

This module only normalises that shape into the page/block views consumed by
``parsing.mineru``.  It never rewrites cell text and never guesses a source
page: page numbers come from ``page_idx`` plus an explicit page map.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from ..utils import normalize_whitespace

SCHEMA_PREFIX = "docvortex.middle"


def is_mineru4(raw: dict) -> bool:
    """Return True for the 4.x native schema, False for the 3.x pdf_info one."""
    if not isinstance(raw, dict):
        return False
    schema = raw.get("schema")
    if isinstance(schema, str) and schema.startswith(SCHEMA_PREFIX):
        return True
    return "pdf_info" not in raw and isinstance(raw.get("pages"), list)


@dataclass
class BlockView:
    """A page block with absolute PDF-point coordinates."""

    type: str
    index: int
    position: int
    bbox: list[float] | None
    text: str
    table_htmls: list[str] = field(default_factory=list)
    captions: list[str] = field(default_factory=list)
    footnotes: list[str] = field(default_factory=list)
    continues_prev: bool = False
    raw: dict = field(default_factory=dict)


@dataclass
class PageView:
    """One parsed physical page in reading order."""

    page_no: int
    width: float
    height: float
    blocks: list[BlockView]


@dataclass
class Mineru4Document:
    path: Path
    sha256: str
    schema: str
    schema_version: str
    version: str
    tier: str
    parse_mode: str
    page_count: int
    pages: list[PageView]
    layout_pages: list[dict]


def _content_text(item) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        value = item.get("content")
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            return normalize_whitespace("".join(_content_text(part) for part in value))
    return ""


def _page_sizes(raw: dict) -> list[dict]:
    extensions = raw.get("extensions") or {}
    layout = extensions.get("docvortex_layout") or {}
    pages = layout.get("pages") or []
    return [page for page in pages if isinstance(page, dict)]


def _scale(bbox, width: float, height: float) -> list[float] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(value) for value in bbox)
    except (TypeError, ValueError):
        return None
    return [round(x0 * width, 4), round(y0 * height, 4),
            round(x1 * width, 4), round(y1 * height, 4)]


def _block_view(block: dict, width: float, height: float, position: int) -> BlockView | None:
    block_type = str(block.get("type") or "text")
    if block_type in {"image", "figure", "chart"}:
        return None
    content = block.get("content") or []
    texts: list[str] = []
    htmls: list[str] = []
    captions: list[str] = []
    footnotes: list[str] = []
    for item in content:
        if not isinstance(item, dict):
            texts.append(_content_text(item))
            continue
        kind = item.get("type")
        if kind == "table_body":
            html = item.get("content")
            if isinstance(html, str) and html.strip():
                htmls.append(html)
            continue
        text = normalize_whitespace(_content_text(item))
        if not text:
            continue
        if kind == "table_caption":
            captions.append(text)
        elif kind == "table_footnote":
            footnotes.append(text)
        else:
            texts.append(text)
    return BlockView(
        type=block_type,
        index=int(block.get("index", position)),
        position=position,
        bbox=_scale(block.get("bbox"), width, height),
        text=normalize_whitespace(" ".join(part for part in texts if part)).strip(),
        table_htmls=htmls,
        captions=captions,
        footnotes=footnotes,
        continues_prev=block.get("continues_prev") is True,
    )


def load_document(path: str | Path) -> Mineru4Document:
    """Read a 4.x middle JSON and normalise its pages to absolute coordinates."""
    path = Path(path)
    contents = path.read_bytes()
    raw = json.loads(contents.decode("utf-8"))
    if not is_mineru4(raw):
        raise ValueError("Not a MinerU 4.x middle JSON: missing docvortex.middle pages")
    pages = raw.get("pages")
    if not isinstance(pages, list) or not pages:
        raise ValueError("MinerU 4.x middle JSON has no pages")
    sizes = _page_sizes(raw)
    metadata = raw.get("metadata") or {}
    producer = metadata.get("producer") or {}
    extensions = raw.get("extensions") or {}
    mineru_meta = extensions.get("mineru") or {}

    page_views: list[PageView] = []
    for index, page in enumerate(pages):
        if not isinstance(page, dict):
            raise ValueError("MinerU 4.x page entry is not an object")
        page_idx = page.get("page_idx")
        if page_idx is not None and int(page_idx) != index:
            raise ValueError(f"MinerU 4.x page_idx {page_idx} differs from array order {index}")
        size = sizes[index] if index < len(sizes) else {}
        width = float(size.get("width_pt") or 0) or 595.0
        height = float(size.get("height_pt") or 0) or 842.0
        blocks = [_block_view(block, width, height, position)
                  for position, block in enumerate(page.get("blocks") or [])]
        page_views.append(PageView(page_no=index + 1, width=width, height=height,
                                   blocks=[block for block in blocks if block is not None]))

    return Mineru4Document(
        path=path,
        sha256=hashlib.sha256(contents).hexdigest(),
        schema=str(raw.get("schema") or ""),
        schema_version=str(raw.get("schema_version") or ""),
        version=str(producer.get("version") or ""),
        tier=str(mineru_meta.get("tier") or ""),
        parse_mode=str(mineru_meta.get("parse_mode") or ""),
        page_count=len(page_views),
        pages=page_views,
        layout_pages=sizes,
    )
