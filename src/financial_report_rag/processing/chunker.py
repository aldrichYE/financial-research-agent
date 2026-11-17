"""DeepDoc 风格的正文分区切块和表格保护切块。"""

from __future__ import annotations

import re
from typing import Iterable

from ..parsing.mineru import index_review_reasons, table_fragment_pages
from ..parsing.table_structure import split_protected_table_rows
from ..utils import normalize_whitespace


BOUNDARY_RE = re.compile(r"[。！？；;]\s*|\n+")
UNFINISHED_TAILS = (
    "分别为",
    "主要为",
    "包括",
    "如下",
    "其中",
    "同比",
    "环比",
    "达到",
    "为",
)
UNFINISHED_CHARS = ("，", ",", "、", "/", "：", ":")


def _boundary_ends(text: str, start: int, end: int) -> list[int]:
    """找出指定区间内适合作为句子边界的结束位置。"""
    return [start + match.end() for match in BOUNDARY_RE.finditer(text[start:end])]


def _looks_unfinished(piece: str) -> bool:
    """判断 chunk 尾部是否明显像半句话。"""
    tail = piece.rstrip()
    if not tail:
        return False
    if tail.endswith(UNFINISHED_CHARS):
        return True
    compact_tail = re.sub(r"\s+", "", tail)
    return any(compact_tail.endswith(word) for word in UNFINISHED_TAILS)


def _choose_semantic_end(text: str, start: int, hard_end: int, chunk_size: int) -> int:
    """在固定窗口附近选择更自然的句子结束位置。"""
    if hard_end >= len(text):
        return len(text)

    min_piece_len = max(80, int(chunk_size * 0.5))
    min_end = min(hard_end, start + min_piece_len)
    candidates = _boundary_ends(text, min_end, hard_end)
    for end in reversed(candidates):
        if not _looks_unfinished(text[start:end]):
            return end
    if candidates:
        return candidates[-1]

    max_extension = min(240, max(80, chunk_size // 2))
    extended_end = min(len(text), hard_end + max_extension)
    for end in _boundary_ends(text, hard_end, extended_end):
        if not _looks_unfinished(text[start:end]):
            return end
    return hard_end


def _choose_next_start(text: str, current_start: int, current_end: int, overlap: int) -> int:
    """为下一个 chunk 选择不容易切半句话的起点。"""
    proposed = max(current_end - overlap, current_start + 1)
    if proposed >= current_end:
        return proposed
    candidates = _boundary_ends(text, proposed, current_end)
    if candidates:
        return max(candidates[-1], current_start + 1)
    return proposed


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """按固定窗口切分普通文本，并尽量保护中文句子边界。"""
    text = normalize_whitespace(text)
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须为正数")
    if overlap < 0:
        raise ValueError("overlap 不能为负数")
    if overlap >= chunk_size:
        raise ValueError("overlap 必须小于 chunk_size")

    chunks = []
    start = 0
    while start < len(text):
        hard_end = min(start + chunk_size, len(text))
        end = _choose_semantic_end(text, start, hard_end, chunk_size)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = _choose_next_start(text, start, end, overlap)
    return chunks


def _base_chunk(page: dict, chunk_id: str, text: str, chunk_type: str, has_table: bool,
                pages: list[int] | None = None) -> dict:
    """生成所有 chunk 共用的基础字段。"""
    return {
        "chunk_id": chunk_id,
        "doc_id": page["doc_id"],
        "source": page["source"],
        "pages": list(pages) if pages else [page["page"]],
        "text": text,
        "chunk_type": chunk_type,
        "has_table": has_table,
        "metadata": page.get("metadata", {}),
    }


def _is_mineru_page(page: dict) -> bool:
    return (page.get("metadata") or {}).get("parser") == "mineru"


def _chunk_sections(page: dict, chunk_size: int, overlap: int) -> list[dict]:
    """优先基于版面 section 生成正文 chunk。"""
    chunks: list[dict] = []
    is_mineru = _is_mineru_page(page)
    for section in page.get("sections", []):
        section_text = normalize_whitespace(section.get("text", ""))
        if not section_text:
            continue
        pieces = split_text(section_text, chunk_size, overlap)
        for piece_index, text in enumerate(pieces, start=1):
            section_id = section.get("section_id") or f"{page['doc_id']}-p{page['page']:03d}-s{len(chunks) + 1:03d}"
            chunk_id = f"{section_id}-c{piece_index:03d}"
            section_pages = section.get("pages") if is_mineru else None
            chunk = _base_chunk(page, chunk_id, text, section.get("layout_type") or "text", False,
                                pages=section_pages)
            chunk["section"] = {
                "section_id": section_id,
                "layout_type": section.get("layout_type"),
                "layoutno": section.get("layoutno"),
                "col_id": section.get("col_id"),
                "bbox": section.get("bbox"),
                "box_ids": section.get("box_ids", []),
            }
            if is_mineru:
                chunk["section"]["pages"] = section_pages or [page["page"]]
            chunks.append(chunk)
    return chunks


def _chunk_page_text_fallback(page: dict, chunk_size: int, overlap: int) -> list[dict]:
    """当没有 section 时回退到整页文本切块。"""
    chunks: list[dict] = []
    for idx, text in enumerate(split_text(page.get("text", ""), chunk_size, overlap), start=1):
        chunk_id = f"{page['doc_id']}-p{page['page']:03d}-c{idx:03d}"
        chunks.append(_base_chunk(page, chunk_id, text, "text", False))
    return chunks


def _split_oversized_row(table_text: str, chunk_size: int, prefix: str = "") -> list[str]:
    """Split a very long prose table part at sentence boundaries.

    Numeric rows are kept intact; only a body with a long prose run (for
    example a research-project description) is split, and the caption/header
    prefix is repeated on every piece.
    """
    if len(table_text) <= chunk_size * 2:
        return [table_text]
    body = table_text[len(prefix):].lstrip("\n") if prefix and table_text.startswith(prefix) else table_text
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", body))
    if len(body) <= chunk_size or cjk_chars < 200:
        return [table_text]
    pieces = split_text(body, chunk_size, 0)
    if len(pieces) <= 1:
        return [table_text]
    head = prefix.rstrip("\n")
    return [(head + "\n" + piece).strip() if head else piece for piece in pieces]


def _chunk_tables(page: dict, chunk_size: int) -> list[dict]:
    """按表格行边界生成 table chunk，避免切断单行。"""
    chunks: list[dict] = []
    for table_index, table in enumerate(page.get("tables", []), start=1):
        is_mineru = table.get("source") == "mineru_html" or _is_mineru_page(page)
        if is_mineru and index_review_reasons(table):
            continue
        table_id = table.get("table_id") or f"{page['doc_id']}-p{page['page']:03d}-t{table_index:03d}"
        table_chunk_size = max(200, int(chunk_size * 0.75)) if is_mineru else chunk_size
        protected_parts = split_protected_table_rows(table, table_chunk_size, include_prefix=is_mineru)
        for part_index, part in enumerate(protected_parts, start=1):
            table_text = normalize_whitespace(part.get("text", ""))
            if not table_text:
                continue
            pieces = (_split_oversized_row(table_text, table_chunk_size, prefix=part.get("prefix", ""))
                      if is_mineru else [table_text])
            pages = table_fragment_pages(table, part.get("row_start"), part.get("row_end")) if is_mineru else None
            for split_index, piece in enumerate(pieces, start=1):
                chunk_id = table_id if len(protected_parts) == 1 else f"{table_id}-part{part_index:03d}"
                if len(pieces) > 1:
                    chunk_id += f"-split{split_index:02d}"
                chunk = _base_chunk(page, chunk_id, piece, "table", True,
                                    pages=pages)
                if is_mineru:
                    chunk["evidence_text"] = piece
                chunk["table"] = {
                    "table_id": table_id,
                    "parent_table_id": table_id,
                    "part_index": part_index,
                    "part_count": len(protected_parts),
                    **({
                        "row_split": len(pieces) > 1,
                        "row_split_index": split_index,
                        "row_split_count": len(pieces),
                    } if is_mineru else {}),
                    "rows": table.get("rows"),
                    "columns": table.get("columns"),
                    "row_start": part.get("row_start"),
                    "row_end": part.get("row_end"),
                    "row_count": part.get("row_count"),
                    "bbox": table.get("bbox"),
                    "caption": table.get("caption", ""),
                    **({
                        "unit": table.get("unit", ""),
                        "header_rows": table.get("header_rows"),
                        "header_confidence": table.get("header_confidence", ""),
                        "review_reasons": table.get("review_reasons", []),
                    } if is_mineru else {}),
                    "html": table.get("html", ""),
                    "source": table.get("source", ""),
                    "cells": table.get("cells", []),
                    "protected_rows": table.get("protected_rows", []),
                    **({
                        "pages": chunk["pages"],
                        "provenance": table.get("provenance", {}),
                    } if is_mineru else {}),
                    "table_protection": "row_boundary",
                }
                chunks.append(chunk)
    return chunks


def chunk_page(page: dict, chunk_size: int, overlap: int) -> list[dict]:
    """把一个页面转换为正文 chunk 和表格 chunk。"""
    chunks = _chunk_sections(page, chunk_size, overlap)
    if not chunks:
        chunks = _chunk_page_text_fallback(page, chunk_size, overlap)
    chunks.extend(_chunk_tables(page, chunk_size))
    return chunks


def chunk_pages(pages: Iterable[dict], chunk_size: int, overlap: int) -> Iterable[dict]:
    """批量把页面流转换为 chunk 流。"""
    for page in pages:
        yield from chunk_page(page, chunk_size, overlap)
