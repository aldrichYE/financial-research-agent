"""Bind model quotes to the exact numbered source bodies sent in the prompt."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
import re
import unicodedata

from .calculator import NUMBER_TOKEN, normalized_numeric_text, parse_decimal


def _canonical(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split())


def _original_slice(source: str, quote: str) -> str | None:
    target = _canonical(quote)
    if not target:
        return None
    folded = _canonical(source)
    start = folded.find(target)
    if start < 0:
        return None

    positions = [index for index, char in enumerate(source) for _ in _canonical(char)]
    # NFKC sometimes composes neighboring code points, e.g. e + combining
    # acute. The prefix boundaries keep those code points in the returned slice.
    boundaries = None
    if "".join(_canonical(char) for char in source) != folded:
        boundaries = [len(_canonical(source[:index])) for index in range(len(source) + 1)]
    while start >= 0:
        end = start + len(target)
        if boundaries is None:
            first, last = positions[start], positions[end - 1] + 1
        else:
            first = bisect_right(boundaries, start) - 1
            last = bisect_right(boundaries, end) - 1
            if boundaries[bisect_left(boundaries, end)] != end:
                last = 0
        original = source[first:last].strip()
        if _canonical(original) == target:
            return original
        start = folded.find(target, start + 1)
    return None


def literal_text_is_present(value: str, source: str) -> bool:
    return _original_slice(source, value) is not None


def reference_number(ref_id: str) -> int:
    match = re.fullmatch(r"资料([1-9][0-9]*)", ref_id) if isinstance(ref_id, str) else None
    return int(match[1]) if match else 0


class CitationVerifier:
    """Check source identity, verbatim anchors and numeric token equality."""

    def __init__(self, sources: dict[int, str], references: list[dict]):
        self.sources = sources
        self.references = {reference_number(ref.get("ref_id")): ref for ref in references}

    def anchor(self, ref: int, quote: str, value: str | None = None) -> str:
        reference = self.references.get(ref) if type(ref) is int and ref > 0 else None
        if not reference or ref not in self.sources:
            raise ValueError("引用编号不在本次发送的资料中")
        pages = reference.get("pages")
        source = reference.get("source")
        if not isinstance(source, str) or not source.lower().endswith(".pdf") or not isinstance(pages, list) \
                or not pages or any(type(page) is not int or page < 1 for page in pages):
            raise ValueError("引用缺少已登记的 PDF 路径或物理页")
        original = _original_slice(self.sources[ref], quote) if isinstance(quote, str) else None
        if original is None:
            raise ValueError("引文未逐字出现在所指定的资料中")
        if value is not None:
            number = parse_decimal(value)
            tokens = NUMBER_TOKEN.finditer(normalized_numeric_text(original))
            if not any(parse_decimal(token.group()) == number for token in tokens):
                raise ValueError("原文引文中没有所报数值")
        return original
