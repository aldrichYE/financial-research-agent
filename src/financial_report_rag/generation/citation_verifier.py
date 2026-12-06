"""Bind model quotes to the exact numbered source bodies sent in the prompt."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
import re
import unicodedata

from .calculator import NUMBER_TOKEN, normalized_numeric_text, parse_decimal


# The legacy PDF text keeps digit groups in one cell and appends the
# displaced commas after them. Allow a cell boundary only before a final ")".
_DISPLACED = r"([0-9]{1,3}(?:[ \t]+[0-9]{3})+(?:\.[0-9]+)?)[ \t]+(,(?:[ \t]*,)*)"
_NUMERIC_SPAN = re.compile(
    rf"(?P<wrapped>\([ \t]*[+-]?[ \t]*[0-9.][0-9., \t]*(?:\|[ \t]*)?\))"
    rf"|(?P<displaced>(?<![0-9.,+-]){_DISPLACED}(?![ \t]*[0-9,]))"
    rf"|{NUMBER_TOKEN.pattern}"
)


def _displaced_number(body: str, *, negative: bool):
    match = re.fullmatch(_DISPLACED, body)
    if not match:
        return None
    groups, commas = match.groups()
    digits = groups.split()
    if commas.count(",") != len(digits) - 1:
        return None
    text = "".join(digits)
    return parse_decimal("-" + text if negative else text)


def _anchored_numbers(source: str, original: str):
    # Surrounding text establishes token boundaries only. A numeric token
    # must be wholly inside the exact source slice approved by _original_slice.
    offset = source.index(original)
    left = normalized_numeric_text(source[:offset])
    body = normalized_numeric_text(original)
    text = left + body + normalized_numeric_text(source[offset + len(original):])
    start, end = len(left), len(left) + len(body)
    for token in _NUMERIC_SPAN.finditer(text):
        if token.end() <= start:
            continue
        if token.start() >= end:
            break
        if token.start() < start or token.end() > end:
            continue
        if token.group("wrapped") or token.group("displaced"):
            before = text[:token.start()].rstrip(" \t")
            if before.endswith(("(", "-", "+")) or re.match(r"[ \t]*(?:\|[ \t]*)?\)", text[token.end():]):
                continue
        try:
            if token.group("wrapped"):
                wrapped = token.group()
                try:
                    yield parse_decimal(wrapped)
                except ValueError:
                    inside = wrapped[1:-1].rstrip().removesuffix("|").strip()
                    value = _displaced_number(inside, negative=True)
                    if value is not None:
                        yield value
            elif token.group("displaced"):
                value = _displaced_number(token.group(), negative=False)
                if value is not None:
                    yield value
            else:
                yield parse_decimal(token.group())
        except ValueError:
            continue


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
            if not any(candidate == number for candidate in _anchored_numbers(self.sources[ref], original)):
                raise ValueError("原文引文中没有所报数值")
        return original
