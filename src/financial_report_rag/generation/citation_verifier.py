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
_YEAR = re.compile(r"(?<![0-9])(?:19|20)[0-9]{2}(?![0-9])")
_ANNUAL_REPORT = re.compile(r"(?m)^来源报告期\s*:\s*((?:19|20)[0-9]{2})-01-01\s*至\s*\1-12-31\s*$")
_YEAR_HEADER = re.compile(r"^(?:(?:截至|截至于|截止至))?((?:19|20)[0-9]{2})(?=$|年|[-./][0-9])")
_PIPE_ROW = re.compile(r"[ \t]*\|(?:[^|\r\n]*\|){2,}[ \t]*")
_RULE_CELL = re.compile(r":?-{3,}:?")
_HEADER_LABELS = {"项目", "科目", "指标", "财务指标", "项目名称", "会计科目"}
_CURRENT_YEAR = {"本期发生额", "本期金额", "本年金额", "本年度", "本期"}
_PRIOR_YEAR = {"上期发生额", "上期金额", "上年金额", "上年度", "上期", "上年同期"}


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


def _anchored_numbers(source: str, original: str, *, offset=None):
    # Surrounding text establishes token boundaries only. A numeric token
    # must be wholly inside the exact source slice approved by _original_slice.
    offset = source.index(original) if offset is None else offset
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


def _one_year(text: str) -> str | None:
    years = set(_YEAR.findall(normalized_numeric_text(text)))
    return next(iter(years)) if len(years) == 1 else None


def _header_year(text: str, annual_year: str | None) -> str | None:
    label = _canonical(text)
    match = _YEAR_HEADER.match(label)
    if match and _one_year(label) == match[1] and not re.search(r"同比|增减|变动|增长|变化|比上年", label):
        return match[1]
    if annual_year and label in _CURRENT_YEAR:
        return annual_year
    if annual_year and label in _PRIOR_YEAR:
        return str(int(annual_year) - 1)
    return None


def _column_year_rows(source: str):
    """Yield intact pipe rows under a local header with at least two parsed years."""
    annual_match = _ANNUAL_REPORT.search(normalized_numeric_text(source))
    annual_year = annual_match[1] if annual_match else None
    header = None
    previous = None
    for line in re.finditer(r"(?m)^[^\r\n]*", source):
        if not _PIPE_ROW.fullmatch(line[0]):
            header = previous = None
            continue
        pipes = [match.start() for match in re.finditer(r"\|", line[0])]
        bounds = list(zip(pipes[:-1], pipes[1:], strict=True))
        cells = [line[0][left + 1:right] for left, right in bounds]
        if all(_RULE_CELL.fullmatch(cell.strip()) for cell in cells):
            header = previous if previous and len(previous) == len(cells) else None
            continue
        if header and len(header) == len(cells):
            years = [_header_year(label, annual_year) for label in header]
            if len(set(filter(None, years))) >= 2:
                yield line.start(), bounds, cells, header, years
        if previous is None and _canonical(cells[0]) in _HEADER_LABELS:
            # Plain pipe tables can omit Markdown's separator line.
            header = cells
        previous = cells


def _verify_column_year(source: str, original: str, number, year: str) -> None:
    offsets = [match.start() for match in re.finditer(re.escape(original), source)]
    seen = {offset: set() for offset in offsets}
    for line_offset, bounds, cells, header, years in _column_year_rows(source):
        row_end = line_offset + bounds[-1][1] + 1
        for start in offsets:
            stop = start + len(original)
            if start >= row_end or stop <= line_offset:
                continue
            # Some legacy merged cells shifted data relative to the printed
            # headers. Do not infer a year from their unlabelled numeric cells.
            if any(not label.strip() and any(_anchored_numbers(cell, cell))
                   for label, cell in zip(header, cells, strict=True)):
                continue
            for (left, right), cell, col_year in zip(bounds, cells, years, strict=True):
                first = max(0, start - line_offset - left - 1)
                last = min(len(cell), stop - line_offset - left - 1)
                if first < last and any(
                    candidate == number for candidate in _anchored_numbers(cell, cell[first:last], offset=first)
                ):
                    seen[start].add(col_year)
    if any(years and year not in years for years in seen.values()):
        raise ValueError(f"原文引文中的数值不属于所报年份 {year} 的表格列")


class CitationVerifier:
    """Check source identity, verbatim anchors and numeric token equality."""

    def __init__(self, sources: dict[int, str], references: list[dict]):
        self.sources = sources
        self.references = {reference_number(ref.get("ref_id")): ref for ref in references}

    def anchor(self, ref: int, quote: str, value: str | None = None, *, period: str | None = None) -> str:
        reference = self.references.get(ref) if type(ref) is int and ref > 0 else None
        if not reference or ref not in self.sources:
            raise ValueError("引用编号不在本次发送的资料中")
        pages = reference.get("pages")
        source = reference.get("source")
        if not isinstance(source, str) or not source.lower().endswith(".pdf") or not isinstance(pages, list) \
                or not pages or any(type(page) is not int or page < 1 for page in pages):
            raise ValueError("引用缺少已登记的 PDF 路径或物理页")
        body = self.sources[ref]
        original = _original_slice(body, quote) if isinstance(quote, str) else None
        if original is None:
            raise ValueError("引文未逐字出现在所指定的资料中")
        if value is not None:
            number = parse_decimal(value)
            if not any(candidate == number for candidate in _anchored_numbers(body, original)):
                raise ValueError("原文引文中没有所报数值")
            if isinstance(period, str) and (year := _one_year(period)):
                _verify_column_year(body, original, number, year)
        return original
