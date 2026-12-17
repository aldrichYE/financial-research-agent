"""Extract issuer-level financial observations from the registered report tables."""

from __future__ import annotations

from calendar import monthrange
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import date, timedelta
from decimal import Decimal, localcontext
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

import pymupdf

from ..generation.calculator import parse_decimal
from ..retrieval.parent_document import parse_pages
from .metric_registry import (
    EXTRACTOR_METRIC_LABELS as METRIC_LABELS,
    METRIC_CODES,
    STATEMENT_FAMILY_METRICS as _FAMILY,
)


_STATEMENT = re.compile(r"^(?:[(（]?[一二三四五六七八九十0-9]+[)、.])?"
                        r"(合并|母公司|公司)?(资产负债表|利润表|现金流量表)(?:[(（]续[)）])?$")
_SCOPE = {"合并": "consolidated", "母公司": "parent", "公司": "parent", None: "unspecified"}
_CN_DATE = re.compile(r"(20\d\d)年(\d{1,2})月(\d{1,2})日")
_ISO_DATE = re.compile(r"(20\d\d)-(\d{2})-(\d{2})")
_YEAR = re.compile(r"(20\d\d)(?:年度|年末|年初|年)")
_MONTH_SPAN = re.compile(r"(20\d\d)年(\d{1,2})[-—–至](\d{1,2})月")
_QUARTER = re.compile(r"(20\d\d)年第?([一二三四1-4])季度")
_CURRENT = re.compile(r"(?:本期|本年|当期|当年)(?:发生额|金额|数|余额)?")
_PRIOR = re.compile(r"(?:上年年末|上年同期|上期|上年)(?:发生额|金额|数|余额)?")
_POINT = {"期末", "期末余额", "本期末", "年末", "年末余额", "期末数", "本年末",
          "期初", "期初余额", "本期初", "年初", "年初余额", "期初数", "本年初"}
_RESTATEMENT = re.compile(r"\(?((?:经|已)?重述(?:后)?|调整前|调整后|更正后)\)?")
_STANDALONE_RESTATEMENT = re.compile(r"^\(?((?:经|已)?重述(?:后)?|调整前|调整后|更正后)\)?$")
_UNIT_PATTERN = r"(?:人民币|港币|港元|美元)?(?:百万|千|万|亿)?元"
_LOCAL_UNIT = re.compile(rf"(?:金额单位|报表(?:的)?单位|单位)(?:均)?(?:为)?[:：]?({_UNIT_PATTERN})(?![/％%人])")
_GLOBAL_UNIT = re.compile(rf"(?:本财务报表(?:的金额)?(?:中)?[^。]{{0,16}}|(?:除有特别说明外|除另有注明外)[^。]{{0,8}})"
                          rf"(?:以|为)({_UNIT_PATTERN})(?:为单位|列示|表示)")
_CURRENCY = {"人民币": "CNY", "港币": "HKD", "港元": "HKD", "美元": "USD"}
_SCALE = {"元": "1", "千元": "1000", "万元": "10000", "百万元": "1000000", "亿元": "100000000"}
_BLANK = {"", "-", "—", "–", "－", "--", "不适用"}
_NOTES = re.compile(r"^(?:[一二三四五六七八九十\d]+[、.])?(?:财务报表附注|会计政策和会计估计)(?:[:：]|$)")
_ROW_SUFFIX = re.compile(r"\((?:净亏损|亏损|净损失|损失)[^)]{0,35}填列\)|\((?:人民币)?(?:百万|千|万|亿)?元\)")
_ROW_ORDER = re.compile(r"^(?:其中:|减:|加:)|^(?:[(]?[一二三四五六七八九十\d]+[)、.．:])+")
_COLUMN_DECORATION = re.compile(r"[(（]?(?:经重述|调整前|调整后|更正后|重述后)[)）]?")


@dataclass(frozen=True)
class _Column:
    index: int
    header: str
    start: date
    end: date
    kind: str


@dataclass(frozen=True)
class _Table:
    scope: str
    title: str
    family: str


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(text)))


def canonical_metric_label(label: str) -> str | None:
    """Return the exact metric spelling, preserving gross and attributable items."""
    normalized = _ROW_SUFFIX.sub("", _compact(label)).strip(".:、，")
    previous = None
    while normalized != previous:
        previous = normalized
        normalized = _ROW_ORDER.sub("", normalized)
    if normalized.startswith("减营业成本"):
        normalized = normalized.removeprefix("减")
    for name in METRIC_LABELS:
        if normalized == name or re.fullmatch(rf"{re.escape(name)}(?:\d{{1,3}}|[一二三四五六七八九十]{{1,3}})[、.]?", normalized):
            return name
        if re.fullmatch(rf"[一二三四五六七八九十]{{1,3}}{re.escape(name)}[、.]?", normalized):
            return name
    return None


def _statement(lines) -> _Table | None:
    for line in lines:
        if line.startswith("|"):
            break
        if match := _STATEMENT.fullmatch(_compact(line)):
            subject, family = match.groups()
            return _Table(_SCOPE[subject], (subject or "") + family, family)
    return None


def _cells(line: str) -> list[str]:
    line = line.strip()
    return [cell.strip() for cell in line[1:-1].split("|")] if line.startswith("|") and line.endswith("|") else []


def _year_shift(day: date, years: int) -> date:
    year = day.year + years
    return day.replace(year=year, day=min(day.day, monthrange(year, day.month)[1]))


def _duration_kind(start: date, end: date) -> str:
    if (start.month, start.day, end.month, end.day) == (1, 1, 12, 31):
        return "annual"
    return "quarterly" if start.month in {1, 4, 7, 10} and end.month == start.month + 2 else "interim"


def _column_period(header: str, first: date, last: date, balance: bool) -> tuple[date, date, str] | None:
    text = _COLUMN_DECORATION.sub("", _compact(header)).strip("()")
    try:
        if match := _CN_DATE.fullmatch(text) or _ISO_DATE.fullmatch(text):
            day = date(*map(int, match.groups()))
            if balance:
                return day, day, "point_in_time"
            return None
        if match := _MONTH_SPAN.fullmatch(text):
            year, month, last_month = map(int, match.groups())
            start, end = date(year, month, 1), date(year, last_month, monthrange(year, last_month)[1])
            return (start, end, _duration_kind(start, end)) if start <= end and not balance else None
        if match := _QUARTER.fullmatch(text):
            year = int(match[1])
            quarter = int(match[2]) if match[2].isdigit() else "一二三四".index(match[2]) + 1
            start, end = date(year, quarter * 3 - 2, 1), date(year, quarter * 3, monthrange(year, quarter * 3)[1])
            return (start, end, "quarterly") if not balance else None
        if match := _YEAR.fullmatch(text):
            year = int(match[1])
            if balance:
                day = date(year - 1 if text.endswith("年初") else year, 12, 31)
                return day, day, "point_in_time"
            return date(year, 1, 1), date(year, 12, 31), "annual"
        if text in _POINT and balance:
            day = first - timedelta(days=1) if "初" in text else last
            return day, day, "point_in_time"
        if _CURRENT.fullmatch(text) or _PRIOR.fullmatch(text):
            shift = -1 if _PRIOR.fullmatch(text) else 0
            start, end = _year_shift(first, shift), _year_shift(last, shift)
            return (end, end, "point_in_time") if balance else (start, end, _duration_kind(start, end))
    except ValueError:
        return None
    return None


def _unit(printed: str, currency_hint: str = "") -> tuple[str, str, str | None]:
    prefix = next((key for key in _CURRENCY if printed.startswith(key)), "")
    name = printed.removeprefix(prefix)
    currency = _CURRENCY.get(prefix or currency_hint, "CNY")
    return name, currency, _SCALE.get(name) if currency == "CNY" else None


def _units(text_lines, global_unit):
    text = "\n".join(_compact(line) for line in text_lines if not line.startswith("|"))
    currency = re.search(r"币种[:：]?(人民币|美元|港币|港元)", text)
    if match := _LOCAL_UNIT.search(text):
        return _unit(match[1], currency[1] if currency else "")
    if match := _GLOBAL_UNIT.search(text):
        return _unit(match[1], currency[1] if currency else "")
    return global_unit


def _number(cell: str) -> Decimal | None:
    try:
        return parse_decimal(_compact(cell))
    except ValueError:
        return None


def _overlap(span, column):
    """Fraction of the physical span inside a column, in PDF points."""
    return max(0, min(span[2], column[2]) - max(span[0], column[0])) / max(.01, span[2] - span[0])


def _project_amounts(row, cells, columns, words):
    """Move complete printed amounts only. Fail the entire row on conflicting evidence."""
    bounds = [c for c in cells if c]
    if not bounds or any(c is None for c in columns.values()):
        return None
    left = min(c[0] for c in columns.values())
    top, bottom = min(c[1] for c in bounds), max(c[3] for c in bounds)
    right = max(c[2] for c in columns.values())
    tokens = [w for w in words if top <= (w[1] + w[3]) / 2 < bottom
              and left <= (w[0] + w[2]) / 2 <= right]
    sources, targets = set(), {}
    for i, (value, box) in enumerate(zip(row, cells, strict=True)):
        if not value or not box or box[2] <= left:
            continue
        if _number(value) is None and _compact(value) not in _BLANK:
            return None
        owners = [k for k, col in columns.items() if _overlap(box, col) >= .80]
        if len(owners) != 1 or owners[0] in targets:
            return None
        k = owners[0]
        hits = [w for w in tokens if box[0] <= (w[0] + w[2]) / 2 < box[2]]
        if (not hits or any(_overlap(w, columns[k]) < .9 for w in hits)
                or _compact("".join(w[4] for w in sorted(hits, key=lambda w: w[0]))) != _compact(value)):
            return None
        sources.add(i)
        targets[k] = value
        tokens = [w for w in tokens if w not in hits]
    if tokens or any(row[k] and k not in sources for k in targets):
        return None
    result = row.copy()
    for i in sources:
        result[i] = ""
    for k, value in targets.items():
        result[k] = value
    return result


def _statement_columns(table, period):
    statement = _statement(table.context)
    if not statement or not period or not table.rows:
        return {}
    first, last = date.fromisoformat(period["start"]), date.fromisoformat(period["end"])
    return {i: table.cells[0][i] for i, text in enumerate(table.rows[0])
            if _column_period(text, first, last, statement.family == "资产负债表")}


def statement_continuation_cells(previous, table, period):
    """Blank opening rows need a later pair of amounts under the same two periods."""
    columns = list(_statement_columns(previous, period).values())
    if len(columns) != 2 or not all(columns):
        return None
    for row, cells in zip(table.rows, table.cells, strict=True):
        amounts = [box for v, box in zip(row, cells, strict=True) if box and _number(v) is not None]
        if len(amounts) == 2 and all(min(_overlap(a, b), _overlap(b, a)) >= .8
                                     for a, b in zip(amounts, columns, strict=True)):
            return cells
    return None


def align_statement_rows(table, page, period):
    """Use the original PDF rectangles before Markdown serialization loses them.

    Return rejected row indices separately so uncertain evidence stays readable
    but cannot become a verified or a blank observation.
    """
    columns = _statement_columns(table, period)
    if not columns:
        return table, []
    header = table.rows[0]
    # Empty grid slots may be gutters, including one immediately before a year.
    # A printed notes column is never a candidate amount.
    def displaced(row):
        return any(not header[i] and _number(v) is not None for i, v in enumerate(row) if v)

    indices = [i for i, row in enumerate(table.rows[1:], 1) if displaced(row)]
    if not indices:
        return table, []
    boxes = list(columns.values())
    simple = (len(boxes) == 2 and all(boxes) and boxes[0][2] <= boxes[1][0]
              and len({_compact(header[k]) for k in columns}) == 2)
    words = page.get_text("words")
    if simple and table.number == table.header_page:
        for k, box in columns.items():
            printed = [w for w in words if box[0] <= (w[0] + w[2]) / 2 < box[2]
                       and box[1] <= (w[1] + w[3]) / 2 < box[3]]
            if _compact("".join(w[4] for w in sorted(printed, key=lambda w: w[0]))) != _compact(header[k]):
                return table, indices
    rows, rejected = table.rows.copy(), []
    for i in indices:
        row = rows[i]
        projected = _project_amounts(row, table.cells[i], columns, words) if simple else None
        if projected is None or displaced(projected):
            rejected.append(i)
        else:
            rows[i] = projected
    return replace(table, rows=rows), rejected


def _aligned_markdown_cells(row, columns):
    """Handle an extra empty PDF grid cell only when no amount could be skipped."""
    cells = [row[col.index] if col.index < len(row) else "" for col in columns]
    for i, col in enumerate(columns):
        if (col.index + 1 < len(row) and _compact(row[col.index + 1]) == ")"
                and re.fullmatch(r"\(\d{1,3}(?:\s+\d{3})+\s*[,\s]+", cells[i])):
            cells[i] = re.sub(r"[,\s]", "", cells[i]) + ")"
    if (len(columns) == 2 and all(_CN_DATE.fullmatch(_compact(col.header)) for col in columns)
            and columns[1].index == columns[0].index + 1 and _number(cells[0]) is not None
            and not cells[1] and len(row) == columns[1].index + 2):
        next_cell = row[columns[1].index + 1]
        if _number(next_cell) is not None:
            columns = [columns[0], replace(columns[1], index=columns[1].index + 1)]
            cells[1] = next_cell
    return columns, cells


def _amount_text(value):
    return format(value, "f")


def _observed_amounts(page_text, label, raw_cells):
    """Match one issuer metric row in physical PDF text, including localized tokens."""
    label = r"\s*".join(map(re.escape, label))
    candidates = tuple(_number(cell) for cell in raw_cells if _number(cell) is not None)
    for match in re.finditer(label, page_text):
        end = match.end()
        # The PDF may put the rest of a explanatory caption on another line.
        caption = page_text[end:end + 230].split("\n", 9)[:9]
        tail = "\n".join(caption)
        if not candidates:
            return True
        tokens = []
        for line in tail.splitlines():
            for part in line.split():
                if (value := _number(part)) is not None:
                    tokens.append(value)
        # A small pure integer immediately after a caption can be a note
        # number. Do not jump over another monetary amount to find a match.
        offset = 0
        if (len(tokens) > len(candidates) and tokens[0] != candidates[0]
                and abs(tokens[0]) < 1000 and tokens[0] == tokens[0].to_integral_value()):
            offset = 1
        if tuple(tokens[offset:offset + len(candidates)]) == candidates:
            return True
    return False


def _pdf_page(pages, document, page_cache, label, raw_cells):
    if not document:
        return None
    verified = []
    for page in pages:
        if page not in page_cache:
            lines = document[page - 1].get_text().splitlines() if page <= len(document) else []
            page_cache[page] = "\n".join(_compact(line) for line in lines)
        if _observed_amounts(page_cache[page], label, raw_cells):
            verified.append(page)
    return verified[0] if len(verified) == 1 else None


def _continuation(table: _Table, text: str):
    compact = _compact(text)
    terms = {
        "资产负债表": r"流动负债|流动资产|所有者权益|股东权益合计|202\d年12月31日",
        "利润表": r"净利润|综合收益|每股收益",
        "现金流量表": r"现金流量|活动现金",
    }
    return bool(re.search(terms[table.family], compact))


def _rows(chunk, document, page_cache, table, first, last, global_unit, header):
    lines = chunk["text"].splitlines()
    pages = parse_pages(chunk.get("pages", ()))
    previous = None
    row_found = False
    for line in lines:
        row = _cells(line)
        if not row:
            continue
        declared = [_Column(index, cell, *period) for index, cell in enumerate(row)
                    if (period := _column_period(cell, first, last, table.family == "资产负债表"))]
        if declared:
            header[:] = declared
            previous = None
            continue
        if header and not row_found and any(_STANDALONE_RESTATEMENT.fullmatch(_compact(cell)) for cell in row):
            header[:] = [replace(col, header=f"{col.header} {row[col.index]}")
                      if col.index < len(row) and _STANDALONE_RESTATEMENT.fullmatch(_compact(row[col.index])) else col
                      for col in header]
            continue
        if not header:
            continue
        label_cells = row[:header[0].index]
        label = " ".join(cell for cell in label_cells if cell)
        metric_label = next((name for cell in reversed(label_cells)
                             if (name := canonical_metric_label(cell))), None)
        if not metric_label or METRIC_LABELS[metric_label] not in _FAMILY[table.family]:
            previous = None
            continue
        row_found = True
        if line in chunk.get("unverified_statement_rows", ()):
            yield label, metric_label, line, header, [""] * len(header), None, None, pages[-1]
            continue
        bound_columns, raw_cells = _aligned_markdown_cells(row, header)
        unit = _units(lines[:next((i for i, item in enumerate(lines) if item.startswith("|")), len(lines))], global_unit)
        page = _pdf_page(pages, document, page_cache, metric_label, raw_cells)
        # A row is attributable only to a physical page carrying that row.
        # Preserve single-page ambiguity in the audit, without a numeric value.
        if page is None and len(pages) != 1:
            continue
        if (page or pages[0], metric_label, line) == previous:
            continue
        previous = (page or pages[0], metric_label, line)
        yield label, metric_label, line, bound_columns, raw_cells, unit, page, pages[0]


def _document_path(document, relocated_documents):
    path = document.get("stored_pdf") or document.get("source")
    if path and relocated_documents:
        old, new = map(Path, relocated_documents)
        if Path(path).is_relative_to(old):
            path = new / Path(path).relative_to(old)
    return Path(path) if path else None


def extract_observations(*, kb_version_id, chunks, catalog, relocated_documents=None):
    """Yield immutable observations keyed by document, row, and physical column."""
    sources = defaultdict(list)
    for chunk in chunks:
        if chunk.get("doc_id") in catalog:
            sources[chunk["doc_id"]].append(chunk)

    for doc_id, items in sources.items():
        doc = catalog[doc_id]
        if doc.get("status", "active") == "deprecated":
            continue
        period = doc.get("report_period") or {}
        if not period.get("start") or not period.get("end"):
            continue
        first, last = date.fromisoformat(period["start"]), date.fromisoformat(period["end"])
        document_path = _document_path(doc, relocated_documents)
        document_context = pymupdf.open(document_path) if document_path and document_path.is_file() else nullcontext()
        disclosures = {_unit(match[1]) for chunk in items for match in _GLOBAL_UNIT.finditer(_compact(chunk["text"]))}
        global_unit = next(iter(disclosures)) if len(disclosures) == 1 else None
        last_table, last_page = None, None
        page_cache = {}
        with document_context as pdf:
            observations = []
            balances = defaultdict(dict)
            seen = set()
            for chunk in items:
                lines = chunk["text"].splitlines()
                pages = parse_pages(chunk.get("pages", ()))
                if not pages:
                    continue
                table = _statement(lines)
                if table:
                    header = []
                    last_table, last_page = table, pages[0]
                elif any(_NOTES.match(_compact(line)) for line in lines[3:9]):
                    last_table = None
                elif (last_table and 0 <= pages[0] - last_page <= 2
                      and _continuation(last_table, chunk["text"])):
                    table = last_table
                if not table or not any(line.startswith("|") for line in lines):
                    continue
                for label, metric_label, quote, columns, raw_cells, unit, matched_page, fallback_page in _rows(
                        chunk, pdf, page_cache, table, first, last, global_unit, header):
                    unit_name, currency, scale = unit or (None, None, None)
                    for column, raw_cell in zip(columns, raw_cells, strict=True):
                        number = _number(raw_cell)
                        blank = _compact(raw_cell) in _BLANK
                        status = ("blank_cell" if blank and matched_page is not None else
                                  "verified" if number is not None and scale and matched_page is not None else
                                  "rejected_ambiguous")
                        normalized = None
                        if status == "verified":
                            with localcontext() as context:
                                context.prec = max(40, len(number.as_tuple().digits) + 15)
                                normalized = _amount_text(number * Decimal(scale))
                        identity = (kb_version_id, doc_id, chunk["chunk_id"], matched_page or fallback_page, quote,
                                    column.index, column.header, column.start.isoformat(), column.end.isoformat())
                        if identity in seen:
                            continue
                        seen.add(identity)
                        observation = {
                            "observation_id": sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest(),
                            "kb_version_id": kb_version_id,
                            "doc_id": doc_id,
                            "company": doc["company"],
                            "metric_code": METRIC_LABELS[metric_label],
                            "metric_label_raw": metric_label,
                            "period_start": column.start.isoformat(),
                            "period_end": column.end.isoformat(),
                            "period_type": column.kind,
                            "statement_scope": table.scope,
                            "raw_value": _amount_text(number) if number is not None else None,
                            "unit": unit_name,
                            "currency": currency,
                            "scale_to_cny_yuan": scale,
                            "normalized_value_yuan": normalized,
                            "report_version": doc.get("report_version", "original"),
                            "version_rank": doc.get("version_rank", 1),
                            "filing_date": doc.get("filing_date"),
                            "source_role": "primary_period" if column.end == last else "comparative_period",
                            "physical_page": matched_page or fallback_page,
                            "chunk_id": chunk["chunk_id"],
                            "table_title": table.title,
                            "row_label": label,
                            "col_index": column.index,
                            "col_header": column.header,
                            "raw_row_quote": quote,
                            "verification_status": status,
                        }
                        observations.append(observation)
                        if table.family == "资产负债表":
                            balances[table.scope, column.end][observation["metric_code"]] = observation
            failed = {key for key, group in balances.items() if _balance_conflict(group)}
            for obs in observations:
                if ((obs["statement_scope"], date.fromisoformat(obs["period_end"])) in failed
                        and obs["period_type"] == "point_in_time"):
                    obs = {**obs, "verification_status": "rejected_ambiguous",
                           "raw_value": None, "normalized_value_yuan": None}
                yield obs
            for key, group in balances.items():
                if key not in failed:
                    yield from _unlisted(group, pdf)


def _balance_conflict(group):
    """Fail closed on a proven contradiction. Never infer a missing operand."""
    totals = [group.get(code) for code in ("total_assets", "total_liabilities", "total_equity")]
    if not all(t and t["verification_status"] == "verified" for t in totals):
        return False
    with localcontext() as context:
        context.prec = 50
        assets, debt, equity = (Decimal(t["normalized_value_yuan"]) for t in totals)
        return assets != debt + equity


def _unlisted(group, pdf):
    """Use the verified span of the physical statement, never absence from retrieved chunks."""
    optional = {"notes_receivable", "receivables_financing", "notes_payable", "contract_liabilities"}
    required = _FAMILY["资产负债表"] - optional
    if not pdf or not all(group.get(code, {}).get("verification_status") == "verified" for code in required):
        return
    anchor = group["accounts_receivable"]
    start, end = anchor["physical_page"], group["total_equity"]["physical_page"]
    if not 0 <= end - start <= 4:
        return
    pages = [_compact(pdf[i - 1].get_text()) for i in range(start, end + 1)]
    if not all(pages) or "流动资产" not in pages[0]:
        return
    text = "".join(pages)
    for label, code in METRIC_LABELS.items():
        if code in optional and code not in group and label not in text:
            key = f"{anchor['observation_id']}:{code}:not_listed"
            yield {**anchor, "observation_id": sha256(key.encode()).hexdigest(),
                   "metric_code": code, "metric_label_raw": label, "row_label": "",
                   "raw_row_quote": "", "raw_value": None, "normalized_value_yuan": None,
                   "verification_status": "not_listed_on_statement"}
