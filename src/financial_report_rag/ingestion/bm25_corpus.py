"""Build source-addressed BM25 evidence from the physical pages of report PDFs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
import json
from pathlib import Path
import re
from datetime import date, datetime, timedelta
from calendar import monthrange
import warnings

import pdfplumber
import pymupdf

from financial_report_rag.data.company_identity import CompanyDirectory, _verified_aliases
from financial_report_rag.facts.fact_extractor import align_statement_rows, statement_continuation_cells
from financial_report_rag.generation.context_formatter import ContextFormatConfig
from financial_report_rag.parsing.mineru_source import file_sha256
from financial_report_rag.retrieval.bm25_store import BM25Store, classify_table_rows
from financial_report_rag.retrieval.index_identity import BM25_INDEX_SCHEMA, read_index_identity

PROSE_OVERLAP = 120
CONTEXT_LIMIT = ContextFormatConfig().max_chars_per_context
PERIOD_TITLE = re.compile(r"((?:19|20)\d{2})\s*年\s*(年度|半年度|(?:第)?[一三13]季度)\s*报告")
PERIOD_END = {"年度": "12-31", "半年度": "06-30", "一季度": "03-31", "三季度": "09-30"}
LEGAL_NAME = re.compile(r"[\u3400-\u9fffA-Za-z0-9（）()·]{2,48}?(?:股份有限公司|有限责任公司|有限公司)")
PAGE_NUMBER = re.compile(r"(?:(?:第)?\s*\d+\s*页(?:\s*共\s*\d+\s*页)?|[-–]?\s*\d+\s*[-–]?|\d+\s*[/／]\s*\d+)")
NUMERIC_CELL = re.compile(r"[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")
# PDF drawing order can place trailing punctuation after an otherwise
# digit-only line. The cell rectangle bounds the independent glyph readback.
DISPLACED_PUNCTUATION = re.compile(
    r"\d[^\n]*\n[\s,，.．%％+−-]+$|^[-+−(（]?\d[\d ()）]*[ \t]+[,，.．%％][\s,，.．%％]*$"
)
STATEMENT_NAME = r"(?:资产负债表|利润表|现金流量表|所有者权益变动表|股东权益变动表)"
# Only a complete printed heading establishes scope. Sentence fragments in
# notes frequently mention a statement (including "未合并") in the body.
HEADING_NUMBER = r"(?:(?:[（(][一二三四五六七八九十0-9]+[）)]|[一二三四五六七八九十0-9]+[、.．]|第[一二三四五六七八九十0-9]+节))*"
HEADING_CONTINUED = r"(?:[（(]续(?:表)?[）)])?"
CORE_DATA_TITLE = (
    r"(?:(?:截至报告期末公司)?近[两三二23]年的?|分季度)?"
    r"(?:主要会计数据(?:[和及](?:主要)?财务指标)?|主要财务指标)"
    r"|利润表及现金流量表相关科目变动分析表"
)
STATEMENT_TITLE = re.compile(
    rf"{HEADING_NUMBER}(?:(?P<parent>(?:母公司|公司){STATEMENT_NAME})|"
    rf"(?P<consolidated>合并{STATEMENT_NAME}|{CORE_DATA_TITLE})){HEADING_CONTINUED}"
)
SECTION_HEADING = re.compile(r"^[一二三四五六七八九十]+[、.．]\s*([^。]{1,48})$")
STATEMENTS_UNIT = re.compile(r"^(?:财务附注中报表的单位为|(?:本|上述)?财务报表(?:的)?(?:金额)?单位(?:为)?)\s*[：:]")
LOCAL_UNIT = re.compile(r"单位(?:为)?\s*[：:]")
REPORT_UNIT = re.compile(
    r"(?:本|该|合并)财务报表[^。；]{0,100}?以(?P<unit>(?:人民币|港币|美元|欧元)(?:百万元|万元|千元|元))"
    r"为单位(?:表示|列报)"
)
BBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class TextLine:
    box: BBox
    text: str


@dataclass(frozen=True)
class Table:
    box: BBox
    rows: list[list[str]]
    cells: list[list[BBox | None]]
    number: int
    header_page: int
    context: tuple[str, ...] = ()
    context_page: int | None = None
    unit_page: int | None = None

    @property
    def pages(self) -> list[int]:
        pages = {self.number, self.header_page}
        if self.context_page is not None:
            pages.add(self.context_page)
        if self.unit_page is not None:
            pages.add(self.unit_page)
        return sorted(pages)


@lru_cache(maxsize=1)
def _company_directory():
    return CompanyDirectory([{"companies": [entry["legal_name"]], "aliases": []}
                             for entry in _verified_aliases().values()])


_EN_COMPANY = re.compile(
    r"^[ \t]*([A-Z0-9][\w&.,'() -]{0,85}?\b(?:Inc\.?|Corp\.?|Corporation|Limited|Ltd\.?|PLC))(?=\s|$)", re.I | re.M)
_ALIAS = re.compile(
    r"(?:股[份票]|證券|证券|公司(?:的?中文)?)(?:簡稱|简称|代號|代码|代碼)|Stock\s+(?:Code|Short Name|Symbol)|Trading\s+Symbol(?:\(s\))?|Ticker",
    re.I)


def _aliases(text):
    values = []
    for label in _ALIAS.finditer(text):
        if text[max(0, label.start()-3):label.start()].endswith(("变更前", "變更前", "原")):
            continue
        tail = text[label.end():].lstrip(" \t\n:：|")
        code = re.search("代|Code|Symbol|Ticker", label[0], re.I)
        token = r"(?:\d{4,6}(?!\d)|[A-Z]{1,6}(?:[.-][A-Z])?(?![A-Za-z]))" if code else r"[\w*.-]{2,30}"
        hit = re.match(token, tail)
        if hit and not _ALIAS.match(tail) and hit[0] not in {"公司", "公司名称", "公司名稱", "未识别", "A股", "B股", "H股", "证券代码", "股票代码"}:
            values.append(hit[0])
    # SEC tables often separate the symbol column from its heading.
    if re.search(r"股票简称\s+股票代码", text):
        for name, code in re.findall(r"证券交易所\s+([\w*.-]{2,16})\s+(\d{6})(?!\d)", text):
            values.extend([name, code])
    if re.search("Trading Symbol", text, re.I):
        values.extend(re.findall(r"\b([A-Z]{1,6})\s+(?=(?:The )?(?:Nasdaq|NASDAQ|NYSE|New York Stock Exchange))", text))
    return list(dict.fromkeys(values))


def _period(value):
    if re.fullmatch(r"(?:19|20)\d\d年?", str(value)):
        value = {"start": f"{str(value)[:4]}-01-01", "end": f"{str(value)[:4]}-12-31"}
    try:
        start, end = (date.fromisoformat(value[k]) for k in ("start", "end"))
        if start <= end:
            return {"start": start.isoformat(), "end": end.isoformat()}
    except (KeyError, TypeError, ValueError):
        pass
    raise ValueError("报告期需提供年份或有效的 start/end 日期")


def _report_period(text):
    normalized = text.translate(str.maketrans("〇零一二三四五六七八九報", "00123456789报"))
    fiscal = re.search(r"(?:for the )?(?:fiscal year|quarter(?:ly period)?|year)\s+ended\s+"
                       r"([A-Za-z]+ \d{1,2},? \d{4}|\d{1,2} [A-Za-z]+ \d{4}|\d{4}-\d\d-\d\d)", text, re.I)
    hk = re.search(r"截至\s*(\d{4})年\s*(\d{1,2})月\s*(\d{1,2})日止年度", normalized)
    if fiscal or hk:
        if hk:
            end = date(*map(int, hk.groups()))
        else:
            raw = fiscal[1].replace(",", "")
            for fmt in ("%B %d %Y", "%d %B %Y", "%b %d %Y", "%d %b %Y", "%Y-%m-%d"):
                try:
                    end = datetime.strptime(raw, fmt).date()
                    break
                except ValueError:
                    continue
            else:
                raise ValueError("无法识别财年截止日")
        months = 3 if fiscal and "quarter" in fiscal[0].lower() else 12
        year, month = divmod(end.year * 12 + end.month - 1 - months, 12)
        last = monthrange(year, month+1)[1]
        day = last if end.day == monthrange(end.year, end.month)[1] else min(last, end.day)
        start = date(year, month+1, day) + timedelta(days=1)
        return {"start": start.isoformat(), "end": end.isoformat()}, (hk or fiscal)[0]
    hit = PERIOD_TITLE.search(text.replace("報", "报"))
    if hit:
        year, kind = hit.groups()
        kind = kind.removeprefix("第").replace("1", "一").replace("3", "三")
        return {"start": f"{year}-01-01", "end": f"{year}-{PERIOD_END[kind]}"}, re.sub(r"\s+", "", hit[0])
    hit = re.search(r"((?:19|20)\d\d)\s*(?:年(?:年|度)?报(?:告)?|annual report)|annual report\s*((?:19|20)\d\d)", normalized, re.I)
    return (_period(hit[1] or hit[2]), hit[0]) if hit else ({}, "")


_NAME_FIELD = re.compile(r"^公司(?:的?中文名|名|全)[称稱][:：|]?")
_TITLE_START = re.compile(
    r"^(?:[〇零一二三四五六七八九\d]{4}|截至|annual report|(?:for the )?(?:fiscal year|quarter|year))", re.I)
_DISCLAIMER = re.compile(
    r"概不|不[负負][责責]|不承担|不承擔|免[责責][声聲]明|"
    r"(?:take|accept|assume)s? no responsibility|disclaim.{0,25}liability", re.I)


def _issuer_from_front_matter(pages, directory):
    """Prefer explicit name fields and report headings over incidental mentions."""
    evidence = {}
    seen = {}
    for number, page in enumerate(pages):
        lines = [s.strip() for s in page.splitlines() if s.strip()]
        for i, raw in enumerate(lines):
            following = lines[i+1] if i+1 < len(lines) else ""
            if _DISCLAIMER.search(raw) or _DISCLAIMER.search(following):
                continue
            line = re.sub(r"(?<=[\u3400-\u9fff])[ \t]+(?=[\u3400-\u9fff])", "", raw)
            line, labelled = _NAME_FIELD.subn("", line)
            line = line.strip()
            hit = LEGAL_NAME.match(line) or _EN_COMPANY.match(line)
            if hit:
                name = hit[0].strip()
                tail = line[hit.end():].strip()
            else:
                # A registered short name is useful on a cover, not in prose.
                short = PERIOD_TITLE.split(line, maxsplit=1)[0].strip()
                if not short or len(short) > 40:
                    continue
                resolved = directory.resolve(short)
                if resolved.status != "unique":
                    continue
                name, tail = resolved.companies[0], line[len(short):].strip()
            heading = tail or following
            if not _TITLE_START.match(heading) or not _report_period(heading)[0]:
                if tail and not labelled:
                    continue
                heading = ""
            seen.setdefault(name, set()).add(number)
            title, field, legal = evidence.get(name, ("", False, False))
            evidence[name] = (title or heading, field or bool(labelled), legal or bool(hit))
    if not evidence:
        return "", ""
    # Count independent pages, not repeated mentions on the same page.
    scores = {name: (field, bool(title), legal, len(seen[name]))
              for name, (title, field, legal) in evidence.items()}
    winner = max(scores, key=scores.get)
    if list(scores.values()).count(scores[winner]) > 1:
        return "", ""
    return winner, evidence[winner][0]


def _identify_report(document, company_override=None, report_period_override=None, aliases_override=None):
    directory = _company_directory()
    pages = [document[n].get_text(sort=True) for n in range(min(10, len(document)))]
    text = "\n".join(pages)
    if company_override is not None and not isinstance(company_override, str):
        raise ValueError("公司名称应为字符串")
    company = (company_override or "").strip()
    period_text = text
    if not company and company_override is None:
        company, heading = _issuer_from_front_matter(pages, directory)
        if heading and report_period_override is None:
            # A covering announcement may also mention an earlier reporting year.
            period_text = heading
    match = directory.resolve(company)
    if match.status == "unique":
        company = match.companies[0]
    period, title = (_report_period(period_text) if report_period_override is None
                     else (_period(report_period_override), ""))
    aliases = _aliases(text) if aliases_override is None else aliases_override
    # A disclosure wrapper can push the issuer profile past the cover scan.
    # Extend only alias lookup, never the evidence used to select issuer or year.
    if aliases_override is None and company and all(a.isdigit() for a in aliases):
        profile_names = set()
        for n in range(len(pages), min(30, len(document))):
            lines = [line.strip() for line in document[n].get_text(sort=True).splitlines() if line.strip()]
            for label, following in zip(lines, lines[1:]):
                if not re.fullmatch(r"公司的?中文名[称稱][:：]?" + re.escape(company), re.sub(r"\s+", "", label)):
                    continue
                if re.fullmatch(r"公司的?中文(?:简称|簡稱)[\s:：]+[\w*.-]{2,30}", following):
                    profile_names.update(_aliases(following))
        if len(profile_names) == 1:
            aliases.extend(profile_names)
    if not isinstance(aliases, (list, tuple)) or any(
            not isinstance(a, str) or not a.strip() or "未识别" in a or len(a) > 100 for a in aliases):
        raise ValueError("aliases_override 须为有效别名列表")
    if not company or "未识别" in company or len(company) > 150 or len(company.splitlines()) != 1:
        raise ValueError("缺失公司或报告期，请指定 company_override / report_period_override")
    return company, period, f"{company} {title or period.get('end', '')}", list(dict.fromkeys(a.strip() for a in aliases))


def _reading_order(lines, tolerance=0.5):
    """Sort sub-point baseline jitter as one row without chaining adjacent rows."""
    row = []
    for line in sorted(lines, key=lambda item: item.box[1]):
        if row and line.box[1] - row[0].box[1] > tolerance:
            yield from sorted(row, key=lambda item: item.box[0])
            row = []
        row.append(line)
    yield from sorted(row, key=lambda item: item.box[0])


def _plain_lines(page):
    lines = []
    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT, sort=True)["blocks"]:
        for line in block["lines"]:
            value = "".join(span["text"] for span in line["spans"]).strip()
            if value:
                lines.append(TextLine(tuple(line["bbox"]), value))
    return lines


def _margin_line(line, height):
    return line.box[1] <= 0.10 * height or line.box[3] >= 0.90 * height


def _repeated_margin_lines(pages):
    counts = Counter()
    for height, lines in pages.values():
        counts.update({line.text for line in lines if _margin_line(line, height)})
    return {line for line, count in counts.items() if count >= max(2, len(pages) * 0.35)}


def _clean_cell(value):
    if not value:
        return ""
    # Preserve punctuation, join wraps inside a cell, and keep spaces between Latin words.
    value = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", value)
    return " ".join(value.split())


def _usable_rows(rows):
    return rows and any(sum(bool(cell and cell.strip()) for cell in row) >= 2 for row in rows)


def _read_numeric_cell(page, bounds, original):
    raw = page.get_text("rawdict", clip=pymupdf.Rect(bounds), flags=pymupdf.TEXTFLAGS_TEXT)
    glyphs = [char for block in raw["blocks"] for line in block["lines"]
              for span in line["spans"] for char in span["chars"] if not char["c"].isspace()]
    if not glyphs:
        return original
    baseline = min(char["origin"][1] for char in glyphs)
    if max(char["origin"][1] for char in glyphs) - baseline > 1:
        return original
    digits = "".join(char["c"] for char in sorted(glyphs, key=lambda char: char["origin"][0]))
    numeric = digits[1:-1] if digits.startswith(("(", "（")) and digits.endswith((")", "）")) else digits
    return digits if NUMERIC_CELL.fullmatch(numeric) else original


def _restore_numeric_rows(page, rows, boxes):
    restored = []
    for row, bounds in zip(rows, boxes, strict=True):
        if len(row) != len(bounds):
            raise ValueError("table row and cell bounds lengths differ")
        cleaned = [_clean_cell(value) for value in row]
        for index, rect in enumerate(bounds):
            value = cleaned[index]
            if not rect or not value or not DISPLACED_PUNCTUATION.search(row[index]):
                continue
            # The extractor can separate the closing glyph into its own cell.
            # Consume it only if same-baseline glyph readback restores the
            # complete parenthesized amount.
            if (value.startswith(("(", "（")) and not value.endswith((")", "）"))
                    and index + 1 < len(row) and cleaned[index + 1] in (")", "）") and bounds[index + 1]):
                joined = pymupdf.Rect(rect) | pymupdf.Rect(bounds[index + 1])
                amount = _clean_cell(_read_numeric_cell(page, joined, value))
                if (amount.startswith(("(", "（")) and amount.endswith((")", "）"))
                        and not amount[1:-1].startswith(("-", "−", "+"))):
                    cleaned[index:index + 2] = [amount, ""]
                    continue
            cleaned[index] = _clean_cell(_read_numeric_cell(page, rect, row[index]))
        restored.append(cleaned)
    return restored


def _extract_tables(page, page_number, plumber):
    native = page.find_tables(paths=page.get_drawings()).tables
    extracted = [(table, table.extract()) for table in native]
    anomalous = any(
        not _usable_rows(rows)
        or any(DISPLACED_PUNCTUATION.search(cell) for row in rows for cell in row if cell)
        for _, rows in extracted
    )
    if not native or anomalous:
        fallback = plumber.pages[page_number - 1]
        # pdfplumber orders Chinese PDF number glyphs using horizontal
        # coordinates. Its line-based geometry also separates adjacent grids.
        alternative = [(table, table.extract()) for table in fallback.find_tables()]
        if any(_usable_rows(rows) for _, rows in alternative):
            extracted = alternative
        fallback.close()
    tables = []
    for table, rows in extracted:
        if _usable_rows(rows):
            cells = [list(row.cells) for row in table.rows]
            tables.append(Table(tuple(table.bbox), _restore_numeric_rows(page, rows, cells),
                                cells, page_number, page_number))
    return sorted(tables, key=lambda table: (table.box[1], table.box[0]))


def _covered_by_table(line, tables):
    x0, y0, x1, y1 = line.box
    area = max(1, (x1 - x0) * (y1 - y0))
    for table in tables:
        a, b, c, d = table.box
        overlap = max(0, min(x1, c) - max(x0, a)) * max(0, min(y1, d) - max(y0, b))
        if overlap >= area * 0.55:
            return True
    return False


def _table_context(table, plaintext, tables):
    top = table.box[1]
    lower = max((other.box[3] for other in tables if other.box[3] <= top), default=0)
    captions = [line.text for line in plaintext if lower <= line.box[1] and 0 <= top - line.box[3] <= 150]
    return tuple(captions[-5:])


def _printed_statement_scope(context):
    for title in reversed(context):
        match = STATEMENT_TITLE.fullmatch(re.sub(r"\s+", "", title))
        if match:
            return match.lastgroup
    return "unspecified"


def _statement_unit_by_page(page_lines):
    """Carry a printed unit declared for the financial statement section."""
    stated_units = {}
    for number, (_, lines) in page_lines.items():
        for line in lines:
            match = REPORT_UNIT.search(line.text)
            if match:
                stated_units[match["unit"]] = (number, line.text)
    units = {}
    in_statements = False
    declared = None
    for number, (_, lines) in page_lines.items():
        for line in lines:
            section = SECTION_HEADING.fullmatch(line.text)
            if section and section[1].strip() in ("财务报表", "财务报表及附注"):
                in_statements, declared = True, None
            elif in_statements and section and ("基本情况" in section[1] or "审计报告" in section[1]):
                in_statements, declared = False, None
            if in_statements and (marker := STATEMENTS_UNIT.match(line.text)):
                unit = line.text[marker.end():].strip(" 。")
                matches = [location for label, location in stated_units.items() if unit and label.endswith(unit)]
                declared = matches[0] if len(matches) == 1 else (number, line.text)
        if declared:
            units[number] = declared
    return units


def _header_for_continuation(previous, table, columns=None):
    """Project a prior printed header onto the current grid by horizontal overlap."""
    header = previous.rows[0]
    if columns is None:
        columns = max(zip(table.rows, table.cells, strict=True), key=lambda pair: sum(bool(c) for c in pair[0]))[1]
    values = [""] * len(columns)
    for name, bounds in zip(header, previous.cells[0], strict=True):
        if not name or bounds is None:
            continue
        overlaps = [max(0, min(cell[2], bounds[2]) - max(cell[0], bounds[0])) if cell else 0 for cell in columns]
        index = max(range(len(columns)), key=overlaps.__getitem__)
        if overlaps[index] <= 1 or values[index]:
            return None
        values[index] = name
    if sum(bool(cell) for cell in values) < 2:
        return None
    return values, columns


def _continue_table(previous, table, previous_height, height, period=None):
    if (previous is None or previous.number != table.number - 1 or previous.box[3] < previous_height * 0.78
            or table.box[1] > height * 0.18
            or max(abs(table.box[i] - previous.box[i]) for i in (0, 2)) > 8):
        return table
    if table.rows[0] == previous.rows[0]:
        return table if table.context else replace(
            table, context=previous.context, context_page=previous.context_page, unit_page=previous.unit_page)
    body_near_top = any(sum(bool(NUMERIC_CELL.fullmatch(cell)) for cell in row) >= 2 for row in table.rows[:3])
    if table.context:
        return table
    columns = None
    if not body_near_top:
        columns = statement_continuation_cells(previous, table, period)
        if columns is None:
            return table
    projected = _header_for_continuation(previous, table, columns)
    if projected is None:
        return table
    header, bounds = projected
    return replace(table, rows=[header, *table.rows], cells=[bounds, *table.cells],
                   header_page=previous.header_page, context=previous.context, context_page=previous.context_page,
                   unit_page=previous.unit_page)


def _markdown_row(row):
    return "| " + " | ".join(cell.replace("|", "｜") for cell in row) + " |"


def _table_fragments(table, prefix, target, doc_id):
    context = "\n".join(table.context)
    preamble = prefix + (f"{context}\n" if context else "")
    header, *rows = table.rows
    if len(_markdown_row(header)) > target // 2:
        # A wide merged body cell may occupy the first row. Keep it once.
        rows = table.rows
        header = [""] * len(header)
    delimiter = _markdown_row(["---"] * len(header))
    stem = "\n".join((preamble.rstrip(), _markdown_row(header), delimiter))
    fragment = stem
    count = 0
    for row in rows:
        if not any(row):
            continue
        line = _markdown_row(row)
        if count and len(fragment) + 1 + len(line) > target:
            yield fragment
            fragment, count = stem, 0
        fragment += "\n" + line
        count += 1
        if len(fragment) >= CONTEXT_LIMIT:
            warnings.warn(f"{doc_id} 节选物理页 {table.pages} 的单行或表头超过上下文字符预算，保留完整原行")
    yield fragment


def _prose_fragments(lines, prefix, target):
    body = "\n".join(line.text for line in lines)
    budget = target - len(prefix)
    if budget <= 0:
        raise ValueError("正文预算不足以容纳文档头")
    overlap = min(PROSE_OVERLAP, budget // 4)
    start = 0
    while start < len(body):
        end = min(start + budget, len(body))
        if end < len(body):
            boundary = max(body.rfind(marker, start + budget // 2, end) for marker in ("\n", "。", "；"))
            if boundary >= 0:
                end = boundary + 1
        yield prefix + body[start:end].strip()
        if end == len(body):
            break
        start = end - overlap


def _report_chunks(path, selected_pages, company_override, prose_size, table_size, *, report_period_override=None, aliases_override=None):
    source_hash = file_sha256(path)
    chunks = []
    with pymupdf.open(path) as document, pdfplumber.open(path) as plumber:
        company, period, title, aliases = _identify_report(
            document, company_override, report_period_override, aliases_override)
        pages = selected_pages or list(range(1, len(document) + 1))
        if any(number < 1 or number > len(document) for number in pages):
            raise ValueError(f"{path.name} 的物理页须在 1–{len(document)} 内")
        doc_id = f"{path.stem}_{source_hash[:12]}"
        info = {"doc_id": doc_id, "source": str(path), "source_sha256": source_hash,
                "company": company, "aliases": aliases, "report_period": period, "document_title": title or path.stem}
        dates = " 至 ".join(period.values())
        prefix = (f"来源公司：{company}\n来源报告期：{dates}\n"
                  f"文档标题：{info['document_title']}\n")
        page_lines = {number: (document[number - 1].rect.height, _plain_lines(document[number - 1]))
                      for number in range(1, len(document) + 1)}
        statement_units = _statement_unit_by_page(page_lines)
        repeated = _repeated_margin_lines({number: page_lines[number] for number in pages})
        previous, previous_height = None, 0
        for number in pages:
            page = document[number - 1]
            height, lines = page_lines[number]
            tables = _extract_tables(page, number, plumber)
            plaintext = [line for line in lines if not _covered_by_table(line, tables)
                         and not (_margin_line(line, height)
                                  and (line.text in repeated or PAGE_NUMBER.fullmatch(line.text)))]
            plaintext = list(_reading_order(plaintext))
            for text in _prose_fragments(plaintext, prefix, prose_size):
                chunks.append({**info, "pages": [number], "chunk_type": "text", "has_table": False, "text": text})
            for position, table in enumerate(tables):
                context = _table_context(table, plaintext, tables)
                if context:
                    table = replace(table, context=context, context_page=number)
                if position == 0:
                    table = _continue_table(previous, table, previous_height, height, period)
                scope = _printed_statement_scope(table.context)
                if (number in statement_units and scope != "unspecified"
                        and any(re.search(STATEMENT_NAME, line) for line in table.context)
                        and not any(LOCAL_UNIT.search(line) or REPORT_UNIT.search(line) for line in table.context)):
                    unit_page, unit = statement_units[number]
                    table = replace(table, context=(*table.context, unit), unit_page=unit_page)
                aligned, rejected = align_statement_rows(table, page, period)
                rejected_lines = {_markdown_row(table.rows[i]) for i in rejected}
                table_kind = classify_table_rows(aligned.rows)
                for text in _table_fragments(aligned, prefix, table_size, doc_id):
                    unverified = sorted(rejected_lines.intersection(text.splitlines()))
                    chunks.append({**info, "pages": table.pages, "chunk_type": "table", "has_table": True,
                                   "table_kind": table_kind,
                                   **({"unverified_statement_rows": unverified} if unverified else {}),
                                   "table_context": "\n".join(table.context), "statement_scope": scope, "text": text})
            previous, previous_height = (table if tables else None), height
        report = {**info, "page_count": len(document), "indexed_pages": pages, "chunk_count": len(chunks),
                  "table_chunk_count": sum(chunk.get("table_kind") == "data" for chunk in chunks)}
        report["prose_chunk_count"] = report["chunk_count"] - report["table_chunk_count"]
    for number, chunk in enumerate(chunks, start=1):
        chunk.update(chunk_id=f"{doc_id}:{number}", bm25_text=chunk["text"], evidence_text=chunk["text"])
    return report, chunks


def build_corpus(pdf_paths, output_dir, *, pages=None, company=None, company_override=None,
                 report_period_override=None, aliases_override=None, prose_chunk_size=800,
                 table_chunk_size=1200, tokenizer="jieba", on_document=None):
    """Parse reports, publish a fresh verified BM25 index and return its identity."""
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"输出目录已存在：{output_dir}")
    sources = sorted({Path(path).expanduser().resolve(strict=True) for path in pdf_paths})
    if not sources:
        raise ValueError("没有可索引的 PDF")
    if pages and len(sources) != 1:
        raise ValueError("--pages 仅适用于单份 PDF")
    if not 0 < prose_chunk_size < CONTEXT_LIMIT or not 0 < table_chunk_size < CONTEXT_LIMIT:
        raise ValueError(f"切块目标须在 1–{CONTEXT_LIMIT - 1} 字符内")
    documents, chunks = [], []
    for path in sources:
        report, extracted = _report_chunks(
            path, pages, company if company_override is None else company_override, prose_chunk_size,
            table_chunk_size, report_period_override=report_period_override, aliases_override=aliases_override)
        if not report["report_period"]:
            raise ValueError("缺失报告期，请指定 report_period_override")
        if not extracted:
            raise ValueError(f"所选物理页没有可索引的 PDF 文本或表格：{path.name}")
        documents.append(report)
        chunks.extend(extracted)
        if on_document is not None:
            on_document(report)
    store = BM25Store.from_chunks(chunks, tokenizer=tokenizer)
    output_dir.mkdir(parents=True, exist_ok=False)
    metadata = output_dir / "chunks_meta.jsonl"
    with metadata.open("x", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    store.save(output_dir / "bm25.pkl")
    table_count = sum(report["table_chunk_count"] for report in documents)
    manifest = {
        "schema": BM25_INDEX_SCHEMA, "status": "complete", "index_mode": "bm25",
        "documents": documents, "chunk_count": len(chunks), "tokenizer": tokenizer,
        "table_chunk_count": table_count, "prose_chunk_count": len(chunks) - table_count,
        "artifact_sha256": {name: file_sha256(output_dir / name) for name in ("chunks_meta.jsonl", "bm25.pkl")},
    }
    (output_dir / "index_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
    return read_index_identity(output_dir)
