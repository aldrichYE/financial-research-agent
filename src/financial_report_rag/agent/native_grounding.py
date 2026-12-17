"""Per-turn evidence and operands. Neither model text nor history is a receipt."""
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..generation.calculator import calculate, normalized_numeric_text, parse_decimal
from ..generation.citation_verifier import CitationVerifier
from ..generation.fact_answer import canonical_unit, compact
from .native_render import metric_label

GROUND = "ground_evidence_and_calculate"
Id = Annotated[str, Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,31}$")]
Quote = Annotated[str, Field(min_length=2, max_length=1100)]
Chunk = Annotated[str, Field(min_length=1, max_length=512)]


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Extract(Args):
    id: Id
    chunk_id: Chunk
    quote: Quote
    label: str = Field(min_length=1, max_length=120)
    year: int = Field(ge=1900, le=2200)
    value: str = Field(min_length=1, max_length=100)
    unit: str = Field(min_length=1, max_length=20)


class Operation(Args):
    op: Literal["subtract", "yoy_growth", "ratio_percent", "divide", "pp_diff"]
    left: Id
    right: Id


class Citation(Args):
    chunk_id: Chunk
    quote: Quote


class Point(Args):
    kind: Literal["source_fact", "inference"]
    point: str = Field(min_length=2, max_length=500, description="只写定性短句，数字只出现在引文中")
    evidence: list[Citation] = Field(min_length=1, max_length=6)

    @model_validator(mode="before")
    @classmethod
    def paired_citations(cls, data):
        # Also accept the public contract, but never zip away an unmatched quote.
        if not isinstance(data, dict) or "evidence" in data:
            return data
        values = data.copy()
        refs, quotes = values.pop("refs", None), values.pop("quotes", None)
        if not isinstance(refs, list) or not isinstance(quotes, list) or len(refs) != len(quotes):
            raise ValueError("每条引文都需要对应的片段编号")
        values["evidence"] = [dict(chunk_id=k, quote=q) for k, q in zip(refs, quotes, strict=True)]
        return values


class Ground(Args):
    facts: list[Extract] = Field(default_factory=list, max_length=16)
    calculations: list[Operation] = Field(default_factory=list, max_length=12)
    analysis: list[Point] = Field(default_factory=list, max_length=8)
    complete: bool = False


def _unit(text):
    unit = canonical_unit(text)
    return {"名": "人", "人民币元": "元"}.get(unit, unit)


def _cell_matches(cell, amount, unit, declared):
    # Inline suffixes take precedence over a table-wide currency declaration.
    match = re.fullmatch(r"(\(?[+\-−]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)\)?)([^\d()]*)", cell)
    if not match:
        return False
    try:
        return parse_decimal(match[1]) == amount and _unit(match[2] or declared) == unit
    except ValueError:
        return False


def _table_matches(lines, index, label, value, unit, year, report_year):
    """Keep the caption, local unit and data column on the same row."""
    cells = [compact(c) for c in lines[index].strip().strip("|").split("|") if c.strip()]
    if len(cells) < 2:
        return False
    caption, *values = cells
    local = re.search(r"\(([^()]+)\)$", caption)
    if label != caption and not (local and label == caption[:local.start()] and _unit(local[1]) == unit):
        return False
    start = index
    header = []
    while start and "|" in lines[start-1]:
        start -= 1
        headings = [compact(c) for c in lines[start].strip().strip("|").split("|") if c.strip()]
        if not header and any(re.match(r"^(?:19|20|21)\d{2}(?:年|$)", c) for c in headings):
            header = headings
    declared = re.fullmatch(r"单位:([^\s,;]+)", compact(lines[start-1])) if start else None
    row_unit = local[1] if local else declared[1] if declared else ""
    if not header:
        # A comparative column cannot be dated just from the filing year.
        return start == index and len(values) == 1 and year == report_year and _cell_matches(values[0], value, unit, row_unit)
    # Ignore empty Markdown padding only when the remaining columns align.
    if len(header) == len(cells) and not header[0][:4].isdigit():
        header = header[1:]
    if len(header) != len(values) or len(set(header)) != len(header):
        return False
    for title, cell in zip(header, values, strict=True):
        if not re.fullmatch(rf"{year}(?:年度?|年末|年12月31日)?(?:\([^()]*\))?", title):
            continue
        column = re.search(r"\(([^()]+)\)$", title)
        stated = row_unit or (column[1] if column else "")
        if _cell_matches(cell, value, unit, stated):
            return True
    return False


def _bind(fact, hit, original):
    label, unit = compact(fact.label), _unit(fact.unit)
    # A redundant year may be discarded only when it agrees with the independently checked column.
    if "|" in original and label not in compact(original):
        label = re.sub(rf"\({fact.year}年度?\)$", "", label)
    if (not label or label not in compact(original) or not unit or "|" in label
            or "\n" in original or "\n" in fact.label or "\n" in fact.unit):
        raise ValueError("请引用单行原文，填写原指标名和单位")
    value = parse_decimal(fact.value)
    body = hit["text"]
    if body.count(original) != 1:
        raise ValueError("引文不唯一，请提供完整行")
    lines = body.splitlines()
    index = body[:body.index(original)].count("\n")
    line = lines[index]
    if "|" in line:
        if compact(line).strip("|") != compact(original).strip("|"):
            raise ValueError("表格引文需包括完整数据行")
        if _table_matches(lines, index, label, value, unit, fact.year, hit["source_report_year"]):
            return next(c.strip() for c in line.split("|") if c.strip())
    else:
        # In prose require a complete labelled quantity with its own suffix.
        if re.match(r"\d{4}年", label):
            raise ValueError("年份需独立于指标名")
        for span in re.split(r"[；;。]|，(?!\d)|,(?!\d)", compact(line)):
            match = re.fullmatch(r"(?:(\d{4})年度?)?" + re.escape(label) + r"(?:为|是|:|达)?(.+)", span)
            if (match and int(match[1] or hit["source_report_year"]) == fact.year
                    and _cell_matches(match[2], value, unit, "") and span in compact(original)):
                return fact.label.strip()
    raise ValueError("行名、数值、原单位或年份列不一致，请核对表头与完整行")


def _calculation(spec, operands):
    if spec.left not in operands or spec.right not in operands:
        raise ValueError("操作数必须使用已签发的 id")
    a, b = operands[spec.left], operands[spec.right]
    op = spec.op
    if op == "yoy_growth" and (a["company"] != b["company"] or a["metric"] != b["metric"]
                               or a["data_year"] != b["data_year"] + 1):
        raise ValueError("同比需要同一主体和指标的相邻年度，先本期后上期")
    scopes = {"parent": "母公司", "consolidated": "合并", "unspecified": "未注明"}
    terms = [dict(value=r["value"], unit=r["unit"], scope=scopes[r["scope"]], ref=r["id"]) for r in (a, b)]
    result = calculate(op, terms)
    if result["status"] != "verified":
        raise ValueError(result["reason"])
    names = list(dict.fromkeys(r["metric"] if r.get("extracted") else metric_label(r["metric"]) for r in (a, b)))
    suffix = {"subtract": "差额", "yoy_growth": "同比", "divide": "倍数",
              "ratio_percent": "比率", "pp_diff": "百分点差"}[op]
    companies = list(dict.fromkeys([a["company"], b["company"]]))
    row = dict(metric=" / ".join(names) + suffix, company=" / ".join(companies),
               scope=a["scope"] if a["scope"] == b["scope"] else "unspecified", data_year=a["data_year"], value=result["computed_value"],
               unit=result["result_unit"] or "倍", sources=a["sources"] + b["sources"],
               calculation=dict(result, op=op), operands=[a, b])
    if a["data_year"] != b["data_year"]:
        row["from_year"] = b["data_year"]
    return row


_TOTAL = re.compile(r"合计|总额|整体|总体|总计")
_PART = re.compile(r"其中|分项|子项|小计|明细项")
_RESERVATION = re.compile(r"不能|不可|不宜|未必|不代表|并非|不等于|不意味着|无法|没有|不足以|尚未|未能|是否|可能|假设|若|并未|并不")
_MOVEMENT = re.compile(r"(增加|上升|增长|提高|下降|减少|下滑|降低)(?!幅度|率|速度)")
_MODIFIERS = re.compile(r"(?:同比|环比|较上年同期|较上年|较上期|大幅|明显|有所|显著|小幅|持续|亦|也|均|为)+$")


def _movements(text):
    for match in _MOVEMENT.finditer(text):
        prefix = text[:match.start()]
        if _RESERVATION.search(prefix) or prefix.endswith(("未", "不", "无")):
            continue
        subject = _MODIFIERS.sub("", prefix)
        subject = re.sub(r"^(?:年报显示|报告显示|公司|本期|本年|报告期内|其中:?|[|:])+", "", subject)
        if len(subject) >= 2:
            yield subject, match[1] in ("增加", "上升", "增长", "提高")


def _total_pair(line, body):
    """Only compare an intact total row under an unambiguous two-period header."""
    if body.count(line) != 1 or line not in body.splitlines():
        return None
    cells = compact(line).strip("|").split("|")
    if len(cells) != 3 or not _TOTAL.search(cells[0]):
        return None
    try:
        amounts = [parse_decimal(v) for v in cells[1:]]
    except ValueError:
        return None
    for previous in reversed(body[:body.index(line)].strip().splitlines()):
        if "|" not in previous:
            break
        header = compact(previous).strip("|").split("|")
        if len(header) != 3:
            continue
        periods = [re.fullmatch(r"(本期|上期|本年|上年|期末|期初|年末|年初)(?:金额|发生额|余额)?", s)
                   for s in header[1:]]
        if all(periods):
            labels = [p[1] for p in periods]
            for current, prior in (("本期", "上期"), ("本年", "上年"), ("期末", "期初"), ("年末", "年初")):
                if set(labels) == {current, prior}:
                    return amounts[labels.index(current)], amounts[labels.index(prior)]
    return None


def _check_total(claim, total, sources, hits):
    pairs = {_total_pair(line, hits[s["chunk_id"]]["text"])
             for s in sources for line in s["quote"].splitlines()
             if "|" in line and _TOTAL.search(line) and compact(line).strip("|").split("|")[0] in claim}
    if len(pairs) != 1 or None in pairs:
        return
    current, prior = pairs.pop()
    predicate = claim[total.end():]
    if re.search(r"未|不曾|并非", predicate):
        return
    if ((re.search(r"由负转正|扭亏为盈|由亏转盈", predicate) and not prior < 0 < current)
            or (re.search(r"由正转负|由盈转亏", predicate) and not prior > 0 > current)):
        raise ValueError("合计行两期数值不支持所述正负变化")
    for subject, up in _movements(claim):
        if _TOTAL.search(subject) and subject.endswith(("合计", "总额", "总计", "整体", "总体", "余额")) and (
                current == prior or up != (current > prior)):
            raise ValueError("合计行两期数值与论点增减方向冲突")


def _check_claim(point, sources, hits):
    """Reject explicit contradictions after anchoring. Silence is not proof of entailment."""
    lines, clauses = [], []
    for source in sources:
        quote = source["quote"]
        lines.extend(line for line in quote.splitlines() if line.strip())
        # Preserve a scope marker immediately before a cropped quote, never adjacent amounts.
        body = hits[source["chunk_id"]]["text"]
        if body.count(quote) == 1 and re.search(r"(?:其中|分项|子项)[:|,]*$", compact(body[:body.index(quote)])):
            quote = "其中:" + quote
        clauses.extend(compact(part) for part in re.split(r"[。;,、\n]", normalized_numeric_text(quote)) if part)
    totals = [c for c in clauses if _TOTAL.search(c) and not _PART.search(c) and not _RESERVATION.search(c)]
    for claim in re.split(r"[。;,、]", compact(point)):
        if not claim or _RESERVATION.search(claim):
            continue
        if re.search(r"(?:栏|列|项)(?:均|全|全部)?(?:为空|空白|留空)", claim):
            if all(re.match(r"^\|+[+\-(−]?\d", compact(line)) for line in lines):
                raise ValueError("无行名的数值行不能证明整栏为空，请补充项目名及对应范围")
        total = _TOTAL.search(claim)
        evidence = clauses
        if total and not _PART.search(claim):
            # A named total for another subject cannot validate this one.
            evidence = []
            for clause in totals:
                label = _TOTAL.split(clause, maxsplit=1)[0].strip("|:")
                label = re.sub(r"^(?:公司|本期|本年|报告期内)+", "", label)
                if not label or label in claim:
                    evidence.append(clause)
            if not evidence and any(_PART.search(c) for c in clauses):
                raise ValueError("分项引文不能证明合计或整体结论，请引用对应总计")
            if "环比" not in claim:
                _check_total(claim, total, sources, hits)
        for subject, up in _movements(claim):
            directions = {direction for clause in evidence if ("环比" in clause) == ("环比" in claim)
                          for other, direction in _movements(clause) if subject == other}
            if directions == {not up}:
                raise ValueError("论点与同一项目引文的增减方向冲突")



class EvidenceLedger:
    def __init__(self):
        self.hits = {}
        self.operands = {}

    def register(self, rows, scope, company=None):
        for row in rows:
            key = f"m{len(self.operands)+1}"
            row.update(id=key, scope=scope)
            if company:
                row["company"] = company
            for source in row["sources"]:
                source["company"] = row["company"]
            self.operands[key] = row

    def _anchor(self, chunk_id, quote, *, value=None, year=None):
        hit = self.hits.get(chunk_id)
        if not hit:
            raise ValueError("引用不属于本轮检索结果")
        verifier = CitationVerifier({1: hit["text"]}, [dict(ref_id="资料1", source=hit["source"], pages=hit["pages"])])
        original = verifier.anchor(1, quote, value, period=str(year) if year else None)
        return dict(chunk_id=chunk_id, doc_id=hit["doc_id"], company=hit["company"],
                    pages=hit["pages"], source_report_year=hit["source_report_year"],
                    quote=original, data_year=year or hit["source_report_year"])

    def _fact(self, fact):
        source = self._anchor(fact.chunk_id, fact.quote, value=fact.value, year=fact.year)
        hit = self.hits[fact.chunk_id]
        label = _bind(fact, hit, source["quote"])
        return dict(id=fact.id, company=hit["company"], scope=hit["scope"], data_year=fact.year,
                    metric=label, value=format(parse_decimal(fact.value), "f"),
                    unit=_unit(fact.unit), sources=[source], extracted=True)

    def _point(self, item):
        if not item.point.strip():
            raise ValueError("论点和逐项配对的引文不能为空")
        sources = [self._anchor(c.chunk_id, c.quote) for c in item.evidence]
        # A qualitative point cannot smuggle unverified amounts past the table.
        years = {str(s["source_report_year"]) for s in sources}
        text = normalized_numeric_text(item.point)
        for year in years:
            text = re.sub(rf"(?<![\d.]){year}(?=\s*年)", "", text)
        if re.search(r"\d", text):
            raise ValueError("分析论点只写定性内容，金额和比率请提交 facts 或 calculations")
        _check_claim(item.point, sources, self.hits)
        return dict(kind=item.kind, point=item.point.strip(), sources=sources)

    def ground(self, args):
        # Commit only after validating the entire submitted batch.
        signed = dict(self.operands)
        rows = []
        for fact in args.facts:
            if fact.id in signed or re.fullmatch(r"m\d+", fact.id):
                raise ValueError("id 已占用，请用新 id 或直接引用已签发项")
            row = self._fact(fact)
            signed[fact.id] = row
            rows.append(row)
        rows.extend(_calculation(spec, signed) for spec in args.calculations)
        points = [self._point(point) for point in args.analysis]
        if not rows and not points:
            raise ValueError("没有提交事实、计算或论点")
        self.operands = signed
        return dict(status="answered", complete=args.complete, verified_rows=rows, verified_points=points,
                    outputs=[{k: r[k] for k in ("id", "metric", "value", "unit") if k in r} for r in rows],
                    points=len(points))
