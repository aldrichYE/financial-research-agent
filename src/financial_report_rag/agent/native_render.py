"""Turn-local numeric receipts. The model cannot author the signed table."""
from decimal import Decimal, ROUND_HALF_UP, localcontext
import re

from ..facts.derived_formulas import NAMES
from ..facts.metric_registry import METRIC_LABELS, QUERY_METRIC_ALIASES
from ..generation.calculator import parse_decimal
from ..generation.fact_answer import ref_number

_LABELS = {
    **METRIC_LABELS, **NAMES,
    "DSO": "应收账款周转天数", "DIO": "存货周转天数", "DPO": "应付账款周转天数",
    "ROE": "净资产收益率", "ROE变化": "净资产收益率变化",
    "inventory_turnover": "存货周转率", "payables_turnover": "应付账款周转率",
    "receivables_turnover": "应收账款周转率", "total_asset_turnover": "总资产周转率",
    "attributable_net_margin": "归母净利率", "equity_multiplier": "归母权益乘数",
    "wc_cash_impact": "营运资本现金影响（主表估算）",
    "dupont_roe_product": "杜邦三因素乘积", "dupont_margin_effect_pp": "归母净利率贡献",
    "dupont_turnover_effect_pp": "总资产周转率贡献", "dupont_leverage_effect_pp": "权益乘数贡献",
    "dupont_effect_sum_pp": "三因素贡献合计", "roe_pp": "净资产收益率变化",
    "attributable_net_margin_pp": "归母净利率变化", "total_asset_turnover_diff": "总资产周转率变化",
    "equity_multiplier_diff": "归母权益乘数变化",
}
_OPS = {"difference": "变动额", "yoy": "同比", "percentage_point": "百分点变动"}
_CORE = ("营业收入", "归属于母公司所有者的净利润", "经营活动产生的现金流量净额",
         "净利润", "资产总计", "净现比", "毛利率", "净资产收益率")


def metric_label(code):
    name = _LABELS.get(code, code.upper() if code.isascii() else code)
    return _LABELS.get(name, name)


def _summary(rows):
    # Align current core metrics across issuers before filling with requested details.
    if len(rows) <= 12:
        return list(rows)
    groups = {}
    for row in rows:
        groups.setdefault(row["company"], []).append(row)
    for group in groups.values():
        group.sort(key=lambda r: (-r["data_year"],
                                  _CORE.index(r["label"]) if r["label"] in _CORE else len(_CORE),
                                  not r["requested"]))
    return [group[i] for i in range(12) for group in groups.values() if i < len(group)][:12]


def verified_table(steps, delivery=None):
    rows, refs = {}, {}
    facts, calculations, analysis = [], [], []

    def bind(source, company):
        doc, chunk = source["doc_id"], source["chunk_id"]
        pages = source.get("pages") or [source["physical_page"]]
        quote = source.get("quote")
        key = (doc, chunk, tuple(pages), quote)
        if key not in refs:
            ref = dict(ref_id=f"资料{len(refs)+1}", doc_id=doc, chunk_id=chunk,
                       company=source.get("company", company), pages=pages)
            if quote:
                ref["quote"] = quote
            refs[key] = ref
        return refs[key]

    def fact(raw):
        refs_used = [bind(s, raw["company"]) for s in raw["sources"]]
        data = dict(id=raw["id"], label=label_of(raw), company=raw["company"], scope=raw["scope"],
                    period=f"{raw['data_year']}年", value=raw["value"], unit=raw["unit"],
                    ref=ref_number(refs_used[0]["ref_id"]))
        if raw.get("extracted"):
            data["quote"] = refs_used[0]["quote"]
        if len(refs_used) > 1:
            data["refs"] = [ref_number(r["ref_id"]) for r in refs_used]
        return data

    def label_of(raw):
        if raw.get("extracted") or raw.get("calculation"):
            return raw["metric"]
        return metric_label(raw["metric"]) + _OPS.get(raw.get("operation"), "")

    for step in steps:
        for item in step.get("results", []):
            result = item["result"]
            for raw in item.get("verified_rows", []):
                company = raw.get("company") or result["company"]
                scope = raw.get("scope") or result["scope"]
                label = label_of(raw)
                if raw.get("extracted"):
                    facts.append(fact(raw))
                if raw.get("calculation"):
                    calculations.append(dict(raw["calculation"], label=label,
                                             operands=[fact(r) for r in raw["operands"]]))
                value, unit = raw["value"], raw["unit"]
                amount = None
                if unit in ("元", "人民币元"):
                    with localcontext() as ctx:
                        ctx.prec = max(32, len(value) + 8)
                        amount = str((Decimal(value) / 100_000_000).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))
                year = raw["data_year"]
                period = f"{raw['from_year']}→{year}" if "from_year" in raw else str(year)
                sources = []
                for source in raw["sources"]:
                    ref = bind(source, company)
                    pages = ref["pages"]
                    entry = dict(data_year=source["data_year"], source_report_year=source["source_report_year"],
                                 physical_page=pages[0] if len(pages) == 1 else None, ref_id=ref["ref_id"])
                    if len(pages) > 1:
                        entry["pages"] = pages
                    sources.append(entry)
                key = (company, scope, period, label, value, unit,
                       tuple((s["data_year"], s["ref_id"]) for s in sources))
                row = rows.setdefault(key, dict(company=company, scope=scope, label=label,
                                                period=period, data_year=year, value=value, unit=unit,
                                                amount_yi=amount, sources=sources, requested=False))
                if item["name"] != "run_analysis_template":
                    row["requested"] = True
            for point in item.get("verified_points", []):
                cited = [bind(s, s["company"]) for s in point["sources"]]
                analysis.append(dict(kind=point["kind"], point=point["point"],
                                     refs=[ref_number(r["ref_id"]) for r in cited], quotes=[r["quote"] for r in cited]))
    if delivery is not None:
        delivery.update(facts=facts, calculations=calculations, analysis=analysis)
    full = list(rows.values())
    return {"summary": _summary(full), "rows": full}, list(refs.values())


def render_summary(table):
    if not table["rows"]:
        return ""
    lines = ["### 已核验数据", "", "| 公司与口径 | 年度 | 指标 | 原值 | 约合亿元 | 来源 |",
             "|---|---|---|---:|---:|---|"]
    for row in table["summary"]:
        pages = dict.fromkeys(f"{s['source_report_year']}年报第{page}页" for s in row["sources"]
                              for page in s.get("pages", [s["physical_page"]]))
        scope = {"consolidated": "合并", "parent": "母公司"}.get(row["scope"], "口径未注明")
        cells = (f"{row['company']}（{scope}）", row["period"], row["label"], row["value"] + row["unit"],
                 row["amount_yi"] or "—", "；".join(pages))
        lines.append("| " + " | ".join(c.replace("|", "&#124;").replace("\n", " ") for c in cells) + " |")
    return "\n".join(lines)


# Only line-leading list syntax is structural. A leading decimal is still a claim.
_ORDINAL = re.compile(r"^\s*(?:#{1,6}\s+)?(?:[（(][1-9]\d?[）)]|[1-9]\d?(?:[、)]|[.．](?!\d)))"
                      r"(?=\s*(?![%％]|(?:[亿万千]?元|倍|天|股)(?:[，。；]|$))\S)")
_NUMBER = re.compile(
    r"(?<![\d.])(?P<start>\d{4})\s*年?\s*[-–—至到~～]\s*(?P<end>\d{4})(?!\d|\s*(?:[.．]\d|[%％元亿万千股天倍]))|"
    r"(?P<num>(?:[+＋−－-][ \t]*)?(?:\d+(?:[.,，．]\d+)*|\.\d+)(?:[eE][+-]?\d+)?)"
    r"(?:[ \t]*(?P<unit>人民币元|[亿万千百]?(?:美元|港元|欧元|元|股|辆|人)|个百分点|[pP]{2}(?![a-zA-Z])|[%％]|天|次|倍|年|页|亿|万|USD|HKD|EUR|CNY|RMB))?", re.IGNORECASE)
_UNITS = {"人民币元": "元", "％": "%", "亿": "亿元", "pp": "个百分点"}
_TABLE_UNIT = re.compile(r"单位\s*[:：]\s*(?:人民币)?\s*(亿元|万元|千元|元)\s*$")


def _key(match):
    try:
        value = parse_decimal(re.sub(r"[ \t]", "", match["num"]))
    except ValueError:
        return None
    # A per-share rate or a different currency is not a plain amount.
    if re.match(r"\s*(?:[/／每]\s*(?:[百千万亿]?[股人吨辆]|年|月|日)|[A-Za-z]+元)", match.string[match.end():]):
        return None
    unit = (match["unit"] or "").lower()
    return value, _UNITS.get(unit, unit)


def _subject(prefix):
    # Require the same local subject, not just a coincidental number in a filing.
    phrase = re.sub(r"\s+", "", prefix)
    phrase = re.sub(r"\d{4}年", "", phrase)
    phrase = re.sub(r"(?:同比|环比|变动|增长|增加|减少|上升|下降|达到|为|达|至|约|仅增|增|降|[:：])+$", "", phrase)
    return re.split(r"[^\u4e00-\u9fffA-Za-z]", phrase)[-1]


def _filing_numbers(steps):
    """Index only the excerpts returned by successful searches in this turn."""
    index = {}
    for step in steps:
        for item in step.get("results", []):
            result = item["result"]
            if item["name"] != "search_filings" or result.get("error"):
                continue
            for hit in result.get("hits", []):
                if not (result.get("company") and hit.get("chunk_id") and hit.get("pages") and hit.get("doc_id")
                        and hit.get("doc_id") in result.get("allowed_doc_ids", ())):
                    continue
                for key, subject, year, quote in _excerpt_numbers(hit):
                    if key and len(subject) >= 2:
                        index.setdefault(key, []).append((subject, year, quote, result["company"], hit))
    return index


def _excerpt_numbers(hit):
    # A header only governs its own contiguous table. Never borrow units
    # from another page, an unrelated paragraph, or another tool call.
    table_unit = None
    columns = []
    for line in hit["text"].splitlines():
        line = line.strip()
        if "|" not in line:
            columns = []
            header = _TABLE_UNIT.fullmatch(line)
            table_unit = header[1] if header and not hit.get("unit_context_missing") else None
            for match in _NUMBER.finditer(line):
                if not match["num"] or match["unit"] in (None, "年", "页"):
                    continue
                prefix = line[:match.start()]
                years = re.findall(r"(\d{4})\s*年", prefix)
                year = int(years[-1]) if years else hit.get("source_report_year")
                yield _key(match), _subject(prefix), year, line
            continue

        cells = [cell.strip() for cell in line.strip("|").split("|") if cell.strip()]
        if not cells or all(re.fullmatch(r":?-+:?", cell) for cell in cells):
            continue
        if not columns:
            columns = cells
            continue
        if len(cells) != len(columns) or len(cells) < 2:
            continue
        for column, cell in zip(columns[1:], cells[1:]):
            match = _NUMBER.fullmatch(cell)
            if not match or not match["num"]:
                continue
            key = _key(match)
            if key is None or key[1] in ("年", "页"):
                continue
            year = re.fullmatch(r"(\d{4})\s*年?", column)
            if not key[1]:
                if not line.endswith("|") or not table_unit or not year or re.search(r"[%％率]", cells[0]):
                    continue
                key = key[0], table_unit
            yield key, _subject(cells[0]), int(year[1]) if year else hit.get("source_report_year"), line


_ALIASES = {alias: METRIC_LABELS[code] for alias, code in QUERY_METRIC_ALIASES.items()}
_ALIASES.update({key: value for key, value in _LABELS.items() if key.isupper()})


# Only grammatical connectors and already stated quantities may separate a
# metric from its value. A new noun must not inherit an earlier subject.
_LINK = re.compile(r"(?:同比|环比|变动|增长|增加|减少|上升|下降|达到|扩大|转为|下滑|降低|"
                   r"从|由|再|也|到|为|达|至|约|仅|增|降|净流入|净流出|持续|大额|流出|且|"
                   r"亿元|万元|千元|元|年|倍|天|[%％]|\d|[+−－.:：、→（）(),-])+")


def _context(prefix, labels):
    # Only inherit within the current clause (including an adjacent series or parenthesis).
    sentence = re.split(r"[。！？；]", prefix)[-1]
    clause = re.split(r"，|,(?!\d)", sentence)[-1]
    clause = re.sub(r"\s+", "", clause)
    years = re.findall(r"(\d{4})\s*年", sentence)
    names = {**dict.fromkeys(labels), **_ALIASES}
    hits = [(clause.rfind(name) + len(name), len(name), canonical or name)
            for name, canonical in names.items() if name and name in clause]
    subject = None
    if hits:
        end, _, name = max(hits)
        if end == len(clause) or _LINK.fullmatch(clause[end:]):
            subject = name
    return subject, int(years[-1]) if years else None


def _receipt_display(match, key, rows):
    # Strict formatting equivalences, never an epsilon comparison. Emit the
    # signed table's two-decimal amount even if the model wrote whole yi.
    value, unit = key
    prefix = match.string[:match.start()]
    decreasing = re.search(r"(?:下降|减少|下滑|降低)\s*$", prefix)
    if decreasing and not match["num"][0].isdecimal():
        return None
    if not decreasing and unit not in ("亿元", "倍", ""):
        return None
    candidates = []
    labels = {r["label"].split("（")[0].removesuffix("变动额").removesuffix("同比") for r in rows}
    subject, year = _context(prefix, labels)
    if not subject:
        return None
    for row in rows:
        label = row["label"].split("（")[0]
        if year and year != row["data_year"]:
            continue
        if decreasing and value > 0 and label in {subject+"变动额", subject+"同比", subject+"百分点变动"}:
            expected = row["amount_yi"] if unit == "亿元" else row["value"] if unit == row["unit"] else None
            if expected is not None and Decimal(expected) == -value:
                candidates.append(match.group())
        elif label == subject and not decreasing:
            if unit == "亿元" and row["amount_yi"] and year and value.as_tuple().exponent == 0:
                raw = Decimal(row["value"]) / 100_000_000
                if abs(raw) >= 1 and raw.quantize(Decimal(1), rounding=ROUND_HALF_UP) == value:
                    candidates.append(row["amount_yi"] + "亿元")
            elif not unit and row["unit"] in ("天", "次", "倍", "%") and Decimal(row["value"]) == value:
                series = re.match(r"(?:\s*→\s*\d+(?:\.\d+)?)+\s*([天次倍%])", match.string[match.end():])
                if series and series[1] == row["unit"]:
                    candidates.append(match.group() + row["unit"])
            elif unit in ("", "倍") and row["unit"] in ("", "倍") and value.as_tuple().exponent == -2:
                if Decimal(row["value"]).quantize(Decimal(".01"), rounding=ROUND_HALF_UP) == value and value:
                    candidates.append(match.group())
    return candidates[0] if len(candidates) == 1 else None


def _cite(index, key, prefix, references, companies):
    candidates = index.get(key, ())
    if not candidates or references is None:
        return None
    subject, claimed_year = _context(prefix, [entry[0] for entry in candidates])
    matches = []
    for term, year, quote, company, hit in candidates:
        if len(companies) > 1 and company not in re.split(r"[。！？；，]", prefix)[-1]:
            continue
        if claimed_year and year != claimed_year:
            continue
        if subject == _ALIASES.get(term, term):
            matches.append((company, year, quote, hit))
    if len({(c, y) for c, y, _, _ in matches}) != 1:
        return None
    company, _, quote, hit = matches[0]
    for ref in references:
        if ref["doc_id"] == hit["doc_id"] and ref["chunk_id"] == hit["chunk_id"] and ref.get("quote") == quote:
            return ref["ref_id"]
    ref_id = f"资料{len(references)+1}"
    references.append(dict(ref_id=ref_id, company=company, doc_id=hit["doc_id"],
                           chunk_id=hit["chunk_id"], pages=hit["pages"], quote=quote))
    return ref_id


def check_narrative(text, rows, *, steps=(), references=None):
    """Keep receipt matches and attach clickable references to exact excerpt matches."""
    allowed = set()
    years = set()
    for row in rows:
        unit = _UNITS.get(row["unit"], row["unit"])
        value = Decimal(row["value"])
        allowed.add((value, unit))
        if unit in ("元", ""):
            allowed.add((value, ""))
        if row["amount_yi"] is not None:
            allowed.add((Decimal(row["amount_yi"]), "亿元"))
        years.add(row["data_year"])
        for src in row["sources"]:
            years.update((src["data_year"], src["source_report_year"]))
    index = _filing_numbers(steps)
    companies = {r.get("company") for r in rows if r.get("company")}
    companies.update(c for entries in index.values() for _, _, _, c, _ in entries)
    removed = 0

    def checked(match):
        nonlocal removed
        if match["start"]:
            if int(match["start"]) in years and int(match["end"]) in years:
                return match.group()
            removed += 1
            return "〔年度未核实〕"
        key = _key(match)
        if key and (key in allowed or (key[1] == "年" and key[0] in years)):
            return match.group()
        if key and key[1] and (ref := _cite(index, key, match.string[:match.start()], references, companies)):
            return f"{match.group()}[{ref}]"
        if key and len(companies) == 1 and (display := _receipt_display(match, key, rows)):
            return display
        removed += 1
        return "〔数值未核实〕"

    kept = []
    for line in text.splitlines():
        if "|" in line:
            continue
        if any(c.isdecimal() for c in line):
            line = line.replace("**", "")
            marker = _ORDINAL.match(line) or re.match(r"^\s*[-+]\s+", line)
            offset = marker.end() if marker else 0
            line = line[:offset] + _NUMBER.sub(checked, line[offset:])
        kept.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip(), removed
