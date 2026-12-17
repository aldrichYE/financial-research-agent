"""Turn-local numeric receipts. The model cannot author the signed table."""
from decimal import Decimal, ROUND_HALF_UP, localcontext
import re

from ..facts.derived_formulas import NAMES
from ..facts.metric_registry import METRIC_LABELS
from ..generation.calculator import normalized_numeric_text, parse_decimal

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


def verified_table(steps):
    rows, refs = {}, {}
    for step in steps:
        for item in step.get("results", []):
            result = item["result"]
            for raw in item.get("verified_rows", []):
                company = raw.get("company") or result["company"]
                label = metric_label(raw["metric"]) + _OPS.get(raw.get("operation"), "")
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
                    doc, chunk, page = source["doc_id"], source["chunk_id"], source["physical_page"]
                    ref = refs.setdefault((doc, chunk, page), dict(ref_id=f"资料{len(refs)+1}", doc_id=doc,
                                                                   company=company, chunk_id=chunk, pages=[page]))
                    sources.append(dict(data_year=source["data_year"], source_report_year=source["source_report_year"],
                                        physical_page=page, ref_id=ref["ref_id"]))
                key = (company, result["scope"], period, label, value, unit,
                       tuple((s["data_year"], s["ref_id"]) for s in sources))
                row = rows.setdefault(key, dict(company=company, scope=result["scope"], label=label,
                                                period=period, data_year=year, value=value, unit=unit,
                                                amount_yi=amount, sources=sources, requested=False))
                if item["name"] == "compute_financial_metrics":
                    row["requested"] = True
    full = list(rows.values())
    return {"summary": _summary(full), "rows": full}, list(refs.values())


def render_summary(table):
    if not table["rows"]:
        return ""
    lines = ["### 已核验数据", "", "| 公司与口径 | 年度 | 指标 | 原值 | 约合亿元 | 来源 |",
             "|---|---|---|---:|---:|---|"]
    for row in table["summary"]:
        pages = dict.fromkeys(f"{s['source_report_year']}年报第{s['physical_page']}页" for s in row["sources"])
        scope = "合并" if row["scope"] == "consolidated" else "母公司"
        cells = (f"{row['company']}（{scope}）", row["period"], row["label"], row["value"] + row["unit"],
                 row["amount_yi"] or "—", "；".join(pages))
        lines.append("| " + " | ".join(c.replace("|", "&#124;").replace("\n", " ") for c in cells) + " |")
    return "\n".join(lines)


_NUMBER = re.compile(r"(?<!\d)(?P<start>\d{4})\s*[-–—至~]\s*(?P<end>\d{4})(?![\d.%元亿万])|"
                     r"([+−－-]?(?:\d+(?:[.,，．]\d+)*|\.\d+)(?:[eE][+-]?\d+)?)"
                     r"[ \t]*(人民币元|亿元|万元|千元|元|个百分点|[%％]|天|次|倍|年|页|亿|万|美元|港元|股|辆|人)?")
_UNITS = {"人民币元": "元", "％": "%", "亿": "亿元"}


def check_narrative(text, rows):
    """Retain matching values and redact unsupported numbers without discarding surrounding prose."""
    allowed = set()
    for row in rows:
        unit = _UNITS.get(row["unit"], row["unit"])
        value = Decimal(row["value"])
        allowed.add((value, unit))
        if unit in ("元", ""):
            allowed.add((value, ""))
        if row["amount_yi"] is not None:
            allowed.add((Decimal(row["amount_yi"]), "亿元"))
        allowed.add((Decimal(row["data_year"]), "年"))
        for src in row["sources"]:
            allowed.add((Decimal(src["data_year"]), "年"))
            allowed.add((Decimal(src["source_report_year"]), "年"))

    removed = 0

    def checked(match):
        nonlocal removed
        start, end, num, unit = match.groups(default="")
        if start:
            if all((Decimal(y), "年") in allowed for y in (start, end)):
                return match.group()
            removed += 1
            return "〔年度未核实〕"
        try:
            value = parse_decimal(normalized_numeric_text(num))
        except ValueError:
            value = None
        if (value, _UNITS.get(unit, unit)) in allowed:
            return match.group()
        removed += 1
        return "〔数值未核实〕"

    kept = []
    for line in text.splitlines():
        # Only the service renders tables. Strip markdown emphasis inside
        # numeric expressions so a unit cannot be separated from its value.
        if "|" in line:
            continue
        if any(c.isdecimal() for c in line):
            line = line.replace("**", "")
            line = _NUMBER.sub(checked, line)
        kept.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip(), removed
