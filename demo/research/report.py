"""Presentation only. All amounts, growth rates and signals come from AnalysisResult."""
from decimal import Decimal
from html import escape
from math import ceil, floor, log10
from pathlib import Path
import json

from financial_report_rag.facts.query_plan import document_rows


def annual_catalog(identity):
    """Use only the local catalog whose snapshot was checked by the page."""
    path = (identity or {}).get("snapshot_dir")
    if not path or not identity.get("financial_facts_path"):
        return {}
    issuers = {}
    try:
        docs = document_rows(json.loads((Path(path) / "catalog.json").read_text(encoding="utf-8")))
        for row in docs:
            period = row.get("report_period") or {}
            end = period.get("end") or ""
            if (len(row["companies"]) == 1 and end.endswith("-12-31")
                    and period.get("start") == end[:4] + "-01-01"):
                issuers.setdefault(row["companies"][0], set()).add(int(end[:4]))
    except (OSError, TypeError, ValueError, KeyError, AttributeError):
        return {}
    return {name: sorted(years) for name, years in issuers.items()}


def _money(value):
    return Decimal(value) / Decimal("100000000")


def _fmt(value, precision=2):
    if value is None:
        return "—"
    if value and abs(value) < Decimal(10) ** -precision:
        return f"{value:.2E}"
    return f"{value:,.{precision}f}"


def _series(data, years):
    # Exclude opening balances carried by a comparison column.
    rows = {y: {} for y in years}
    for item in data["disclosed_facts"]:
        year = int(item["period_end"][:4])
        if year in rows and item["normalized_value_yuan"] is not None:
            rows[year][item["metric_code"]] = _money(item["normalized_value_yuan"])
    for item in data["computed_metrics"]:
        if item["period"] in rows and item["computed_value"] is not None:
            rows[item["period"]][item["metric_code"]] = Decimal(item["computed_value"])
    return rows


def _spark(values):
    if len(values) < 2 or None in values:
        return ""
    lo, hi = min(values), max(values)
    coords = [(i * 100 / (len(values) - 1), 50 if hi == lo else 89 - 78 * float((v-lo)/(hi-lo)))
              for i, v in enumerate(values)]
    # Native HTML sanitization removes inline SVG. Both polygons share the same measured points.
    line = ", ".join(f"{x:.1f}% {y:.1f}%" for x, y in coords)
    edge = ", ".join(f"{x:.1f}% {y+8:.1f}%" for x, y in reversed(coords))
    return ('<span aria-hidden="true" class="spark">'
            f'<i style="clip-path:polygon({line}, {edge})"></i>'
            f'<i style="clip-path:polygon({line}, 100% 100%, 0 100%)"></i></span>')


def _scorecard(rows, years):
    cells = []
    for key, title, unit, change in [
        ("revenue", "营业收入", "亿元", "revenue_yoy"),
        ("net_profit", "净利润", "亿元", "net_profit_yoy"),
        ("operating_cash_flow", "经营现金流净额", "亿元", "operating_cash_flow_yoy"),
        ("ocf_to_net_profit", "净现比", "倍", None),
    ]:
        last = rows[years[-1]]
        trend = ""
        color = ""
        if change and last.get(change) is not None:
            delta = last[change]
            color = "pos" if delta > 0 else "neg" if delta < 0 else ""
            trend = f'同比 <b class="{color}">{delta:+.2f}%</b>'
        elif change is None:
            trend = "经营现金流净额 / 净利润"
        else:
            trend = "无可比同比"
        values = [rows[y].get(key) for y in years]
        chart = _spark(values) if all(b-a == 1 for a, b in zip(years, years[1:])) else ""
        cells.append(f'<div class="rr-stat {color}"><div>{title}<span class="rr-year-tag">{years[-1]}</span></div>'
                     f'<strong>{escape(_fmt(values[-1]))}</strong>'
                     f'<small>{unit}</small><div class="rr-change">{trend}</div>{chart}</div>')
    return '<div class="rr-stats">' + "".join(cells) + '</div>'


def _comparison(rows, years):
    """Grouped bars share one zero baseline, including losses and negative cash flow."""
    series = (("net_profit", "净利润"), ("operating_cash_flow", "经营现金流净额"))
    shown = years[-5:]
    values = [float(rows[y][k]) for k, _ in series for y in shown if k in rows[y]]
    if not values:
        return '<div class="rr-missing">所选年度没有可绘制的利润或现金流数据。</div>'
    lo, hi = min(0, *values), max(0, *values)
    scale = (hi - lo or 1) / 4
    power = 10 ** floor(log10(scale))
    step = next(n * power for n in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if n * power >= scale * (1 - 1e-12))
    bottom, top = floor(lo / step), ceil(hi / step)
    if bottom == top:
        top += 1
    span = (top - bottom) * step
    zero = -bottom * step * 100 / span
    grid = "".join(
        f'<div class="rr-line {"zero" if i == 0 else ""}" style="bottom:{(i-bottom)*100/(top-bottom):.3f}%">'
        f'<span>{i*step:,.5g}</span></div>' for i in range(bottom, top + 1))
    groups = []
    for year in shown:
        bars = []
        for key, label in series:
            raw = rows[year].get(key)
            height = float(raw or 0) * 100 / span
            tooltip = f"{year} 年 · {label} " + (_fmt(raw) + " 亿元" if raw is not None else "无可用数据")
            bars.append(f'<div class="rr-bar {key} {"loss" if height < 0 else ""}" '
                        f'style="bottom:{min(zero, zero + height):.3f}%;height:{abs(height):.3f}%" '
                        f'title="{escape(tooltip)}"><span>{escape(_fmt(raw, 1))}</span></div>')
        groups.append(f'<div class="rr-group">{"".join(bars)}<div class="rr-year">{year}</div></div>')
    period = "最近 5 个可用年度 · " if len(years) > 5 else ""
    return f"""<section class="rr-panel rr-plot">
        <div class="rr-heading">利润与现金流<span>{period}单位 / 亿元</span></div>
        <div class="rr-key"><i></i>净利润<i></i>经营现金流净额</div>
        <div class="rr-plot-scroll"><div class="rr-plot-box {'compact' if len(shown) <= 3 else ''}" style="min-width:{len(shown)*118+50}px">
        <div class="rr-chart">{grid}{"".join(groups)}</div></div></div></section>"""


def _signals(data, year):
    signals = [s for s in data["diagnostic_signals"] if s["periods"] and s["periods"][-1] == year]
    labels = {"profitability": "盈利", "cash_quality": "现金流", "divergence": "背离",
              "working_capital": "营运资本"}
    body = "".join(
        f'<li><span>{escape(s["title"])}</span><small>{labels.get(s["category"], "指标")}</small></li>'
        for s in signals)
    if not body:
        body = '<li>本期无已触发信号，请结合可用数据判断。</li>'
    return f"""<section class="rr-panel rr-notes"><div class="rr-heading">诊断信号<span>{year} 年 · {len(signals)} 项</span></div>
        <ul>{body}</ul><div class="rr-note">由指标规则触发，具体原因需回查年报。</div></section>"""


def _matrix(rows, years):
    metrics = (("revenue", "营业收入", ""), ("net_profit", "净利润", ""),
               ("operating_cash_flow", "经营现金流净额", ""), ("gross_margin", "毛利率", "%"),
               ("net_margin", "净利率", "%"), ("ocf_to_net_profit", "净现比", " 倍"),
               ("dso", "应收账款周转天数", " 天"), ("dio", "存货周转天数", " 天"),
               ("dpo", "应付账款周转天数", " 天"))
    lines = []
    for key, name, suffix in metrics:
        cells = "".join(f'<td>{escape(_fmt(rows[y][key]))}{suffix}</td>' if key in rows[y]
                        else '<td>—</td>' for y in years)
        lines.append(f'<tr><th scope="row">{name}</th>{cells}</tr>')
    header = "".join(f'<th scope="col">{y} 年</th>' for y in years)
    return f"""<section class="rr-panel rr-matrix"><div class="rr-heading">年度指标对比<span>金额单位 / 亿元</span></div>
        <div class="rr-overflow"><table><thead><tr><th>指标</th>{header}</tr></thead>
        <tbody>{"".join(lines)}</tbody></table></div>
        <div class="rr-note">— 表示缺少可用数据或不适用。原始金额、计算口径与来源见下方明细。</div></section>"""


def overview_html(data):
    resolved = data["request_resolved"]
    years = [int(y) for y in resolved.get("periods") or []]
    if not years or data["status"] not in {"completed", "partial"}:
        gaps = " ".join(g["message"] for g in data.get("coverage_gaps", []))
        return f'<div class="rr-warning">{escape(gaps or "没有可用的分析结果，请核对公司、期间和快照。")}</div>'
    rows = _series(data, years)
    unavailable = sorted(set(resolved.get("requested_periods", [])) - set(years))
    notes = []
    if unavailable:
        notes.append("、".join(map(str, unavailable)) + " 年报在所选快照和截止日内不可用，已排除。")
    changed = sorted({g["period"] for g in data["coverage_gaps"] if g.get("code") == "restatement_notice"})
    if changed:
        notes.append("、".join(map(str, changed)) + " 年存在与原报不同的比较列，采用后续披露值。")
    if data["status"] == "partial" and (not unavailable or any(
            g.get("code") not in {"excluded_report", "missing_report", "restatement_notice"}
            for g in data["coverage_gaps"])):
        notes.append("部分指标或归因缺少依据，详见未确认事项。")
    notice = f'<div class="rr-warning">{escape(" ".join(notes))}</div>' if notes else ""
    return ('<div class="rr-summary">' + _scorecard(rows, years) + (notice if unavailable else "") + '<div class="rr-split">'
            + _comparison(rows, years) + _signals(data, years[-1]) + '</div>'
            + ('' if unavailable else notice) + _matrix(rows, years) + '</div>')
