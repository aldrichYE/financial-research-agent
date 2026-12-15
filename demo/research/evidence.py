"""Render an AnalysisResult ledger as a single, replaceable Streamlit HTML block."""

from collections import defaultdict
from html import escape
from pathlib import PureWindowsPath
import re

from financial_report_rag.analysis.signals import CAVEAT
from financial_report_rag.facts.metric_registry import METRIC_LABELS


_STYLE = """
<style>
.report-evidence {
  --ink:#142e2b; --accent:#087564; --rule:#dfe6e2; --muted:#556d68;
  background:#fff; color:var(--ink); border:1px solid var(--rule); border-radius:12px;
  overflow:hidden; font:inherit; font-size:14px; line-height:1.6; font-variant-numeric:tabular-nums;
  overflow-wrap:anywhere;
}
.report-evidence details {margin:0; padding:0}
.report-evidence details + details, .report-evidence .ev-row + .ev-row {border-top:1px solid var(--rule)}
.report-evidence summary {
  display:flex; align-items:center; gap:12px; padding:13px 19px;
  cursor:pointer; list-style:none; font-size:14px; font-weight:600; color:var(--ink)
}
.report-evidence summary::-webkit-details-marker {display:none}
.report-evidence summary::after {
  content:""; flex:none; width:7px; height:7px;
  border-right:1.5px solid var(--muted); border-bottom:1.5px solid var(--muted);
  transform:rotate(45deg) translateY(-2px); margin-left:4px
}
.report-evidence details[open] > summary::after {transform:rotate(225deg) translateY(-2px)}
.report-evidence summary:hover, .report-evidence details[open] > summary {background:#f2f8f6; color:var(--accent)}
.report-evidence summary:focus-visible {outline:2px solid var(--accent); outline-offset:-3px}
.report-evidence .ev-count, .report-evidence .ev-page {
  margin-left:auto; color:var(--muted); font-size:12px; font-weight:500; flex:none
}
.report-evidence .ev-body {padding:0 19px; max-height:min(65vh,540px); overflow:auto}
.report-evidence .ev-row {
  display:grid; grid-template-columns:6.5em minmax(0,1fr) minmax(90px,20%);
  gap:8px 16px; align-items:baseline; padding:12px 0
}
.report-evidence .ev-year {color:var(--muted); font-size:13px}
.report-evidence .ev-cite {font-size:12px; color:var(--accent); text-align:right}
.report-evidence .ev-body .ev-cite summary {
  justify-content:flex-end; padding:0 3px; font-size:12px; color:var(--accent); gap:6px
}
.report-evidence .ev-number {display:flex; justify-content:space-between; gap:6px 14px; flex-wrap:wrap}
.report-evidence .ev-number b {font-weight:600}
.report-evidence .ev-note {font-size:13px; color:var(--muted); padding-top:4px}
.report-evidence .ev-tip {padding:12px 0; font-size:13px; color:var(--muted)}
.report-evidence .ev-body summary {font-weight:400; font-size:13px; padding:11px 4px}
.report-evidence .ev-source {color:var(--accent); font-weight:600; flex:none}
.report-evidence .ev-quote {
  padding:12px 14px; margin:8px 0 16px; white-space:pre-wrap;
  border-left:2px solid #85bcb1; background:#f7f9f8; font-size:13px; line-height:1.8
}
@media(max-width:760px) {
  .report-evidence summary {padding:13px; gap:8px}
  .report-evidence .ev-body {padding:0 12px}
  .report-evidence .ev-row {grid-template-columns:1fr 1.5fr; gap:4px 8px}
  .report-evidence .ev-row > div {grid-area:2 / 1 / 3 / -1}
  .report-evidence .ev-body summary {flex-wrap:wrap}
  .report-evidence .ev-page {flex-shrink:1}
}
</style>
"""

_LABELS = {
    **METRIC_LABELS,
    "receivables_turnover": "应收款项周转率",
    "inventory_turnover": "存货周转率",
    "payables_turnover": "应付款项周转率",
    "DSO": "应收款项周转天数（DSO）",
    "DIO": "存货周转天数（DIO）",
    "DPO": "应付款项周转天数（DPO）",
    "avg_balance_arithmetic": "期初期末平均余额",
    "profitability": "盈利能力",
    "cashflow_wc": "现金流与营运资本",
    "AND": "且",
}


def _text(value):
    return escape(str(value)) if value is not None else ""


def _label(text, labels):
    return re.sub(r"[A-Za-z_]+", lambda m: labels.get(m[0], m[0]), text)


def _group(title, count, content, empty):
    body = content or f'<div class="ev-tip">{empty}</div>'
    return (f'<details><summary>{title}<span class="ev-count">{count} 项</span></summary>'
            f'<div class="ev-body">{body}</div></details>')


def _row(years, content, citations):
    ids = dict.fromkeys(_text(c["ref_id"]) for c in citations)
    refs = " · ".join(ids)
    citation = (f'<details class="ev-cite"><summary>{len(ids)} 条资料</summary>{refs}</details>'
                if len(ids) > 3 else f'<span class="ev-cite">{refs}</span>')
    return f'<div class="ev-row"><span class="ev-year">{_text(years)}</span><div>{content}</div>{citation}</div>'


def _number(node):
    # Keep every digit supplied by the ledger, including trailing decimal zeroes.
    amount = _text(node["computed_value"])
    integer, dot, fraction = amount.partition(".")
    if re.fullmatch(r"-?\d{4,}", integer):
        amount = re.sub(r"(?<=\d)(?=(\d{3})+$)", ",", integer) + dot + fraction
    unit = _text(node.get("unit"))
    return amount + (" " if unit and unit != "%" else "") + unit


def _claim_html(claim, nodes, labels):
    kind = claim["kind"]
    years = ("–" if len(claim["periods"]) == 2 else "、").join(map(str, claim["periods"]))
    statement = claim["statement"]
    if kind == "unconfirmed":
        statement = re.sub(r"（[0-9a-f]{64}）", "", statement)
        statement = _label(statement, labels)
    if kind == "deterministic_signal":
        statement = statement.removesuffix(CAVEAT)
    content = _text(statement)
    inputs = [nodes[key] for key in claim["node_ids"] if key in nodes]
    if kind in ("disclosed_fact", "computed_metric") and len(inputs) == 1:
        node = inputs[0]
        label = _text(_label(node["label"], labels))
        if claim.get("company"):
            label = _text(claim["company"]) + " · " + label
        content = f'<div class="ev-number"><span>{label}</span><b>{_number(node)}</b></div>'
    if basis := claim.get("basis_spec"):
        label = _text(_label(basis, labels).replace("辅助项:", "辅助项 · "))
        content += f'<div class="ev-note" title="{_text(basis)}">{label}</div>'
    if kind == "deterministic_signal" and inputs:
        values = " · ".join(f'{_text(node["label"])} {_number(node)}' for node in inputs)
        content += f'<div class="ev-note">{values}</div>'
    return _row(years, content, claim["citations"])


def _notices(claims, labels):
    """Describe repeated limitations once while retaining each year's evidence numbers."""
    messages = defaultdict(list)
    for claim in claims:
        messages[claim["statement"]].append(claim)
    for message, rows in messages.items():
        if len(rows) == 1:
            yield _claim_html(rows[0], {}, labels)
            continue
        yield f'<div class="ev-tip">{_text(_label(message, labels))}</div>'
        for row in rows:
            years = "、".join(map(str, row["periods"]))
            yield _row(years, "相关依据", row["citations"])


def _reference_html(ref, facts):
    source = PureWindowsPath(str(ref.get("source") or "")).name
    pages = "、".join(map(str, ref.get("pages") or [ref.get("physical_page") or "—"]))
    if "dimensions" in ref:
        section = ref["section"]
        if section == "MD&A":
            section = "管理层讨论与分析"
        label = f'{ref["period"]} 年报 · {section}'
        description = " / ".join(_LABELS.get(dim, dim) for dim in ref["dimensions"])
        quote = ref["text"]
    else:
        fact = facts.get(ref.get("observation_id"), {})
        year = (fact.get("period_end") or "")[:4]
        label = " · ".join(filter(None, (fact.get("company"), f"{year} 年数据" if year else "",
                                           ref["table_title"], ref["row_label"])))
        description = f'原表列名　{ref["col_header"]}'
        if fact.get("unit"):
            description += f'　金额单位　{fact["unit"]}'
        quote = ref.get("quote") or ""
    return (f'<details><summary><span class="ev-source">{_text(ref["ref_id"])}</span>'
            f'<span>{_text(label)}</span><span class="ev-page">物理页 {_text(pages)}</span></summary>'
            f'<div class="ev-note">{_text(description)}</div><div class="ev-note">{_text(source)}</div>'
            f'<div class="ev-quote">{_text(quote)}</div></details>')


def evidence_html(data: dict) -> str:
    """Display only audited claims and their source material, without recalculation or script."""
    nodes = {n["node_id"]: n for n in data.get("dag_execution_receipt", {}).get("dag_nodes", [])}
    labels = {m["metric_code"]: m["label"] for m in data.get("computed_metrics", [])} | _LABELS
    grouped = defaultdict(list)
    for claim in data.get("audited_claims", []):
        grouped[claim["kind"]].append(claim)
    if not grouped:
        for gap in data.get("coverage_gaps", []):
            grouped["unconfirmed"].append(dict(kind="unconfirmed", statement=gap["message"],
                                               periods=[], node_ids=[], citations=[]))

    sections = []
    for kind, title, empty in (
        ("disclosed_fact", "披露事实", "暂无可核验的披露数据。"),
        ("computed_metric", "计算明细", "暂无可核验的计算结果。"),
        ("deterministic_signal", "诊断依据", "本次没有可展示的诊断信号。"),
        ("llm_inference", "模型归因与逐字引文",
         "未取得通过核验的归因引文。" if data.get("execution_mode") == "full_generation" else "本次未启用模型归因。"),
        ("unconfirmed", "未确认事项", "暂无未确认事项。"),
    ):
        claims = grouped[kind]
        content = ("".join(_notices(claims, labels)) if kind == "unconfirmed"
                   else "".join(_claim_html(c, nodes, labels) for c in claims))
        if claims and kind == "deterministic_signal":
            content += f'<div class="ev-tip">规则按未舍入的计算值判断。{_text(CAVEAT)}</div>'
        if claims and kind == "llm_inference":
            content = '<div class="ev-tip">年份对应引文所在的年报，文中可能涉及其他年度。</div>' + content
        sections.append(_group(title, len(claims), content, empty))

    facts = {f["observation_id"]: f for f in data.get("disclosed_facts", [])}
    refs = data.get("references", [])
    sources = "".join(_reference_html(ref, facts) for ref in refs)
    sections.append(_group("原始引用", len(refs), sources, "暂无可回查的资料。"))
    return _STYLE + '<div class="report-evidence">' + "".join(sections) + "</div>"
