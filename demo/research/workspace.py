"""Streamlit controls for the existing local and HTTP analysis entry points."""
from html import escape
import json

import httpx
import streamlit as st

from financial_report_rag.analysis import AnalysisEngine, AnalysisRequest, render_markdown
from financial_report_rag.analysis.templates.dupont_roe import TEMPLATE_ID as DUPONT
from financial_report_rag.analysis.templates.peer_comparison import TEMPLATE_ID as PEER
from financial_report_rag.analysis.templates.profitability_cashflow import TEMPLATE_ID

from .evidence import evidence_html
from .report import overview_html


TEMPLATES = {TEMPLATE_ID: "盈利能力与现金流质量", DUPONT: "杜邦 ROE 拆解", PEER: "多公司横向对比"}
EXAMPLES = {TEMPLATE_ID: "近三年盈利与现金流质量如何", DUPONT: "近三年杜邦 ROE 拆解",
            PEER: "所有覆盖公司近三年横向对比"}
MODES = {"calc_plus_evidence": "计算与取证", "calc_only": "仅计算", "full_generation": "模型归因 · 付费"}
SCOPES = {"consolidated": "合并", "parent": "母公司"}


def _short_name(name):
    return name.removesuffix("股份有限公司").removesuffix("有限责任公司")


def sidebar_brand():
    st.html("""<div class="desk-brand">
        <div>财报研究室<small>FINANCIAL RESEARCH</small></div></div>""")


def coverage_html(catalog, identity, via_api):
    if not identity:
        return '<div class="desk-source">数据源未连接</div>'

    def periods(years):
        if len(years) >= 3 and years[-1] - years[0] + 1 == len(years):
            return f"{years[0]} – {years[-1]}"
        return ", ".join(map(str, years))

    names = "".join(
        f'<div class="desk-company"><span>{escape(_short_name(name))}</span>'
        f'<span>{periods(years)}</span></div>'
        for name, years in list(catalog.items())[:5])
    total = sum(map(len, catalog.values()))
    source = "远程服务" if via_api else "本地知识库" if identity.get("is_managed_kb") else "本地索引"
    summary = f"{len(catalog)} 家公司 · {total} 份年报" if catalog else "服务已连接" if via_api else "索引已加载"
    more = f'<small>另有 {len(catalog)-5} 家公司</small>' if len(catalog) > 5 else ""
    return (f'<div class="desk-source"><div class="source-label"><i></i>{source}</div>'
            f'<div class="source-summary">{summary}</div>{names}{more}</div>')


def _filters(catalog, structured, ready, template):
    peer = template == PEER
    with st.container(key="analysis_filters"):
        # Keep the mode and action in stable slots when switching input types.
        fields, mode_col, action = st.columns([5.1, 1.43, 1.32], vertical_alignment="bottom")
        if structured:
            company_col, left, right, scope_col = fields.columns([1.85, 1, 1, 1.05])
            if peer:
                companies = company_col.multiselect("对比公司", list(catalog), default=list(catalog),
                                                    key="analysis_companies", format_func=_short_name)
                years = sorted({y for c in companies for y in catalog[c]})
            elif catalog:
                company = company_col.selectbox("公司", list(catalog), key="analysis_company",
                                                format_func=_short_name)
                companies, years = [company], catalog[company]
            else:
                name = company_col.text_input("公司", key="analysis_name", placeholder="公司全称或简称").strip()
                companies, years = [name] if name else [], []
            if years:
                start = left.selectbox("起始年", years, key="analysis_start")
                end = right.selectbox("结束年", years, index=len(years)-1, key="analysis_end")
            else:
                start = left.number_input("起始年", 1900, 2100, 2023, key="analysis_from")
                end = right.number_input("结束年", 1900, 2100, 2025, key="analysis_until")
            scope = scope_col.selectbox("报表口径", list(SCOPES), format_func=SCOPES.get,
                                        key="analysis_scope" if template == TEMPLATE_ID else "analysis_panel_scope")
            valid = len(companies) >= (2 if peer else 1) and start <= end < start + 30
            options = dict(template_id=template, companies=companies, periods=list(range(start, end + 1)),
                           statement_scope=scope)
        else:
            example = ("" if peer else _short_name(next(iter(catalog), "公司名"))) + EXAMPLES[template]
            query = fields.text_input("分析问题", key="analysis_query", placeholder="例如，" + example).strip()
            valid, options = bool(query), dict(query=query)
        if template == TEMPLATE_ID:
            mode = mode_col.selectbox("分析方式", list(MODES), format_func=MODES.get, key="analysis_mode")
        else:
            mode = "calc_only"
            mode_col.caption("仅计算 · 不调用模型")
            if structured:
                valid = valid and scope == "consolidated"
        run = action.button("运行深度分析", type="primary", width="stretch", key="run_analysis",
                            disabled=not ready or not valid)
        notice = st.empty()
        if structured and not (start <= end < start + 30):
            notice.warning("结束年不得早于起始年，最多选择 30 年。")
        elif structured and peer and len(companies) < 2:
            notice.warning("请至少选择两家公司。")
        elif template != TEMPLATE_ID:
            notice.caption("仅支持合并报表，ROE 采用归母口径。母公司报表缺少归母数据。")
        elif mode == "full_generation":
            notice.caption("点击运行将调用生成模型，可能产生费用。侧栏的只检索选项仅适用于财报问答。")
    return run, options, mode


def _execute(api, index_dir, options):
    if api:
        path = "/v1/analysis/query" if "query" in options else "/v1/analysis/run"
        return api("POST", path, **options)
    engine = AnalysisEngine(index_dir)
    if "query" in options:
        result = engine.run_query(**options)
    else:
        result = engine.run(AnalysisRequest(**options))
    return result.to_dict() if result else None


def _report(data, preview):
    resolved = data["request_resolved"]
    years = [int(y) for y in resolved.get("periods", [])]
    if years and data["status"] in {"completed", "partial"}:
        period = f"{years[0]}–{years[-1]}" if len(years) == years[-1] - years[0] + 1 and len(years) > 1 else "、".join(map(str, years))
        state = {"calc_only": "仅计算", "calc_plus_evidence": "离线取证", "full_generation": "模型归因"}[data["execution_mode"]]
        if preview:
            state = "仅计算预览"
        if data["execution_mode"] == "full_generation" and not any(
                c["kind"] == "llm_inference" for c in data["audited_claims"]):
            state = "无已核实的模型归因"
        if data["status"] == "partial":
            state += " · 部分可用"
        scope = SCOPES[resolved["statement_scope"]]
        cutoff = data.get("as_of_date")
        suffix = f" · 截至 {escape(cutoff)}" if cutoff else ""
        title = TEMPLATES[data["template_id"]]
        issuer = resolved.get("company") or "、".join(map(_short_name, resolved["companies"]))
        with st.container(key="report_heading", horizontal=True, vertical_alignment="center"):
            st.html(f'<div class="rr-issuer">{escape(issuer)} <em>{state}</em>'
                    f'<span>{title} · {period} 年 · {scope}口径{suffix}</span></div>')
            st.download_button("JSON", json.dumps(data, ensure_ascii=False, indent=2),
                               "analysis.json", "application/json", icon=":material/download:", on_click="ignore")
            st.download_button("Markdown", render_markdown(data), "analysis.md", "text/markdown",
                               icon=":material/download:", on_click="ignore")
        st.html(overview_html(data))
        st.html(f'<div class="rr-heading rr-details-title">证据与口径<span>快照 {escape(data["kb_version_id"] or "未指定")}</span></div>'
                + evidence_html(data))
    else:
        st.html(overview_html(data))


def render_analysis(api, index_dir, identity, version, cutoff, catalog, source_key):
    with st.container(key="analysis_title", horizontal=True, vertical_alignment="center"):
        template = st.segmented_control("分析模板", list(TEMPLATES), format_func=TEMPLATES.get,
                                        default=TEMPLATE_ID, required=True, key="analysis_template",
                                        label_visibility="collapsed")
        entry = st.segmented_control("录入方式", ["选择条件", "输入问题"], default="选择条件",
                                     required=True, key="analysis_input", label_visibility="collapsed")
    structured = entry == "选择条件"
    ready = bool(identity and (api or catalog))
    run, options, mode = _filters(catalog, structured, ready, template)
    version = version or (identity or {}).get("kb_version_id")
    options.update(execution_mode=mode, kb_version=version, as_of_date=cutoff)
    signature = (template, entry, source_key, (identity or {}).get("identity_id"), ready, json.dumps(options, sort_keys=True))
    state = st.session_state
    # The initial local preview never runs retrieval or generation, even on an API-enabled machine.
    preview = ("analysis_selection" not in state and not run and ready and not api and structured
               and mode == "calc_plus_evidence" and not cutoff and 0 < len(options["periods"]) <= 30)
    region = st.empty()
    if state.get("analysis_selection") != signature or run:
        region.empty()
        state["analysis_selection"] = signature
        state["analysis_result"] = None
        state["analysis_preview"] = False
        state["analysis_notice"] = ""
    # Use one replaceable region. A shorter report must not inherit the tail of an earlier render.
    if run or preview:
        try:
            request = dict(options, execution_mode="calc_only") if preview else options
            with st.spinner("正在核对财报与计算口径…"):
                data = _execute(api, index_dir, request)
            if data:
                state["analysis_result"] = data
                state["analysis_preview"] = preview
            else:
                state["analysis_notice"] = "未匹配年度分析。请说明公司和分析主题。"
        except (OSError, ValueError, httpx.HTTPError):
            state["analysis_notice"] = "本次分析未完成，请核对公司、年度、截止日及知识库版本。"
    data = state["analysis_result"]
    if not data:
        if state["analysis_notice"]:
            region.warning(state["analysis_notice"])
        elif not ready:
            region.info("深度分析需要已登记财务事实的知识库。可在侧栏切换数据源，或使用财报问答。")
        else:
            region.html('<div class="rr-empty">运行深度分析后，可查看年度趋势、诊断信号和原始证据。</div>')
        return
    with region.container(key="analysis_report"):
        _report(data, state["analysis_preview"])
