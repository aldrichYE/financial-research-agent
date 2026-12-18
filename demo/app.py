"""Streamlit 财报研究室。"""

from __future__ import annotations

import json
import os
import sys
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from ipaddress import ip_address
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode, urlsplit
from uuid import uuid4

import httpx

import streamlit as st
from streamlit import runtime


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DEMO_DIR = ROOT / "demo"
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from research.workspace import coverage_html, render_analysis, sidebar_brand  # noqa: E402
from financial_report_rag.analysis.engine import annual_catalog  # noqa: E402
from financial_report_rag.evaluation.feedback_loop import TRIAGE_CATEGORIES, FeedbackStore  # noqa: E402
from financial_report_rag.facts.query_plan import METRIC_LABELS  # noqa: E402
from financial_report_rag.governance.runtime import OpsRuntime  # noqa: E402
from financial_report_rag.generation.answer_service import FLASH_BASE_URL, answer_question, default_deepseek_model  # noqa: E402
from financial_report_rag.generation.llm_client import DEFAULT_MAX_TOKENS, OpenAIChatClient, OpenAIChatConfig  # noqa: E402
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase  # noqa: E402
from financial_report_rag.retrieval.index_identity import default_index_dir, read_index_identity  # noqa: E402
from financial_report_rag.retrieval.query_service import persist_query_record  # noqa: E402
from financial_report_rag.retrieval.routed_retriever import graph_receipt  # noqa: E402
from financial_report_rag.service.audit import AuditWriter  # noqa: E402
from financial_report_rag.service.context_mode import CONTEXT_MODES, ContextModeError, recap_session_findings  # noqa: E402
from financial_report_rag.service.memory_store import (  # noqa: E402
    BOOKMARK_PROGRESS, ProfileMemoryStore, SessionWorkingMemory, bookmark_source_fields,
    bookmark_verification_receipt, evaluate_bookmark, evaluate_findings, extract_memory_proposals,
    make_verified_finding, resolve_bookmark_snapshot, restore_bookmark_to_session, validate_constraints,
    validate_profile_id,
)
from financial_report_rag.service.session_store import SessionConflict, SessionStore, persist_session_turn  # noqa: E402


@dataclass(frozen=True)
class DemoConfig:
    """Cache the configured mode and selected index identity."""

    index_dir: str
    index_type: str = "flat"
    bm25_path: str = ""
    index_identity: str = ""
    retrieval_mode: str = "bm25"
    rerank_mode: str = "off"
    graph_mode: str = "off"
    graph_db_path: str | None = None


@st.cache_resource(show_spinner=False)
def load_retriever(config: DemoConfig):
    from financial_report_rag.retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig

    settings = RoutedRetrieverConfig(index_dir=config.index_dir, index_type=config.index_type,
                                     bm25_path=config.bm25_path, retrieval_mode=config.retrieval_mode,
                                     rerank_mode=config.rerank_mode, graph_mode=config.graph_mode,
                                     graph_db_path=config.graph_db_path)
    return RoutedRetriever(settings, base_dir=ROOT)


def render_index_identity(identity: dict) -> None:
    st.caption(f"所用索引：{identity['index_dir']}")
    st.caption(f"索引身份：{identity['identity_id']}")
    if identity.get("is_managed_kb"):
        st.caption(f"钉死版本：{identity['kb_version_id']} · 向量后端：{identity['vector_backend']}")
    if identity.get("index_mode") == "bm25":
        st.caption(f"索引模式：纯 BM25（零本地模型） · 片段：{identity['chunk_count']} · "
                   f"表格块：{identity['table_chunk_count']}")
    elif identity.get("backend") == "deterministic":
        st.caption(f"离线词项向量：{identity['model']} · {identity['dimension']} 维")
    elif identity.get("index_mode") == "hybrid":
        st.caption(f"云端 Embedding：{identity['model']} · {identity['dimension']} 维 · {identity['backend']}")
        st.caption(f"端点：{identity['endpoint_host']} · 文本版本：{identity['text_version']}")
    else:
        st.caption(f"索引登记的 Embedding：{identity['model']}（{identity['backend']}） · "
                   f"片段：{identity['chunk_count']} · 事实块：{identity['fact_chunk_count']}")
    with st.expander("索引登记与文件校验", expanded=False):
        st.json(identity)


def build_client(api_key: str, base_url: str, model: str, timeout: float, max_tokens: int) -> OpenAIChatClient:
    """构造 OpenAI-compatible 生成客户端。"""
    return OpenAIChatClient(
        OpenAIChatConfig(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=0.0,
            max_tokens=max_tokens,
            timeout=timeout, max_retries=0,
        )
    )


def sample_questions() -> dict[str, tuple[str, str]]:
    """提供可以一键填入的演示问题。"""
    return {
        "宽泛总览": ("auto", "分析一下比亚迪2024年的整体经营和财务表现"),
        "模糊反问": ("auto", "帮我查一下营收"),
        "单项事实": ("auto", "比亚迪2023年营收有多少？请按年报数字报到元。"),
        "确定性计算": ("auto", "长安汽车2024年研发人员数量比2023年增加多少人？同比增长率是多少？"),
        "跨公司对比": ("auto", "比亚迪和上汽集团2025年末总资产分别是多少元？请按合并口径对比。"),
        "原因分析": ("auto", "上汽2023年经营活动产生的现金流量净额为何同比增长？请把原文事实与推断分开。"),
        "越期拒答": ("auto", "长安汽车2026年一季度营业收入是多少？"),
    }


def resolve_source_path(source: str) -> Path:
    """把引用中的 source 路径解析到本地 PDF 文件。"""
    path = Path(source)
    if path.is_absolute():
        return path
    return ROOT / path


@st.cache_data(show_spinner=False)
def read_pdf_bytes(path_text: str) -> bytes:
    """读取 PDF 字节，供下载按钮复用。"""
    return Path(path_text).read_bytes()


def render_references(references: list[dict]) -> None:
    """展示结构化引用来源。"""
    if not references:
        st.info("本次没有可展示的引用。")
        return
    rows = []
    for ref in references:
        source = ref.get("source", "")
        rows.append(
            {
                "ref_id": ref.get("ref_id", ""),
                "source": Path(source).name if source else "",
                "pages": ",".join(str(page) for page in ref.get("pages") or []),
                "score": round(float(ref.get("score", 0.0)), 4),
                "chunk_id": ref.get("chunk_id", ""),
            }
        )
    st.dataframe(rows, width="stretch", hide_index=True)


def render_pdf_downloads(references: list[dict], key_prefix: str = "pdf") -> None:
    """为引用到的 PDF 提供下载按钮。"""
    sources: dict[str, Path] = {}
    for ref in references:
        source = str(ref.get("source") or "")
        if not source:
            continue
        source_path = resolve_source_path(source)
        sources[source] = source_path

    if not sources:
        st.info("本次没有可下载的 PDF 来源。")
        return

    st.caption("点击页码打开原 PDF，可另行下载完整报告。")
    columns = st.columns(2)
    for index, (source, source_path) in enumerate(sources.items()):
        column = columns[index % 2]
        file_name = source_path.name
        pages = sorted(
            {
                page
                for ref in references
                if str(ref.get("source") or "") == source
                for page in (ref.get("pages") or [])
                if isinstance(page, int) and page > 0
            }
        )
        page_text = ",".join(str(page) for page in pages) if pages else "-"
        with column:
            st.markdown(f"**{file_name}**")
            st.caption(f"引用页码：{page_text}")
            if source_path.is_file() and source_path.suffix.lower() == ".pdf":
                pdf = read_pdf_bytes(str(source_path))
                if pages and runtime.exists():
                    # The same bytes are available inline as browser PDF media.
                    # The download widget serves an attachment and cannot jump to a page.
                    media_url = runtime.get_instance().media_file_mgr.add(
                        pdf, "application/pdf", f"{key_prefix}_preview_{index}"
                    )
                    base = st.get_option("server.baseUrlPath").strip("/")
                    url = "/".join(part for part in (base, media_url.lstrip("/")) if part)
                    for page in pages:
                        st.link_button(f"打开原 PDF · 物理第 {page} 页", f"/{url}#page={page}")
                st.download_button(
                    label="下载 PDF",
                    data=pdf,
                    file_name=file_name,
                    mime="application/pdf",
                    key=f"{key_prefix}_download_{index}_{file_name}",
                    on_click="ignore",
                    width="stretch",
                )
            else:
                st.warning(f"本地文件不存在：{source_path}")


def render_status_cards(items: list[tuple[str, str | int]]) -> None:
    """展示问答检索状态。"""
    columns = st.columns(len(items))
    for column, (label, value) in zip(columns, items):
        with column:
            st.markdown(
                f"""
                <div class="status-card">
                    <span>{label}</span>
                    <strong>{value}</strong>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_contexts(formatted) -> None:
    """逐条展示进入 LLM 的证据块。"""
    for context in formatted.contexts:
        source_name = Path(context.source).name if context.source else ""
        pages = ",".join(str(page) for page in context.pages) if context.pages else "-"
        title = f"资料{context.index} | {source_name} | pages={pages} | score={context.score:.4f}"
        with st.expander(title, expanded=context.index <= 2):
            st.caption(f"chunk_id: {context.chunk_id}")
            st.write(context.text)


def retrieval_run_record(result: dict) -> dict:
    """Export only retrieval evidence and per-query usage, without credentials."""
    if result.get("query_record") is not None:
        return {**result["query_record"],
                "runtime": {"pid": os.getpid(), "entrypoint": str(Path(__file__).resolve()),
                            "working_directory": str(Path.cwd())},
                "trace_scope": "evidence_pipeline_before_optional_generation"}
    formatted = result["formatted"]
    return {"index_identity": result["index_identity"], "query": result["query"],
            "question_type": result["question_type"], "context": formatted.text,
            "references": formatted.references, "token_count": formatted.token_count,
            "skipped": formatted.skipped, "embedding_usage": result["embedding_usage"],
            "elapsed_seconds": result["elapsed_seconds"],
            "retrieval_trace": result.get("retrieval_trace", {}),
            "context_trace": getattr(formatted, "trace", {}),
            "runtime": {"pid": os.getpid(), "entrypoint": str(Path(__file__).resolve()),
                        "working_directory": str(Path.cwd())}}


def render_graph_paths(receipt) -> None:
    if not receipt or not receipt.get("paths"):
        return
    st.markdown("**图谱多跳路径**")
    triggers = "、".join(receipt["triggers"])
    st.caption(f"状态 {receipt['status']} · 触发 {triggers} · 最远 {receipt['hops_traversed']} 跳")
    for path in receipt["paths"]:
        st.text(path["path_summary"])


def render_pipeline_trace(trace: dict) -> None:
    if not trace:
        return
    with st.expander("十阶段 Trace（prepare → judge）"):
        st.caption(f"Run ID：{trace['run_id']}")
        st.table([{"阶段": node["stage"], "状态": node["status"], "版本": node["version"],
                   "毫秒": node["elapsed_ms"], "候选变化":
                       f"{node['candidate_delta']['before_count']} → {node['candidate_delta']['after_count']}"}
                  for node in trace["stages"]])
        stages = {node["stage"]: node for node in trace["stages"]}
        route = stages["route"]["output"]
        prepare = stages["prepare"]["output"]
        if governance := prepare.get("governance"):
            st.markdown("**财报版本与披露时点**")
            st.json(governance, expanded=False)
        render_memory_audit(prepare)
        render_graph_paths(trace.get("graph_retrieval"))
        st.markdown("**内容分流 · 检索算法 · 过滤策略**")
        st.json({key: route[key] for key in ("content_channels", "algorithms", "filter_policy")}, expanded=False)
        if route["filter_policy"]["general"]["enabled"]:
            st.markdown("**主改写 · 子查询 · 同义扩展**")
            st.json(stages["rewrite"]["output"], expanded=False)
            st.markdown("**定向与通用召回**")
            st.json({key: stages["retrieval"]["output"][key] for key in ("by_filter", "filter_delta")}, expanded=False)
            st.markdown("**财务证据保全**")
            diagnostics = stages["truncation"]["output"]
            st.json({"保全": diagnostics["trims"], "跳过": diagnostics["skipped"],
                     "结构守卫": stages["boundary"]["output"]["structural_rejections"]}, expanded=False)
        if stages["rerank"]["version"] == "rerank.dashscope.v2":
            st.markdown("**云端精排与用量**")
            st.json({**stages["rerank"]["output"], "candidate_delta": stages["rerank"]["candidate_delta"]}, expanded=False)
        st.json(trace, expanded=False)
        st.download_button("下载十阶段 Trace", data=json.dumps(trace, ensure_ascii=False, indent=2),
                           file_name=f"pipeline-trace-{trace['run_id']}.json", mime="application/json")


def render_agent_loop(trace):
    loop = (trace or {}).get("agent_loop") or {}
    if not loop.get("triggered"):
        return
    with st.expander(f"受控补检过程（Round 1 → Round {len(loop['rounds'])}）"):
        st.json(loop["gap_triage"], expanded=False)
        for item in loop["rounds"]:
            change = " → ".join(status for status in (item["before_status"], item["after_status"]) if status)
            st.markdown(f"**Round {item['round_index']} · {change or '未签发'}**")
            if item["followup_queries"]:
                st.json({"补检查询": item["followup_queries"], "新增证据块": item["added_chunk_ids"],
                         "采用结果": item.get("accepted", False), "错误": item.get("error")}, expanded=False)
        st.caption(f"停止原因：{loop['stop_reason']} · 补检 {loop['steps_executed']} 步")
        st.json(loop["totals"], expanded=False)


def _fill_question(question, question_type="auto"):
    st.session_state["query"] = question
    st.session_state["question_type"] = question_type


def render_query_guidance(result):
    clarification = result.get("clarification") or {}
    broad = result.get("broad_query")
    if clarification.get("needed"):
        st.info("问题缺少关键细节，请补充后再查")
        st.markdown(clarification["prompt"])
        suggestions = clarification["suggested_queries"]
    elif broad:
        labels = {
            "broad_profitability": "业绩与盈利", "broad_cashflow_balance": "现金流与资产负债",
            "broad_business_mda": "主营业务与研发", "broad_risk_outlook": "风险与展望",
        }
        dimensions = dict.fromkeys(labels[sub["purpose"]] for sub in broad["expanded_subqueries"])
        with st.expander("总览检索范围"):
            if dimensions:
                st.write("检索维度：" + "、".join(dimensions))
            for company, periods in broad["report_periods"].items():
                st.write(f"{company} · {'、'.join(periods)}")
            for note in [*broad["assumed_defaults"], broad["coverage_note"]]:
                if note:
                    st.caption(note)
        suggestions = result.get("follow_up_suggestions", [])
    else:
        suggestions = []
        for note in result.get("assumed_defaults", []):
            st.caption(note)
    if follow := result.get("follow_up"):
        st.caption(follow["prompt"])
        suggestions = result["follow_up_suggestions"]
    if suggestions:
        st.caption("点击填入问题，再开始问答")
        for index, query in enumerate(suggestions):
            label = f"{index+1}. {follow['options'][index]['label']}" if follow else query
            st.button(label, key=f"query-suggestion-{result['run_id']}-{index}",
                      on_click=_fill_question, args=(query,))
    return bool(clarification.get("needed"))


def render_pre_generation_eval(result: dict) -> None:
    receipt = result.get("pre_generation_eval") or {}
    trace = result.get("pipeline_trace") or result.get("pipeline_trace_summary") or {}
    threshold = result.get("dynamic_threshold") or trace.get("dynamic_threshold")
    parts = []
    grades = {"sufficient": "证据充足", "ambiguous": "证据有缺口", "insufficient": "证据不足"}
    if receipt:
        parts.append("生成前检查 · " + grades[receipt["grade"]])
        if receipt.get("corrective_improved"):
            parts.append("已补充证据 · " + grades[receipt["after_grade"]])
        elif receipt.get("corrective_attempted"):
            parts.append("补检未改善")
        elif receipt.get("action") == "corrective_retrieve":
            parts.append("未执行补检")
    if threshold:
        parts.append(f"阈值剔除 {threshold['dropped_count']} 个候选")
    if parts:
        st.caption(" · ".join(parts))


def render_result(result: dict) -> None:
    """渲染一次问答结果。"""
    render_proposal_receipt(result)
    if result.get("index_identity"):
        with st.expander("本次问答的数据源"):
            render_index_identity(result["index_identity"])
    if result.get("rollout_bucket") in {"stable", "canary", "pinned"}:
        st.caption(f"灰度分流 · {result['rollout_bucket']}")
    render_pipeline_trace(result.get("pipeline_trace"))
    render_agent_loop(result.get("pipeline_trace"))
    render_pre_generation_eval(result)
    if not (result.get("clarification") or {}).get("needed"):
        _render_local_answer(result)
    render_query_guidance(result)


def _render_local_answer(result: dict) -> None:
    if result.get("recap") is not None:
        render_recap(result["recap"])
        return
    if result.get("memory_constraint_updates") and result.get("formatted") is None and not result.get("error"):
        st.markdown(result["answer"])
        return
    if result.get("fact_layer") is not None and result.get("formatted") is None:
        st.caption("回答状态：" + result["status"])
        st.markdown(result["answer"])
        render_financial_sources(result["fact_layer"])
        render_references(result["references"])
        render_pdf_downloads(result["references"])
        return
    if result.get("formatted") is None:
        st.error(result["answer"])
        if (detail := (result.get("error") or {}).get("detail")):
            st.caption(detail)
        return
    coverage = result.get("coverage", {})
    if coverage.get("allow_context") is False:
        st.warning(coverage["message"])
    else:
        st.success(f"检索完成：策略 `{result['strategy']}`，进入上下文资料 {len(result['formatted'].contexts)} 条。")
    render_status_cards(
        [
            ("问题类型", result["question_type"]),
            ("最终证据数", len(result["formatted"].contexts)),
            ("候选证据数", result["candidate_count"]),
            ("Prompt 字数", sum(len(m["content"]) for m in result["messages"])),
        ]
    )

    answer_tab, evidence_tab, prompt_tab = st.tabs(["回答与引用", "召回证据", "完整 Prompt"])
    with answer_tab:
        answer_col, reference_col = st.columns([1.15, 1])
        with answer_col:
            st.subheader("回答")
            if result.get("status"):
                st.caption("回答状态：" + result["status"])
            st.markdown(result["answer"])
            if result.get("fact_layer") is not None:
                render_financial_sources(result["fact_layer"])
        with reference_col:
            st.subheader("引用来源")
            render_references(result["references"])
            st.subheader("原 PDF")
            render_pdf_downloads(result["references"])

    with evidence_tab:
        st.subheader("上下文证据")
        render_contexts(result["formatted"])
        if result["formatted"].token_count is not None:
            st.caption(f"完整上下文 token 数：{result['formatted'].token_count}")
        if result["formatted"].skipped:
            with st.expander("未纳入上下文的证据及原因"):
                st.json(result["formatted"].skipped)

    with prompt_tab:
        st.subheader("完整 Prompt")
        st.json(result["messages"])

    record = result.get("run_record")
    if record is not None:
        with st.expander("本次检索运行记录（含用量与完整上下文）", expanded=False):
            # Full stage snapshots remain in the download/journal. Rendering
            # hundreds of complete chunks as a JSON tree can stall Streamlit.
            st.json({key: value for key, value in record.items()
                     if key not in {"retrieval_trace", "context_trace"}})
            if result.get("record_path"):
                st.caption(f"本次完整证据流已保存：{result['record_path']}")
            st.download_button("下载本次检索记录", data=json.dumps(record, ensure_ascii=False, indent=2),
                               file_name="financial_rag_retrieval_record.json", mime="application/json")


def render_financial_sources(layer):
    rows = [
        {"公司": row["company"], "科目": row["metric_label_raw"], "口径": row["statement_scope"],
         "报告期间": row["period_end"], "原值": row["raw_value"], "原单位": row["unit"],
         "归一化（元）": row["normalized_value_yuan"], "表格": row["table_title"],
         "列标题": row["col_header"], "物理页": row["physical_page"]}
        for row in layer["observations_used"]
    ]
    if rows:
        st.subheader("结构化财务来源")
        st.dataframe(rows, width="stretch", hide_index=True)


_FEEDBACK_LABELS = {
    "knowledge_gap": "知识缺口", "wrong_answer": "错答", "data_error": "数据错误", "analysis_bias": "分析偏差",
    "product_request": "产品建议", "bug": "功能故障", "ux_issue": "体验问题", "invalid": "无效反馈",
}


def render_feedback(result, api=None):
    if (api is None and not result.get("record_path")) or not result.get("run_id"):
        return
    run_id = result["run_id"]
    with st.expander("反馈与闭环登记"):
        with st.form(key=f"feedback_{run_id}", clear_on_submit=True):
            rating = st.radio("本次回答", ["positive", "negative"],
                              format_func=lambda value: "👍 有帮助" if value == "positive" else "👎 有问题",
                              horizontal=True)
            category = st.selectbox("分诊类别", TRIAGE_CATEGORIES, format_func=_FEEDBACK_LABELS.__getitem__)
            comment = st.text_area("备注（可选）")
            submitted = st.form_submit_button("提交反馈")
        if submitted:
            store = FeedbackStore(os.environ.get("FINANCIAL_RAG_FEEDBACK_DIR", str(ROOT / "work/feedback")))
            try:
                if api is not None:
                    item = api("POST", "/v1/feedback", run_id=run_id, rating=rating, category=category, comment=comment)
                else:
                    item = store.submit(trace_path=result["record_path"], run_id=run_id,
                                        rating=rating, category=category, comment=comment)
            except (OSError, ValueError, KeyError, TypeError, httpx.HTTPError):
                st.error("反馈登记失败，请检查运行记录与反馈目录。")
            else:
                st.success(f"反馈已登记 {item['feedback_id']}，关联 Run ID {run_id}。")


def show_actual_mode(slot, record: dict) -> None:
    mode = record.get("retrieval_mode_actual")
    if mode == "bm25_fallback":
        slot.warning(f"实际检索模式：{mode}。{record['fallback_reason']}")
    elif not mode and record.get("retrieval_mode_requested") in {"dense", "hybrid"}:
        error = record.get("error") or {}
        slot.error(f"检索失败（{record['retrieval_mode_requested']}）：{error.get('detail') or '向量检索不可用'}")
    else:
        slot.caption(f"实际检索模式：{mode or '检索失败'}")
    rerank = (record.get("retrieval_trace") or {}).get("cloud_rerank", {})
    if rerank.get("status") == "fallback":
        slot.warning(f"实际检索模式：{mode}。语义精排已降级：{rerank['reason']}")
    elif rerank.get("status") == "completed":
        tokens = rerank.get("total_tokens")
        st.caption(f"语义精排：{rerank['model']} · Token：{tokens if tokens is not None else '未返回'}")
    if record.get("index_identity", {}).get("index_mode") == "hybrid":
        usage = record.get("embedding_usage") or {}
        if "request_count" in usage:
            tokens = usage.get("prompt_eval_count")
            if usage["request_count"] == 0:
                tokens = 0
            attempts = sum(r.get("attempts", 1) for r in usage.get("requests", []))
            st.caption(f"本次云端 Embedding 请求：{usage['request_count']} 批 / {attempts} 次尝试 · "
                       f"输入 Token：{tokens if tokens is not None else '未返回'}")


def _kb_action(action, *args, **kwargs):
    try:
        result = action(*args, **kwargs)
    except (OSError, ValueError) as exc:
        st.error(str(exc))
        return
    st.session_state["kb_action_result"] = result
    st.rerun()


def _submit_kb_pdf(kb, upload, version, filing_date, previous, candidate_only=False):
    if upload is None:
        st.warning("请先上传财报 PDF。")
        return
    try:
        with TemporaryDirectory(prefix="financial-kb-upload-") as directory:
            path = Path(directory) / Path(upload.name).name
            path.write_bytes(upload.getbuffer())
            if previous:
                _kb_action(kb.correct, path, supersedes_doc_id=previous,
                           filing_date=filing_date, report_version=version, candidate_only=candidate_only)
            else:
                _kb_action(kb.add_batch, [path], filing_date=filing_date, candidate_only=candidate_only,
                           session_id=st.session_state.get("session_selector_local"))
    except OSError as exc:
        st.error(str(exc))


def _batch_form(*, kb=None, api=None, suffix="local"):
    with st.form("kb_batch"):
        uploads = st.file_uploader("新增财报 PDF（可多选）", type=["pdf"], accept_multiple_files=True)
        manifest = st.text_area("按文件名覆盖元数据（可选 JSON）", placeholder=(
            '{"报告.pdf":{"company_override":"示例股份有限公司","report_period_override":"2025",'
            '"aliases_override":["示例"],"filing_date":"2026-04-01"}}'))
        skip = st.checkbox("跳过无效文件")
        candidate = st.checkbox("仅准备候选快照", key="batch_candidate")
        if st.form_submit_button("批量入库"):
            try:
                if not uploads:
                    st.warning("请先上传 PDF。")
                    return
                options = {"manifest": json.loads(manifest or "{}"), "skip_invalid": skip,
                           "candidate_only": candidate, "session_id": st.session_state.get(f"session_selector_{suffix}")}
                if api:
                    files = [("files", (upload.name, upload.getvalue(), "application/pdf")) for upload in uploads]
                    data = {k: v for k, v in options.items() if v is not None}
                    data["manifest"] = manifest or "{}"
                    receipt = api("POST", "/v1/kb/documents/batch", files=files, data=data)
                    st.session_state[f"batch_job_{suffix}"] = receipt["job_id"]
                else:
                    with TemporaryDirectory(prefix="financial-kb-batch-") as folder:
                        paths = []
                        for index, upload in enumerate(uploads):
                            path = Path(folder) / str(index) / Path(upload.name).name
                            path.parent.mkdir()
                            path.write_bytes(upload.getbuffer())
                            paths.append(path)
                        _kb_action(kb.add_batch, paths, **options)
            except (ValueError, OSError, httpx.HTTPError) as error:
                st.error(str(error))
    if api and (job := st.session_state.get(f"batch_job_{suffix}")):
        st.button("刷新入库任务")
        st.json(api("GET", f"/v1/kb/jobs/{job}"))


def render_kb_management(kb):
    receipt = st.session_state.pop("kb_action_result", None)
    if receipt:
        if receipt.get("results"):
            st.dataframe(receipt["results"])
        status = receipt.get("status")
        if status == "failed":
            st.error(f"入库任务失败。{receipt.get('error')} · {receipt['job_id']}")
        elif status == "noop_duplicate":
            st.info(f"noop_duplicate · 已登记 {receipt['doc_id']} · 当前版本 {receipt['kb_version_id']}")
        elif status == "prepared":
            st.success(f"已准备候选 {receipt['kb_version_id']}")
        else:
            st.success(f"当前生效版本 {receipt['kb_version_id']}")
    catalog = kb.status()
    current = catalog["current"]
    if current is None:
        st.info("在侧边栏填写受管 KB 根目录。可用 manage_kb.py init 初始化或导入现有索引。")
        return
    st.caption(f"生效版本 {current['kb_version_id']} · {current['vector_backend']}")
    versions = kb.versions()
    documents = catalog["documents"]
    active = {doc["doc_id"]: doc["document_title"] or doc["doc_id"]
              for doc in documents if doc["status"] == "active"}
    st.subheader("文档台账")
    st.dataframe([{key: doc.get(key) for key in ("doc_id", "company", "report_year", "report_version",
                                                "filing_date", "status", "deprecation_reason")} for doc in documents],
                 hide_index=True)
    st.subheader("上传报告")
    _batch_form(kb=kb)
    operation = st.radio("单份报告操作", ["新增", "更正 / 重述"], key="kb_upload_operation", horizontal=True)
    with st.form("kb_add_report"):
        upload = st.file_uploader("上传 PDF", type=["pdf"], key="kb_upload")
        date = st.text_input("披露日期（YYYY-MM-DD）", key="kb_filing_date").strip() or None
        prior, version = None, "original"
        if operation == "更正 / 重述" and active:
            prior = st.selectbox("被更正报告", list(active), format_func=lambda doc_id: active[doc_id], key="kb_supersedes")
            version = st.selectbox("报告版本", ["restated", "revised", "corrected"], key="kb_report_version")
        prepare_only = st.checkbox("仅准备候选快照", key="kb_candidate_only")
        if st.form_submit_button("提交入库", disabled=operation != "新增" and prior is None):
            _submit_kb_pdf(kb, upload, version, date, prior, prepare_only)
    if active:
        with st.form("kb_deprecate"):
            document = st.selectbox("停用文档", list(active), format_func=lambda doc_id: active[doc_id], key="kb_deprecate_doc")
            reason = st.text_input("停用原因")
            candidate_only = st.checkbox("仅准备停用候选", key="kb_deprecate_candidate")
            if st.form_submit_button("提交停用"):
                _kb_action(kb.deprecate, document, reason=reason, candidate_only=candidate_only)
    st.subheader("版本历史")
    st.dataframe(versions, hide_index=True)
    historical = [row["kb_version_id"] for row in versions if not row["current"] and not row.get("candidate_only")]
    if historical:
        selected = st.selectbox("回滚到历史快照", historical, key="kb_rollback_version")
        if st.button("回滚并生效", key="kb_rollback"):
            _kb_action(kb.rollback, selected)
    st.subheader("入库任务")
    st.dataframe([{key: row.get(key) for key in ("job_id", "operation", "status", "failed_phase",
                                               "updated_at", "error")} for row in catalog["jobs"]], hide_index=True)
    pending = [row["job_id"] for row in catalog["jobs"] if row["status"] not in {"published", "noop_duplicate", "prepared"}]
    if pending:
        job_id = st.selectbox("待恢复任务", pending, key="kb_resume_job")
        if st.button("恢复入库", key="kb_resume"):
            _kb_action(kb.resume, job_id)
    _render_kb_diff(kb=kb, versions=versions)


def _render_kb_diff(*, kb=None, api=None, versions=None):
    st.subheader("版本与重述比对")
    version_ids = [row["kb_version_id"] for row in (versions or [])]
    mode = st.radio(
        "比对模式",
        ["restatement_scan", "snapshot_diff"],
        format_func=lambda item: "单快照重述扫描" if item == "restatement_scan" else "跨快照版本比对",
        horizontal=True,
        key="kb_diff_mode",
    )
    base_version, target_version = None, (version_ids[0] if version_ids else None)
    if version_ids:
        if mode == "snapshot_diff":
            col_base, col_target = st.columns(2)
            base_version = col_base.selectbox(
                "基线快照", version_ids, index=min(1, len(version_ids) - 1), key="kb_diff_base",
            )
            target_version = col_target.selectbox("目标快照", version_ids, index=0, key="kb_diff_target")
        else:
            target_version = st.selectbox("扫描快照", version_ids, index=0, key="kb_diff_scan_target")
    with_analysis = st.checkbox("附带阶段二抗幻觉语义研判（需配置模型密钥，离线可勾选 dry-run）", key="kb_diff_analysis")
    dry_run = st.checkbox("阶段二 dry-run（只检索原文不调模型）", value=True, key="kb_diff_dry_run")
    if st.button("执行双阶段比对", key="kb_diff_run", disabled=not version_ids):
        try:
            if api is not None:
                payload = {"mode": mode, "target_kb_version": target_version,
                           "with_analysis": with_analysis, "dry_run": dry_run}
                if mode == "snapshot_diff":
                    payload["base_kb_version"] = base_version
                diff_result = api("POST", "/v1/kb/diff", **payload)
            elif mode == "restatement_scan":
                from financial_report_rag.facts.version_diff import scan_snapshot_restatements
                diff_result = scan_snapshot_restatements(
                    kb.root, kb_version=target_version, with_analysis=with_analysis, dry_run=dry_run,
                )
            else:
                from financial_report_rag.facts.version_diff import diff_kb_snapshots
                diff_result = diff_kb_snapshots(
                    kb.root, base_kb_version=base_version, target_kb_version=target_version,
                    with_analysis=with_analysis, dry_run=dry_run,
                )
            st.session_state["kb_diff_result"] = diff_result
        except (ValueError, OSError, sqlite3.Error, httpx.HTTPError) as exc:
            st.error(f"版本比对失败：{exc}")
    diff_result = st.session_state.get("kb_diff_result")
    if not diff_result:
        return
    summary = diff_result.get("summary") or {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("数值变动", summary.get("modified", 0))
    c2.metric("新增观测", summary.get("added", 0))
    c3.metric("移除观测", summary.get("removed", 0))
    c4.metric("未变动", summary.get("unchanged", 0))
    rows = [
        {
            "公司": item["company"],
            "指标": item["metric_label"],
            "年份": item["period_year"],
            "口径": item["statement_scope_label"],
            "变更类型": item["change_type"],
            "基期(元)": (item["base"] or {}).get("normalized_value_yuan"),
            "目标(元)": (item["target"] or {}).get("normalized_value_yuan"),
            "差值(元)": item.get("delta_yuan"),
            "变动幅度": f"{item['pct_change']}%" if item.get("pct_change") is not None else (
                item.get("pct_change_unavailable_reason") or "—"),
            "目标页码": (item["target"] or {}).get("physical_page"),
        }
        for item in diff_result.get("diff_items", [])
    ]
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.info("所选范围内未发现财务指标变动。")
    analysis = diff_result.get("semantic_analysis")
    if analysis:
        st.caption(f"阶段二语义研判状态：{analysis.get('status')} · 模型调用次数：{analysis.get('generation_requests', 0)}")
        if analysis.get("executive_summary"):
            st.write(analysis["executive_summary"])
        for assessment in analysis.get("item_assessments", []):
            st.markdown(f"- **{assessment['diff_id']}**（`{assessment['cause_status']}`）：{assessment['explanation']}")
            for cite in assessment.get("verified_citations", []):
                st.caption(f"  [{cite['ref_id']}] {cite['doc_id']} 第{cite['pages']}页：「{cite['quote']}」")


class APIRequestError(ValueError):
    def __init__(self, status_code, message="API 请求未成功"):
        super().__init__(message)
        self.status_code = status_code


def _api_client(service_url, token, timeout):
    url = urlsplit(service_url)
    if (url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password
            or url.query or url.fragment):
        raise ValueError("API 服务地址须为无凭据的 HTTP(S) URL。")
    try:
        local = ip_address(url.hostname).is_loopback
    except ValueError:
        local = url.hostname.lower() == "localhost"
    if token and url.scheme != "https" and not local:
        raise ValueError("携带 Token 的远端服务需要 HTTPS。")

    def request(method, path, **body):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        with httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False) as client:
            response = client.request(method, service_url.rstrip("/") + path, headers=headers, **(body if "files" in body else {"json": body or None}))
            if not response.is_success:
                if response.status_code == 503 and path == "/v1/qa":
                    try:
                        error = response.json()
                    except ValueError:
                        error = None
                    if isinstance(error, dict) and error.get("code") == "graph_unavailable":
                        raise APIRequestError(503, "当前索引的财报知识图谱不可用。")
                message = "API 问答失败，请检查服务和请求参数。" if path == "/v1/qa" else "API 请求未成功"
                raise APIRequestError(response.status_code, message)
            return response.json() if response.content else None

    return request


def _set_implicit_mode(suffix):
    if not st.session_state.get(f"context_mode_explicit_{suffix}"):
        st.session_state[f"context_mode_{suffix}"] = (
            "session_working" if st.session_state.get(f"session_selector_{suffix}") else "stateless")


def _mark_context_mode_explicit(suffix):
    st.session_state[f"context_mode_explicit_{suffix}"] = True


def _render_session_panel(api=None, api_key="", *, context_mode="stateless"):
    path = Path(os.getenv("FINANCIAL_RAG_SESSION_DB", str(ROOT / "work/service/sessions.sqlite")))
    store = SessionStore(path) if api is None and path.is_file() else None
    suffix = api_key if api is not None else "local"
    if api is None:
        sessions = store.list_sessions() if store is not None else []
    else:
        sessions = api("GET", "/v1/sessions")
    title_counts = Counter(item["title"] for item in sessions)
    names = {item["session_id"]: (f"{item['title']} · {item['session_id'][:8]}"
                                  if title_counts[item["title"]] > 1 else item["title"])
             for item in sessions}
    with st.expander("多轮会话", expanded=context_mode != "stateless", icon=":material/forum:"):
        label = "当前会话"
        session_id = st.selectbox(label, [None, *names], key=f"session_selector_{suffix}",
                                  format_func=lambda key: names.get(key, "单次问答"),
                                  on_change=_set_implicit_mode, args=(suffix,))
        if st.button("新建会话", key="new_session"):
            if api is None:
                store = store or SessionStore(path)
                new = store.create_session()
            else:
                new = api("POST", "/v1/sessions", title="新会话")
            st.session_state[f"pending_session_{suffix}"] = new["session_id"]
            st.rerun()
        if session_id is not None and st.button("清空会话", key="clear_session"):
            if api is None:
                store.delete_session(session_id)
            else:
                api("DELETE", f"/v1/sessions/{session_id}")
            st.session_state[f"pending_session_{suffix}"] = None
            st.rerun()
        if context_mode == "stateless" or session_id is None:
            return store, None
        session = store.get_session(session_id) if api is None else api("GET", f"/v1/sessions/{session_id}")
        for turn in session["turns"]:
            st.text(turn["original_query"])
            show_session_rewrite(turn.get("session_rewrite"))
            if turn["answer"]:
                st.markdown(turn["answer"])
    return store, session


def show_session_rewrite(rewrite):
    if rewrite and rewrite["rewritten"]:
        st.caption(f"原始追问 → 独立查询：{rewrite['original_query']} → {rewrite['standalone_query']}")


def render_memory_audit(data):
    if mode := data.get("context_mode"):
        st.caption(f"上下文模式 · {mode}")
        if data.get("profile_id"):
            st.caption(f"Profile ID · {data['profile_id']}")
        st.json(data.get("memory_applied") or {}, expanded=False)


def render_proposal_receipt(result):
    if proposals := result.get("memory_proposals"):
        st.caption(f"此问有 {len(proposals)} 项待确认的记忆提议，可在记忆与研究白板中处理。")


def render_recap(recap):
    st.caption(f"汇总状态 · {recap['status']}")
    st.markdown(recap["answer"])
    if recap["references"]:
        render_references(recap["references"])


def _split_companies(text):
    return [name.strip() for name in text.replace("，", ",").replace("、", ",").split(",") if name.strip()]


def _refresh_memory_view(message):
    for key in ("last_demo_result", "last_api_result"):
        st.session_state.pop(key, None)
    st.session_state["memory_flash"] = message
    st.rerun()


_MEMORY_LABELS = {"watchlist_companies": "关注公司", "default_statement_scope": "默认口径",
                  "default_display_unit": "默认展示单位", "default_metrics": "常用指标", "explicit_notes": "研究备注"}
_SCOPE_LABELS = {None: "跟随本次问答", "consolidated": "合并", "parent": "母公司"}
_UNIT_LABELS = {"auto": "原始单位", "yuan": "元", "yi_yuan": "亿元"}


def _memory_display(memory_type, value):
    if memory_type == "default_statement_scope":
        return _SCOPE_LABELS[value]
    if memory_type == "default_display_unit":
        return _UNIT_LABELS[value]
    if memory_type == "default_metrics":
        return "、".join(METRIC_LABELS[code] for code in value)
    return "\n".join(value)


def _memory_value_editor(memory_type, value, key):
    if memory_type == "default_statement_scope":
        scopes = ["consolidated", "parent"]
        return st.selectbox("记忆值", scopes, index=scopes.index(value), format_func=_SCOPE_LABELS.__getitem__, key=key)
    if memory_type == "default_display_unit":
        units = list(_UNIT_LABELS)
        return st.selectbox("记忆值", units, index=units.index(value), format_func=_UNIT_LABELS.__getitem__, key=key)
    if memory_type == "default_metrics":
        return st.multiselect("记忆值", list(METRIC_LABELS), default=value, format_func=METRIC_LABELS.__getitem__, key=key)
    if memory_type == "watchlist_companies":
        return _split_companies(st.text_input("记忆值（公司逗号分隔）", ", ".join(value), key=key))
    return [line.strip() for line in st.text_area("记忆值（每行一条）", "\n".join(value), key=key).splitlines()
            if line.strip()]


def _render_memory_lifecycle(profile_id, profiles, api, path, namespace, proposals, memories):
    def mutate(method, endpoint, action, item_id, message, **body):
        if api is None:
            action(profile_id, item_id, **body, audit_context={"actor": "streamlit", "method": method,
                                                               "path": endpoint,
                                                               "status_code": 204 if method == "DELETE" else 200})
        else:
            api(method, endpoint, **body)
        _refresh_memory_view(message)

    pending = [proposal for proposal in proposals if proposal["status"] == "pending"]
    if pending:
        st.markdown("**待确认的记忆提议**")
    for proposal in pending:
        proposal_id, memory_type = proposal["proposal_id"], proposal["memory_type"]
        key = f"{namespace}_{proposal_id}"
        endpoint = f"{path}/proposals/{proposal_id}"
        st.caption(_MEMORY_LABELS[memory_type])
        st.text(_memory_display(memory_type, proposal["value"]))
        confirm, reject = st.columns(2)
        if confirm.button("确认", key=f"confirm_{key}"):
            mutate("POST", endpoint + "/confirm", profiles.confirm_proposal if profiles else None,
                   proposal_id, "已确认长期记忆。")
        if reject.button("拒绝", key=f"reject_{key}"):
            mutate("POST", endpoint + "/reject", profiles.reject_proposal if profiles else None,
                   proposal_id, "已拒绝记忆提议。")
    if memories:
        st.markdown("**已确认的长期记忆**")
    for memory in memories:
        memory_id, memory_type = memory["memory_id"], memory["memory_type"]
        endpoint = f"{path}/memories/{memory_id}"
        key = f"{namespace}_{memory_id}"
        active = memory["status"] == "active"
        st.caption(f"{_MEMORY_LABELS[memory_type]} · {'生效' if active else '已撤销'}")
        if active:
            with st.form(f"edit_memory_{key}"):
                value = _memory_value_editor(memory_type, memory["value"], f"value_{key}")
                update = st.form_submit_button("更新")
            if update:
                mutate("PUT", endpoint, profiles.update_memory if profiles else None,
                       memory_id, "已更新长期记忆。", value=value)
            if st.button("撤销", key=f"revoke_{key}"):
                mutate("POST", endpoint + "/revoke", profiles.revoke_memory if profiles else None,
                       memory_id, "已撤销长期记忆。")
        else:
            st.text(_memory_display(memory_type, memory["value"]))
        if st.button("删除", key=f"delete_{key}"):
            mutate("DELETE", endpoint, profiles.delete_memory if profiles else None, memory_id, "已删除长期记忆。")


def _render_profile_editor(profile_id, profiles, api, path, namespace, has_bookmarks):
    if api is None:
        profile = profiles.get_profile(profile_id)
        proposals = profiles.list_proposals(profile_id)
        memories = profiles.list_memories(profile_id, status="all")
    else:
        try:
            profile = api("GET", path)
        except APIRequestError as error:
            if error.status_code != 404:
                raise
            profile = None
        proposals = api("GET", f"{path}/proposals")
        memories = api("GET", f"{path}/memories?status=all")
    profile_data = profile or {}
    scope_options = [None, "consolidated", "parent"]
    unit_options = list(_UNIT_LABELS)
    with st.form(f"profile_preferences_{namespace}"):
        st.markdown("**长期偏好**")
        watchlist = st.text_input("关注公司（逗号分隔）", ", ".join(profile_data.get("watchlist_companies", [])))
        scope = st.selectbox("默认口径", scope_options, index=scope_options.index(profile_data.get("default_statement_scope")),
                             format_func=_SCOPE_LABELS.__getitem__)
        unit = st.selectbox("默认展示单位", unit_options,
                            index=unit_options.index(profile_data.get("default_display_unit") or "auto"),
                            format_func=_UNIT_LABELS.__getitem__)
        metrics = st.multiselect("常用指标", list(METRIC_LABELS), default=profile_data.get("default_metrics", []),
                                 format_func=METRIC_LABELS.__getitem__)
        notes = st.text_area("研究偏好备注（每行一条）", "\n".join(profile_data.get("explicit_notes", [])))
        save = st.form_submit_button("保存长期偏好")
    if save:
        payload = {"watchlist_companies": _split_companies(watchlist),
                   "default_statement_scope": scope, "default_display_unit": unit,
                   "default_metrics": metrics, "explicit_notes": [item.strip() for item in notes.splitlines() if item.strip()]}
        if api is None:
            profiles.upsert_profile(profile_id, payload)
        else:
            api("PUT", path, **payload)
        _refresh_memory_view("已保存长期偏好。")
    if st.button("遗忘此 Profile", key=f"forget_profile_{namespace}",
                 disabled=profile is None and not proposals and not memories and not has_bookmarks):
        if api is None:
            profiles.delete_profile(profile_id)
        else:
            api("DELETE", path)
        _refresh_memory_view("已删除此 Profile 的长期偏好与研究书签。")
    _render_memory_lifecycle(profile_id, profiles, api, path, namespace, proposals, memories)


def _render_working_board(session, store, api, *, version, pinned_version, as_of_date):
    if as_of_date is not None:
        validate_constraints({"as_of_date": as_of_date})
    session_id = session["session_id"]
    local = SessionWorkingMemory(store) if api is None else None
    path = f"/v1/sessions/{session_id}"
    if api is None:
        memory = local.get(session_id)
        constraints = memory["session_constraints"]
        cutoff = as_of_date or constraints.get("as_of_date")
        findings = evaluate_findings(memory["pinned_findings"], version, cutoff)
    else:
        params = {key: value for key, value in (("kb_version", pinned_version), ("as_of_date", as_of_date)) if value}
        query = f"?{urlencode(params)}" if params else ""
        memory = api("GET", f"{path}/working-memory{query}")
        constraints = memory["session_constraints"]
        cutoff = memory["as_of_date"]
        version = memory["kb_version_id"]
        findings = memory["pinned_findings"]
    st.markdown("**会话约束**")
    scope_options = [None, "consolidated", "parent"]
    scope_labels = {None: "未指定", "consolidated": "合并", "parent": "母公司"}
    unit_options = [None, "auto", "yuan", "yi_yuan"]
    unit_labels = {None: "未指定", "auto": "原始单位", "yuan": "元", "yi_yuan": "亿元"}
    with st.form(f"session_constraints_{session_id}"):
        companies = st.text_input("会话关注公司（逗号分隔）", ", ".join(constraints.get("focus_companies", [])))
        scope = st.selectbox("会话口径", scope_options, index=scope_options.index(constraints.get("statement_scope")),
                             format_func=scope_labels.__getitem__)
        unit = st.selectbox("会话展示单位", unit_options, index=unit_options.index(constraints.get("display_unit")),
                            format_func=unit_labels.__getitem__)
        cutoff_text = st.text_input("会话披露截止时点（YYYY-MM-DD）", constraints.get("as_of_date") or "")
        save = st.form_submit_button("保存会话约束")
    if save:
        edits = validate_constraints({"focus_companies": _split_companies(companies) or None,
                                      "statement_scope": scope, "display_unit": unit,
                                      "as_of_date": cutoff_text.strip() or None})
        if api is None:
            local.set_constraints(session_id, edits)
        else:
            api("PUT", f"{path}/constraints", **edits)
        _refresh_memory_view("已保存会话约束。")
    if st.button("清除会话约束", key=f"clear_constraints_{session_id}", disabled=not constraints):
        clear = {field: None for field in constraints}
        if api is None:
            local.set_constraints(session_id, clear)
        else:
            api("PUT", f"{path}/constraints", **clear)
        _refresh_memory_view("已清除会话约束。")
    st.markdown("**已核验发现**")
    st.caption(f"知识库版本 · {version or '未设置'}　披露截止时点 · {cutoff or '不限'}")
    reasons = {"kb_version_changed": "快照版本已变化", "as_of_date_changed": "披露截止时点已变化"}
    for finding in findings:
        if finding["status"] == "valid":
            st.markdown(f"有效 · {'；'.join(finding['verified_summary'])}")
            st.caption(f"Run ID · {finding['run_id']}")
        else:
            st.warning(f"已失效 (stale) · {finding['finding_id']} · {reasons[finding['stale_reason']]}")
    if not findings:
        st.caption("暂无已核验发现。")
    if st.button("汇总本会话已核验发现", key=f"recap_session_{session_id}"):
        recap = (recap_session_findings(memory["pinned_findings"], version, cutoff)
                 if api is None else api("POST", f"{path}/recap", **params))
        render_recap(recap)
    return memory


def _reverify_local_bookmark(bookmark, profiles, board, session, resolved, catalog, *, as_of_date,
                             retrieval_mode, dry_run, model, timeout, graph_mode="off"):
    directory, _, version = resolved
    identity = read_index_identity(directory, _resolved=resolved)
    config = DemoConfig(index_dir=identity["index_dir"], bm25_path=identity["bm25_path"],
                        index_identity=identity["identity_id"], retrieval_mode=retrieval_mode, graph_mode=graph_mode,
                        graph_db_path=os.getenv("FINANCIAL_RAG_GRAPH_DB") or None)
    session_id = session["session_id"] if session else None
    memory = {"profile_id": bookmark["profile_id"], "profile": profiles.get_effective_profile(bookmark["profile_id"])}
    if session_id:
        state = board.get(session_id)
        memory.update(history=[turn for turn in session["turns"][-3:] if turn.get("kb_version_id") == version],
                      constraints=state["session_constraints"], findings=state["pinned_findings"])
    cutoff = as_of_date or bookmark["as_of_date"]
    question_type = bookmark["research_context"].get("question_type")
    if question_type not in ("auto", "fact", "compare", "summary"):
        question_type = "auto"
    request_id = uuid4().hex
    result, _ = answer_question(
        lambda: load_retriever(config), bookmark["standalone_query"] or bookmark["original_query"], question_type,
        index_identity=identity, client_factory=lambda: build_client(
            os.getenv("DEEPSEEK_API_KEY", ""), FLASH_BASE_URL, model, float(timeout), DEFAULT_MAX_TOKENS,
        ),
        dry_run=dry_run, as_of_date=cutoff, session_id=session_id, context_mode="profile_memory",
        memory_context=memory, request_id=request_id, graph_mode_requested=graph_mode,
    )
    historical = evaluate_bookmark(bookmark, current_kb_version_id=version,
                                   current_as_of_date=cutoff, current_catalog=catalog)
    finding = make_verified_finding(result, as_of_date=result.get("effective_as_of_date", cutoff))
    return bookmark_verification_receipt(historical, {**result, "request_id": request_id},
                                         finding=finding, catalog=catalog)


def _render_bookmarks(profile_id, profiles, board, api, path, namespace, bookmarks, session, findings, *,
                      index_dir, resolved, catalog, params, retrieval_mode, dry_run, model, timeout, graph_mode="off"):
    st.markdown("### 跨会话研究书签")
    session_id = session["session_id"] if session else None
    latest = findings[-1] if findings else None
    choices = ["手动填写"] + (["最近一次已核验问答"] if latest else [])
    source_choice = st.radio("书签来源", choices, index=len(choices) - 1,
                             key=f"bookmark_source_{namespace}_{session_id}_{bool(latest)}")
    use_run = source_choice == "最近一次已核验问答"
    current_version = params.get("kb_version") or resolved[2]
    cutoff = params.get("as_of_date")
    with st.form(f"bookmark_create_{namespace}"):
        title = st.text_input("书签标题", max_chars=160)
        notes = st.text_area("新书签备注", max_chars=2000)
        if use_run:
            st.caption(f"已核验运行 {latest['run_id']} · {latest['kb_version_id']}")
            source = {"source_session_id": session_id, "source_run_id": latest["run_id"]}
        else:
            original_query = st.text_area("书签研究问题", max_chars=4000)
            with st.expander("书签研究范围"):
                companies = st.text_input("书签公司（逗号分隔）")
                periods = st.text_input("书签年份（逗号分隔）")
                metrics = st.text_input("书签指标（逗号分隔）")
                scope = st.selectbox("书签报表口径", [None, "consolidated", "parent"],
                                     format_func=_SCOPE_LABELS.__getitem__)
                unit = st.selectbox("书签展示单位", [None, *_UNIT_LABELS],
                                    format_func=lambda value: _UNIT_LABELS.get(value, "未指定"))
                version = current_version or st.text_input("书签知识库版本", max_chars=80)
            source = {"original_query": original_query, "companies": _split_companies(companies),
                      "metrics": _split_companies(metrics), "statement_scope": scope, "kb_version_id": version,
                      "as_of_date": cutoff, "research_context": {"display_unit": unit} if unit else {}}
        create = st.form_submit_button("保存书签")
    audit = {"actor": "streamlit", "method": "POST", "path": "demo/bookmarks"}
    if create:
        if not use_run:
            source["periods"] = [int(year) for year in _split_companies(periods)]
        if api is not None:
            api("POST", path, title=title, user_notes=notes, **source)
        else:
            if use_run:
                source = bookmark_source_fields(board, session_id=session_id, run_id=latest["run_id"], index_dir=index_dir)
            profiles.create_bookmark(profile_id, title=title, user_notes=notes, **source, audit_context=audit)
        _refresh_memory_view("已保存研究书签。")
    if not bookmarks:
        st.caption("暂无研究书签。")
    for bookmark in bookmarks:
        bookmark_id = bookmark["bookmark_id"]
        key = f"{namespace}_{bookmark_id}"
        item_path = f"{path}/{bookmark_id}"
        st.text(bookmark["title"])
        if bookmark["requires_reverification"]:
            st.warning("stale · 需要重新核验 · " + "、".join(bookmark["stale_reasons"]))
        else:
            st.caption("valid")
        st.caption(f"历史快照 {bookmark['kb_version_id']} · 截止时点 {bookmark['as_of_date'] or '不限'}")
        if summary := bookmark["verified_summary"]:
            st.text("\n".join(summary))
        with st.form(f"bookmark_edit_{key}"):
            edit_title = st.text_input("修改书签标题", bookmark["title"], max_chars=160)
            edit_notes = st.text_area("书签备注", bookmark["user_notes"], max_chars=2000)
            progress = st.selectbox("书签进度", BOOKMARK_PROGRESS,
                                    index=BOOKMARK_PROGRESS.index(bookmark["progress_status"]))
            update = st.form_submit_button("更新书签")
        if update:
            updates = {"title": edit_title, "user_notes": edit_notes, "progress_status": progress}
            if api is not None:
                api("PUT", item_path, **updates)
            else:
                profiles.update_bookmark(profile_id, bookmark_id, **updates, audit_context={**audit, "method": "PUT"})
            _refresh_memory_view("已更新研究书签。")
        restore_col, verify_col, delete_col = st.columns(3)
        if restore_col.button("恢复研究现场", key=f"bookmark_restore_{key}", disabled=session_id is None):
            if api is not None:
                restored = api("POST", f"{item_path}/restore", target_session_id=session_id, **params)
            else:
                restored = restore_bookmark_to_session(
                    profiles, board, profile_id=profile_id, bookmark_id=bookmark_id, target_session_id=session_id,
                    current_kb_version_id=resolved[2], current_as_of_date=cutoff, current_catalog=catalog,
                    audit_context=audit,
                )
            message = "已恢复研究现场，证据仍为历史快照。"
            if restored["bookmark"]["requires_reverification"]:
                message += "书签已过期，需要重新核验。"
            _refresh_memory_view(message)
        if verify_col.button("重新检索核验", key=f"bookmark_reverify_{key}"):
            with st.spinner("正在重新检索及核对证据..."):
                if api is not None:
                    receipt = api("POST", f"{item_path}/reverify", target_session_id=session_id,
                                  retrieval_mode=retrieval_mode, graph_mode=graph_mode, dry_run=dry_run, **params)
                else:
                    receipt = _reverify_local_bookmark(
                        bookmark, profiles, board, session, resolved, catalog, as_of_date=cutoff,
                        retrieval_mode=retrieval_mode, dry_run=dry_run, model=model, timeout=timeout, graph_mode=graph_mode,
                    )
            verification = receipt["verification_result"]
            st.markdown("**本次核验结果**")
            if receipt["changed_from_snapshot"]:
                st.info("本次核验的数值或证据与历史快照有变化。")
            st.markdown(verification["answer"])
            render_references(verification["references"] or verification.get("context_references", []))
        if delete_col.button("删除书签", key=f"bookmark_delete_{key}"):
            if api is not None:
                api("DELETE", item_path)
            else:
                profiles.delete_bookmark(profile_id, bookmark_id, audit_context={**audit, "method": "DELETE"})
            _refresh_memory_view("已删除研究书签。")


def render_memory_panel(context_mode, profile_id, session, store, api, *, suffix,
                        version, pinned_version, as_of_date, index_dir, retrieval_mode, dry_run, model, timeout,
                        graph_mode="off"):
    with st.expander("记忆与研究白板"):
        if message := st.session_state.pop("memory_flash", None):
            st.success(message)
        if context_mode == "stateless":
            st.caption("切换至 session_working 或 profile_memory 可使用研究白板。")
            return
        if context_mode == "profile_memory":
            if profile_id:
                namespace = sha256(f"{suffix}:{profile_id}".encode()).hexdigest()[:12]
                profile_segment = profile_id.replace(".", "%2E") if profile_id in {".", ".."} else profile_id
                path = f"/v1/memory/profiles/{profile_segment}"
                params = {key: value for key, value in (("kb_version", pinned_version), ("as_of_date", as_of_date))
                          if value is not None}
                if api is None:
                    profiles = ProfileMemoryStore(
                        os.getenv("FINANCIAL_RAG_MEMORY_DB") or ROOT / "work/service/memory.sqlite")
                    resolved, catalog = resolve_bookmark_snapshot(index_dir, pinned_version)
                    bookmarks = [evaluate_bookmark(row, current_kb_version_id=resolved[2],
                                                   current_as_of_date=as_of_date, current_catalog=catalog)
                                 for row in profiles.list_bookmarks(profile_id)]
                else:
                    profiles, catalog = None, None
                    resolved = (None, None, version)
                    query = f"?{urlencode(params)}" if params else ""
                    bookmarks = api("GET", f"{path}/bookmarks{query}")
                _render_profile_editor(profile_id, profiles, api, path, namespace, bool(bookmarks))
            else:
                st.info("请在侧栏填写 Profile ID。")
        memory = {}
        if session is not None:
            memory = _render_working_board(session, store, api, version=version,
                                           pinned_version=pinned_version, as_of_date=as_of_date)
        else:
            st.caption("选择或创建会话以使用研究白板。")
        if context_mode == "profile_memory" and profile_id:
            board = SessionWorkingMemory(store) if store is not None and api is None else None
            _render_bookmarks(profile_id, profiles, board, api, f"{path}/bookmarks", namespace, bookmarks, session,
                              memory.get("pinned_findings", []), index_dir=index_dir, resolved=resolved, catalog=catalog,
                              params=params, retrieval_mode=retrieval_mode, dry_run=dry_run, model=model, timeout=timeout,
                              graph_mode=graph_mode)


def render_api_result(result, api):
    render_proposal_receipt(result)
    render_pre_generation_eval(result)
    show_session_rewrite(result.get("session_rewrite"))
    if result.get("kb_version_id"):
        st.caption(f"钉死版本：{result['kb_version_id']} · 向量后端：{result['vector_backend']}")
    if result.get("rollout_bucket") in {"stable", "canary", "pinned"}:
        st.caption(f"灰度分流 · {result['rollout_bucket']}")
    if (result.get("clarification") or {}).get("needed"):
        render_query_guidance(result)
    elif result.get("error"):
        st.error(result["error"]["message"])
    elif result.get("recap") is not None:
        render_recap(result["recap"])
    else:
        st.markdown(result["answer"])
        if result.get("fact_layer") is not None:
            render_financial_sources(result["fact_layer"])
        render_references(result["references"] or result.get("context_references", []))
        render_query_guidance(result)
    with st.expander("十阶段 Trace 摘要"):
        render_memory_audit(result)
        render_graph_paths(result.get("graph_retrieval"))
        st.json(result["pipeline_trace_summary"])
    render_feedback(result, api=api)


def render_ops(ops, api=None, kb=None):
    window = st.selectbox("遥测窗口（小时）", [1, 6, 24, 168], index=2, key="ops_window")

    def call(method, path, action, **kwargs):
        try:
            if api is not None:
                return api(method, f"/v1/ops/{path}", **kwargs)
            return action(**kwargs)
        except (ValueError, OSError, sqlite3.Error, httpx.HTTPError):
            st.warning("该治理操作未完成，请核对权限和当前状态。")
            return None

    if api is not None:
        summary = call("GET", f"summary?window_hours={window}", None)
    elif ops is not None:
        summary = call("GET", "summary", ops.summary, window_hours=window)
    else:
        return
    if summary is None:
        return
    columns = st.columns(5)
    columns[0].metric("请求数", summary["requests"])
    for column, key in zip(columns[1:4], ("p50", "p95", "p99")):
        value = summary["latency_ms"][key]
        column.metric(key, "—" if value is None else f"{value:g} ms")
    columns[4].metric("估算成本", f"¥{summary['estimated_cost_cny']:.6f}")
    slo = summary["slo"]
    if slo["status"] == "breach":
        st.error("SLO 违约")
    elif slo["status"] == "warning":
        st.warning("SLO 待观察")
    else:
        st.caption("SLO 达标")
    if slo["alerts"]:
        st.dataframe(slo["alerts"], hide_index=True)
    versions = summary["by_kb_version"]
    st.dataframe([{"kb_version_id": key, "请求数": values["requests"], "p95 ms": values["latency_ms"]["p95"],
                   "错误率": values["error_rate"], "降级率": values["fallback_rate"],
                   "告警": values["slo"]["status"]} for key, values in versions.items()], hide_index=True)

    stage_timing = summary.get("stage_latency_ms") or {}
    if stage_timing:
        st.subheader("分阶段耗时（ms）")
        st.dataframe([
            {
                "阶段": stage,
                "均值 ms": None if vals.get("mean") is None else round(vals["mean"], 2),
                "P95 ms": None if vals.get("p95") is None else round(vals["p95"], 2),
            }
            for stage, vals in stage_timing.items()
        ], hide_index=True)

    funnel = summary.get("funnel")
    if funnel:
        st.subheader("查询转化漏斗与高频排行")
        fcols = st.columns(5)
        fcols[0].metric("总查询", funnel.get("total_requests", 0))
        fcols[1].metric("命中证据", funnel.get("evidence_hit", 0))
        fcols[2].metric("核验通过", funnel.get("verified_answered", 0))
        fcols[3].metric("拒答/未命中", funnel.get("refused_not_found", 0))
        fcols[4].metric("正向反馈", funnel.get("positive_feedback", 0))
        q_left, q_right = st.columns(2)
        with q_left:
            st.caption("高频 Query 排行")
            st.dataframe(summary.get("top_queries") or [], hide_index=True)
        with q_right:
            st.caption("高频拒答 / 未命中 Query 排行")
            st.dataframe(summary.get("top_refused_queries") or [], hide_index=True)

    st.subheader("回归待审样本")
    samples = (call("GET", f"samples?window_hours={window}", None) if api else
               call("GET", "samples", ops.samples, window_hours=window))
    st.dataframe(samples or [], hide_index=True)
    if st.button("导出待审样本", key="ops_export"):
        exported = (call("POST", "samples/export", None, window_hours=window) if api else
                    call("POST", "samples/export", ops.samples, export=True, window_hours=window))
        if exported is not None:
            st.caption(f"已入池 {exported['exported']} 条")

    promotable = [row["feedback_id"] for row in (samples or []) if row.get("feedback_id")]
    if promotable:
        with st.form("ops_promote_feedback"):
            fb_id = st.selectbox("选择反馈样本晋升回归评测集", promotable, key="ops_promote_fb_id")
            exp_status = st.multiselect("预期回答状态", ["answered", "partial", "not_found"], default=["answered"])
            exp_tokens = st.text_input("预期证据关键词（逗号分隔，可选）")
            fb_summary = st.text_input("根因摘要", value="看板一键晋升回归题")
            if st.form_submit_button("一键晋升回归评测用例"):
                tokens_list = [tok.strip() for tok in exp_tokens.split(",") if tok.strip()]
                if api is not None:
                    promoted = call("POST", "feedback/promote", None, feedback_id=fb_id,
                                    expected_status=exp_status, expected_retrieval_tokens=tokens_list,
                                    summary=fb_summary)
                else:
                    def _local_promote():
                        item = ops.feedback.get(fb_id)
                        if item["status"] == "open":
                            ops.feedback.triage(fb_id, category=item["triage_category"],
                                                stage=item.get("pipeline_stage_hint") or "answer",
                                                summary=fb_summary)
                        return ops.feedback.promote(fb_id, {"expected_status": exp_status,
                                                            "expected_retrieval_tokens": tokens_list})
                    promoted = call("POST", "feedback/promote", _local_promote)
                if promoted is not None:
                    st.success(f"已晋升为回归题：{promoted['question_id']}")

    st.subheader("安全与变更审计日志")
    audit_rows = (call("GET", "audit?limit=30", None) if api else
                  call("GET", "audit", lambda: AuditWriter(ops.telemetry.path).list_events(limit=30)))
    st.dataframe([
        {key: row.get(key) for key in ("created_at", "category", "action", "status_code",
                                       "request_id", "actor", "method", "path", "resource_id", "detail")}
        for row in (audit_rows or [])
    ], hide_index=True)

    st.subheader("发布门禁与灰度")
    gates = call("GET", "gates", ops.gates.list if ops else None) or []
    st.dataframe([{key: gate.get(key) for key in ("gate_id", "candidate_version_id", "decision", "created_at")}
                  for gate in gates], hide_index=True)
    state = call("GET", "rollout", ops.rollout.status if ops else None) or {}
    st.caption(f"灰度状态 · {state.get('status', '—')} · {state.get('canary_percent', 0)}%")
    if state.get("status") == "active":
        st.caption(f"稳定版 {state['stable_version_id']} · 灰度版 {state['canary_version_id']}")
        auto = st.checkbox("SLO 违约时自动回滚", key="ops_auto_rollback")
        if st.button("评估灰度", key="ops_evaluate"):
            review = call("POST", "rollout/evaluate", ops.rollout.evaluate_canary_health if ops else None,
                          auto_rollback=auto, window_hours=window)
            if review:
                st.json(review)
        reason = st.text_input("晋升或回滚原因", key="ops_reason")
        left, right = st.columns(2)
        if left.button("晋升灰度", key="ops_promote", disabled=not reason.strip()):
            call("POST", "rollout/promote", ops.rollout.promote_canary if ops else None, reason=reason)
        if right.button("回滚灰度", key="ops_rollback", disabled=not reason.strip()):
            call("POST", "rollout/rollback", ops.rollout.rollback_canary if ops else None, reason=reason)
    elif state.get("current_version_id"):
        candidates = api("GET", "/v1/kb/versions") if api else kb.versions()
        choices = [row["kb_version_id"] for row in candidates if not row["current"]]
        if not choices:
            return
        selected = st.selectbox("候选快照", choices, key="ops_candidate")
        if st.button("运行离线门禁", key="ops_gate"):
            gate = call("POST", "gates/evaluate", ops.gate if ops else None, candidate_version_id=selected)
            if gate:
                st.json(gate)
        passing = [gate["gate_id"] for gate in gates if gate["decision"] == "pass"
                   and gate["candidate_version_id"] == selected
                   and gate["baseline_version_id"] == state["current_version_id"]]
        gate_id = st.selectbox("已通过的门禁", passing, key="ops_gate_id") if passing else None
        percent = st.number_input("灰度流量百分比", min_value=1, max_value=100, value=50, key="ops_percent")
        if st.button("启动 Canary", key="ops_start", disabled=gate_id is None):
            started = call("POST", "rollout/start", ops.rollout.start_canary if ops else None,
                           candidate_version_id=selected, canary_percent=percent, gate_id=gate_id)
            if started:
                st.rerun()


def main() -> None:
    """启动 Streamlit 页面。"""
    st.set_page_config(page_title="财报研究室", layout="wide", initial_sidebar_state="auto")
    st.html(DEMO_DIR / "research" / "style.css")

    identity, api, api_key, pinned_version, selected_path = None, None, "", None, None
    with st.sidebar:
        sidebar_brand()
        coverage = st.empty()
        as_of_date = st.text_input("截止时点（可选，YYYY-MM-DD）", key="as_of_date", placeholder="不限披露日期",
                                   help="仅使用截至该日已披露并可核验的财报。").strip() or None
        st.html('<div class="desk-label">工作区设置</div>')
        problem = st.empty()
        with st.expander("数据源与版本", icon=":material/database:"):
            transport = st.selectbox("问答连接", ["本机直调", "FastAPI 服务"], key="qa_transport")
            kb = None
            api_requested = transport == "FastAPI 服务"
            if api_requested:
                configured_url = os.getenv("FINANCIAL_RAG_API_URL", "http://127.0.0.1:8000")
                service_url = st.text_input("API 服务地址", value=configured_url, key="qa_api_url").strip()
                api_key = sha256(service_url.encode()).hexdigest()[:12]
                token = st.text_input("API Token（可选）", type="password", key=f"qa_token_{api_key}",
                                      value=os.getenv("FINANCIAL_RAG_API_TOKEN", "") if service_url == configured_url else "")
                try:
                    api = _api_client(service_url, token, timeout=180)
                    ready = api("GET", "/readyz")
                    identity = {"index_mode": "hybrid" if ready["vector_backend"] in {"faiss", "qdrant"} else "bm25",
                                "kb_version_id": ready["kb_version_id"], "vector_backend": ready["vector_backend"]}
                    if ready["kb_version_id"]:
                        versions = api("GET", "/v1/kb/versions")
                        pinned_version = st.selectbox("知识库版本", [None, *[row["kb_version_id"] for row in versions]],
                                                      format_func=lambda version: version or "当前生效版本",
                                                      key="api_kb_version")
                        st.caption(f"知识库版本：{pinned_version or ready['kb_version_id']} · {ready['vector_backend']}")
                except (ValueError, httpx.HTTPError):
                    api, identity = None, None
                    problem.error("API 服务不可用，请核对地址、服务状态和 Token。")
            else:
                selected_directory = st.text_input("索引目录", value=str(default_index_dir(ROOT)), key="index_directory",
                                                   help="可选择既有索引目录或受管知识库根目录。")
                selected_path = (ROOT / Path(selected_directory).expanduser()).resolve()
                kb = KnowledgeBase(selected_path)
                try:
                    if (selected_path / "current.json").is_file():
                        versions = kb.versions()
                        pinned_version = st.selectbox("知识库版本", [None, *[row["kb_version_id"] for row in versions]],
                                                      format_func=lambda value: value or "当前生效版本", key="kb_version")
                    identity = read_index_identity(selected_path, kb_version=pinned_version)
                    if identity.get("kb_root"):
                        kb = KnowledgeBase(identity["kb_root"])
                    render_index_identity(identity)
                    if identity["fact_chunk_count"]:
                        st.caption("完整证据上下文预算：4096 tokens（包含引用头；超预算整块跳过）。")
                except (OSError, ValueError, TypeError) as exc:
                    problem.error(f"所选索引不可用：{exc}")
        source_key = (api_key, sha256(token.encode()).hexdigest()) if api_requested else str(selected_path)
        catalog = annual_catalog(identity)
        remote_status = None
        if api and identity.get("kb_version_id"):
            version = pinned_version or identity["kb_version_id"]
            try:
                remote_status = api("GET", f"/v1/kb/status?catalog_version={version}")
                catalog = remote_status.get("annual_catalog", {})
            except (ValueError, httpx.HTTPError):
                problem.warning("未能获取所选版本的年报目录，可输入分析问题。")
        coverage.html(coverage_html(catalog, identity, api_requested))
        suffix = api_key if api_requested else "local"
        pending = f"pending_session_{suffix}"
        if pending in st.session_state:
            st.session_state[f"session_selector_{suffix}"] = st.session_state.pop(pending)
        _set_implicit_mode(suffix)
        with st.expander("检索与上下文", icon=":material/tune:"):
            context_mode = st.selectbox("上下文模式", CONTEXT_MODES, key=f"context_mode_{suffix}",
                                        on_change=_mark_context_mode_explicit, args=(suffix,))
            profile_id = None
            if context_mode == "profile_memory":
                entered_profile = st.text_input("Profile ID", key=f"memory_profile_{suffix}").strip()
                if entered_profile:
                    try:
                        profile_id = validate_profile_id(entered_profile)
                    except ValueError as exc:
                        st.error(str(exc))
            modes = ["auto", "hybrid", "dense", "bm25"]
            default_mode = "auto" if identity and identity.get("index_mode") == "hybrid" else "bm25"
            retrieval_mode = st.selectbox("检索模式", modes, index=modes.index(default_mode), key="retrieval_mode")
            rerank_modes = ["off", "auto", "cloud"]
            hybrid_index = bool(identity and identity.get("index_mode") == "hybrid")
            rerank_mode = st.selectbox("语义精排", rerank_modes, index=1 if hybrid_index else 0,
                                      key="rerank_hybrid" if hybrid_index else "rerank_bm25",
                                      disabled=not hybrid_index)
            graph_mode = st.selectbox("图谱多跳检索", ["off", "auto", "on"], key="graph_mode")
            agent_modes = ["off", "auto"]
            agent_mode = st.selectbox("受控补检 Agent", agent_modes, index=1 if hybrid_index else 0,
                                      key="agent_hybrid" if hybrid_index else "agent_bm25")
            max_agent_steps = st.selectbox("最大补检步数", [1, 2], index=1, key="max_agent_steps",
                                           disabled=agent_mode == "off")
            dual_filter = hybrid_index and retrieval_mode in {"hybrid", "auto"}
            st.caption("过滤策略：定向 + 通用" if dual_filter else "过滤策略：定向")
            actual_mode = st.empty()
            actual_mode.caption("实际检索模式：待查询")
            registry_text = ("" if api_requested else
                             st.text_input("版本登记表路径（可选）", key="version_registry").strip())
            version_registry = (ROOT / Path(registry_text).expanduser()) if registry_text else None
        with st.expander("问答生成设置", icon=":material/forum:"):
            dry_run = st.checkbox("只检索证据（不调用生成模型）", value=True, key="retrieval_only")
            model = default_deepseek_model()
            timeout = st.number_input("超时秒数", min_value=10, max_value=300, value=90, step=10)
            st.caption(f"DeepSeek 模型：{model}")

    ops = None
    if not api_requested and kb is not None and identity is not None:
        try:
            ops = OpsRuntime(kb.root)
        except (OSError, ValueError, sqlite3.Error):
            pass
    qa, analysis, management, governance = st.tabs(
        ["财报问答", "深度分析", "知识库管理", "运行治理"],
        default="深度分析" if catalog else "财报问答", key="workspace_tabs",
    )
    with analysis:
        render_analysis(api, selected_path if not api_requested else None, identity, pinned_version,
                        as_of_date, catalog, source_key)
    with governance:
        st.html('<h1 class="desk-title">运行治理</h1>')
        try:
            render_ops(ops, api, kb)
        except (OSError, ValueError, sqlite3.Error, httpx.HTTPError):
            st.warning("运行治理暂不可用。")
    with management:
        st.html('<h1 class="desk-title">知识库管理</h1>')
        try:
            if kb is not None:
                render_kb_management(kb)
            elif api and identity and identity.get("kb_version_id"):
                state = remote_status or api("GET", "/v1/kb/status")
                st.caption(f"生效版本 {state['current']['kb_version_id']}")
                st.dataframe(state["documents"], hide_index=True)
                _batch_form(api=api, suffix=suffix)
                _render_kb_diff(api=api, versions=versions)
            else:
                st.info("所选服务未提供受管知识库。")
        except (ValueError, OSError, httpx.HTTPError):
            st.error("知识库状态暂不可用。")
    with qa:
        st.html('<h1 class="desk-title">财报问答</h1>')
        store, session = None, None
        if not api_requested or api is not None:
            try:
                store, session = _render_session_panel(api, api_key, context_mode=context_mode)
            except (ValueError, OSError, sqlite3.Error, httpx.HTTPError):
                st.error("会话暂不可用。")
                return
        render_qa(identity, retrieval_mode, rerank_mode, actual_mode, as_of_date, registry_text,
                  version_registry, dry_run, agent_mode, max_agent_steps, model, timeout,
                  store=store, session=session, api=api, pinned_version=pinned_version, api_key=api_key, ops=ops,
                  context_mode=context_mode, profile_id=profile_id, graph_mode=graph_mode)
        if not api_requested or api is not None:
            version = pinned_version or (identity or {}).get("kb_version_id")
            if session and ops is not None and version:
                turns = session["turns"]
                previous = turns[-1].get("kb_version_id") if turns else None
                version, _, _ = ops.rollout.route(session["session_id"], pinned_version, previous_version=previous)
            try:
                render_memory_panel(context_mode, profile_id, session, store, api, suffix=suffix,
                                    version=version, pinned_version=pinned_version, as_of_date=as_of_date,
                                    index_dir=selected_path, retrieval_mode=retrieval_mode,
                                    dry_run=dry_run, model=model, timeout=timeout, graph_mode=graph_mode)
            except (OSError, ValueError, KeyError, sqlite3.Error, httpx.HTTPError):
                st.warning("记忆操作未完成，请核对截止时点、服务权限与会话状态。")


def render_qa(identity, retrieval_mode, rerank_mode, actual_mode, as_of_date, registry_text,
              version_registry, dry_run, agent_mode, max_agent_steps, model, timeout, *,
              store=None, session=None, api=None, pinned_version=None, api_key="", ops=None,
              context_mode="stateless", profile_id=None, graph_mode="off"):
    session_id = session["session_id"] if session else None
    samples = sample_questions()
    with st.container(key="question_box", border=True):
        question_types = ["auto", "fact", "compare", "summary"]
        st.session_state.setdefault("question_type", "auto")
        st.session_state.setdefault("query", samples["单项事实"][1])
        question_type = st.radio(
            "问题类型", question_types, horizontal=True, key="question_type", label_visibility="collapsed",
            format_func={"auto": "自动识别", "fact": "财务查数", "compare": "横向对比", "summary": "经营分析"}.get,
        )
        query = st.text_area("问题", key="query", height=108, label_visibility="collapsed",
                             placeholder="输入公司、年份与希望核对的指标")
        with st.container(horizontal=True, vertical_alignment="center"):
            st.html('<div class="qa-mode">' + ("仅检索证据" if dry_run else "生成回答 · 可能付费") + '</div>')
            run = st.button("开始问答", key="run_answer", type="primary", icon=":material/arrow_forward:",
                            icon_position="right", disabled=identity is None or (context_mode == "profile_memory" and not profile_id))
    with st.container(horizontal=True, key="sample_questions"):
        for label, (sample_type, sample_query) in samples.items():
            st.button(label, on_click=_fill_question, args=(sample_query, sample_type))
    if identity is None:
        st.info("请在左侧明确选择可用索引。当前未加载其他索引。")
        return
    if api is not None:
        selection = (api_key, session_id, pinned_version or identity.get("kb_version_id"), as_of_date,
                     retrieval_mode, rerank_mode, graph_mode, agent_mode, max_agent_steps, dry_run, context_mode, profile_id)
        if run:
            if not query.strip():
                st.warning("请先输入问题。")
                return
            try:
                result = api("POST", "/v1/qa", question=query.strip(), question_type=question_type,
                             session_id=session_id, kb_version=pinned_version, as_of_date=as_of_date,
                             retrieval_mode=retrieval_mode, rerank_mode=rerank_mode, graph_mode=graph_mode, dry_run=dry_run,
                             agent_mode=agent_mode, max_agent_steps=max_agent_steps,
                             context_mode=context_mode, profile_id=profile_id)
            except APIRequestError as exc:
                st.error(str(exc))
                return
            except (ValueError, httpx.HTTPError):
                st.error("API 问答失败，请检查服务和请求参数。")
                return
            st.session_state["last_api_result"] = (selection, result)
        else:
            previous = st.session_state.get("last_api_result")
            if not previous or previous[0] != selection:
                return
            result = previous[1]
        actual_mode.caption(f"实际检索模式：{result.get('retrieval_mode_actual') or '未执行'}")
        render_api_result(result, api)
        return
    base_index_id = identity["identity_id"]
    request_id = uuid4().hex
    bucket, rollout_id = "default", None
    if run and ops is not None and identity.get("kb_root"):
        turns = session["turns"] if session else []
        previous = turns[-1].get("kb_version_id") if turns else None
        version, bucket, rollout_id = ops.rollout.route(session_id or request_id, pinned_version,
                                                        previous_version=previous)
        if version and version != identity.get("kb_version_id"):
            identity = read_index_identity(identity["kb_root"], kb_version=version)
    config = DemoConfig(index_dir=identity["index_dir"], bm25_path=identity["bm25_path"],
                        index_identity=identity["identity_id"], retrieval_mode=retrieval_mode, rerank_mode=rerank_mode,
                        graph_mode=graph_mode, graph_db_path=os.getenv("FINANCIAL_RAG_GRAPH_DB") or None)

    if not run:
        last_result = st.session_state.get("last_demo_result")
        if (last_result and last_result.get("base_index_id") == base_index_id
                and last_result.get("run_record", {}).get("retrieval_mode_requested") == retrieval_mode
                and last_result.get("run_record", {}).get("rerank_mode_requested") == rerank_mode
                and last_result.get("run_record", {}).get("graph_mode_requested") == graph_mode
                and last_result.get("governance_options") == (as_of_date, registry_text)
                and last_result.get("agent_options") == (agent_mode, max_agent_steps)
                and last_result.get("session_id") == session_id
                and last_result.get("memory_options") == (context_mode, profile_id)):
            show_actual_mode(actual_mode, last_result["run_record"])
            st.caption("以下为当前索引的上一次问答结果。修改问题后，请重新点击“开始问答”刷新。")
            show_session_rewrite(last_result.get("session_rewrite"))
            render_result(last_result)
            render_feedback(last_result)
        else:
            st.caption("选择示例可填入问题。点击开始问答后，可回查年报原文与引用页码。")
        return

    if not query.strip():
        st.warning("请先输入问题。")
        return

    def client():
        return build_client(os.getenv("DEEPSEEK_API_KEY", ""), FLASH_BASE_URL, model, float(timeout), DEFAULT_MAX_TOKENS)

    started = time.perf_counter()
    memory = {}
    try:
        if session:
            state = SessionWorkingMemory(store).get(session_id)
            if identity.get("kb_root"):
                memory["upload_doc_id"] = KnowledgeBase(identity["kb_root"]).upload_focus(
                    session_id, identity.get("kb_version_id"))
            memory.update(history=[turn for turn in session["turns"][-3:]
                                   if turn.get("kb_version_id") == identity.get("kb_version_id")],
                          constraints=state["session_constraints"], findings=state["pinned_findings"])
        if context_mode == "profile_memory" and profile_id:
            profiles = ProfileMemoryStore(os.getenv("FINANCIAL_RAG_MEMORY_DB") or ROOT / "work/service/memory.sqlite")
            memory.update(profile_id=profile_id, profile=profiles.get_effective_profile(profile_id))
    except (ValueError, OSError, KeyError, sqlite3.Error):
        st.warning("记忆暂不可用。")
        return
    with st.spinner("正在检索及核对证据..."):
        try:
            result, execution = answer_question(lambda: load_retriever(config), query.strip(), question_type,
                                                index_identity=identity, client_factory=client, dry_run=dry_run,
                                                as_of_date=as_of_date, version_registry=version_registry,
                                                agent_mode=agent_mode, max_agent_steps=max_agent_steps,
                                                session_id=session_id, rollout_bucket=bucket,
                                                context_mode=context_mode, memory_context=memory,
                                                graph_mode_requested=graph_mode)
        except ContextModeError as exc:
            st.error(str(exc))
            return
    record = execution["record"] if execution else {
        "index_identity": identity, "query": query.strip(), "retrieval_mode_requested": retrieval_mode,
        "retrieval_mode_actual": None, "fallback_reason": None, "error": result.get("error"),
    }
    show_actual_mode(actual_mode, record)
    run_record = retrieval_run_record({"query_record": record})
    graph_retrieval = result.get("graph_retrieval", record.get("graph_retrieval"))
    if graph_retrieval is None:
        graph_retrieval = graph_receipt(graph_mode, "off")
    run_record.update(run_id=result["run_id"], pipeline_trace=result["pipeline_trace"], rerank_mode_requested=rerank_mode,
                      graph_mode_requested=result.get("graph_mode_requested", graph_mode), graph_retrieval=graph_retrieval,
                      answer_status=result["status"], answer=result["answer"], answer_references=result["references"],
                      facts=result["facts"], calculations=result["calculations"], analysis=result["analysis"],
                      missing=result["missing"], answer_engine=result.get("answer_engine"),
                      generation_requests=result["generation_requests"], generation_usage=result["usage"],
                      error=result["error"], trace_scope="retrieval_and_answer")
    if result.get("fact_layer") is not None:
        run_record["fact_layer"] = result["fact_layer"]
    record_path = persist_query_record(run_record, os.environ.get(
        "FINANCIAL_RAG_QUERY_LOG_DIR", str(ROOT / "data/processed/query_runs")))
    if ops is not None:
        try:
            ops.telemetry.record_run(result, elapsed_ms=(time.perf_counter() - started) * 1000, entrypoint="ui",
                                     request_id=request_id, trace_path=record_path, rollout_id=rollout_id)
        except (ValueError, OSError, sqlite3.Error):
            pass
    rewrite = result.get("session_rewrite")
    turn = None
    if session and rewrite is not None and result.get("recap") is None:
        try:
            turn = persist_session_turn(store, session, rewrite, result, as_of_date=result.get("effective_as_of_date"),
                                        trace_path=record_path, verified_result=result, record_memory=True)
        except (SessionConflict, KeyError):
            st.warning("会话已更新，本次未写入会话历史。")
    if context_mode == "profile_memory" and profile_id:
        proposals = {}
        try:
            for candidate in extract_memory_proposals(query):
                proposal = profiles.propose_memory(
                    profile_id, **candidate, source_kind="user_utterance", source_session_id=session_id,
                    source_turn_id=turn["turn_id"] if turn else None, source_run_id=result["run_id"],
                    source_excerpt=query, audit_context={"request_id": request_id, "actor": "streamlit",
                                                         "method": "POST", "path": "demo/qa"},
                )
                if proposal["status"] == "pending":
                    proposals.setdefault(proposal["proposal_id"], proposal)
        except (ValueError, OSError, sqlite3.Error):
            st.warning("长期记忆提议写入未完成。")
        if proposals:
            result["memory_proposals"] = list(proposals.values())
    show_session_rewrite(rewrite)
    result.update(base_index_id=base_index_id, index_identity=identity, formatted=execution["formatted"] if execution else None,
                  coverage=record.get("coverage", {}), candidate_count=record.get("candidate_count_before_eligibility", 0),
                  strategy=record.get("strategy"), run_record=run_record, record_path=str(record_path),
                  governance_options=(as_of_date, registry_text), agent_options=(agent_mode, max_agent_steps),
                  memory_options=(context_mode, profile_id))
    st.session_state["last_demo_result"] = result
    render_result(result)
    render_feedback(result)


if __name__ == "__main__":
    main()
