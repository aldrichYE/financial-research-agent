"""Streamlit Demo：金融研报 RAG 问答系统。"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st
from streamlit import runtime


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from financial_report_rag.evaluation.feedback_loop import TRIAGE_CATEGORIES, FeedbackStore  # noqa: E402
from financial_report_rag.generation.answer_service import FLASH_BASE_URL, answer_question, default_deepseek_model  # noqa: E402
from financial_report_rag.generation.llm_client import DEFAULT_MAX_TOKENS, OpenAIChatClient, OpenAIChatConfig  # noqa: E402
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase  # noqa: E402
from financial_report_rag.retrieval.index_identity import default_index_dir, read_index_identity  # noqa: E402
from financial_report_rag.retrieval.query_service import persist_query_record  # noqa: E402


@dataclass(frozen=True)
class DemoConfig:
    """Cache the configured mode and selected index identity."""

    index_dir: str
    index_type: str = "flat"
    bm25_path: str = ""
    index_identity: str = ""
    retrieval_mode: str = "bm25"
    rerank_mode: str = "off"


@st.cache_resource(show_spinner=False)
def load_retriever(config: DemoConfig):
    from financial_report_rag.retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig

    settings = RoutedRetrieverConfig(index_dir=config.index_dir, index_type=config.index_type,
                                     bm25_path=config.bm25_path, retrieval_mode=config.retrieval_mode,
                                     rerank_mode=config.rerank_mode)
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


def apply_page_style() -> None:
    """注入少量页面样式，让 Demo 更适合现场展示。"""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }
        div[data-testid="stExpander"] {
            border-radius: 8px;
        }
        .status-card {
            border: 1px solid rgba(128, 128, 128, 0.28);
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
            background: rgba(128, 128, 128, 0.08);
            min-height: 4.2rem;
        }
        .status-card span {
            display: block;
            color: #9ca3af;
            font-size: 0.82rem;
            margin-bottom: 0.25rem;
        }
        .status-card strong {
            display: block;
            font-size: 1.05rem;
            line-height: 1.3;
            word-break: break-word;
        }
        .demo-subtitle {
            color: #4b5563;
            font-size: 0.98rem;
            margin-top: -0.4rem;
            margin-bottom: 1.2rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def sample_questions() -> dict[str, tuple[str, str]]:
    """提供可以一键填入的演示问题。"""
    return {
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
    """用暗色主题友好的小卡片展示运行状态。"""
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
        if governance := stages["prepare"]["output"].get("governance"):
            st.markdown("**财报版本与披露时点**")
            st.json(governance, expanded=False)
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


def render_result(result: dict) -> None:
    """渲染一次问答结果。"""
    if result.get("index_identity"):
        render_index_identity(result["index_identity"])
    render_pipeline_trace(result.get("pipeline_trace"))
    render_agent_loop(result.get("pipeline_trace"))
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


_FEEDBACK_LABELS = {
    "knowledge_gap": "知识缺口", "wrong_answer": "错答", "data_error": "数据错误", "analysis_bias": "分析偏差",
    "product_request": "产品建议", "bug": "功能故障", "ux_issue": "体验问题", "invalid": "无效反馈",
}


def render_feedback(result):
    if not result.get("record_path") or not result.get("run_id"):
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
                item = store.submit(trace_path=result["record_path"], run_id=run_id,
                                    rating=rating, category=category, comment=comment)
            except (OSError, ValueError, KeyError, TypeError):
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


def _submit_kb_pdf(kb, upload, version, filing_date, previous):
    if upload is None:
        st.warning("请先上传财报 PDF。")
        return
    try:
        with TemporaryDirectory(prefix="financial-kb-upload-") as directory:
            path = Path(directory) / Path(upload.name).name
            path.write_bytes(upload.getbuffer())
            if previous:
                _kb_action(kb.correct, path, supersedes_doc_id=previous,
                           filing_date=filing_date, report_version=version)
            else:
                _kb_action(kb.add, path, filing_date=filing_date)
    except OSError as exc:
        st.error(str(exc))


def render_kb_management(kb):
    receipt = st.session_state.pop("kb_action_result", None)
    if receipt:
        status = receipt.get("status")
        if status == "failed":
            st.error(f"入库任务失败。{receipt.get('error')} · {receipt['job_id']}")
        elif status == "noop_duplicate":
            st.info(f"noop_duplicate · 已登记 {receipt['doc_id']} · 当前版本 {receipt['kb_version_id']}")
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
    operation = st.radio("报告操作", ["新增", "更正 / 重述"], key="kb_upload_operation", horizontal=True)
    with st.form("kb_add_report"):
        upload = st.file_uploader("上传 PDF", type=["pdf"], key="kb_upload")
        date = st.text_input("披露日期（YYYY-MM-DD）", key="kb_filing_date").strip() or None
        prior, version = None, "original"
        if operation == "更正 / 重述" and active:
            prior = st.selectbox("被更正报告", list(active), format_func=lambda doc_id: active[doc_id], key="kb_supersedes")
            version = st.selectbox("报告版本", ["restated", "revised", "corrected"], key="kb_report_version")
        if st.form_submit_button("提交入库", disabled=operation != "新增" and prior is None):
            _submit_kb_pdf(kb, upload, version, date, prior)
    if active:
        with st.form("kb_deprecate"):
            document = st.selectbox("停用文档", list(active), format_func=lambda doc_id: active[doc_id], key="kb_deprecate_doc")
            reason = st.text_input("停用原因")
            if st.form_submit_button("停用并发布"):
                _kb_action(kb.deprecate, document, reason=reason)
    st.subheader("版本历史")
    st.dataframe(versions, hide_index=True)
    historical = [row["kb_version_id"] for row in versions if not row["current"]]
    if historical:
        selected = st.selectbox("回滚到历史快照", historical, key="kb_rollback_version")
        if st.button("回滚并生效", key="kb_rollback"):
            _kb_action(kb.rollback, selected)
    st.subheader("入库任务")
    st.dataframe([{key: row.get(key) for key in ("job_id", "operation", "status", "failed_phase",
                                               "updated_at", "error")} for row in catalog["jobs"]], hide_index=True)
    pending = [row["job_id"] for row in catalog["jobs"] if row["status"] not in {"published", "noop_duplicate"}]
    if pending:
        job_id = st.selectbox("待恢复任务", pending, key="kb_resume_job")
        if st.button("恢复入库", key="kb_resume"):
            _kb_action(kb.resume, job_id)


def main() -> None:
    """启动 Streamlit 页面。"""
    st.set_page_config(page_title="金融研报 RAG Demo", layout="wide")
    apply_page_style()
    st.title("金融研报 RAG Demo")
    st.markdown(
        '<div class="demo-subtitle">输入问题后，系统会展示路由策略、召回证据、最终回答、引用来源，并支持下载对应 PDF。</div>',
        unsafe_allow_html=True,
    )

    identity, index_error = None, None
    with st.sidebar:
        st.header("运行配置")
        selected_directory = st.text_input(
            "索引目录", value=str(default_index_dir(ROOT)), key="index_directory",
            help="可选择既有索引目录或受管知识库根目录。",
        )
        selected_path = (ROOT / Path(selected_directory).expanduser()).resolve()
        kb = KnowledgeBase(selected_path)
        try:
            pinned_version = None
            if (selected_path / "current.json").is_file():
                versions = kb.versions()
                pinned_version = st.selectbox("知识库版本", [None, *[row["kb_version_id"] for row in versions]],
                                              format_func=lambda value: value or "当前生效版本",
                                              key="kb_version")
            identity = read_index_identity(selected_path, kb_version=pinned_version)
            if identity.get("kb_root"):
                kb = KnowledgeBase(identity["kb_root"])
            render_index_identity(identity)
            if identity["fact_chunk_count"]:
                st.caption("完整证据上下文预算：4096 tokens（包含引用头；超预算整块跳过）。")
        except (OSError, ValueError, TypeError) as exc:
            index_error = str(exc)
            st.error(f"所选索引不可用：{index_error}")
        modes = ["auto", "hybrid", "dense", "bm25"]
        default_mode = "auto" if identity and identity.get("index_mode") == "hybrid" else "bm25"
        retrieval_mode = st.selectbox("检索模式", modes, index=modes.index(default_mode), key="retrieval_mode")
        rerank_modes = ["off", "auto", "cloud"]
        hybrid_index = bool(identity and identity.get("index_mode") == "hybrid")
        rerank_mode = st.selectbox("语义精排", rerank_modes, index=1 if hybrid_index else 0,
                                  key="rerank_hybrid" if hybrid_index else "rerank_bm25",
                                  disabled=not hybrid_index)
        agent_modes = ["off", "auto"]
        agent_mode = st.selectbox("受控补检 Agent", agent_modes, index=1 if hybrid_index else 0,
                                  key="agent_hybrid" if hybrid_index else "agent_bm25")
        max_agent_steps = st.selectbox("最大补检步数", [1, 2], index=1, key="max_agent_steps",
                                       disabled=agent_mode == "off")
        dual_filter = hybrid_index and retrieval_mode in {"hybrid", "auto"}
        st.caption("过滤策略：定向 + 通用" if dual_filter else "过滤策略：定向")
        actual_mode = st.empty()
        actual_mode.caption("实际检索模式：待查询")
        as_of_date = st.text_input("截止时点（可选，YYYY-MM-DD）", key="as_of_date",
                                   help="只使用截止日已披露且可核验的财报。").strip() or None
        registry_text = st.text_input("版本登记表路径（可选）", key="version_registry").strip()
        version_registry = (ROOT / Path(registry_text).expanduser()) if registry_text else None
        dry_run = st.checkbox("只检索证据（不调用生成模型）", value=True, key="retrieval_only")
        model = default_deepseek_model()
        timeout = st.number_input("超时秒数", min_value=10, max_value=300, value=90, step=10)
        st.caption(f"DeepSeek 模型：{model}")

    qa, management = st.tabs(["财报问答", "知识库管理"])
    with management:
        try:
            render_kb_management(kb)
        except (ValueError, OSError) as exc:
            st.error(str(exc))
    with qa:
        render_qa(identity, retrieval_mode, rerank_mode, actual_mode, as_of_date, registry_text,
                  version_registry, dry_run, agent_mode, max_agent_steps, model, timeout)


def render_qa(identity, retrieval_mode, rerank_mode, actual_mode, as_of_date, registry_text,
              version_registry, dry_run, agent_mode, max_agent_steps, model, timeout):
    samples = sample_questions()
    st.subheader("示例问题")
    cols = st.columns(len(samples))
    for col, (label, (sample_type, sample_query)) in zip(cols, samples.items()):
        if col.button(label, width="stretch"):
            st.session_state["question_type"] = sample_type
            st.session_state["query"] = sample_query

    st.subheader("输入问题")
    question_types = ["auto", "fact", "compare", "summary"]
    question_type = st.radio(
        "问题类型",
        options=question_types,
        horizontal=True,
        index=question_types.index(st.session_state.get("question_type", "auto")),
    )
    query = st.text_area(
        "问题",
        value=st.session_state.get("query", samples["单项事实"][1]),
        height=90,
    )
    run = st.button("开始问答", key="run_answer", type="primary", width="stretch", disabled=identity is None)
    if identity is None:
        st.info("请在左侧明确选择可用索引。当前未加载其他索引。")
        return
    config = DemoConfig(index_dir=identity["index_dir"], bm25_path=identity["bm25_path"],
                        index_identity=identity["identity_id"], retrieval_mode=retrieval_mode, rerank_mode=rerank_mode)

    if not run:
        last_result = st.session_state.get("last_demo_result")
        if (last_result and last_result.get("index_identity", {}).get("identity_id") == identity["identity_id"]
                and last_result.get("run_record", {}).get("retrieval_mode_requested") == retrieval_mode
                and last_result.get("run_record", {}).get("rerank_mode_requested") == rerank_mode
                and last_result.get("governance_options") == (as_of_date, registry_text)
                and last_result.get("agent_options") == (agent_mode, max_agent_steps)):
            show_actual_mode(actual_mode, last_result["run_record"])
            st.caption("以下为当前索引的上一次问答结果。修改问题后，请重新点击“开始问答”刷新。")
            render_result(last_result)
            render_feedback(last_result)
        else:
            st.info("可以先点一个示例问题，也可以直接输入自己的问题。")
        return

    if not query.strip():
        st.warning("请先输入问题。")
        return

    def client():
        return build_client(os.getenv("DEEPSEEK_API_KEY", ""), FLASH_BASE_URL, model, float(timeout), DEFAULT_MAX_TOKENS)

    with st.spinner("正在检索及核对证据..."):
        result, execution = answer_question(lambda: load_retriever(config), query.strip(), question_type,
                                            index_identity=identity, client_factory=client, dry_run=dry_run,
                                            as_of_date=as_of_date, version_registry=version_registry,
                                            agent_mode=agent_mode, max_agent_steps=max_agent_steps)
    record = execution["record"] if execution else {
        "index_identity": identity, "query": query.strip(), "retrieval_mode_requested": retrieval_mode,
        "retrieval_mode_actual": None, "fallback_reason": None, "error": result.get("error"),
    }
    show_actual_mode(actual_mode, record)
    run_record = retrieval_run_record({"query_record": record})
    run_record.update(run_id=result["run_id"], pipeline_trace=result["pipeline_trace"], rerank_mode_requested=rerank_mode,
                      answer_status=result["status"], answer=result["answer"], answer_references=result["references"],
                      facts=result["facts"], calculations=result["calculations"], analysis=result["analysis"],
                      missing=result["missing"], answer_engine=result.get("answer_engine"),
                      generation_requests=result["generation_requests"], generation_usage=result["usage"],
                      error=result["error"], trace_scope="retrieval_and_answer")
    record_path = persist_query_record(run_record, os.environ.get(
        "FINANCIAL_RAG_QUERY_LOG_DIR", str(ROOT / "data/processed/query_runs")))
    result.update(index_identity=identity, formatted=execution["formatted"] if execution else None,
                  coverage=record.get("coverage", {}), candidate_count=record.get("candidate_count_before_eligibility", 0),
                  strategy=record.get("strategy"), run_record=run_record, record_path=str(record_path),
                  governance_options=(as_of_date, registry_text), agent_options=(agent_mode, max_agent_steps))
    st.session_state["last_demo_result"] = result
    render_result(result)
    render_feedback(result)


if __name__ == "__main__":
    main()
