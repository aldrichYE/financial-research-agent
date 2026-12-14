#!/usr/bin/env python
"""基于 routed 检索结果调用 LLM 生成答案。"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
import os
import sqlite3
import sys
import time
from dataclasses import fields
from datetime import datetime
from pathlib import Path


def find_project_root() -> Path:
    """从脚本位置向上查找项目根目录。"""
    for parent in Path(__file__).resolve().parents:
        if (parent / "src" / "financial_report_rag").exists():
            return parent
    raise RuntimeError("无法定位项目根目录")


ROOT = find_project_root()
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from financial_report_rag.generation.context_formatter import ContextFormatConfig  # noqa: E402
from financial_report_rag.retrieval.index_identity import default_index_dir, read_index_identity  # noqa: E402
from financial_report_rag.generation.llm_client import DEFAULT_MAX_TOKENS, OpenAIChatClient, OpenAIChatConfig  # noqa: E402
from financial_report_rag.generation.answer_service import answer_question, default_deepseek_model  # noqa: E402
from financial_report_rag.generation.provider import resolve_provider_route  # noqa: E402
from financial_report_rag.generation.summary_evidence import SummaryEvidenceConfig  # noqa: E402
from financial_report_rag.service.context_mode import CONTEXT_MODES, ContextModeError, select_context_mode  # noqa: E402
from financial_report_rag.service.memory_store import ProfileMemoryStore, SessionWorkingMemory, validate_profile_id  # noqa: E402
from financial_report_rag.service.session_store import SessionConflict, SessionStore, persist_session_turn  # noqa: E402


def parse_args() -> argparse.Namespace:
    """读取回答生成参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--query", help="单条问题。")
    input_group.add_argument("--eval", help="评测集 JSON/JSONL，批量生成答案。")
    parser.add_argument("--question-type", choices=["auto", "fact", "compare", "summary"], default="auto")
    parser.add_argument("--output", default="data/generated/routed_answers.jsonl")
    parser.add_argument("--trace-output", help="将完整十阶段 Trace 另写到新 JSONL 文件")
    parser.add_argument("--limit", type=int, default=0, help="批量模式最多处理多少条，0 表示不限制。")
    parser.add_argument("--start", type=int, default=0, help="批量模式从第几条开始处理。")
    parser.add_argument("--only-question-type", choices=["auto", "fact", "compare", "summary"], default="", help="批量模式只处理某类问题。")
    parser.add_argument("--dry-run", action="store_true", help="只保存 prompt 和上下文，不调用 API。")

    parser.add_argument("--provider", choices=["deepseek", "openai", "custom"],
                        help="默认 DeepSeek，显式选择旧 OPENAI_API_KEY 时沿用 OpenAI 配置。")
    parser.add_argument("--api-key-env", help="凭据环境变量名。自定义模式须显式指定。")
    parser.add_argument("--base-url", default="", help="自定义模式须显式指定端点。OpenAI 模式支持 OPENAI_BASE_URL。")
    parser.add_argument("--model", default="", help="自定义模式须显式指定模型。OpenAI 模式支持 OPENAI_MODEL。")
    parser.add_argument("--max-requests", type=int, help="本批真实生成调用上限，到达即停。")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)

    parser.add_argument("--planner-mode", choices=["rules", "legacy_single"], default="rules")
    parser.add_argument("--agent-mode", choices=["off", "auto"], default="off", help="是否按证据缺口执行受控补检。")
    parser.add_argument("--max-agent-steps", type=int, choices=range(3), default=2, help="最多补检 0 至 2 步。")
    parser.add_argument("--as-of-date", help="只使用该日期已披露的有效报告，格式 YYYY-MM-DD。")
    parser.add_argument("--context-mode", choices=CONTEXT_MODES, help="上下文模式。有会话时默认为 session_working。")
    parser.add_argument("--session-id", help="多轮会话 ID。")
    parser.add_argument("--profile-id", help="profile_memory 使用的长期偏好 ID。")
    parser.add_argument("--session-db", type=Path, help="会话和研究白板 SQLite 路径。")
    parser.add_argument("--memory-db", type=Path, help="长期偏好 SQLite 路径。")
    parser.add_argument("--version-registry", type=Path, help="可选的报告版本登记表 JSON。")
    parser.add_argument("--ops-db", type=Path, help="运行遥测 SQLite 路径。")
    parser.add_argument("--kb-version", help="固定受管 KB 的历史快照版本。")
    parser.add_argument("--index-dir", help="覆盖环境变量或默认发现的索引目录。")
    parser.add_argument("--index-type", choices=["flat", "ivf", "hnsw"], default="flat")
    parser.add_argument("--bm25-path", default="")
    parser.add_argument("--retrieval-mode", choices=["bm25", "dense", "auto", "hybrid"], default="bm25",
                        help="BM25、严格向量、自动降级或严格混合检索。")
    parser.add_argument("--rerank-mode", choices=["off", "auto", "cloud"],
                        help="云端语义精排。混合索引默认 auto，纯 BM25 索引默认 off。")
    parser.add_argument("--graph-mode", choices=["off", "auto", "on"], default="off")
    parser.add_argument("--graph-db", dest="graph_db_path", help="可选的候选 graph.sqlite 路径。")
    parser.add_argument("--embedding-model", default="models/bge-large-zh-v1.5")
    parser.add_argument("--embedding-backend", choices=["sentence-transformers", "flagembedding", "ollama", "openai-compatible"], default="sentence-transformers")
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--embedding-max-length", type=int, default=512)
    parser.add_argument("--reranker-model", default="models/bge-reranker-v2-m3")
    parser.add_argument("--reranker-backend", choices=["flagembedding", "transformers"], default="transformers")
    parser.add_argument("--reranker-batch-size", type=int, default=2)
    parser.add_argument("--reranker-max-length", type=int, default=512)
    parser.add_argument("--score-activation", choices=["none", "sigmoid"], default="none")
    parser.add_argument("--score-threshold", type=float, default=None)
    parser.add_argument("--relative-drop-threshold", type=float, default=None)
    parser.add_argument("--use-fp16", action="store_true")
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--vector-weight", type=float, default=0.6)
    parser.add_argument("--bm25-weight", type=float, default=0.4)
    parser.add_argument("--fusion", choices=["weighted", "rrf"], default="weighted")
    parser.add_argument("--rrf-k", type=int, default=60)

    parser.add_argument("--parent-window-pages", type=int, default=0)
    parser.add_argument("--parent-max-chars", type=int, default=0)
    parser.add_argument("--fact-top-k", type=int, default=6)
    parser.add_argument("--compare-candidate-top-k", type=int, default=20)
    parser.add_argument("--compare-entity-top-k", type=int, default=8)
    parser.add_argument("--compare-top-k", type=int, default=6)
    parser.add_argument("--summary-candidate-top-k", type=int, default=50)
    parser.add_argument("--summary-top-k", type=int, default=8)
    parser.add_argument("--summary-per-source", type=int, default=2)

    parser.add_argument("--max-contexts", type=int, default=8)
    parser.add_argument("--max-chars-per-context", type=int, default=None)
    parser.add_argument("--max-total-context-chars", type=int, default=None)
    parser.add_argument("--summary-evidence-pack", action="store_true", help="仅对 summary 题启用证据包压缩和专属 prompt。")
    parser.add_argument("--summary-evidence-points-per-context", type=int, default=6)
    parser.add_argument("--summary-evidence-max-chars", type=int, default=7000)
    args = parser.parse_args()
    if args.index_dir is None:
        args.index_dir = str(default_index_dir(ROOT))
    return args


def resolve_path(path_text: str) -> Path:
    """把项目相对路径解析为绝对路径。"""
    path = Path(path_text).expanduser()
    if path.is_absolute():
        return path
    return ROOT / path


def display_path(path: Path) -> str:
    """优先显示项目相对路径，项目外路径则原样显示。"""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def build_retriever(args: argparse.Namespace):
    """Build the shared retriever for all question types."""
    from financial_report_rag.retrieval.routed_retriever import (
        RoutedRetrievalConfig, RoutedRetriever, RoutedRetrieverConfig,
    )
    settings = {f.name: getattr(args, f.name) for f in fields(RoutedRetrieverConfig) if hasattr(args, f.name)}
    settings["normalize_embeddings"] = not args.no_normalize
    route = {f.name: getattr(args, f.name) for f in fields(RoutedRetrievalConfig) if hasattr(args, f.name)}
    return RoutedRetriever(RoutedRetrieverConfig(**settings), RoutedRetrievalConfig(**route), base_dir=ROOT)


def resolve_provider(args: argparse.Namespace) -> tuple[str, str, str]:
    provider = getattr(args, "provider", None)
    deepseek = provider == "deepseek" or (provider is None and args.api_key_env in (None, "DEEPSEEK_API_KEY"))
    model = args.model or (default_deepseek_model() if deepseek else "")
    return resolve_provider_route(provider=provider, key_env=args.api_key_env, base_url=args.base_url, model=model)


def build_llm_client(args: argparse.Namespace) -> OpenAIChatClient | None:
    """按需从预先核对的供应商配置构建客户端。"""
    if args.dry_run:
        return None
    key_env, base_url, model = resolve_provider(args)
    api_key = os.getenv(key_env, "")
    return OpenAIChatClient(
        OpenAIChatConfig(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.timeout, max_retries=0,
        )
    )


def iter_questions(args: argparse.Namespace) -> list[dict]:
    """读取单条问题或批量评测集问题。"""
    if args.query:
        return [
            {
                "question_id": "manual_001",
                "question_type": args.question_type,
                "query": args.query,
            }
        ]

    rows = load_rows(resolve_path(args.eval))
    questions = []
    for row in rows:
        query = str(row.get("query") or "").strip()
        if not query:
            continue
        question_type = str(row.get("question_type") or "auto")
        if args.only_question_type and question_type != args.only_question_type:
            continue
        questions.append(
            {
                "question_id": str(row.get("question_id") or row.get("id") or f"sample_{len(questions) + 1:03d}"),
                "question_type": question_type,
                "query": query,
            }
        )
    if args.start:
        questions = questions[args.start :]
    if args.limit > 0:
        questions = questions[: args.limit]
    return questions


def load_rows(path: Path) -> list[dict]:
    """读取 JSON 数组或 JSONL 文件。"""
    if path.suffix.lower() == ".jsonl":
        rows: list[dict] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("cases"), list):
        return data["cases"]
    if isinstance(data, dict) and isinstance(data.get("data"), list):
        return data["data"]
    raise ValueError(f"不支持的评测集格式：{path}")


def generate_one(question, retriever_factory, client_factory, identity, args, *,
                 remaining_requests=None, memory_options=None):
    native = bool(identity.get("fact_chunk_count"))
    context_config = ContextFormatConfig(
        max_contexts=args.max_contexts,
        max_chars_per_context=(0 if native else 1800) if args.max_chars_per_context is None else args.max_chars_per_context,
        max_total_chars=(0 if native else 9000) if args.max_total_context_chars is None else args.max_total_context_chars,
        token_budget=4096 if native else None,
    )
    summary = SummaryEvidenceConfig(max_points_per_context=args.summary_evidence_points_per_context,
                                   max_total_chars=args.summary_evidence_max_chars) if args.summary_evidence_pack else None
    steps = getattr(args, "max_agent_steps", 2)
    if remaining_requests is not None:
        steps = min(steps, max(0, remaining_requests - 1))
    result, execution = answer_question(
        retriever_factory, question["query"], question["question_type"], index_identity=identity,
        client_factory=client_factory, question_id=question["question_id"], context_config=context_config,
        dry_run=args.dry_run, summary_config=summary, as_of_date=getattr(args, "as_of_date", None),
        version_registry=getattr(args, "version_registry", None),
        planner_mode=getattr(args, "planner_mode", "rules"),
        agent_mode=getattr(args, "agent_mode", "off"), max_agent_steps=steps,
        graph_mode_requested=getattr(args, "graph_mode", "off"), **(memory_options or {}))
    record = execution["record"] if execution else {}
    row = {**result, "question_id": question["question_id"], "strategy": record.get("strategy"),
           "dry_run": args.dry_run, "generated_at": datetime.now().isoformat(timespec="seconds"),
           "context_token_count": record.get("token_count"), "context_skipped": record.get("skipped", []),
           "context_text": record.get("context", "") if args.dry_run else "",
           "context_references": record.get("references", []),
           "embedding_usage": record.get("embedding_usage"),
           "coverage": record.get("coverage", {}).get("code"),
           "retrieval_mode_requested": record.get("retrieval_mode_requested", args.retrieval_mode),
           "retrieval_mode_actual": record.get("retrieval_mode_actual"),
           "fallback_reason": record.get("fallback_reason")}
    return row


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """追加写入 JSONL。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()


def main() -> None:
    """执行回答生成。"""
    args = parse_args()
    try:
        context_mode = select_context_mode(getattr(args, "context_mode", None),
                                           session_id=getattr(args, "session_id", None),
                                           profile_id=getattr(args, "profile_id", None))
        if context_mode == "profile_memory":
            validate_profile_id(args.profile_id)
        if not args.dry_run:
            resolve_provider(args)
    except ValueError as exc:
        raise SystemExit(f"生成配置错误：{exc}") from None
    questions = iter_questions(args)
    if not questions:
        raise SystemExit("没有可处理的问题。")

    session_id = getattr(args, "session_id", None) if context_mode != "stateless" else None
    sessions = (SessionStore(getattr(args, "session_db", None) or os.getenv("FINANCIAL_RAG_SESSION_DB")
                             or ROOT / "work/service/sessions.sqlite") if session_id else None)
    working_memory = SessionWorkingMemory(sessions) if sessions is not None else None
    profiles = (ProfileMemoryStore(getattr(args, "memory_db", None) or os.getenv("FINANCIAL_RAG_MEMORY_DB")
                                   or ROOT / "work/service/memory.sqlite")
                if context_mode == "profile_memory" else None)

    @lru_cache(maxsize=1)
    def retriever_for(path):
        settings = argparse.Namespace(**vars(args))
        settings.index_dir = path
        settings.kb_version = None
        return build_retriever(settings)

    def retriever():
        if index_problem is not None:
            raise index_problem
        return retriever_for(identity["index_dir"])

    @lru_cache(maxsize=1)
    def client():
        return build_llm_client(args)

    directory = resolve_path(args.index_dir)
    def pin_index():
        try:
            return read_index_identity(directory, index_type=args.index_type,
                                       kb_version=getattr(args, "kb_version", None),
                                       bm25_path=resolve_path(args.bm25_path) if args.bm25_path else None), None
        except (OSError, ValueError, TypeError) as error:
            return {"index_dir": str(directory)}, error

    identity, index_problem = pin_index()
    output_path = resolve_path(args.output)
    trace_path = resolve_path(args.trace_output) if args.trace_output else None
    if trace_path:
        if trace_path.resolve() == output_path.resolve():
            raise SystemExit("--trace-output 须与 --output 不同")
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.touch(exist_ok=False)
    from financial_report_rag.governance.telemetry import OpsTelemetryStore

    try:
        telemetry = OpsTelemetryStore(getattr(args, "ops_db", None) or os.getenv("FINANCIAL_RAG_OPS_DB")
                                      or ROOT / "work/governance/ops.sqlite")
    except (ValueError, OSError, sqlite3.Error):
        telemetry = None
    failed = False
    used = 0
    for index, question in enumerate(questions, start=1):
        if not args.dry_run and args.max_requests is not None and used >= args.max_requests:
            print(f"生成预算已用 {used}/{args.max_requests}，剩余 {len(questions) - index + 1} 题未运行。")
            break
        remaining = args.max_requests - used if not args.dry_run and args.max_requests is not None else None
        if index > 1 and not getattr(args, "kb_version", None) and (directory / "current.json").is_file():
            identity, index_problem = pin_index()
        memory_options, session = {}, None
        if context_mode != "stateless" or getattr(args, "context_mode", None) is not None:
            memory = {}
            memory_options = {"context_mode": context_mode, "memory_context": memory}
            if sessions is not None:
                session = sessions.get_session(session_id, recent=3)
                if session is None:
                    raise SystemExit("会话不存在。")
                board = working_memory.get(session_id)
                memory.update(
                    history=[turn for turn in session["turns"] if turn.get("kb_version_id") == identity.get("kb_version_id")],
                    constraints=board["session_constraints"], findings=board["pinned_findings"],
                )
                memory_options["session_id"] = session_id
            if profiles is not None:
                memory.update(profile_id=args.profile_id, profile=profiles.get_profile(args.profile_id))
        started = time.perf_counter()
        try:
            row = generate_one(question, retriever, client, identity, args, remaining_requests=remaining,
                               **({"memory_options": memory_options} if memory_options else {}))
        except ContextModeError as exc:
            raise SystemExit(f"上下文配置错误：{exc}") from None
        used += row["generation_requests"]
        failed |= row["status"] == "error"
        write_jsonl(output_path, [row])
        if trace_path:
            write_jsonl(trace_path, [row["pipeline_trace"]])
        if session is not None and row.get("session_rewrite") is not None and row.get("recap") is None:
            try:
                persist_session_turn(sessions, session, row["session_rewrite"], row,
                                     as_of_date=row.get("effective_as_of_date"), trace_path=trace_path or output_path,
                                     verified_result=row, record_memory=True)
            except (SessionConflict, KeyError):
                print("会话已更新，本次结果未写入会话历史。", file=sys.stderr)
                failed = True
        if telemetry is not None:
            try:
                telemetry.record_run(row, elapsed_ms=(time.perf_counter() - started) * 1000,
                                     entrypoint="cli", trace_path=trace_path or output_path)
            except (ValueError, OSError, RuntimeError, KeyError, sqlite3.Error):
                print("运行遥测写入失败。", file=sys.stderr)
        print(f"[{index}/{len(questions)}] wrote {question['question_id']} -> {display_path(output_path)}")
        actual = row.get("retrieval_mode_actual")
        if row.get("fact_layer") is not None:
            layer = row["fact_layer"]
            print(f"财务事实快照：{layer['kb_version_id']} · 原文解释：{layer['dual_engine']['status']}")
        if actual:
            message = f"实际检索模式：{actual}"
            if actual == "bm25_fallback":
                message += f"。{row['fallback_reason']}"
            print(message)
        if row["answer"]:
            print(row["answer"])
        error = row.get("error") or {}
        if error.get("detail"):
            print(error["detail"], file=sys.stderr)
        if error.get("http_status") in (401, 403):
            break
        if args.sleep_seconds > 0 and index < len(questions):
            time.sleep(args.sleep_seconds)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
