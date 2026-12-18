"""FastAPI access to the same financial question answering and KB runtime."""
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import date
from functools import cache
from hashlib import sha256
import hmac
import json
import logging
import math
import os
from pathlib import Path
import re
import secrets
import sqlite3
from threading import BoundedSemaphore, Event, Lock
import time
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.staticfiles import StaticFiles
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.datastructures import UploadFile as FormFile
from starlette.exceptions import HTTPException as StarletteHTTPException

from .. import access
from ..facts.answer_path import restatement_evidence
from ..analysis import AnalysisEngine
from ..analysis.engine import annual_catalog
from ..evaluation.feedback_loop import FeedbackStore, _clean_feedback
from ..facts.answer_path import render_fact_answer
from ..facts.version_diff import diff_kb_snapshots, scan_snapshot_restatements
from ..generation.answer_service import FLASH_BASE_URL, _render_grounded, answer_question, default_deepseek_model
from ..generation.llm_client import OpenAIChatClient, OpenAIChatConfig, create_shared_http_client
from ..graph.store import GRAPH_STORE_NAME, read_graph_summary
from ..ingestion.kb_lifecycle import KnowledgeBase, _read, _write
from ..ingestion.kb_maintenance import gc_snapshots
from ..governance.runtime import OpsRuntime
from ..governance.rollout import RolloutConflict
from ..pipeline_trace import _safe_snapshot, current_trace_stages, public_payload
from ..retrieval.evidence_evaluator import pre_generation_summary
from ..request_context import REQUEST_ID_PATTERN, RequestDisconnected, check_request_connected, request_scope
from ..retrieval.index_identity import default_index_dir, read_index_identity, resolve_snapshot
from ..retrieval.routed_retriever import GraphUnavailableError, graph_receipt
from ..retrieval.snapshot_leases import snapshot_lease
from .analysis_inputs import AnalysisInput, AnalysisQueryInput
from .audit import AuditWriter
from .context_mode import ContextModeError, recap_session_findings, select_context_mode
from .idempotency import IdempotencyConflict, IdempotencyStore, Replay, fingerprint
from .job_runner import JobRunner, UploadError
from .memory_store import (
    ProfileMemoryStore, SessionWorkingMemory, bookmark_audit_summary, bookmark_source_fields,
    bookmark_verification_receipt, evaluate_bookmark, evaluate_findings, extract_memory_proposals,
    make_verified_finding, resolve_bookmark_snapshot, restore_bookmark_to_session, validate_profile_id,
)
from .retriever_pool import RetrieverPool
from .session_store import SessionConflict, SessionStore, persist_session_turn

_LOGGER = logging.getLogger(__name__)
_ProfileID = Annotated[str, Field(pattern=r"^[A-Za-z0-9_.-]{1,80}$")]
_MESSAGES = {
    "forbidden": "当前权限不允许访问。",
    "timeout": "查询超过时间限制。",
    "analysis_not_matched": "未命中年度分析模板。",
    "analysis_unavailable": "分析快照或财务事实不可用。",
    "unauthorized": "需要有效的 Bearer Token。", "rate_limited": "请求频率超过限制。",
    "invalid_request": "请求参数无效。", "not_found": "指定资源不存在。",
    "invalid_idempotency_key": "请提供一个 1 至 128 位的安全幂等键，仅允许英文字母、数字及 _ . : -。",
    "idempotency_conflict": "该幂等键已用于其他请求，请为新操作使用新的幂等键。",
    "idempotency_in_progress": "相同请求正在处理中，请稍后使用原幂等键重试。",
    "session_conflict": "会话已更新，请重新获取最新会话后重试。",
    "invalid_filename": "仅接收文件名安全的 PDF。", "invalid_pdf": "上传内容须为 PDF。",
    "upload_too_large": "PDF 大小超过限制。", "kb_unavailable": "请为服务配置已初始化的受管知识库。",
    "index_unavailable": "所选索引或历史快照不可用。", "answer_failed": "本次问答未能完成核验。",
    "graph_unavailable": "当前索引的财报知识图谱不可用。",
    "memory_unavailable": "长期记忆存储暂不可用。",
    "job_conflict": "当前任务状态不允许恢复。", "internal_error": "服务未能完成请求。",
    "method_not_allowed": "接口不支持该请求方法。",
    "rollout_conflict": "灰度状态、候选门禁或 SLO 未满足当前操作条件。",
}

# Declarative route auth baseline checked by the CI route auth gate.
# Every HTTP route on the FastAPI app MUST be listed here with its exact auth tier.
ROUTE_AUTH_POLICY: dict[tuple[str, str], str] = {
    ("GET", "/healthz"): "public",
    ("GET", "/readyz"): "public",
    ("POST", "/v1/analysis/run"): "api_token",
    ("POST", "/v1/analysis/query"): "api_token",
    ("POST", "/v1/qa"): "api_token",
    ("POST", "/v1/qa/stream"): "api_token",
    ("POST", "/v1/sessions"): "api_token",
    ("GET", "/v1/sessions"): "api_token",
    ("GET", "/v1/sessions/{session_id}"): "api_token",
    ("PUT", "/v1/sessions/{session_id}/title"): "api_token",
    ("GET", "/v1/sessions/{session_id}/turns/{turn_id}/evidence"): "api_token",
    ("DELETE", "/v1/sessions/{session_id}"): "api_token",
    ("GET", "/v1/memory/profiles/{profile_id}"): "strict_bearer_required",
    ("PUT", "/v1/memory/profiles/{profile_id}"): "strict_bearer_required",
    ("DELETE", "/v1/memory/profiles/{profile_id}"): "strict_bearer_required",
    ("GET", "/v1/memory/profiles/{profile_id}/proposals"): "strict_bearer_required",
    ("POST", "/v1/memory/profiles/{profile_id}/proposals"): "strict_bearer_required",
    ("POST", "/v1/memory/profiles/{profile_id}/proposals/{proposal_id}/confirm"): "strict_bearer_required",
    ("POST", "/v1/memory/profiles/{profile_id}/proposals/{proposal_id}/reject"): "strict_bearer_required",
    ("GET", "/v1/memory/profiles/{profile_id}/memories"): "strict_bearer_required",
    ("PUT", "/v1/memory/profiles/{profile_id}/memories/{memory_id}"): "strict_bearer_required",
    ("POST", "/v1/memory/profiles/{profile_id}/memories/{memory_id}/revoke"): "strict_bearer_required",
    ("DELETE", "/v1/memory/profiles/{profile_id}/memories/{memory_id}"): "strict_bearer_required",
    ("POST", "/v1/memory/profiles/{profile_id}/bookmarks"): "strict_bearer_required",
    ("GET", "/v1/memory/profiles/{profile_id}/bookmarks"): "strict_bearer_required",
    ("GET", "/v1/memory/profiles/{profile_id}/bookmarks/{bookmark_id}"): "strict_bearer_required",
    ("PUT", "/v1/memory/profiles/{profile_id}/bookmarks/{bookmark_id}"): "strict_bearer_required",
    ("DELETE", "/v1/memory/profiles/{profile_id}/bookmarks/{bookmark_id}"): "strict_bearer_required",
    ("POST", "/v1/memory/profiles/{profile_id}/bookmarks/{bookmark_id}/restore"): "strict_bearer_required",
    ("POST", "/v1/memory/profiles/{profile_id}/bookmarks/{bookmark_id}/reverify"): "strict_bearer_required",
    ("GET", "/v1/sessions/{session_id}/working-memory"): "strict_bearer_required",
    ("DELETE", "/v1/sessions/{session_id}/working-memory"): "strict_bearer_required",
    ("PUT", "/v1/sessions/{session_id}/constraints"): "strict_bearer_required",
    ("POST", "/v1/sessions/{session_id}/recap"): "strict_bearer_required",
    ("GET", "/v1/kb/status"): "api_token",
    ("GET", "/v1/kb/versions"): "api_token",
    ("GET", "/v1/kb/graph/summary"): "api_token",
    ("POST", "/v1/kb/diff"): "api_token",
    ("POST", "/v1/kb/documents/batch"): "api_token",
    ("POST", "/v1/kb/documents"): "api_token",
    ("POST", "/v1/kb/deprecate"): "api_token",
    ("POST", "/v1/kb/rollback"): "api_token",
    ("GET", "/v1/kb/jobs/{job_id}"): "api_token",
    ("POST", "/v1/kb/jobs/{job_id}/resume"): "api_token",
    ("POST", "/v1/feedback"): "api_token",
    ("GET", "/v1/ops/summary"): "strict_bearer_required",
    ("GET", "/v1/ops/audit"): "strict_bearer_required",
    ("POST", "/v1/ops/feedback/promote"): "strict_bearer_required",
    ("GET", "/v1/ops/gc/preview"): "strict_bearer_required",
    ("POST", "/v1/ops/gc"): "strict_bearer_required",
    ("GET", "/v1/ops/samples"): "strict_bearer_required",
    ("POST", "/v1/ops/samples/export"): "strict_bearer_required",
    ("GET", "/v1/ops/gates"): "strict_bearer_required",
    ("POST", "/v1/ops/gates/evaluate"): "strict_bearer_required",
    ("GET", "/v1/ops/rollout"): "strict_bearer_required",
    ("POST", "/v1/ops/rollout/start"): "strict_bearer_required",
    ("POST", "/v1/ops/rollout/evaluate"): "strict_bearer_required",
    ("POST", "/v1/ops/rollout/promote"): "strict_bearer_required",
    ("POST", "/v1/ops/rollout/rollback"): "strict_bearer_required",
}
_VALID_AUTH_TIERS = {"public", "api_token", "strict_bearer_required"}
_OPENAPI_DOC_PATHS = {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}
_KEY_PATTERN = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
_WRITE_POSTS = {
    "/v1/sessions", "/v1/feedback",
    "/v1/kb/documents/batch", "/v1/kb/documents", "/v1/kb/deprecate", "/v1/kb/rollback", "/v1/kb/jobs/{job_id}/resume",
    "/v1/ops/feedback/promote", "/v1/ops/gc", "/v1/ops/samples/export", "/v1/ops/gates/evaluate",
    "/v1/ops/rollout/start", "/v1/ops/rollout/promote", "/v1/ops/rollout/rollback", "/v1/ops/rollout/evaluate",
    "/v1/memory/profiles/{profile_id}/proposals",
    "/v1/memory/profiles/{profile_id}/proposals/{proposal_id}/confirm",
    "/v1/memory/profiles/{profile_id}/proposals/{proposal_id}/reject",
    "/v1/memory/profiles/{profile_id}/memories/{memory_id}/revoke",
    "/v1/memory/profiles/{profile_id}/bookmarks",
    "/v1/memory/profiles/{profile_id}/bookmarks/{bookmark_id}/restore",
}


def validate_route_auth_policy(app: FastAPI) -> dict:
    """CI route auth gate: verify every FastAPI route is explicitly governed."""
    discovered: set[tuple[str, str]] = set()
    for route in app.routes:
        path = getattr(route, "path", None)
        methods = getattr(route, "methods", None)
        if not path or not methods or path in _OPENAPI_DOC_PATHS:
            continue
        for method in methods:
            if method in {"HEAD", "OPTIONS"}:
                continue
            discovered.add((method.upper(), path))

    missing = sorted(discovered - set(ROUTE_AUTH_POLICY))
    orphaned = sorted(set(ROUTE_AUTH_POLICY) - discovered)
    violations: list[str] = []
    for key, tier in sorted(ROUTE_AUTH_POLICY.items()):
        method, path = key
        if tier not in _VALID_AUTH_TIERS:
            violations.append(f"非法鉴权等级 {key}: {tier}")
        if tier == "public" and path not in {"/healthz", "/readyz"}:
            violations.append(f"非健康检查路由禁止设为 public: {method} {path}")
        sensitive = (
            path.startswith(("/v1/ops/", "/v1/memory/"))
            or path.endswith(("/working-memory", "/constraints", "/recap"))
        )
        if sensitive and tier != "strict_bearer_required":
            violations.append(f"敏感管理/记忆路由必须为 strict_bearer_required: {method} {path}")

    if missing:
        violations.extend(f"未在 ROUTE_AUTH_POLICY 登记的新路由: {m} {p}" for m, p in missing)
    if orphaned:
        violations.extend(f"ROUTE_AUTH_POLICY 中存在冗余路由: {m} {p}" for m, p in orphaned)
    if violations:
        raise ValueError("CI 路由鉴权门禁未通过：" + "；".join(violations))
    return {
        "checked_routes": len(discovered),
        "strict_bearer_routes": sum(1 for tier in ROUTE_AUTH_POLICY.values() if tier == "strict_bearer_required"),
        "api_token_routes": sum(1 for tier in ROUTE_AUTH_POLICY.values() if tier == "api_token"),
        "public_routes": sum(1 for tier in ROUTE_AUTH_POLICY.values() if tier == "public"),
    }


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class GCInput(_Input):
    retain_recent: int = Field(default=3, ge=0)
    protect_referenced: bool = True


class QAInput(_Input):
    qa_mode: Literal["legacy", "llm_native"] = "legacy"
    analysis_mode: Literal["off", "auto"] = "off"
    question: str = Field(min_length=1, max_length=4000)
    session_id: UUID | None = None
    expected_latest_turn_id: UUID | None = None
    kb_version: str | None = Field(default=None, max_length=80)
    as_of_date: date | None = None
    question_type: Literal["auto", "fact", "compare", "summary"] = "auto"
    retrieval_mode: Literal["bm25", "auto", "hybrid", "dense"] = "bm25"
    rerank_mode: Literal["off", "auto", "cloud"] | None = None
    graph_mode: Literal["off", "auto", "on"] = "off"
    agent_mode: Literal["off", "auto"] = "off"
    max_agent_steps: int = Field(default=2, ge=0, le=2)
    dry_run: bool = False
    context_mode: Literal["stateless", "session_working", "profile_memory"] | None = None
    profile_id: _ProfileID | None = None

    @model_validator(mode="after")
    def validate_profile_mode(self):
        if self.context_mode == "profile_memory" and self.profile_id is None:
            raise ValueError("profile_memory needs profile_id")
        return self


class SessionInput(_Input):
    title: str = Field(default="新会话", max_length=160)


class TitleInput(_Input):
    title: str | None = Field(default=None, min_length=1, max_length=160)
    auto: bool = False

    @model_validator(mode="after")
    def one_mode(self):
        if self.auto == (self.title is not None):
            raise ValueError("请指定标题或请求自动命名")
        return self


class ProfileInput(_Input):
    watchlist_companies: list[str] | None = None
    default_statement_scope: Literal["consolidated", "parent"] | None = None
    default_display_unit: Literal["auto", "yuan", "yi_yuan"] | None = None
    default_metrics: list[str] | None = None
    explicit_notes: list[str] | None = None


class MemoryValueInput(_Input):
    value: str | list[str]


class MemoryProposalInput(MemoryValueInput):
    memory_type: str
    source_session_id: str | None = None
    source_run_id: str | None = None
    source_excerpt: str = ""


_BookmarkProgress = Literal["open", "in_progress", "needs_recheck", "completed"]


class BookmarkCreateInput(_Input):
    title: str = Field(min_length=1, max_length=160)
    original_query: str | None = None
    standalone_query: str | None = None
    companies: list[str] = Field(default_factory=list)
    periods: list[Annotated[int, Field(strict=True)]] = Field(default_factory=list)
    statement_scope: str | None = None
    metrics: list[str] = Field(default_factory=list)
    as_of_date: str | None = None
    kb_version_id: str | None = None
    index_identity_id: str | None = None
    research_context: dict | None = None
    evidence_refs: list[dict] = Field(default_factory=list)
    verified_summary: list[str] = Field(default_factory=list)
    user_notes: str = Field(default="", max_length=2000)
    progress_status: _BookmarkProgress = "open"
    source_session_id: UUID | None = None
    source_turn_id: str | None = None
    source_run_id: str | None = None

    @model_validator(mode="after")
    def validate_source(self):
        if (self.source_session_id is None) != (self.source_run_id is None):
            raise ValueError("source_session_id 与 source_run_id 须一同提供")
        return self


class BookmarkUpdateInput(_Input):
    title: str | None = None
    user_notes: str | None = None
    progress_status: _BookmarkProgress | None = None


class BookmarkSnapshotInput(_Input):
    kb_version: str | None = Field(default=None, max_length=80)
    as_of_date: date | None = None


class BookmarkRestoreInput(BookmarkSnapshotInput):
    target_session_id: UUID


class BookmarkReverifyInput(BookmarkSnapshotInput):
    target_session_id: UUID | None = None
    retrieval_mode: Literal["bm25", "auto", "hybrid", "dense"] = "bm25"
    graph_mode: Literal["off", "auto", "on"] = "off"
    dry_run: bool = False


class ConstraintsInput(_Input):
    statement_scope: Literal["consolidated", "parent"] | None = None
    as_of_date: date | None = None
    focus_companies: list[str] | None = None
    display_unit: Literal["auto", "yuan", "yi_yuan"] | None = None


class RecapInput(_Input):
    kb_version: str | None = Field(default=None, max_length=80)
    as_of_date: date | None = None


class FeedbackInput(_Input):
    run_id: UUID
    rating: Literal["positive", "negative"]
    category: str = Field(max_length=80)
    comment: str = Field(default="", max_length=4000)


class DeprecateInput(_Input):
    doc_id: str = Field(min_length=1, max_length=255)
    reason: str = Field(min_length=1, max_length=1000)
    candidate_only: bool = False


class RollbackInput(_Input):
    kb_version_id: str = Field(min_length=1, max_length=80)


class DiffInput(_Input):
    mode: Literal["snapshot_diff", "restatement_scan"] = "snapshot_diff"
    base_kb_version: str | None = Field(default=None, max_length=80)
    target_kb_version: str | None = Field(default=None, max_length=80)
    as_of_date: date | None = None
    company: str | None = Field(default=None, max_length=120)
    metric_code: str | None = Field(default=None, max_length=64)
    statement_scope: Literal["consolidated", "parent"] | None = None
    period_year: int | None = Field(default=None, ge=2000, le=2099)
    changed_only: bool = True
    with_analysis: bool = False
    dry_run: bool = False
    retrieval_mode: Literal["bm25", "auto", "hybrid", "dense"] = "bm25"

    @model_validator(mode="after")
    def validate_versions(self):
        if self.mode == "snapshot_diff" and not self.base_kb_version:
            raise ValueError("snapshot_diff requires base_kb_version")
        return self


class SampleInput(_Input):
    window_hours: float = Field(default=24, gt=0, le=8784)
    limit: int = Field(default=50, ge=1, le=1000)
    normal_sample_rate: float = Field(default=.1, ge=0, le=1)
    latency_threshold_ms: float | None = Field(default=None, ge=0)


class GateInput(_Input):
    candidate_version_id: str = Field(min_length=1, max_length=80)
    baseline_version_id: str | None = Field(default=None, max_length=80)
    max_regression_count: int = Field(default=0, ge=0)
    window_hours: float = Field(default=24, gt=0, le=8784)


class StartInput(_Input):
    candidate_version_id: str = Field(min_length=1, max_length=80)
    canary_percent: int = Field(ge=1, le=100)
    gate_id: str = Field(min_length=1, max_length=80)


class ReviewInput(_Input):
    auto_rollback: bool = False
    window_hours: float = Field(default=24, gt=0, le=8784)


class ReasonInput(_Input):
    reason: str = Field(min_length=1, max_length=500)


class PromoteFeedbackInput(_Input):
    feedback_id: str = Field(min_length=1, max_length=80)
    expected_status: list[Literal["answered", "partial", "not_found"]] = Field(min_length=1)
    expected_retrieval_tokens: list[str] = Field(default_factory=list)
    summary: str = Field(default="看板一键晋升回归题", min_length=1, max_length=500)
    stage: str | None = Field(default=None, max_length=40)


class SlidingWindow:
    def __init__(self, limit):
        if limit < 0:
            raise ValueError("rate limit must be nonnegative")
        self.limit = limit
        self.clients = {}
        self.lock = Lock()
        self.next_cleanup = 0

    def retry_after(self, key):
        if not self.limit:
            return None
        with self.lock:
            now = time.monotonic()
            start = now - 60
            if now >= self.next_cleanup:
                self.clients = {key: calls for key, calls in self.clients.items() if calls[-1] > start}
                self.next_cleanup = now + 60
            calls = self.clients.setdefault(key, deque())
            while calls and calls[0] <= start:
                calls.popleft()
            if len(calls) >= self.limit:
                return max(1, math.ceil(calls[0] + 60 - now))
            calls.append(now)
            return None


def _error_body(request_id, code, *, detail=None):
    body = {"error_code": code, "message": _MESSAGES[code], "request_id": request_id}
    if code == "graph_unavailable":
        body.update(code=code, detail=detail or body["message"])
    return body


def _reject(status, code):
    raise HTTPException(status, code)


class _UploadLimit:
    """Bound the multipart body before the framework spools uploaded files."""
    def __init__(self, app, *, max_bytes, public_demo=False):
        self.public_demo = public_demo
        self.app = app
        self.max_bytes = max_bytes + 64 * 1024

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or (not self.public_demo and scope["path"] not in {
                "/v1/kb/documents", "/v1/kb/documents/batch"}):
            await self.app(scope, receive, send)
            return
        consumed = 0

        async def bounded_receive():
            nonlocal consumed
            message = await receive()
            consumed += len(message.get("body", b""))
            if consumed > (65536 if self.public_demo else self.max_bytes):
                _reject(413, "upload_too_large")
            return message

        await self.app(scope, bounded_receive, send)


class _DisconnectAwareStream(StreamingResponse):
    def __init__(self, content, *, disconnected):
        self.disconnected = disconnected
        super().__init__(content, media_type="text/event-stream",
                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    async def __call__(self, scope, receive, send):
        body = asyncio.create_task(self.stream_response(send))
        monitor = asyncio.create_task(self.listen_for_disconnect(receive))
        try:
            finished, _ = await asyncio.wait((body, monitor), return_when=asyncio.FIRST_COMPLETED)
            for task in finished:
                try:
                    task.result()
                except OSError:
                    # An ASGI server may report a closed socket through send().
                    if task is not body:
                        raise
        finally:
            self.disconnected.set()
            for task in (body, monitor):
                task.cancel()
            await asyncio.gather(body, monitor, return_exceptions=True)


def _open_client(http_client=None):
    return OpenAIChatClient(
        OpenAIChatConfig(
            api_key=os.getenv("DEEPSEEK_API_KEY", ""),
            base_url=FLASH_BASE_URL,
            model=default_deepseek_model(),
            temperature=0.0,
            max_retries=0,
        ),
        http_client=http_client,
    )


def _event(event, payload):
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False, allow_nan=False)}\n\n"


def _verification_status(judge):
    # runtime_guard.status mirrors the answer. Only a verdict represents verification.
    if judge.get("status") == "executed":
        output = judge.get("output") or {}
        passed = output.get("strict_pass")
        if isinstance(passed, bool):
            return "passed" if passed else "failed"
        verdict = output.get("verification_status")
        if verdict in ("passed", "verified", "failed"):
            return verdict
    return "unavailable"


def _projection(result, execution, request_id, rewrite, session_id, payload, started):
    trace = result["pipeline_trace"]
    stages = current_trace_stages(trace)
    receipt = execution["record"] if execution else {"graph_retrieval": result.get("graph_retrieval")}
    retrieval = stages["retrieval"]["output"]
    boundary = stages["boundary"]["output"]
    status = result["status"]
    fact_layer = result.get("fact_layer")
    recap = result.get("recap")
    clarification = result.get("clarification")
    broad = result.get("broad_query")
    pre_eval = result.get("pre_generation_eval")
    threshold = trace.get("dynamic_threshold")
    loop = trace.get("agent_loop") or {}
    unavailable = status == "error"
    error = _error_body(request_id, "answer_failed") if unavailable else None
    if (result.get("error") or {}).get("code") == "graph_unavailable":
        error = _error_body(request_id, "graph_unavailable", detail=result["error"]["detail"])
    signed = ""
    native = result.get("qa_mode") == "llm_native"
    if native:
        signed = result["verified_answer"]
    elif status in {"answered", "partial"}:
        signed = (result["answer"] if recap is not None else
                  render_fact_answer(result, include_gaps=False) if fact_layer is not None
                  else _render_grounded({**result, "missing": []}))
    if unavailable:
        display, gaps = _MESSAGES["answer_failed"], []
    elif native or fact_layer is not None or recap is not None or clarification:
        display, gaps = result["answer"], result["missing"]
    elif status == "partial":
        gaps = ["已核验资料只覆盖问题的一部分。"]
        if broad:
            gaps.extend(broad["missing_coverage"])
        gaps.extend(f"当前有效报告未覆盖{year}年。" for year in
                    (execution or {}).get("coverage", {}).get("uncovered_years", []))
        display = signed + "\n\n" + "\n".join(gaps)
    elif status == "not_found" and (pre_eval or {}).get("action") == "short_circuit_insufficient":
        display, gaps = result["answer"], result["missing"]
    elif status == "not_found" and boundary.get("allow_context") is not False:
        display, gaps = "所选报告中未找到可核验的答案。", []
    else:
        display = result["answer"] if result.get("display_amounts") else signed or result["answer"]
        gaps = result["missing"] if result.get("memory_applied") and boundary.get("allow_context") is False else []
    if status in {"answered", "partial"} and (note := result.get("answer_scope_note")) and note not in display:
        display += "\n\n" + note
    display = re.sub(r"查找范围：[^，]+，本次检索", "查找范围：所选索引，本次检索", display)
    layer = fact_layer or {}
    offline = (payload.dry_run and payload.retrieval_mode == "bm25" and not native
               and (payload.rerank_mode == "off" or result.get("vector_backend") == "bm25"))
    observations = layer.get("observations_used") or []
    usage = result.get("usage") or {}
    calls = result.get("generation_requests")
    if retrieval.get("embedding_usage") or (stages["rerank"]["output"] or {}).get("attempts"):
        calls = "unavailable"
    execution_trace = {
        "request_id": request_id, "kb_version_id": result.get("kb_version_id"),
        "qa_mode": payload.qa_mode, "retrieval_mode": payload.retrieval_mode,
        "retrieval_mode_actual": result.get("retrieval_mode_actual") or receipt.get("retrieval_mode_actual") or "unavailable",
        "coverage_code": boundary.get("code"),
        "generation_requests": result["generation_requests"],
        "branch": "llm_native" if native else "facts" if layer else boundary.get("code") or "retrieval",
        "as_of_date": result.get("effective_as_of_date") or layer.get("as_of_date") or
                      (payload.as_of_date.isoformat() if payload.as_of_date else None),
        "stages": {k: {"status": node["status"], "elapsed_ms": node.get("elapsed_ms")
                       if node.get("elapsed_ms") is not None else "unavailable"} for k, node in stages.items()},
        "retrieval_calls": retrieval["retrieval_calls"],
        "retrieval_hits": {k: len(v) for k, v in retrieval.get("by_channel", {}).items() if isinstance(v, list)},
        "context_count": len(receipt.get("references") or []),
        "sql_hits": (len(observations) if not native and not layer.get("exact_cache") else "unavailable"),
        "dag_node_count": len(layer.get("dag_nodes") or []),
        "calculations": [{k: c.get(k) for k in ("formula", "computed_value", "result_unit")}
                         for c in result["calculations"]],
        "citation_count": len(result["references"]), "answer_status": status,
        "verification_status": _verification_status(stages["judge"]),
        "model_calls": 0 if offline else calls if calls is not None else "unavailable",
        "token_usage": {"total_tokens": 0} if offline else usage or "unavailable",
        "cost_usd": 0 if offline else "unavailable",
    }
    if layer:
        execution_trace["stages"]["facts"] = {"status": layer.get("status"), "elapsed_ms": layer.get("elapsed_ms", "unavailable")}
    public = public_payload({
        "execution_trace": execution_trace, "restatements": result.get("restatements", []),
        "request_id": request_id, "run_id": result["run_id"], "session_id": session_id,
        "kb_version_id": result.get("kb_version_id"), "vector_backend": result.get("vector_backend"),
        "rollout_bucket": result.get("rollout_bucket", "default"),
        "session_rewrite": rewrite, "status": status,
        "answer": display, "verified_answer": signed,
        "question_type": result["question_type"], "references": result["references"],
        "context_references": receipt.get("references", []),
        "facts": result["facts"], "calculations": result["calculations"], "analysis": result["analysis"],
        **({"fact_layer": fact_layer} if fact_layer is not None else {}),
        **({"pre_generation_eval": pre_generation_summary(pre_eval)} if pre_eval else {}),
        **{key: result[key] for key in ("context_mode", "profile_id", "memory_applied", "effective_as_of_date",
                                       "display_amounts", "recap", "clarification", "broad_query",
                                       "follow_up", "follow_up_suggestions", "assumed_defaults",
                                       "qa_mode", "verified_table", "narrative") if key in result},
        "missing": gaps,
        "retrieval_mode_actual": result.get("retrieval_mode_actual") if native else receipt.get("retrieval_mode_actual"),
        "graph_mode_requested": result.get("graph_mode_requested", "off"),
        "graph_retrieval": receipt.get("graph_retrieval") or graph_receipt(payload.graph_mode, "off"),
        "pipeline_trace_summary": {
            "schema": trace["schema"], "stages": {name: node["status"] for name, node in stages.items()},
            "coverage_code": boundary.get("code"),
            "retrieval_calls": retrieval["retrieval_calls"],
            "embedding_requests": (retrieval.get("embedding_usage") or {}).get("request_count", 0),
            "generation_requests": result["generation_requests"],
            "agent_steps": loop.get("steps_executed", 0) + loop.get("pre_generation_steps", 0),
            **({"dynamic_threshold": {key: threshold[key] for key in (
                "mode", "applied", "before_count", "after_count", "dropped_count", "protected_count")}}
               if threshold else {}),
        },
        "usage": result["usage"], "error": error,
    })
    public["execution_trace"]["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return public


def _form_fingerprint(form):
    # Ignore multipart boundaries and field order, preserving order within repeated fields.
    fields = {}
    for name, value in form.multi_items():
        if isinstance(value, FormFile):
            digest = sha256()
            while chunk := value.file.read(1024 * 1024):
                digest.update(chunk)
            value.file.seek(0)
            value = {"filename": value.filename, "sha256": digest.hexdigest()}
        fields.setdefault(name, []).append(value)
    return fingerprint(fields)


def _safe_write_response(response, token):
    # These routes return JSON. Scrub before both the first send and storage.
    original = json.loads(response.body)

    def redact(value, *, freeform=False):
        if isinstance(value, dict):
            # Only free-form bookmark data can carry user-supplied property names.
            return {k: redact(v, freeform=freeform or k in {"research_context", "evidence_refs"})
                    for k, v in value.items() if not (freeform and token and token in k)}
        if isinstance(value, list):
            return [redact(v, freeform=freeform) for v in value]
        if isinstance(value, str) and token and (len(token) >= 4 or value == token):
            return value.replace(token, "[REDACTED]")
        return value

    cleaned = redact(_clean_feedback(original))
    if original != cleaned:
        response.body = JSONResponse(cleaned).body
        response.headers["content-length"] = str(len(response.body))
    return Replay(response.status_code, response.headers["content-type"], response.body)


def create_app(*, index_dir=None, allowed_companies=None, public_timeout_seconds=30, public_concurrency=4,
               session_db=None, memory_db=None, feedback_dir=None, trace_dir=None, api_token=None,
               rate_limit_per_minute=120, pool=None, job_runner=None, client_factory=None, execution_mode=None,
               max_upload_bytes=50 * 1024 * 1024, ops_db=None, ops_thresholds=None,
               ops_eval_paths=None, rate_card=None, idempotency_db=None, idempotency_ttl_seconds=86400):
    """Compose the services using an explicit index or the normal local index discovery."""
    root = Path(__file__).resolve().parents[3]
    public_demo = os.getenv("FINANCIAL_RAG_PUBLIC_DEMO_MODE") == "1"
    companies = access.configured(allowed_companies)
    slots = BoundedSemaphore(public_concurrency)
    if public_demo:
        index_dir = index_dir or os.getenv("FINANCIAL_RAG_INDEX_DIR") or root / "demo/public_demo_kb"
        def client_factory():
            raise RuntimeError("Offline only")
    index_dir = Path(index_dir or default_index_dir(root)).expanduser().resolve()
    sessions = SessionStore(session_db or os.getenv("FINANCIAL_RAG_SESSION_DB") or root / "work/service/sessions.sqlite")
    working = SessionWorkingMemory(sessions)
    @cache
    def profiles():
        return ProfileMemoryStore(memory_db or os.getenv("FINANCIAL_RAG_MEMORY_DB") or root / "work/service/memory.sqlite")

    feedback = FeedbackStore(feedback_dir or os.getenv("FINANCIAL_RAG_FEEDBACK_DIR") or root / "work/feedback")
    traces = Path(trace_dir or sessions.path.parent / "traces").resolve()
    ops = OpsRuntime(index_dir, ops_db=ops_db, feedback=feedback, thresholds=ops_thresholds,
                     eval_paths=ops_eval_paths, rate_card=rate_card)
    audit = AuditWriter(ops.telemetry.path)
    http_pool = create_shared_http_client()
    meter = ThreadPoolExecutor(max_workers=1, thread_name_prefix="financial-telemetry")
    retrievers = pool if pool is not None else RetrieverPool()
    kb = KnowledgeBase(index_dir)
    jobs = job_runner if job_runner is not None else JobRunner(
        kb, execution_mode=execution_mode, max_upload_bytes=max_upload_bytes)
    token = api_token if api_token is not None else os.getenv("FINANCIAL_RAG_API_TOKEN", "")
    allowed = ("Bearer " + token).encode() if token else None
    base = ops.telemetry.path if ops_db and not session_db else sessions.path
    idempotency = IdempotencyStore(idempotency_db or base.with_name(base.name + ".idempotency.sqlite"),
                                   idempotency_ttl_seconds)

    @cache
    def profile_idempotency():
        return IdempotencyStore(profiles().path, idempotency_ttl_seconds, profiles=True)

    limiter = SlidingWindow(rate_limit_per_minute)
    streams = {}

    def default_client_factory():
        return _open_client(http_client=http_pool)

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            if streams:
                for disconnected in streams.values():
                    disconnected.set()
                await asyncio.gather(*list(streams), return_exceptions=True)
            try:
                await run_in_threadpool(jobs.shutdown)
            finally:
                try:
                    await run_in_threadpool(retrievers.close_all)
                finally:
                    try:
                        await run_in_threadpool(http_pool.close)
                    finally:
                        await run_in_threadpool(meter.shutdown)

    async def run_write(request, handler, key, request_hash):
        actor = ("bearer", token) if allowed else ("client", request.client.host if request.client else "unknown")
        if public_demo:
            actor = request.state.owner
        scope = fingerprint([request.method, request.scope["path"], actor])
        store = (await run_in_threadpool(profile_idempotency)
                 if "profile_id" in request.path_params else idempotency)
        try:
            claim = await run_in_threadpool(store.claim, scope, key, request_hash)
        except IdempotencyConflict as exc:
            _reject(409, exc.code)
        if isinstance(claim, Replay):
            return Response(claim.body, status_code=claim.status_code, headers={
                "Content-Type": claim.content_type, "Idempotency-Key": key, "Idempotency-Replayed": "true"})
        try:
            response = await handler(request)
        except BaseException:
            await run_in_threadpool(store.release, claim)
            raise
        if 200 <= response.status_code < 300:
            # A persistence failure after a successful write must not unlock a second write.
            snapshot = _safe_write_response(response, token)
            try:
                await run_in_threadpool(store.complete, claim, snapshot)
            except IdempotencyConflict as exc:
                await run_in_threadpool(store.release, claim)
                _reject(409, exc.code)
            response.headers["Idempotency-Key"] = key
        else:
            await run_in_threadpool(store.release, claim)
        return response

    class WriteRoute(APIRoute):
        def get_route_handler(self):
            handler = super().get_route_handler()
            if "POST" not in self.methods or self.path not in _WRITE_POSTS:
                return handler

            async def dispatch(request):
                keys = request.headers.getlist("idempotency-key")
                if not keys:
                    return await handler(request)
                key = keys[0]
                api_key = request.headers.get("x-api-key")
                if (len(keys) != 1 or not _KEY_PATTERN.fullmatch(key) or _clean_feedback(key) != key
                        or (token and token in key) or (api_key and api_key in key)):
                    _reject(400, "invalid_idempotency_key")
                if self.path in {"/v1/kb/documents", "/v1/kb/documents/batch"}:
                    # FastAPI reuses this Request's cached form. Close it even on early replay.
                    async with request.form() as form:
                        digest = await run_in_threadpool(_form_fingerprint, form)
                        return await run_write(request, handler, key, digest)
                raw = await request.body()
                try:
                    payload = await request.json() if raw else None
                    # Never let a caller-controlled header rewrite the response schema or values.
                    if api_key and api_key in json.dumps(payload, ensure_ascii=False):
                        _reject(422, "invalid_request")
                    review_only = (self.path == "/v1/ops/rollout/evaluate"
                                   and not ReviewInput.model_validate(payload).auto_rollback)
                    media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
                    digest = fingerprint([media_type, payload])
                except ValueError:
                    _reject(422, "invalid_request")
                if review_only:
                    return await handler(request)
                return await run_write(request, handler, key, digest)

            return dispatch

    app = FastAPI(title="Financial Report RAG", lifespan=lifespan)
    app.router.route_class = WriteRoute
    app.state.idempotency = idempotency
    app.state.retriever_pool = retrievers
    app.state.ops = ops
    app.state.audit = audit
    app.state.http_pool = http_pool
    app.state.stream_tasks = streams
    app.add_middleware(_UploadLimit, max_bytes=jobs.max_upload_bytes, public_demo=public_demo)

    def _record_security_async(status_code, request_id, actor, method, path, action, detail):
        try:
            audit.record_security_event(
                status_code=status_code, request_id=request_id, actor=actor,
                method=method, path=path, action=action, detail=detail,
            )
        except Exception as exc:
            _LOGGER.warning("Security audit write failed: %s", type(exc).__name__)

    def _audit_mutation(request: Request, action: str, *, resource_id: str | None = None,
                        before=None, after=None, status_code: int = 200, detail: str = ""):
        actor = "bearer" if allowed else (request.client.host if request.client else "anonymous")
        try:
            audit.record_mutation(
                action=action, status_code=status_code, request_id=getattr(request.state, "request_id", None),
                actor=actor, method=request.method, path=request.url.path,
                resource_id=resource_id, before=before, after=after, detail=detail,
            )
        except Exception as exc:
            _LOGGER.warning("Mutation audit write failed: %s", type(exc).__name__)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")
        safe_request_id = (REQUEST_ID_PATTERN.fullmatch(incoming) and _safe_snapshot(incoming) == incoming
                           and (not token or token not in incoming))
        if safe_request_id and "idempotency-key" in request.headers:
            api_key = request.headers.get("x-api-key")
            safe_request_id = _clean_feedback(incoming) == incoming and (not api_key or api_key not in incoming)
        request_id = incoming if safe_request_id else str(uuid4())
        request.state.request_id = request_id
        detail = None
        actor = "bearer" if allowed else (request.client.host if request.client else "unknown")
        if request.url.path.startswith("/v1/"):
            supplied = request.headers.get("authorization", "").encode()
            path = request.url.path.rstrip("/")
            if public_demo:
                detail = re.fullmatch(r"/v1/sessions/([a-f0-9-]{36})(?:/title|/turns/[a-f0-9-]{36}/evidence)?", path)
                if not detail and path not in {"/v1/qa", "/v1/qa/stream", "/v1/kb/diff", "/v1/kb/status", "/v1/sessions",
                                               "/v1/analysis/query", "/v1/analysis/run"}:
                    return JSONResponse(_error_body(request_id, "forbidden"), status_code=403)
                visitor = request.cookies.get("fra_visitor", "")
                if not re.fullmatch("[0-9a-f]{64}", visitor):
                    visitor = secrets.token_hex(32)
                request.state.visitor = visitor
                policy = sorted(companies) if companies is not None else None
                request.state.owner = sha256(f"{visitor}:{public_demo}:{policy}".encode()).hexdigest()
            guarded = (path.startswith(("/v1/ops/", "/v1/memory/")) or
                       path.startswith("/v1/sessions/") and
                       path.rsplit("/", 1)[-1] in {"working-memory", "constraints", "recap"})
            if (guarded and not allowed) or (allowed and not hmac.compare_digest(supplied, allowed)):
                meter.submit(_record_security_async, 401, request_id,
                             request.client.host if request.client else "anonymous",
                             request.method, request.url.path, "auth_rejected",
                             "strict_bearer_missing" if (guarded and not allowed) else "invalid_bearer_token")
                return JSONResponse(_error_body(request_id, "unauthorized"), status_code=401,
                                    headers={"X-Request-ID": request_id, "WWW-Authenticate": "Bearer"})
            retry = limiter.retry_after(actor)
            if retry:
                meter.submit(_record_security_async, 429, request_id, actor,
                             request.method, request.url.path, "rate_limited", f"retry_after={retry}s")
                return JSONResponse(_error_body(request_id, "rate_limited"), status_code=429,
                                    headers={"X-Request-ID": request_id, "Retry-After": str(retry)})
        try:
            with request_scope(request_id), access.scoped(companies):
                if detail:
                    if not await run_in_threadpool(sessions.owns, detail[1], request.state.owner):
                        return JSONResponse(_error_body(request_id, "not_found"), status_code=404)
                if public_demo:
                    response = await asyncio.wait_for(call_next(request), public_timeout_seconds)
                else:
                    response = await call_next(request)
        except TimeoutError:
            return JSONResponse(_error_body(request_id, "timeout"), status_code=504)
        except Exception:
            response = JSONResponse(_error_body(request_id, "internal_error"), status_code=500)
        response.headers["X-Request-ID"] = request_id
        return response

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request, error):
        codes = {404: "not_found", 405: "method_not_allowed", 413: "upload_too_large"}
        code = error.detail if isinstance(error.detail, str) and error.detail in _MESSAGES else codes.get(
            error.status_code, "invalid_request")
        return JSONResponse(_error_body(request.state.request_id, code), status_code=error.status_code,
                            headers=error.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, error):
        return JSONResponse(_error_body(request.state.request_id, "invalid_request"), status_code=422)

    @app.exception_handler(Exception)
    async def internal_error(request, error):
        request_id = request.state.request_id
        return JSONResponse(_error_body(request_id, "internal_error"), status_code=500,
                            headers={"X-Request-ID": request_id})

    @app.get("/healthz")
    def health():
        return {"status": "ok"}

    @app.get("/readyz")
    def ready():
        try:
            with retrievers.acquire(index_dir) as (_, identity):
                result = {"status": "ready", "kb_version_id": identity.get("kb_version_id"),
                          "vector_backend": identity.get("vector_backend") or (
                              "bm25" if identity.get("index_mode") == "bm25" else "faiss")}
        except (OSError, ValueError, RuntimeError, KeyError):
            _reject(503, "index_unavailable")
        return {**result, "pool_stats": retrievers.stats()}

    def check_sources(value, directory=index_dir):
        if companies is not None and not access.safe_response(value, directory):
            _reject(403, "forbidden")
        return value

    def protect(payload, request):
        if not access.safe_input(payload.model_dump()):
            _reject(403, "forbidden")
        if public_demo and getattr(payload, "session_id", None) and not sessions.owns(str(payload.session_id), request.state.owner):
            _reject(404, "not_found")
        if public_demo:
            payload.retrieval_mode = "bm25"
            if isinstance(payload, QAInput):
                payload.dry_run, payload.qa_mode, payload.analysis_mode = True, "legacy", "off"
                payload.rerank_mode = payload.graph_mode = payload.agent_mode = "off"
                if payload.profile_id or payload.context_mode == "profile_memory":
                    _reject(403, "forbidden")
            else:
                payload.execution_mode = "calc_only"

    def limited(fn, *args, **kwargs):
        if not public_demo:
            return fn(*args, **kwargs)
        if not slots.acquire(blocking=False):
            _reject(429, "rate_limited")
        try:
            return fn(*args, **kwargs)
        finally:
            slots.release()

    def qa_mode(payload):
        try:
            mode = select_context_mode(payload.context_mode, session_id=payload.session_id, profile_id=payload.profile_id)
        except ContextModeError:
            _reject(422, "invalid_request")
        if mode == "profile_memory" and not allowed:
            raise HTTPException(401, "unauthorized", headers={"WWW-Authenticate": "Bearer"})
        if mode == "profile_memory":
            require_profile_id(payload.profile_id)
        return mode

    def ask(payload, request_id, progress=None, *, entrypoint="api", mode, include_verified_finding=False,
            query_index_dir=None):
        started = time.perf_counter()
        check_request_connected()
        session_id = str(payload.session_id) if payload.session_id else None
        use_session = mode != "stateless" and session_id is not None
        session = sessions.get_session(session_id, recent=3) if use_session else None
        if session and companies is not None:
            for turn in session["turns"]:
                check_sources(turn)
        if use_session and session is None:
            _reject(404, "not_found")
        # Older clients omit the precondition. Explicit null means an empty chat.
        if "expected_latest_turn_id" in payload.model_fields_set:
            if not use_session:
                _reject(422, "invalid_request")
            latest = session["turns"][-1]["turn_id"] if session["turns"] else None
            expected = str(payload.expected_latest_turn_id) if payload.expected_latest_turn_id else None
            if latest != expected:
                _reject(409, "session_conflict")
        if progress:
            progress("prepare", "started")
        try:
            turns = session["turns"] if session else []
            previous = turns[-1].get("kb_version_id") if turns else None
            version, bucket, rollout_id = ops.rollout.route(session_id or request_id, payload.kb_version,
                                                            previous_version=previous)
            check_request_connected()
            with retrievers.acquire(query_index_dir or index_dir, version) as (retriever, identity):
                question = payload.question.replace(token, "[REDACTED]") if len(token) >= 8 else payload.question
                as_of = payload.as_of_date.isoformat() if payload.as_of_date else None
                context = {}
                if mode != "stateless":
                    board = working.get(session_id) if use_session else {}
                    context.update(upload_doc_id=kb.upload_focus(session_id, identity.get("kb_version_id")),
                                   documents=retriever.documents,
                                   history=[t for t in turns if t.get("kb_version_id") == identity.get("kb_version_id")],
                                   constraints=board.get("session_constraints", {}),
                                   findings=board.get("pinned_findings", []))
                if mode == "profile_memory":
                    context.update(profile_id=payload.profile_id,
                                   profile=memory_call(payload.profile_id, "get_effective_profile"))
                with retriever.routing_options(retrieval_mode=payload.retrieval_mode, rerank_mode=payload.rerank_mode,
                                               graph_mode=payload.graph_mode):
                    result, execution = answer_question(
                        lambda: retriever, question, payload.question_type, index_identity=identity,
                        client_factory=client_factory or default_client_factory, dry_run=payload.dry_run, as_of_date=as_of,
                        agent_mode=payload.agent_mode, max_agent_steps=payload.max_agent_steps,
                        session_id=session_id if use_session else None, progress=progress, answer_engine="grounded",
                        rollout_bucket=bucket, context_mode=mode, memory_context=context, request_id=request_id,
                        graph_mode_requested=payload.graph_mode, qa_mode=payload.qa_mode)
                observations = (result.get("fact_layer") or {}).get("observations_used", [])
                if observations:
                    result["restatements"] = restatement_evidence(observations, getattr(retriever, "metadata", []))
                    for ref in result["references"]:
                        chunk = getattr(retriever, "_chunks_by_id", {}).get(ref.get("chunk_id"))
                        if chunk and chunk["doc_id"] == ref.get("doc_id"):
                            ref.update(document_title=chunk.get("document_title"), table_pages=chunk.get("pages"))
        except ContextModeError:
            _reject(422, "invalid_request")
        except GraphUnavailableError:
            _reject(503, "graph_unavailable")
        except (OSError, ValueError, RuntimeError, KeyError):
            _reject(503, "index_unavailable")
        check_request_connected()
        rewrite = result.get("session_rewrite") or {"original_query": question, "standalone_query": question,
                                                    "resolved_slots": {}, "rewritten": False}
        public = _projection(result, execution, request_id, rewrite, session_id, payload, started)
        check_sources(public, query_index_dir or index_dir)
        if public_demo and public["status"] is None:
            public.update(status="not_found", answer="离线模式未找到可核验的结构化事实，无法生成结论。")
            public["execution_trace"]["answer_status"] = public["status"]
        traces.mkdir(parents=True, exist_ok=True)
        trace_path = traces / f"{result['run_id']}.json"
        _write(trace_path, result["pipeline_trace"])
        try:
            row = ops.telemetry.make_run(result, elapsed_ms=(time.perf_counter() - started) * 1000,
                                         entrypoint=entrypoint, request_id=request_id, trace_path=trace_path,
                                         rollout_id=rollout_id)
            meter.submit(save_telemetry, row)
        except (ValueError, RuntimeError, KeyError, TypeError) as exc:
            _LOGGER.warning("Telemetry event dropped: %s", type(exc).__name__)
        turn = None
        try:
            if use_session and result.get("recap") is None:
                turn = persist_session_turn(sessions, session, public["session_rewrite"], public,
                                            as_of_date=result.get("effective_as_of_date", as_of), trace_path=trace_path,
                                            verified_result=result, record_memory=True)
                public["turn_id"] = turn["turn_id"]
        except (SessionConflict, KeyError):
            _reject(409, "session_conflict")
        if mode == "profile_memory":
            proposals = {}
            for candidate in extract_memory_proposals(question):
                proposal = memory_call(
                    payload.profile_id, "propose_memory", **candidate, source_kind="user_utterance",
                    source_session_id=session_id, source_turn_id=turn["turn_id"] if turn else None,
                    source_run_id=result["run_id"], source_excerpt=question,
                    audit_context={"request_id": request_id, "actor": "bearer", "method": "POST",
                                   "path": "/v1/qa/stream" if entrypoint == "api_stream" else "/v1/qa"},
                )
                if proposal["status"] == "pending":
                    proposals.setdefault(proposal["proposal_id"], proposal)
            if proposals:
                public["memory_proposals"] = list(proposals.values())
        if include_verified_finding:
            return public, make_verified_finding(result, as_of_date=result.get("effective_as_of_date", as_of))
        return public

    def save_telemetry(row):
        try:
            ops.telemetry._insert(row)
        except Exception as exc:
            _LOGGER.warning("Telemetry write failed: %s", type(exc).__name__)

    analysis = AnalysisEngine(index_dir, client_factory=client_factory)

    def analysis_response(request, result):
        status = result.status if result else "unmatched"
        actor = "bearer" if allowed else (request.client.host if request.client else "anonymous")
        code = 422 if result is None else 503 if status == "error" else 200
        _record_security_async(code, request.state.request_id, actor,
                               request.method, request.url.path, "analysis_access", status)
        if result is None:
            _reject(422, "analysis_not_matched")
        if result.status == "error":
            _reject(503, "analysis_unavailable")
        return check_sources(public_payload(result.to_dict()))

    def query_analysis(**options):
        try:
            return analysis.run_query(**options)
        except (OSError, ValueError, KeyError):
            _reject(503, "index_unavailable")

    @app.post("/v1/analysis/run")
    def analysis_run(payload: AnalysisInput, request: Request):
        protect(payload, request)
        return analysis_response(request, limited(analysis.run, payload.request()))

    @app.post("/v1/analysis/query")
    def analysis_query(payload: AnalysisQueryInput, request: Request):
        protect(payload, request)
        return analysis_response(request, limited(query_analysis, **payload.model_dump()))

    @app.post("/v1/qa")
    def qa(payload: QAInput, request: Request):
        protect(payload, request)
        mode = qa_mode(payload)
        if payload.analysis_mode == "auto" and payload.qa_mode == "legacy":
            result = query_analysis(query=payload.question, kb_version=payload.kb_version,
                                    as_of_date=payload.as_of_date.isoformat() if payload.as_of_date else None)
            if result is not None:
                return analysis_response(request, result)
        result = limited(ask, payload, request.state.request_id, mode=mode)
        if (result["error"] or {}).get("code") == "graph_unavailable":
            return JSONResponse(result["error"], status_code=503)
        return result

    @app.post("/v1/qa/stream")
    async def qa_stream(payload: QAInput, request: Request):
        protect(payload, request)
        mode = qa_mode(payload)
        request_id = request.state.request_id
        loop = asyncio.get_running_loop()
        events = asyncio.Queue()
        disconnected = Event()

        def put(event):
            if not disconnected.is_set():
                events.put_nowait(event)

        def enqueue(name, data):
            if not disconnected.is_set():
                loop.call_soon_threadsafe(put, (name, data))

        def publish(name, state):
            check_request_connected()
            enqueue("stage", {"stage": name, "status": state, "request_id": request_id})

        def worker():
            try:
                with access.scoped(companies), request_scope(request_id, disconnected=disconnected):
                    final = limited(ask, payload, request_id, publish, entrypoint="api_stream", mode=mode)
                if final["status"] in {"answered", "partial"}:
                    for segment in final["verified_answer"].splitlines(keepends=True):
                        enqueue("delta", {"text": segment})
                elif final["error"]:
                    enqueue("error", final["error"])
                enqueue("final", final)
            except RequestDisconnected:
                pass
            except StarletteHTTPException as error:
                enqueue("error", _error_body(request_id, error.detail))
            except Exception:
                enqueue("error", _error_body(request_id, "internal_error"))
            finally:
                enqueue("done", {"request_id": request_id})

        async def stream():
            task = asyncio.create_task(run_in_threadpool(worker))
            streams[task] = disconnected
            task.add_done_callback(streams.pop)
            deadline = loop.time() + public_timeout_seconds
            while True:
                try:
                    remaining = min(15, deadline - loop.time()) if public_demo else 15
                    event, data = await asyncio.wait_for(events.get(), timeout=remaining)
                except TimeoutError:
                    if public_demo and loop.time() >= deadline:
                        disconnected.set()
                        yield _event("error", _error_body(request_id, "timeout"))
                        yield _event("done", {"request_id": request_id})
                        break
                    yield ": keepalive\n\n"
                    continue
                yield _event(event, data)
                if event == "done":
                    break

        return _DisconnectAwareStream(stream(), disconnected=disconnected)

    @app.post("/v1/sessions", status_code=201)
    def create_session(request: Request, response: Response, payload: SessionInput | None = None):
        if public_demo:
            response.set_cookie("fra_visitor", request.state.visitor, httponly=True, samesite="strict",
                                secure=request.url.scheme == "https")
        title = (payload or SessionInput()).title
        return sessions.create_session(title, owner=request.state.owner) if public_demo else sessions.create_session(title)

    @app.get("/v1/sessions")
    def list_sessions(request: Request):
        return sessions.list_sessions(owner=getattr(request.state, "owner", None))

    @app.get("/v1/sessions/{session_id}")
    def get_session(session_id: UUID):
        session = sessions.get_session(str(session_id))
        if session is None:
            _reject(404, "not_found")
        for turn in session["turns"]:
            turn.pop("trace_path", None)
            check_sources(turn)
        return session

    @app.put("/v1/sessions/{session_id}/title")
    def set_title(session_id: UUID, payload: TitleInput, request: Request):
        title = payload.title
        if title and token and token in title:
            _reject(422, "invalid_request")
        try:
            result = sessions.update_title(str(session_id), title)
        except KeyError:
            _reject(404, "not_found")
        _audit_mutation(request, "session.title", resource_id=str(session_id), after={"auto": payload.auto})
        return result

    @app.get("/v1/sessions/{session_id}/turns/{turn_id}/evidence")
    def get_evidence(session_id: UUID, turn_id: UUID, chunk_id: str = Query(min_length=1, max_length=1024),
                     ref_id: str = Query(pattern=r"^资料[1-9][0-9]*$", max_length=40)):
        # Never trust a browser-supplied path, version, or unselected retrieval candidate.
        turn = sessions.get_turn(str(session_id), str(turn_id))
        if not turn or turn.get("status") not in ("answered", "partial") or not turn.get("kb_version_id"):
            _reject(404, "not_found")
        refs = [r for r in turn.get("references") or [] if r.get("ref_id") == ref_id]
        if len(refs) != 1 or refs[0].get("chunk_id") != chunk_id or not refs[0].get("doc_id"):
            _reject(404, "not_found")
        version = turn["kb_version_id"]
        try:
            # A directly configured snapshot is already pinned. Never traverse
            # from it to a sibling version or fall back to the current index.
            pinned = index_dir.parent.name == "snapshots" and index_dir.name == version
            with retrievers.acquire(index_dir, None if pinned else version) as (retriever, identity):
                chunk = retriever.evidence_chunk(chunk_id, refs[0]["doc_id"])
                if (not chunk or identity.get("kb_version_id") != version or
                        not set(refs[0].get("pages") or []).intersection(chunk.get("pages") or [])):
                    _reject(404, "not_found")
                return _clean_feedback({**chunk, "kb_version_id": version, "ref_id": ref_id})
        except (OSError, ValueError, RuntimeError, KeyError):
            _reject(404, "not_found")

    @app.delete("/v1/sessions/{session_id}", status_code=204)
    def delete_session(session_id: UUID, request: Request):
        sid = str(session_id)
        if not sessions.delete_session(sid):
            _reject(404, "not_found")
        _audit_mutation(request, "session.delete", resource_id=sid, status_code=204,
                        before={"exists": True}, after={"exists": False})
        return Response(status_code=204)

    def reject_embedded_token(value):
        if len(token) >= 8 and token in value:
            _reject(422, "invalid_request")

    def require_profile_id(profile_id):
        reject_embedded_token(profile_id)
        try:
            validate_profile_id(profile_id)
        except ValueError:
            _reject(422, "invalid_request")

    def memory_call(profile_id, method, *args, **kwargs):
        require_profile_id(profile_id)
        try:
            return getattr(profiles(), method)(profile_id, *args, **kwargs)
        except KeyError:
            _reject(404, "not_found")
        except ValueError:
            _reject(422, "invalid_request")
        except (OSError, sqlite3.Error):
            _reject(503, "memory_unavailable")

    def memory_audit(request, status_code=200):
        return {"request_id": request.state.request_id, "actor": "bearer", "method": request.method,
                "path": request.url.path, "status_code": status_code}

    @app.get("/v1/memory/profiles/{profile_id}")
    def get_profile(profile_id: _ProfileID):
        profile = memory_call(profile_id, "get_profile")
        if profile is None:
            _reject(404, "not_found")
        return profile

    @app.put("/v1/memory/profiles/{profile_id}")
    def update_profile(profile_id: _ProfileID, payload: ProfileInput, request: Request):
        updates = payload.model_dump(exclude_unset=True)
        reject_embedded_token(json.dumps(updates, ensure_ascii=False))
        before = ProfileMemoryStore._audit_summary(memory_call(profile_id, "get_profile"))
        updated = memory_call(profile_id, "upsert_profile", updates, audit_context=memory_audit(request))
        _audit_mutation(request, "profile.upsert", resource_id=profile_id,
                        before=before, after=ProfileMemoryStore._audit_summary(updated))
        return updated

    @app.delete("/v1/memory/profiles/{profile_id}", status_code=204)
    def forget_profile(profile_id: _ProfileID, request: Request):
        before = ProfileMemoryStore._audit_summary(memory_call(profile_id, "get_profile"))
        if not memory_call(profile_id, "delete_profile", audit_context=memory_audit(request, 204)):
            _reject(404, "not_found")
        _audit_mutation(request, "profile.delete", resource_id=profile_id,
                        before=before, after=None, status_code=204, detail="profile_forgotten")
        return Response(status_code=204)

    @app.get("/v1/memory/profiles/{profile_id}/proposals")
    def list_proposals(profile_id: _ProfileID,
                       status: Literal["pending", "confirmed", "rejected", "revoked", "deleted"] | None = None):
        return memory_call(profile_id, "list_proposals", status=status)

    @app.post("/v1/memory/profiles/{profile_id}/proposals", status_code=201)
    def create_proposal(profile_id: _ProfileID, payload: MemoryProposalInput, request: Request):
        fields = payload.model_dump()
        reject_embedded_token(json.dumps(fields, ensure_ascii=False))
        return memory_call(profile_id, "propose_memory", **fields, audit_context=memory_audit(request, 201))

    @app.post("/v1/memory/profiles/{profile_id}/proposals/{proposal_id}/confirm")
    def confirm_proposal(profile_id: _ProfileID, proposal_id: str, request: Request):
        return memory_call(profile_id, "confirm_proposal", proposal_id, audit_context=memory_audit(request))

    @app.post("/v1/memory/profiles/{profile_id}/proposals/{proposal_id}/reject")
    def reject_proposal(profile_id: _ProfileID, proposal_id: str, request: Request):
        return memory_call(profile_id, "reject_proposal", proposal_id, audit_context=memory_audit(request))

    @app.get("/v1/memory/profiles/{profile_id}/memories")
    def list_memories(profile_id: _ProfileID, status: Literal["active", "revoked", "all"] = "active"):
        return memory_call(profile_id, "list_memories", status=status)

    @app.put("/v1/memory/profiles/{profile_id}/memories/{memory_id}")
    def update_memory(profile_id: _ProfileID, memory_id: str, payload: MemoryValueInput, request: Request):
        reject_embedded_token(json.dumps(payload.value, ensure_ascii=False))
        return memory_call(profile_id, "update_memory", memory_id, value=payload.value,
                           audit_context=memory_audit(request))

    @app.post("/v1/memory/profiles/{profile_id}/memories/{memory_id}/revoke")
    def revoke_memory(profile_id: _ProfileID, memory_id: str, request: Request):
        return memory_call(profile_id, "revoke_memory", memory_id, audit_context=memory_audit(request))

    @app.delete("/v1/memory/profiles/{profile_id}/memories/{memory_id}", status_code=204)
    def delete_memory(profile_id: _ProfileID, memory_id: str, request: Request):
        memory_call(profile_id, "delete_memory", memory_id, audit_context=memory_audit(request, 204))
        return Response(status_code=204)

    def bookmark_snapshot(kb_version, as_of_date):
        try:
            (_, root, version), catalog = resolve_bookmark_snapshot(index_dir, kb_version)
        except (OSError, ValueError, RuntimeError, KeyError):
            _reject(503, "index_unavailable")
        return root, {"current_kb_version_id": version, "current_as_of_date": as_of_date, "current_catalog": catalog}

    @app.post("/v1/memory/profiles/{profile_id}/bookmarks", status_code=201)
    def create_bookmark(profile_id: _ProfileID, payload: BookmarkCreateInput, request: Request):
        require_profile_id(profile_id)
        fields = payload.model_dump(mode="json")
        reject_embedded_token(json.dumps(fields, ensure_ascii=False))
        if payload.source_session_id is not None:
            try:
                fields.update(bookmark_source_fields(working, session_id=str(payload.source_session_id),
                                                     run_id=payload.source_run_id, index_dir=index_dir))
            except KeyError:
                _reject(404, "not_found")
            except (OSError, ValueError, RuntimeError):
                _reject(503, "index_unavailable")
            except sqlite3.Error:
                _reject(503, "memory_unavailable")
        return memory_call(profile_id, "create_bookmark", **fields, audit_context=memory_audit(request, 201))

    @app.get("/v1/memory/profiles/{profile_id}/bookmarks")
    def list_bookmarks(profile_id: _ProfileID, progress_status: _BookmarkProgress | None = None,
                       kb_version: str | None = Query(None, max_length=80), as_of_date: date | None = None):
        bookmarks = memory_call(profile_id, "list_bookmarks", progress_status=progress_status)
        if not bookmarks:
            return []
        _, current = bookmark_snapshot(kb_version, as_of_date)
        return [evaluate_bookmark(bookmark, **current) for bookmark in bookmarks]

    @app.get("/v1/memory/profiles/{profile_id}/bookmarks/{bookmark_id}")
    def get_bookmark(profile_id: _ProfileID, bookmark_id: str,
                     kb_version: str | None = Query(None, max_length=80), as_of_date: date | None = None):
        bookmark = memory_call(profile_id, "get_bookmark", bookmark_id)
        _, current = bookmark_snapshot(kb_version, as_of_date)
        return evaluate_bookmark(bookmark, **current)

    @app.put("/v1/memory/profiles/{profile_id}/bookmarks/{bookmark_id}")
    def update_bookmark(profile_id: _ProfileID, bookmark_id: str, payload: BookmarkUpdateInput, request: Request):
        changes = payload.model_dump(exclude_unset=True)
        reject_embedded_token(json.dumps(changes, ensure_ascii=False))
        return memory_call(profile_id, "update_bookmark", bookmark_id, **changes, audit_context=memory_audit(request))

    @app.delete("/v1/memory/profiles/{profile_id}/bookmarks/{bookmark_id}", status_code=204)
    def delete_bookmark(profile_id: _ProfileID, bookmark_id: str, request: Request):
        memory_call(profile_id, "delete_bookmark", bookmark_id, audit_context=memory_audit(request, 204))
        return Response(status_code=204)

    @app.post("/v1/memory/profiles/{profile_id}/bookmarks/{bookmark_id}/restore")
    def restore_bookmark(profile_id: _ProfileID, bookmark_id: str, payload: BookmarkRestoreInput, request: Request):
        memory_call(profile_id, "get_bookmark", bookmark_id)
        _, current = bookmark_snapshot(payload.kb_version, payload.as_of_date)
        try:
            restored = restore_bookmark_to_session(
                profiles(), working, profile_id=profile_id, bookmark_id=bookmark_id,
                target_session_id=str(payload.target_session_id), **current,
            )
        except KeyError:
            _reject(404, "not_found")
        except (OSError, sqlite3.Error):
            _reject(503, "memory_unavailable")
        _audit_mutation(request, "bookmark.restore", resource_id=profile_id,
                        after=bookmark_audit_summary(restored["bookmark"]))
        return restored

    @app.post("/v1/memory/profiles/{profile_id}/bookmarks/{bookmark_id}/reverify")
    def reverify_bookmark(profile_id: _ProfileID, bookmark_id: str, payload: BookmarkReverifyInput, request: Request):
        bookmark = memory_call(profile_id, "get_bookmark", bookmark_id)
        as_of_date = payload.as_of_date or bookmark["as_of_date"]
        root, current = bookmark_snapshot(payload.kb_version, as_of_date)
        question_type = bookmark["research_context"].get("question_type")
        qa_payload = QAInput(
            question=bookmark["standalone_query"] or bookmark["original_query"],
            question_type=question_type if question_type in ("auto", "fact", "compare", "summary") else "auto",
            session_id=payload.target_session_id, kb_version=current["current_kb_version_id"],
            as_of_date=as_of_date, retrieval_mode=payload.retrieval_mode, graph_mode=payload.graph_mode,
            dry_run=payload.dry_run,
            context_mode="profile_memory", profile_id=profile_id,
        )
        verified, finding = ask(qa_payload, request.state.request_id, mode=qa_mode(qa_payload),
                                include_verified_finding=True, query_index_dir=root)
        historical = evaluate_bookmark(bookmark, **current)
        return bookmark_verification_receipt(historical, verified, finding=finding, catalog=current["current_catalog"])

    def memory_state(session_id, kb_version, as_of_date):
        session = sessions.get_session(session_id, recent=1)
        if session is None:
            _reject(404, "not_found")
        turns = session["turns"]
        try:
            board = working.get(session_id)
        except KeyError:
            _reject(404, "not_found")
        try:
            version, _, _ = ops.rollout.route(session_id, kb_version,
                                              previous_version=turns[-1].get("kb_version_id") if turns else None)
            _, _, version = resolve_snapshot(index_dir, version)
        except (OSError, ValueError, RuntimeError, KeyError):
            _reject(503, "index_unavailable")
        constraints = board["session_constraints"]
        cutoff = as_of_date.isoformat() if as_of_date else constraints.get("as_of_date")
        return board, version, cutoff

    @app.get("/v1/sessions/{session_id}/working-memory")
    def working_memory(session_id: UUID, kb_version: str | None = Query(None, max_length=80),
                       as_of_date: date | None = None):
        sid = str(session_id)
        board, version, cutoff = memory_state(sid, kb_version, as_of_date)
        return {"session_id": sid, "kb_version_id": version, "as_of_date": cutoff,
                "session_constraints": board["session_constraints"],
                "pinned_findings": evaluate_findings(board["pinned_findings"], version, cutoff)}

    @app.delete("/v1/sessions/{session_id}/working-memory", status_code=204)
    def clear_working_memory(session_id: UUID):
        try:
            working.clear(str(session_id))
        except KeyError:
            _reject(404, "not_found")
        return Response(status_code=204)

    @app.put("/v1/sessions/{session_id}/constraints")
    def update_constraints(session_id: UUID, payload: ConstraintsInput, request: Request):
        sid = str(session_id)
        updates = payload.model_dump(exclude_unset=True, mode="json")
        reject_embedded_token(json.dumps(updates, ensure_ascii=False))
        try:
            before, after = working.set_constraints(sid, updates, include_before=True)
        except KeyError:
            _reject(404, "not_found")
        except ValueError:
            _reject(422, "invalid_request")
        _audit_mutation(request, "session.constraints.update", resource_id=sid, before=before, after=after)
        return after

    @app.post("/v1/sessions/{session_id}/recap")
    def recap(session_id: UUID, payload: RecapInput | None = None):
        sid = str(session_id)
        payload = payload or RecapInput()
        board, version, cutoff = memory_state(sid, payload.kb_version, payload.as_of_date)
        return {"session_id": sid, **recap_session_findings(board["pinned_findings"], version, cutoff)}

    def require_kb():
        if not (kb.root / "current.json").is_file():
            _reject(409, "kb_unavailable")

    def kb_pointer_summary():
        pointer = _read(kb.root / "current.json")
        return {key: pointer.get(key) for key in ("kb_version_id", "vector_backend", "doc_count", "chunk_count")}

    def audit_queued_job(request, operation, before, receipt, **target):
        # HTTP 202 is a durable acceptance, not a snapshot publication.
        safe_target = {key: value.replace(token, "[REDACTED]") if token and isinstance(value, str) else value
                       for key, value in target.items()}
        _audit_mutation(request, f"kb.{operation}", resource_id=receipt["job_id"], status_code=202,
                        before=before, after={**receipt, "operation": operation, **safe_target})
        return receipt

    @app.get("/v1/kb/status")
    def kb_status(catalog_version: str | None = Query(None, max_length=80)):
        require_kb()
        state = kb.status()
        payload = {"current": {key: state["current"][key] for key in
                            ("kb_version_id", "vector_backend", "published_at", "doc_count", "chunk_count")},
                "documents": [{key: row.get(key) for key in ("doc_id", "company", "document_title", "report_year",
                                                            "report_version", "filing_date", "status")}
                              for row in state["documents"]],
                "jobs": [{key: job.get(key) for key in ("job_id", "status", "operation", "kb_version_id")}
                         for job in state["jobs"]]}

        payload.update(public_demo_mode=public_demo, llm_configured=not public_demo and bool(
            client_factory or os.getenv("DEEPSEEK_API_KEY")), allowed_companies=sorted(companies) if companies is not None else None)
        if public_demo or companies is not None:
            payload["jobs"] = []
            payload["documents"] = [d for d in payload["documents"] if access.permitted(d["company"])]
            payload["current"]["doc_count"] = len(payload["documents"])
            payload["current"]["chunk_count"] = sum(d.get("chunk_count", 0) for d in state["documents"]
                                                    if access.permitted(d.get("company")))
        if catalog_version is not None:
            try:
                snapshot = resolve_snapshot(index_dir, catalog_version)
                with snapshot_lease(*snapshot):
                    payload["annual_catalog"] = annual_catalog(read_index_identity(index_dir, _resolved=snapshot))
            except (OSError, ValueError, RuntimeError):
                _reject(503, "analysis_unavailable")
        return check_sources(payload)

    @app.get("/v1/kb/versions")
    def kb_versions():
        require_kb()
        versions = kb.versions()
        if companies is None:
            return versions
        visible = []
        for version in versions:
            directory = kb.root / "snapshots" / version["kb_version_id"]
            docs = [doc for doc in _read(directory / "catalog.json").values()
                    if access.permitted(doc.get("company"))]
            if docs:
                visible.append({**version, "doc_count": len(docs),
                                "chunk_count": sum(doc.get("chunk_count", 0) for doc in docs)})
        return visible

    @app.get("/v1/kb/graph/summary")
    def kb_graph_summary(kb_version: str | None = Query(None, max_length=80)):
        try:
            resolved = resolve_snapshot(index_dir, kb_version)
            directory, _, version = resolved
            with snapshot_lease(*resolved):
                path = directory / GRAPH_STORE_NAME
                if not path.is_file():
                    return {"available": False, "kb_version_id": version}
                return {"available": True, "kb_version_id": version, **read_graph_summary(path)}
        except (OSError, ValueError, RuntimeError, sqlite3.Error, KeyError):
            _reject(503, "index_unavailable")

    @app.post("/v1/kb/diff")
    def kb_diff(payload: DiffInput, request: Request):
        if not access.safe_input(payload.model_dump()):
            _reject(403, "forbidden")
        if public_demo:
            payload.dry_run = True
            payload.retrieval_mode = "bm25"
            payload.with_analysis = False
        return limited(compare_versions, payload, request)

    def compare_versions(payload, request):
        require_kb()
        as_of = payload.as_of_date.isoformat() if payload.as_of_date else None
        options = {
            "as_of_date": as_of,
            "company": payload.company,
            "metric_code": payload.metric_code,
            "statement_scope": payload.statement_scope,
            "period_year": payload.period_year,
            "changed_only": payload.changed_only,
            "with_analysis": payload.with_analysis,
            "dry_run": payload.dry_run,
            "retrieval_mode": payload.retrieval_mode,
        }
        client = None
        if payload.with_analysis and not payload.dry_run:
            try:
                client = (client_factory or default_client_factory)()
            except Exception:
                _reject(503, "answer_failed")
        try:
            if payload.with_analysis:
                with retrievers.acquire(kb.root, payload.target_kb_version) as (retriever, _):
                    if payload.mode == "restatement_scan":
                        result = scan_snapshot_restatements(
                            kb.root, kb_version=payload.target_kb_version,
                            llm_client=client, retriever=retriever, **options,
                        )
                    else:
                        result = diff_kb_snapshots(
                            kb.root, base_kb_version=payload.base_kb_version,
                            target_kb_version=payload.target_kb_version,
                            llm_client=client, retriever=retriever, **options,
                        )
            else:
                if payload.mode == "restatement_scan":
                    result = scan_snapshot_restatements(kb.root, kb_version=payload.target_kb_version, **options)
                else:
                    result = diff_kb_snapshots(
                        kb.root, base_kb_version=payload.base_kb_version,
                        target_kb_version=payload.target_kb_version, **options,
                    )
        except ValueError:
            _reject(422, "invalid_request")
        except (OSError, RuntimeError):
            _reject(503, "index_unavailable")
        return check_sources(public_payload({"request_id": request.state.request_id, **result}))

    @app.post("/v1/kb/documents/batch", status_code=202)
    def upload_batch(files: list[UploadFile], request: Request, manifest: str = Form("{}"),
                     skip_invalid: bool = Form(False), candidate_only: bool = Form(False),
                     session_id: str | None = Form(None)):
        require_kb()
        if session_id is not None and sessions.get_session(session_id) is None:
            _reject(404, "not_found")
        if sum(file.size or 0 for file in files) > jobs.max_upload_bytes:
            _reject(413, "upload_too_large")
        before = kb_pointer_summary()
        try:
            overrides = json.loads(manifest)
            KnowledgeBase.validate_manifest(overrides, (file.filename for file in files))
            receipt = jobs.submit_batch(files, manifest=overrides, skip_invalid=skip_invalid,
                                        candidate_only=candidate_only, session_id=session_id)
        except UploadError as error:
            _reject(413 if error.code == "upload_too_large" else 422, error.code)
        except ValueError:
            _reject(422, "invalid_request")
        return audit_queued_job(request, "add_batch", before, receipt, count=len(files),
                                skip_invalid=skip_invalid, candidate_only=candidate_only)

    @app.post("/v1/kb/documents", status_code=202)
    def upload_document(file: UploadFile, request: Request, operation: Literal["add", "correct"] = Form("add"),
                        filing_date: date | None = Form(None), report_version: str | None = Form(None),
                        supersedes_doc_id: str | None = Form(None), candidate_only: bool = Form(False)):
        require_kb()
        allowed_versions = {"restated", "corrected", "revised"}
        version = report_version or ("restated" if operation == "correct" else "original")
        if (version not in allowed_versions | {"original"} or
                (operation == "correct" and (not supersedes_doc_id or not filing_date or version not in allowed_versions))
                or (operation == "add" and supersedes_doc_id)):
            _reject(422, "invalid_request")
        options = {"filing_date": filing_date.isoformat() if filing_date else None, "report_version": version,
                   "candidate_only": candidate_only}
        if operation == "correct":
            options["supersedes_doc_id"] = supersedes_doc_id
        try:
            if file.size is not None and file.size > jobs.max_upload_bytes:
                _reject(413, "upload_too_large")
            before = kb_pointer_summary()
            receipt = jobs.submit_upload(file.filename, file.file, operation=operation, **options)
        except UploadError as error:
            _reject(413 if error.code == "upload_too_large" else 422, error.code)
        return audit_queued_job(request, operation, before, receipt, **options)

    @app.post("/v1/kb/deprecate", status_code=202)
    def deprecate(payload: DeprecateInput, request: Request):
        require_kb()
        before = kb_pointer_summary()
        receipt = jobs.submit("deprecate", **payload.model_dump())
        return audit_queued_job(request, "deprecate", before, receipt, doc_id=payload.doc_id)

    @app.post("/v1/kb/rollback", status_code=202)
    def rollback(payload: RollbackInput, request: Request):
        require_kb()
        before = kb_pointer_summary()
        receipt = jobs.submit("rollback", **payload.model_dump())
        return audit_queued_job(request, "rollback", before, receipt, target_version_id=payload.kb_version_id)

    @app.get("/v1/kb/jobs/{job_id}")
    def job_status(job_id: str):
        try:
            return jobs.status(job_id)
        except KeyError:
            _reject(404, "not_found")

    @app.post("/v1/kb/jobs/{job_id}/resume", status_code=202)
    def resume(job_id: str):
        try:
            return jobs.resume(job_id)
        except KeyError:
            _reject(404, "not_found")
        except ValueError:
            _reject(409, "job_conflict")

    @app.post("/v1/feedback", status_code=201)
    def submit_feedback(payload: FeedbackInput):
        run_id = str(payload.run_id)
        trace_path = traces / f"{run_id}.json"
        if not trace_path.is_file():
            _reject(404, "not_found")
        try:
            item = feedback.submit(trace_path=trace_path, run_id=run_id, rating=payload.rating,
                                   category=payload.category, comment=payload.comment)
        except ValueError:
            _reject(422, "invalid_request")
        return {"feedback_id": item["feedback_id"], "run_id": item["run_id"], "status": item["status"]}

    def manage(action, **kwargs):
        try:
            meter.submit(lambda: None).result()
            return action(**kwargs)
        except RolloutConflict:
            _reject(409, "rollout_conflict")
        except ValueError:
            _reject(422, "invalid_request")

    @app.get("/v1/ops/summary")
    def ops_summary(window_hours: float = Query(24, gt=0, le=8784), kb_version_id: str | None = None):
        return manage(ops.summary, window_hours=window_hours, kb_version_id=kb_version_id)

    @app.get("/v1/ops/audit")
    def ops_audit(limit: int = Query(50, ge=1, le=500),
                  category: Literal["security", "mutation"] | None = None,
                  status_code: int | None = Query(None, ge=100, le=599),
                  request_id: str | None = Query(None, max_length=80)):
        meter.submit(lambda: None).result()
        return manage(audit.list_events, limit=limit, category=category,
                      status_code=status_code, request_id=request_id)

    @app.post("/v1/ops/feedback/promote")
    def ops_promote_feedback(payload: PromoteFeedbackInput, request: Request):
        def _promote():
            item = feedback.get(payload.feedback_id)
            if item["status"] == "open":
                stage = payload.stage or item.get("pipeline_stage_hint") or "answer"
                feedback.triage(payload.feedback_id, category=item["triage_category"],
                                stage=stage, summary=payload.summary)
            expectations = {
                "expected_status": payload.expected_status,
                "expected_retrieval_tokens": payload.expected_retrieval_tokens,
            }
            case = feedback.promote(payload.feedback_id, expectations)
            _audit_mutation(request, "feedback.promote", resource_id=payload.feedback_id,
                            before={"status": item["status"]}, after={"question_id": case["question_id"]})
            return case

        return manage(_promote)

    def gc(*, dry_run, retain_recent, protect_referenced):
        require_kb()
        return manage(gc_snapshots, kb_root=kb.root, dry_run=dry_run, retain_recent=retain_recent,
                      protect_referenced=protect_referenced, gate_store=ops.gates,
                      feedback_store=feedback, sample_pool=ops.pool_path, pool=retrievers)

    @app.get("/v1/ops/gc/preview")
    def preview_gc(retain_recent: int = Query(3, ge=0), protect_referenced: bool = True):
        return gc(dry_run=True, retain_recent=retain_recent, protect_referenced=protect_referenced)

    @app.post("/v1/ops/gc")
    def execute_gc(payload: GCInput, request: Request):
        require_kb()
        before = kb_pointer_summary()
        result = gc(dry_run=False, **payload.model_dump())
        _audit_mutation(request, "kb.gc", resource_id=before["kb_version_id"],
                        before={**before, **payload.model_dump()},
                        after={**kb_pointer_summary(), "retired_snapshot_ids": result["candidate_snapshots"],
                               "retired_staging_ids": result["candidate_staging"],
                               "reclaimed_bytes": result["reclaimed_bytes"]})
        return result

    @app.get("/v1/ops/samples")
    def ops_samples(limit: int = Query(50, ge=1, le=1000), window_hours: float = Query(24, gt=0, le=8784),
                    normal_sample_rate: float = Query(.1, ge=0, le=1)):
        return manage(ops.samples, limit=limit, window_hours=window_hours, normal_sample_rate=normal_sample_rate)

    @app.post("/v1/ops/samples/export")
    def ops_export(payload: SampleInput):
        return manage(ops.samples, export=True, **payload.model_dump())

    @app.get("/v1/ops/gates")
    def ops_gates():
        return ops.gates.list()

    @app.post("/v1/ops/gates/evaluate")
    def ops_gate(payload: GateInput):
        require_kb()
        return manage(ops.gate, **payload.model_dump())

    @app.get("/v1/ops/rollout")
    def ops_rollout():
        return ops.rollout.status()

    def rollout_snapshot(state):
        return {key: state[key] for key in ("rollout_id", "status", "current_version_id", "stable_version_id",
                                            "canary_version_id", "canary_percent", "gate_id") if key in state}

    def audited_rollout(request, verb, action, payload):
        before = rollout_snapshot(ops.rollout.status())
        result = manage(action, **payload.model_dump())
        transition = result.get("rollout") if verb == "evaluate" else result
        if transition is not None:
            after = rollout_snapshot({"current_version_id": before["current_version_id"], **transition})
            _audit_mutation(request, f"rollout.{'auto_rollback' if verb == 'evaluate' else verb}",
                            resource_id=transition["rollout_id"], before=before, after=after)
        return result

    @app.post("/v1/ops/rollout/start")
    def ops_start(payload: StartInput, request: Request):
        require_kb()
        return audited_rollout(request, "start", ops.rollout.start_canary, payload)

    @app.post("/v1/ops/rollout/evaluate")
    def ops_review(payload: ReviewInput, request: Request):
        if payload.auto_rollback:
            return audited_rollout(request, "evaluate", ops.rollout.evaluate_canary_health, payload)
        return manage(ops.rollout.evaluate_canary_health, **payload.model_dump())

    @app.post("/v1/ops/rollout/promote")
    def ops_promote(payload: ReasonInput, request: Request):
        return audited_rollout(request, "promote", ops.rollout.promote_canary, payload)

    @app.post("/v1/ops/rollout/rollback")
    def ops_rollback(payload: ReasonInput, request: Request):
        return audited_rollout(request, "rollback", ops.rollout.rollback_canary, payload)

    if dist := os.getenv("FINANCIAL_RAG_FRONTEND_DIST"):
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app
