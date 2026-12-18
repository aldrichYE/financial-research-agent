"""Read-only financial report tools over MCP JSON-RPC stdio."""

from contextlib import ExitStack, contextmanager, redirect_stdout
from datetime import date
import json
import os
from pathlib import Path
import sqlite3
import sys
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, field_validator

from .. import access
from ..analysis import AnalysisEngine
from ..facts.answer_path import compose_fact_answer, run_fact_query
from ..facts.query_plan import document_rows
from ..facts.version_diff import diff_kb_snapshots, scan_snapshot_restatements
from ..generation.answer_service import FLASH_BASE_URL, answer_question, default_deepseek_model
from ..generation.llm_client import OpenAIChatClient, OpenAIChatConfig
from ..ingestion.kb_lifecycle import KnowledgeBase
from ..pipeline_trace import _safe_snapshot, current_trace_stages, public_payload
from ..retrieval.evidence_evaluator import pre_generation_summary
from ..retrieval.evidence import registered_documents
from ..retrieval.index_identity import KB_VERSION_RE, default_index_dir, read_index_identity, resolve_snapshot
from ..retrieval.report_governance import index_version_metadata, resolve_document_versions
from ..retrieval.routed_retriever import graph_receipt, load_index_manifest
from ..retrieval.snapshot_leases import snapshot_lease
from ..retrieval.vector_store import load_chunk_metadata
from .analysis_inputs import AnalysisInput
from .retriever_pool import RetrieverPool


ROOT = Path(__file__).resolve().parents[3]
PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
RETRIEVAL_MODES = ("bm25", "auto", "hybrid", "dense")
GRAPH_MODES = ("off", "auto", "on")
_COVERAGE_RESOURCE = {
    "uri": "financial-rag://kb/coverage",
    "name": "Knowledge Base Coverage",
    "description": "Pinned financial index/KB identity, active companies, report years, and available versions.",
    "mimeType": "application/json",
}
_READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
_TOOL_ERRORS = {
    "unknown_tool": "该工具不可用。请使用 tools/list 查看只读工具。",
    "invalid_arguments": "工具参数无效。请检查 tools/list 中的参数格式和取值。",
    "kb_unavailable": "该工具需要受管知识库。请在启动时指定知识库根目录。",
    "index_unavailable": "所选索引或历史快照不可用。",
    "answer_failed": "本次问答未能完成核验。",
    "graph_unavailable": "当前索引的财报知识图谱不可用。",
    "internal_error": "服务未能完成本次查询。",
}
_COVERAGE_FIELDS = ("code", "allow_context", "matched_companies", "requested_years", "uncovered_years")
_QUERY_NOTES = ("clarification", "broad_query", "follow_up", "follow_up_suggestions", "assumed_defaults")
_FACT_FIELDS = ("status", "answer", "facts", "calculations", "missing", "references", "fact_layer")

_Version = Annotated[str, Field(max_length=80, pattern=f"^{KB_VERSION_RE.pattern}$")]
_ISODate = Annotated[str, Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")]
_RetrievalMode = Literal["bm25", "auto", "hybrid", "dense"]
_GraphMode = Literal["off", "auto", "on"]


class _ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _VersionInput(_ToolInput):
    kb_version: _Version | None = None


class _CoverageInput(_VersionInput):
    as_of_date: _ISODate | None = None

    @field_validator("as_of_date")
    @classmethod
    def validate_date(cls, value):
        if value is not None:
            date.fromisoformat(value)
        return value


class _FactInput(_CoverageInput):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    question_type: Literal["auto", "fact", "compare", "summary"] = "auto"


class _EvidenceInput(_FactInput):
    retrieval_mode: _RetrievalMode | None = None
    graph_mode: _GraphMode | None = None


class _QueryInput(_EvidenceInput):
    agent_mode: Literal["off", "auto"] = "off"
    max_agent_steps: int = Field(default=2, ge=0, le=2)
    dry_run: bool = False


class _DiffInput(_VersionInput):
    from_version: _Version | None = Field(default=None, description="与 to_version 同时提供时比较两个快照。")
    to_version: _Version | None = Field(default=None, description="与 from_version 同时提供时比较两个快照。")
    company: str | None = Field(default=None, min_length=1, max_length=120)
    period_year: int | None = Field(default=None, ge=2000, le=2099)
    dry_run: bool = True


class _ToolError(Exception):
    def __init__(self, code):
        self.code = code


class _RPCError(Exception):
    def __init__(self, code, message):
        self.code, self.message = code, message


def _tool_result(payload, *, is_error=False):
    payload = public_payload(payload)
    return {
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, allow_nan=False)}],
        "structuredContent": payload,
        "isError": is_error,
    }


def _rpc_error(request_id, code, message):
    return {"jsonrpc": "2.0", "id": _safe_snapshot(request_id), "error": {"code": code, "message": message}}


def _reject_json_constant(value):
    raise ValueError("Non-JSON numeric constant")


def _trace_summary(result, stages):
    retrieval = stages["retrieval"]["output"]
    trace = result["pipeline_trace"]
    loop = trace.get("agent_loop") or {}
    return {
        "schema": trace["schema"],
        "stages": {name: node["status"] for name, node in stages.items()},
        "coverage_code": stages["boundary"]["output"].get("code"),
        "retrieval_calls": retrieval["retrieval_calls"],
        "embedding_requests": (retrieval.get("embedding_usage") or {}).get("request_count", 0),
        "generation_requests": result["generation_requests"],
        "agent_steps": loop.get("steps_executed", 0) + loop.get("pre_generation_steps", 0),
    }


class FinancialRagMCPServer:
    """Serve one operator-selected index root and lease one snapshot per read."""

    def __init__(self, index_dir=None, retrieval_mode="bm25", graph_mode="off", offline_only=False,
                 client_factory=None, pool=None, allowed_companies=None):
        if retrieval_mode not in RETRIEVAL_MODES or graph_mode not in GRAPH_MODES:
            raise ValueError("无效的检索或图谱模式。")
        public_demo = os.getenv("FINANCIAL_RAG_PUBLIC_DEMO_MODE") == "1"
        if public_demo and index_dir is None:
            index_dir = os.getenv("FINANCIAL_RAG_INDEX_DIR") or ROOT / "demo/public_demo_kb"
        self.index_dir = Path(index_dir if index_dir is not None else default_index_dir(ROOT)).expanduser().resolve()
        self.retrieval_mode = retrieval_mode
        self.graph_mode = graph_mode
        self.offline_only = offline_only or public_demo
        self.allowed_companies = access.configured(allowed_companies)
        self.pool = pool if pool is not None else RetrieverPool()
        self._client = None
        self._client_factory = client_factory if client_factory is not None else self._open_client
        self._analysis = AnalysisEngine(self.index_dir, client_factory=client_factory)
        self._tools = {
            "run_financial_analysis": (AnalysisInput, self._run_analysis, "年度盈利与现金流质量分析、杜邦 ROE 拆解或多公司横向对比（可传 ALL_COVERED）。后两项仅支持 calc_only。"),
            "list_kb_coverage": (_CoverageInput, self._coverage, "查看固定索引的财报覆盖范围与知识库版本。"),
            "get_report_evidence": (_EvidenceInput, self._evidence, "离线检索财报原文、来源文件名与物理页。"),
            "lookup_audited_facts": (_FactInput, self._facts, "查询已审计财务事实与确定性计算。"),
            "query_financial_report": (_QueryInput, self._query, "问答、计算与原文引用核验。"),
            "diff_report_versions": (_DiffInput, self._diff, "比较两个受管快照或扫描一个快照中的重述。"),
        }

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def close(self):
        try:
            self.pool.close_all()
        finally:
            if self._client is not None:
                client, self._client = self._client, None
                client.close()

    def _open_client(self):
        if self._client is None:
            self._client = OpenAIChatClient(OpenAIChatConfig(
                api_key=os.getenv("DEEPSEEK_API_KEY", ""),
                base_url=FLASH_BASE_URL,
                model=default_deepseek_model(),
                temperature=0.0,
                max_retries=0,
            ))
        return self._client

    def _resolve(self, kb_version=None):
        try:
            if self.index_dir.resolve() != self.index_dir:
                raise ValueError("固定索引目录已变化。")
            if (self.index_dir / "current.json").is_file():
                return resolve_snapshot(self.index_dir, kb_version)
            resolved = resolve_snapshot(self.index_dir)
            if kb_version is not None and kb_version != resolved[2]:
                raise ValueError("固定索引不包含所选版本。")
            return resolved
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            raise _ToolError("index_unavailable") from exc

    @contextmanager
    def _identity(self, kb_version):
        resolved = self._resolve(kb_version)
        with snapshot_lease(*resolved):
            yield resolved, read_index_identity(self.index_dir, kb_version=kb_version, _resolved=resolved)

    def _coverage(self, args):
        with access.scoped(self.allowed_companies):
            return self._visible_coverage(args)

    def _visible_coverage(self, args):
        with self._identity(args.kb_version) as ((directory, root, version), identity):
            if root is None:
                docs = registered_documents(load_chunk_metadata(directory / "chunks_meta.jsonl"))
                metadata = index_version_metadata(load_index_manifest(directory))
                versions = []
            else:
                docs = document_rows(json.loads((directory / "catalog.json").read_text(encoding="utf-8")))
                metadata = None  # The managed catalog already carries publication and version metadata.
                versions = [row for row in KnowledgeBase(root).versions()
                            if root == self.index_dir or row["kb_version_id"] == version]
            if access.companies() is not None:
                docs = document_rows(docs)
                versions = []
            governance = resolve_document_versions(docs, as_of_date=args.as_of_date, version_metadata=metadata)
            active_ids = set(governance["active_doc_ids"])
            active = [doc for doc in docs if doc["doc_id"] in active_ids]
            periods = {tuple(period) for doc in active for period in doc.get("periods", [])}
            for doc in active:
                period = doc.get("report_period") or {}
                if period.get("start") and period.get("end"):
                    periods.add((period["start"], period["end"]))
            backend = identity.get("vector_backend") or ("bm25" if identity.get("index_mode") == "bm25" else "faiss")
            return {
                "index_identity": {key: identity.get(key) for key in
                                   ("identity_id", "schema", "index_mode", "model", "backend", "dimension",
                                    "manifest_sha256", "recorded_artifacts_verified")},
                "kb_version_id": version,
                "is_managed_kb": root is not None,
                "as_of_date": args.as_of_date,
                "active_companies": sorted({name for doc in active for name in doc["companies"]}),
                "report_years": sorted({int(end[:4]) for _, end in periods}),
                "report_periods": [{"start": start, "end": end} for start, end in sorted(periods)],
                "document_count": len(active),
                "chunk_count": identity.get("chunk_count") if access.companies() is None else None,
                "vector_backend": backend,
                "retrieval_modes": list(RETRIEVAL_MODES if backend != "bm25" else ("bm25", "auto")),
                "graph_available": bool(identity.get("financial_graph_path")),
                "audited_facts_available": bool(identity.get("financial_facts_path")),
                "versions": versions,
            }

    def _answer(self, args, *, evidence_only=False, dry_run=False, agent_mode="off", max_agent_steps=0):
        graph_mode = args.graph_mode or self.graph_mode
        offline = evidence_only or self.offline_only
        retrieval_mode = "bm25" if offline else args.retrieval_mode or self.retrieval_mode
        resolved = self._resolve(args.kb_version)
        with snapshot_lease(*resolved), self.pool.acquire(resolved[0]) as (retriever, identity):
            with retriever.routing_options(retrieval_mode=retrieval_mode, graph_mode=graph_mode,
                                           rerank_mode="off" if offline else None):
                result, execution = answer_question(
                    lambda: retriever, _safe_snapshot(args.question), args.question_type,
                    index_identity=identity, client_factory=self._client_factory,
                    dry_run=offline or dry_run, as_of_date=args.as_of_date,
                    agent_mode=agent_mode, max_agent_steps=max_agent_steps,
                    answer_engine="grounded", graph_mode_requested=graph_mode, use_fact_layer=not evidence_only,
                )
        if result["status"] == "error":
            code = (result.get("error") or {}).get("code")
            raise _ToolError("graph_unavailable" if code == "graph_unavailable" else "answer_failed")
        return result, execution

    def _evidence(self, args):
        result, execution = self._answer(args, evidence_only=True)
        pre_eval = result.get("pre_generation_eval")
        if execution is None:
            coverage = current_trace_stages(result["pipeline_trace"])["boundary"]["output"]
            record, references, evidences = {}, [], []
        else:
            coverage, record = execution["coverage"], execution["record"]
            formatted = execution["formatted"]
            references = formatted.references
            evidences = [{"ref_id": f"资料{ctx.index}", "source": ctx.source, "pages": ctx.pages,
                          "doc_id": ctx.doc_id, "text": ctx.text} for ctx in formatted.contexts]
        return {
            **{key: result[key] for key in ("status", "question_type", "kb_version_id", "run_id")},
            **{key: result[key] for key in ("clarification", "broad_query") if key in result},
            **({"pre_generation_eval": pre_generation_summary(pre_eval)} if pre_eval else {}),
            "follow_up": result.get("follow_up"),
            "follow_up_suggestions": result.get("follow_up_suggestions", []),
            "assumed_defaults": result.get("assumed_defaults", result.get("broad_query", {}).get("assumed_defaults", [])),
            "coverage": {key: coverage.get(key) for key in _COVERAGE_FIELDS},
            "references": references,
            "evidences": evidences,
            "retrieval_mode_actual": record.get("retrieval_mode_actual"),
        }

    def _facts(self, args):
        with self._identity(args.kb_version) as ((_, _, version), identity):
            solved = run_fact_query(identity, _safe_snapshot(args.question), args.question_type,
                                    as_of_date=args.as_of_date)
            if solved is None:
                return {
                    "supported": False,
                    "reason": ("question_not_supported" if identity.get("financial_facts_path")
                               else "audited_facts_unavailable"),
                    "hint": "可使用 query_financial_report 或 get_report_evidence 检索原文证据。",
                    "kb_version_id": version,
                }
            result = compose_fact_answer({}, solved)
            return {"supported": True, "kb_version_id": version, **{key: result[key] for key in _FACT_FIELDS}}

    def _query(self, args):
        result, execution = self._answer(args, dry_run=args.dry_run, agent_mode=args.agent_mode,
                                         max_agent_steps=args.max_agent_steps)
        record = execution["record"] if execution else {}
        stages = current_trace_stages(result["pipeline_trace"])
        payload = {key: result[key] for key in (*_FACT_FIELDS, *_QUERY_NOTES, "run_id", "question_type",
                                               "analysis", "kb_version_id", "vector_backend", "usage", "error")
                   if key in result}
        if pre_eval := result.get("pre_generation_eval"):
            payload["pre_generation_eval"] = pre_generation_summary(pre_eval)
        if result["status"] == "not_found" and (location := result["scope"].get("index_dir")):
            payload["answer"] = result["answer"].replace(f"查找范围：{location}，", "查找范围：所选索引，")
        graph_mode = args.graph_mode or self.graph_mode
        payload.update(context_references=record.get("references", []),
                       retrieval_mode_actual=record.get("retrieval_mode_actual"),
                       graph_retrieval=record.get("graph_retrieval") or result.get("graph_retrieval")
                       or graph_receipt(graph_mode, "skipped"),
                       pipeline_trace_summary=_trace_summary(result, stages))
        if self.offline_only:
            payload["offline_only_enforced"] = True
        return payload

    def _run_analysis(self, args):
        if self.offline_only:
            if args.execution_mode == "full_generation":
                raise _ToolError("invalid_arguments")
            args.retrieval_mode = "bm25"
            args.execution_mode = "calc_only"
        self._resolve(args.kb_version)
        result = self._analysis.run(args.request())
        if result.status == "error":
            raise _ToolError("index_unavailable")
        return result.to_dict()

    def _diff(self, args):
        compare = args.from_version is not None and args.to_version is not None
        target = self._resolve(args.to_version if compare else args.kb_version)
        root, version = target[1:]
        if root is None:
            raise _ToolError("kb_unavailable")
        options = {"company": args.company, "period_year": args.period_year,
                   "dry_run": self.offline_only or args.dry_run}
        with ExitStack() as leases:
            leases.enter_context(snapshot_lease(*target))
            if compare:
                base = self._resolve(args.from_version)
                leases.enter_context(snapshot_lease(*base))
                return diff_kb_snapshots(root, base_kb_version=base[2], target_kb_version=version, **options)
            return scan_snapshot_restatements(root, kb_version=version, **options)

    def self_check(self):
        """Return a secret-free readiness summary for the CLI."""
        try:
            coverage = public_payload(self._coverage(_CoverageInput()))
            return {"ready": True, "offline_only": self.offline_only, "coverage": coverage}
        except (Exception, SystemExit):
            return {"ready": False, "error": {"code": "index_unavailable",
                                             "message": _TOOL_ERRORS["index_unavailable"]}}

    def _list_tools(self):
        return [{"name": name, "description": description, "inputSchema": model.model_json_schema(),
                 "annotations": dict(_READ_ONLY)}
                for name, (model, _, description) in self._tools.items()]

    def _call_tool(self, name, arguments):
        try:
            if name not in self._tools:
                raise _ToolError("unknown_tool")
            model, handler, _ = self._tools[name]
            with access.scoped(self.allowed_companies):
                if not access.safe_input(arguments):
                    raise _ToolError("invalid_arguments")
                args = model.model_validate(arguments)
                result = handler(args)
                if self.allowed_companies is not None and not access.safe_response(result, self.index_dir):
                    raise _ToolError("invalid_arguments")
                return _tool_result(result)
        except _ToolError as exc:
            code = exc.code
        except ValidationError:
            code = "invalid_arguments"
        except (OSError, ValueError, sqlite3.Error):
            code = "index_unavailable"
        except (Exception, SystemExit):
            code = "internal_error"
        return _tool_result({"error": {"code": code, "message": _TOOL_ERRORS[code]}}, is_error=True)

    def _dispatch(self, method, params):
        allowed = {
            "initialize": {"protocolVersion": str, "capabilities": dict, "clientInfo": dict},
            "ping": {},
            "tools/list": {"cursor": str},
            "tools/call": {"name": str, "arguments": dict},
            "resources/list": {"cursor": str},
            "resources/read": {"uri": str},
        }
        if method not in allowed:
            raise _RPCError(-32601, "Method not found")
        fields = {**allowed[method], "_meta": dict}
        required = {"initialize": "protocolVersion", "tools/call": "name", "resources/read": "uri"}
        if (not isinstance(params, dict) or (method in required and required[method] not in params)
                or any(key not in fields or not isinstance(value, fields[key]) for key, value in params.items())):
            raise _RPCError(-32602, "Invalid params")
        if method == "initialize":
            version = params["protocolVersion"]
            return {
                "protocolVersion": version if version in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                "capabilities": {"tools": {"listChanged": False}, "resources": {"subscribe": False, "listChanged": False}},
                "serverInfo": {"name": "financial-report-rag", "version": "1.0.0"},
                "instructions": "只读访问固定财报索引。可查看覆盖范围、检索原文、查询已审计事实、核验回答及比较报告版本。",
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": self._list_tools()}
        if method == "tools/call":
            return self._call_tool(params["name"], params.get("arguments", {}))
        if method == "resources/list":
            return {"resources": [dict(_COVERAGE_RESOURCE)]}
        if params["uri"] != _COVERAGE_RESOURCE["uri"]:
            raise _RPCError(-32002, "Resource not found")
        try:
            coverage = public_payload(self._coverage(_CoverageInput()))
            text = json.dumps(coverage, ensure_ascii=False, allow_nan=False)
        except (Exception, SystemExit):
            raise _RPCError(-32002, "Resource unavailable") from None
        return {"contents": [{"uri": _COVERAGE_RESOURCE["uri"], "mimeType": "application/json", "text": text}]}

    def _handle_request(self, request):
        if not isinstance(request, dict):
            return _rpc_error(None, -32600, "Invalid Request")
        request_id = request.get("id")
        if "id" in request and type(request_id) not in (str, int):
            return _rpc_error(None, -32600, "Invalid Request")
        if request.get("jsonrpc") != "2.0" or not isinstance(request.get("method"), str):
            return _rpc_error(request_id, -32600, "Invalid Request")
        if "id" not in request:
            return None
        try:
            result = self._dispatch(request["method"], request.get("params", {}))
        except _RPCError as exc:
            return _rpc_error(request_id, exc.code, exc.message)
        except (Exception, SystemExit):
            return _rpc_error(request_id, -32603, "Internal error")
        return {"jsonrpc": "2.0", "id": _safe_snapshot(request_id), "result": result}

    def _handle_line(self, line):
        try:
            line.encode("utf-8")
            message = json.loads(line, parse_constant=_reject_json_constant)
        except (ValueError, RecursionError):
            return _rpc_error(None, -32700, "Parse error")
        if isinstance(message, list) and message:
            return [reply for request in message if (reply := self._handle_request(request)) is not None] or None
        return self._handle_request(message)

    def serve_stdio(self, stdin=None, stdout=None):
        """Read one UTF-8 JSON-RPC message per line, and flush each response."""
        stdin = sys.stdin if stdin is None else stdin
        stdout = sys.stdout if stdout is None else stdout
        for line in stdin:
            if not line.strip():
                continue
            with redirect_stdout(sys.stderr):
                response = self._handle_line(line)
            if response is not None:
                encoded = json.dumps(response, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                # Escaped lone surrogates in client IDs must not break the UTF-8 stream.
                stdout.write(encoded.encode("utf-8", "backslashreplace").decode("utf-8") + "\n")
                stdout.flush()
