"""Snapshot-pinned analysis and claim rendering."""
from dataclasses import replace
import json
from pathlib import Path
from sqlite3 import Error as DatabaseError

from ..data.company_identity import CompanyDirectory
from ..facts.dag_executor import execute_dag
from ..facts.fact_executor import _time_context
from ..facts.query_plan import ALL_COVERED, _date, document_rows
from ..retrieval.index_identity import read_index_identity, resolve_snapshot
from ..retrieval.snapshot_leases import snapshot_lease
from .evidence_collector import collect_evidence
from .narrator import narrate
from .router import route_analysis_query
from .schema import AnalysisResult, AuditedClaim, PeerComparisonResult
from .templates import dupont_roe, peer_comparison, profitability_cashflow


def annual_catalog(identity):
    """Use only the annual filings from a resolved financial snapshot."""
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


def _resolve(documents, request):
    docs, governance = _time_context(documents, request.as_of_date, None)
    directory = CompanyDirectory(docs.values())
    if request.template_id != peer_comparison.TEMPLATE_ID:
        return _resolve_company(docs, governance, directory, request.companies[0], request)
    names = request.companies
    if names == (ALL_COVERED,):
        names = sorted({docs[k]["companies"][0] for k in governance["active_doc_ids"]})
    companies = {}
    for name in names:
        info, gaps = _resolve_company(docs, governance, directory, name, request)
        if not info:
            return {}, gaps
        companies[info["company"]] = info
    if len(companies) < 2:
        return {}, [dict(code="insufficient_companies", message="横向对比至少需要两家不同公司")]
    requested = sorted({y for info in companies.values() for y in info["requested_periods"]})
    available = {c: info["periods"] for c, info in companies.items()}
    gaps = []
    for company, info in companies.items():
        excluded = {r["period"] for r in info["excluded_reports"]}
        for year in requested:
            if year not in available[company]:
                gaps.append(dict(company=company, period=year,
                                 code="excluded_report" if year in excluded else "missing_report",
                                 message=f"{company} 年报不可用，排除出当年排名"))
    return dict(companies=list(companies), company_periods=available, requested_periods=requested,
                periods=sorted({y for years in available.values() for y in years}),
                statement_scope=request.statement_scope), gaps


def _resolve_company(docs, governance, directory, name, request):
    match = directory.resolve(name)
    if match.status != "unique":
        return {}, [dict(code="outside_or_ambiguous_company", message="公司不在库内或名称不唯一")]
    company, = match.companies
    reports = {}
    for key, doc in docs.items():
        if doc["companies"] != [company]:
            continue
        period = doc.get("report_period") or {}
        end = period.get("end") or ""
        if end.endswith("-12-31") and period.get("start") == end[:4] + "-01-01":
            reports[key] = int(end[:4])
    active = {k: y for k, y in reports.items() if k in governance["active_doc_ids"]}
    requested = set(request.periods if request.periods is not None else reports.values())
    years = sorted(requested.intersection(active.values()))
    excluded = [dict(doc_id=k, period=y) for k, y in reports.items() if k not in active and y in requested]
    resolved = dict(company=company, periods=years, requested_periods=sorted(requested),
                    statement_scope=request.statement_scope, allowed_doc_ids=sorted(active),
                    excluded_reports=excluded)
    gaps = [dict(code="excluded_report" if y in reports.values() else "missing_report",
                 period=y, message=f"{y} 年报未在所选快照和截止日内可用")
            for y in sorted(requested.difference(years))]
    if not years and not gaps:
        gaps.append(dict(code="no_annual_reports", message="没有可用年报"))
    return resolved, gaps


class AnalysisEngine:
    def __init__(self, index_dir, *, evidence_collector=None, narrator=None, client_factory=None):
        self.index_dir = index_dir
        self.templates = {t.TEMPLATE_ID: t for t in (profitability_cashflow, dupont_roe, peer_comparison)}
        self.evidence_collector = evidence_collector or collect_evidence
        self.narrator = narrator or narrate
        self.client_factory = client_factory

    def run_query(self, query, *, kb_version=None, **options):
        snapshot = resolve_snapshot(self.index_dir, kb_version)
        with snapshot_lease(*snapshot):
            catalog = snapshot[0] / "catalog.json"
            if not catalog.is_file():
                return None
            documents = json.loads(catalog.read_text(encoding="utf-8"))
            request = route_analysis_query(query, documents, kb_version=kb_version, **options)
            return self._run(request, snapshot, documents) if request else None

    def run(self, request):
        return self._run(request, None, None)

    def _run(self, request, snapshot, documents):
        base = dict(template_id=request.template_id, execution_mode=request.execution_mode,
                    as_of_date=request.as_of_date, kb_version_id=None, request_resolved={})
        try:
            if request.template_id not in self.templates:
                raise ValueError("未知分析模板")
            if request.execution_mode not in ("calc_only", "calc_plus_evidence", "full_generation"):
                raise ValueError("未知分析模式")
            if request.retrieval_mode not in ("bm25", "auto", "dense", "hybrid"):
                raise ValueError("未知检索模式")
            if request.execution_mode == "calc_plus_evidence" and request.retrieval_mode in ("dense", "hybrid"):
                raise ValueError("离线取证只支持 bm25 或 auto")
            if request.statement_scope not in ("parent", "consolidated"):
                raise ValueError("请指定单一合并或母公司口径")
            template = self.templates[request.template_id]
            if (not isinstance(request.companies, tuple) or not request.companies
                    or any(not isinstance(c, str) for c in request.companies)):
                raise ValueError("请指定公司" if template is peer_comparison else "该模板要求单家公司")
            if template is not peer_comparison and len(request.companies) != 1:
                raise ValueError("该模板要求单家公司")
            if request.periods is not None and (
                    not isinstance(request.periods, tuple) or not request.periods
                    or any(type(y) is not int for y in request.periods)):
                raise ValueError("年度须为非空整数序列")
            if request.as_of_date is not None:
                _date(request.as_of_date)
            thresholds = {}
            if template is profitability_cashflow:
                thresholds = template.resolve_thresholds(request.rule_thresholds)
            elif request.execution_mode != "calc_only" or request.rule_thresholds:
                raise ValueError("该模板仅支持 calc_only 及固定规则")
            elif request.statement_scope == "parent":
                raise ValueError("母公司报表缺少归母口径，请使用合并报表")
        except ValueError as exc:
            return _stop(base, "refused", [dict(code="invalid_request", message=str(exc))])
        try:
            snapshot = snapshot or resolve_snapshot(self.index_dir, request.kb_version)
            with snapshot_lease(*snapshot):
                identity = read_index_identity(self.index_dir, _resolved=snapshot)
                base["kb_version_id"] = identity["kb_version_id"]
                if documents is None:
                    documents = json.loads((snapshot[0] / "catalog.json").read_text(encoding="utf-8"))
                resolved, gaps = _resolve(documents, request)
                base["request_resolved"] = resolved
                if not resolved.get("periods"):
                    return _stop(base, "refused", gaps)
                resolved["rule_thresholds"] = thresholds
                path = identity.get("financial_facts_path")
                if not path:
                    raise ValueError("快照未登记财务事实库")
                binding = dict(kb_version_id=identity["kb_version_id"], documents=documents,
                               as_of_date=request.as_of_date)
                target = (dict(company_periods=resolved["company_periods"]) if template is peer_comparison
                          else dict(company=resolved["company"], periods=resolved["periods"]))
                plan, annual = template.build_plan(path, **binding, **target, scope=request.statement_scope)
                receipt = execute_dag(path, plan, **binding)
                if not receipt["dag_nodes"]:
                    return _stop(base, "error", receipt["coverage_gaps"], receipt)
                result = _assemble(base, template, annual, receipt, gaps)
                if request.execution_mode == "calc_only":
                    return result
                mode = "bm25" if request.retrieval_mode == "auto" else request.retrieval_mode
                refs, trace = self.evidence_collector(result, identity, documents, mode)
                result = replace(result, references=[*result.references, *refs],
                                 trace_summary={**result.trace_summary, **trace})
                if request.execution_mode == "calc_plus_evidence":
                    return result
                return self.narrator(result, refs, self.client_factory)
        except (OSError, DatabaseError, ValueError, KeyError) as exc:
            return _stop(base, "error", [dict(code="analysis_error", message=str(exc))])


def _stop(base, status, gaps, receipt=None):
    result_type = PeerComparisonResult if base["template_id"] == peer_comparison.TEMPLATE_ID else AnalysisResult
    return result_type(**base, status=status, coverage_gaps=gaps, unconfirmed_items=gaps,
                       dag_execution_receipt=receipt or {})


def _assemble(base, template, annual, receipt, gaps):
    resolved = base["request_resolved"]
    company = resolved.get("company")
    peer = template is peer_comparison
    nodes = {n["node_id"]: n for n in receipt["dag_nodes"]}
    metrics = [{**nodes[i], "metric_code": name, "period": int(nodes[i]["financial_type"]["period_end"][:4]),
                **({"company": nodes[i]["financial_type"]["company_id"]} if peer else {})}
               for row in annual.values() for name, i in row.items()
               if nodes[i]["op"] != "FACT_LOOKUP" and nodes[i]["status"] == "verified"]
    extra, skipped = {}, []
    if peer:
        signals, extra = template.compare(annual, nodes, resolved)
    else:
        signals, skipped = template.evaluate_signals(company, annual, nodes, resolved["rule_thresholds"])
    gaps.extend(receipt["coverage_gaps"])
    status = "partial" if gaps else "completed"
    facts, references, claims = [], {}, []
    lookups = {n["source_observation_ids"][0]: n["node_id"] for n in nodes.values()
               if n["op"] == "FACT_LOOKUP" and n["status"] == "verified"}
    for obs in receipt["observations_used"]:
        oid = obs["observation_id"]
        ref = dict(obs["citation"], ref_id=f"资料{len(references) + 1}", observation_id=oid,
                   pages=[obs["physical_page"]])
        references[oid] = ref
        facts.append({**obs, "node_id": lookups[oid], "citation": ref})
        if obs.get("differs_from_original"):
            gaps.append(dict(code="restatement_notice", node_id=lookups[oid], observation_id=oid,
                             period=int(obs["period_end"][:4]), original_observation_id=obs["original_observation_id"],
                             original_value_yuan=obs["original_value_yuan"], physical_page=obs["physical_page"],
                             message=f"{obs['metric_label_raw']}比较列与原报不同，采用第 {obs['physical_page']} 页"
                                     f"比较列 {obs['normalized_value_yuan']} 元，原值 {obs['original_value_yuan']} 元"
                                     f"（{obs['original_observation_id']}），原因未确认。"))

            if peer:
                gap = gaps[-1]
                gap["company"] = obs["company"]
                gap["message"] = gap["company"] + " " + gap["message"]
                extra["comparability_notices"].append(gap)

    def claim(kind, text, periods, ids, basis=None, owner=company):
        oids = tuple(dict.fromkeys(oid for i in ids for oid in nodes[i]["source_observation_ids"]))
        claims.append(AuditedClaim(f"C{len(claims) + 1}", kind, text, owner, periods, ids, oids,
                                   tuple(references[o] for o in oids), basis,
                                   "unconfirmed" if kind == "unconfirmed" else "verified"))

    for item in (*facts, *metrics):
        node = nodes[item["node_id"]]
        kind = "disclosed_fact" if node["op"] == "FACT_LOOKUP" else "computed_metric"
        year = int(node["financial_type"]["period_end"][:4])
        years = (year - 1, year) if node["op"] in ("YOY", "PERCENTAGE_POINT", "STOCK_CHANGE") or (
            kind == "computed_metric" and item["metric_code"].endswith(("_diff", "_effect_pp", "_effect_sum_pp"))) else (year,)
        owner = node["financial_type"]["company_id"]
        prefix = owner + " " if peer else ""
        claim(kind, f"{prefix}{node['label']} {node['computed_value']}{node['unit']}", years,
              (node["node_id"],), node["basis_spec"], owner)
    for signal in signals:
        claim("deterministic_signal", signal.title + "。" + signal.caveat, signal.periods,
              signal.evidence_node_ids, signal.rule_expression, signal.company)
    if template is profitability_cashflow:
        skipped.extend(template.boundaries(metrics))
    if peer:
        skipped.extend(n for n in extra["comparability_notices"] if n["code"] != "restatement_notice")
    unconfirmed = [*gaps, *skipped]
    for item in unconfirmed:
        ids = (item["node_id"],) if item.get("node_id") else item.get("node_ids", ())
        years = (item["period"],) if item.get("period") else item.get("periods", ())
        claim("unconfirmed", item["message"], years, ids, owner=item.get("company") if peer else company)
    result_type = PeerComparisonResult if peer else AnalysisResult
    return result_type(**base, **extra, status=status, disclosed_facts=facts, computed_metrics=metrics,
                          diagnostic_signals=signals, audited_claims=claims, unconfirmed_items=unconfirmed,
                          coverage_gaps=gaps, references=tuple(references.values()), dag_execution_receipt=receipt)


def render_markdown(result):
    if isinstance(result, AnalysisResult):
        result = result.to_dict()
    resolved = result['request_resolved']
    title = f"{resolved.get('company', '')} 盈利能力与利润现金流质量分析"
    if result["template_id"] == dupont_roe.TEMPLATE_ID:
        title = f"{resolved.get('company', '')} 杜邦三因素 ROE 拆解"
    peer = result["template_id"] == peer_comparison.TEMPLATE_ID
    lines = ["# " + ("多公司横向对比矩阵" if peer else title), "",
             f"{result['status']} · {resolved.get('statement_scope', '')} · {result['kb_version_id'] or '无快照'}"
             f" · 截止日 {result['as_of_date'] or '未指定'}"]
    if peer:
        lines.extend(peer_comparison.markdown(result))
    if result["template_id"] == dupont_roe.TEMPLATE_ID and result["computed_metrics"]:
        lines.extend(dupont_roe.markdown(result))
    if not result['audited_claims']:
        lines.extend(g["message"] for g in result['coverage_gaps'])
    for kind, heading in (("disclosed_fact", "披露事实"), ("computed_metric", "计算指标"),
                          ("deterministic_signal", "诊断线索"), ("llm_inference", "模型归因（逐字引文）"),
                          ("unconfirmed", "未确认事项与口径提示")):
        lines.extend(["", "## " + heading, ""])
        for claim in result['audited_claims']:
            if claim['kind'] == kind:
                years = "–".join(map(str, claim['periods']))
                refs = "".join(f"[{ref['ref_id']}]" for ref in claim['citations'])
                basis = f"（{claim['basis_spec']}）" if claim['basis_spec'] else ""
                lines.append(f"- {years} {claim['statement']}{basis} {refs}")
    lines.extend(["", "## 资料", ""])
    for ref in result['references']:
        if "dimensions" in ref:
            lines.append(f"- [{ref['ref_id']}] {ref['doc_id']} 物理页 {ref['pages']} "
                         f"{' / '.join(ref['dimensions'])} · {ref['section']}\n\n{ref['text']}")
            continue
        lines.append(f"- [{ref['ref_id']}] {ref['doc_id']} 物理页 {ref['physical_page']}，"
                     f"{ref['table_title']} {ref['row_label']} {ref['col_header']}")
    return "\n".join(lines) + "\n"
