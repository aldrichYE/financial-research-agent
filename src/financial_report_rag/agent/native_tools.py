"""Read-only financial tools bound to a single QA turn and managed snapshot."""
import json
import re
from collections import defaultdict
from typing import Annotated, Literal

from pydantic import Field, ValidationError

from .. import access
from ..analysis import AnalysisEngine, AnalysisRequest
from ..data.company_identity import CompanyDirectory
from ..facts import derived_formulas as df
from ..facts.dag_executor import execute_dag
from ..facts.metric_registry import METRIC_SPECS, METRIC_LABELS, KNOWN_RATIOS, EXACT_METRIC_LABELS
from ..facts.query_plan import document_rows
from ..retrieval.report_governance import resolve_document_versions

from .native_grounding import Args, EvidenceLedger, GROUND, Ground

FORMULAS = sorted(set(df.NAMES) | set(df.NAMES.values()) | set(KNOWN_RATIOS) |
                  set(df.TURNOVER) | set(df.DAYS) | set(df.DUPONT_FACTORS) |
                  set(df.DUPONT_CHANGES) | {"dupont_roe_product", "DSO", "DIO", "DPO"})
Text = Annotated[str, Field(min_length=1, max_length=400)]
Years = Annotated[list[Annotated[int, Field(ge=1900, le=2200)]], Field(min_length=1, max_length=10)]
Scope = Literal["consolidated", "parent"]


class Lookup(Args):
    keywords: list[Text] = Field(min_length=1, max_length=12)


class Target(Args):
    companies: list[Text] = Field(min_length=1, max_length=10)
    periods: Years
    scope: Scope = "consolidated"


class Compute(Target):
    metrics: list[Text] = Field(default_factory=list, max_length=12)
    derived_formulas: list[Text] = Field(default_factory=list, max_length=12)
    operations: list[Literal["value", "difference", "yoy", "percentage_point"]] = Field(
        default=["value"], min_length=1, max_length=4)


class Template(Target):
    template: Literal["profitability_cashflow_quality", "dupont_roe_analysis", "peer_comparison"]


class Search(Args):
    company: Text
    years: Years
    query: Text
    channel: Literal["both", "tables", "prose"] = "both"
    top_k: int = Field(default=2, ge=1, le=4)


class Ask(Args):
    question: Text
    clarification_type: Literal["missing_info", "ambiguous_requirement", "approach_choice"]
    options: list[Text] = Field(default_factory=list, max_length=6)
    plan_preview: list[Text] | None = Field(default=None, min_length=1, max_length=8,
                                            description="仅 approach_choice 可用，简要列出拟分析模块")


ASK = "ask_clarification"
TOOLS = {
    "get_kb_coverage": (Args, "按当前截止日查询有效年报覆盖，年报可用不保证每个科目有值。"),
    "lookup_metric_definitions": (Lookup, "按关键词列表查指标、别名及已登记派生公式。"),
    "compute_financial_metrics": (Compute, "基础科目填 metrics 代码，公式填 derived_formulas。"
        "operations 可组合，默认 value。difference 为后期减前期，yoy 为同比百分数，percentage_point 为百分点差。"
        "比较必须传入两期或更多年度，按年升序逐对计算。净现比为倍，收现比按项目经营净现金流/营收口径。"
        "data_year 是数据年度。引用用 source_report_year 年报和 physical_page 物理页，多来源按 sources 逐条引用。"),
    "run_analysis_template": (Template, "运行结构化确定性模板。同行至少两家公司，其他只传一家，杜邦和同行限合并。"),
    "search_filings": (Search, "在指定公司及年报年份内检索原文。表格缺明确单位时只能作为线索。"),
    GROUND: (Ground, "签发本轮证据。纯数值只交 facts 和所需 calculations；纯归因只交 analysis。facts 自定 id，label 原样复制行名，不添加年份或公司，quote 逐字复制完整行含竖线。"
             "calculations 的 left/right 只填本批或此前已签发 id，先本期或分子。analysis 每条论点的 evidence 由 chunk_id 和原文短句 quote 成对组成。"
             "每一维度只提炼核心原因，每点优先引用一句。已完整满足用户要求时 complete=true 直接交付。"),
    ASK: (Ask, "当上下文无法确定影响答案的关键含义时，提出一个具体问题，可给选项。确认分析方案时用 approach_choice 和 plan_preview。必须单独调用并停止。"),
}


def schemas():
    return [dict(type="function", function=dict(name=k, description=desc, parameters=t.model_json_schema()))
            for k, (t, desc) in TOOLS.items()]


def lookup(keywords):
    def matches(*terms):
        return any(k.casefold() in s.casefold() for k in keywords for s in terms)
    return dict(metrics=[dict(code=code, label=s.canonical_label, family=s.statement_family,
                              temporal=s.temporal_kind, aliases=list(s.query_aliases))
                         for code, s in METRIC_SPECS.items()
                         if matches(code, s.canonical_label, *s.query_aliases, *s.extractor_labels)],
                formulas={k: KNOWN_RATIOS.get(k, df.NAMES.get(k, k)) for k in FORMULAS
                          if matches(k, df.NAMES.get(k, k))})


def gaps(rows):
    groups = {}
    for row in rows:
        code = row["code"]
        group = groups.setdefault(code, {"count": 0})
        group["count"] += 1
        for key in ("company", "period", "metric_code"):
            value = row.get(key)
            if value is not None and value not in group.setdefault(key, []):
                group[key].append(value)
    return groups


def result_row(label, node, sources, single_company):
    """One verified output. Preserve the pairing of year and page for every input."""
    years = label["periods"]
    out = dict(metric=label["metric"], data_year=years[-1],
               value=node["computed_value"], unit=node["unit"])
    if not single_company:
        out["company"] = label["company"]
    if len(years) > 1:
        out.update(operation=label["operation"], from_year=years[0])
    if node.get("basis_spec"):
        out["basis"] = node["basis_spec"]
    refs = sorted({sources[i] for i in node["source_observation_ids"]})
    if not refs:
        raise ValueError("missing provenance")
    out["sources"] = [dict(data_year=y, source_report_year=r, physical_page=p,
                           doc_id=doc, chunk_id=chunk) for y, r, p, doc, chunk in refs]
    return out


def compact_row(row):
    """Keep internal evidence identifiers off the model wire."""
    out = dict(row)
    refs = [(s["data_year"], s["source_report_year"], s["physical_page"]) for s in out.pop("sources")]
    refs = sorted(set(refs))
    if len(refs) == 1 and refs[0][0] == out["data_year"]:
        out.update(source_report_year=refs[0][1], physical_page=refs[0][2])
    else:
        out["sources"] = [dict(data_year=y, source_report_year=r, physical_page=p)
                          for y, r, p in refs]
    return out


def excerpt(chunk):
    raw = (chunk.get("evidence_text") or chunk["text"])[:1100]
    table = bool(chunk.get("has_table"))
    units = sorted(set(re.findall(r"单位\s*[:：]\s*(?:人民币)?\s*([百千万亿]*元|[千百十万亿]*股|%|辆|人)", raw)))
    return dict(chunk_id=chunk["chunk_id"], doc_id=chunk["doc_id"], pages=chunk["pages"],
                channel="table" if table else "prose", unit_markers=units,
                unit_context_missing=table and not units, text=raw)


class FinancialTools:
    def __init__(self, snapshot, store, cutoff):
        directory, self.root, self.version = snapshot
        self.seen_chunks = set()
        self.ledger = EvidenceLedger()
        self.path = directory / "facts.sqlite"
        self.catalog = json.loads((directory / "catalog.json").read_text())
        self.catalog = {key: row for key, row in self.catalog.items() if access.permitted(row["company"])}
        self.cutoff, self.store = cutoff, store
        docs = document_rows(self.catalog)
        self.report_years = {d["doc_id"]: int(d["report_period"]["end"][:4]) for d in docs}
        governance = resolve_document_versions(docs, as_of_date=cutoff)
        self.allowed = set(governance["active_doc_ids"])
        self.directory = CompanyDirectory(docs)
        self.by_company = defaultdict(dict)
        for doc in docs:
            if doc["doc_id"] in self.allowed and len(doc["companies"]) == 1:
                self.by_company[doc["companies"][0]][self.report_years[doc["doc_id"]]] = doc["doc_id"]
        self.coverage = dict(as_of_date=cutoff, kb_version=self.version,
                             annual_reports={c: sorted(years) for c, years in self.by_company.items()})

    def call(self, name, raw):
        if name not in TOOLS:
            return {"error": "unknown_tool"}
        try:
            args = TOOLS[name][0].model_validate_json(raw)
        except ValidationError as exc:
            return {"error": "invalid_arguments", "issues": exc.errors(include_url=False, include_input=False, include_context=False)}
        if not access.safe_input(args.model_dump()):
            return {"error": "invalid_arguments"}
        if name == GROUND:
            try:
                return self.ledger.ground(args)
            except ValueError as exc:
                return {"error": "grounding_rejected", "reason": str(exc)}
        if name == ASK:
            if not args.question.strip() or any(not v.strip() for v in args.options):
                return {"error": "empty_clarification"}
            if args.plan_preview is not None and args.clarification_type != "approach_choice":
                return {"error": "plan_preview_requires_approach_choice"}
            return args.model_dump(exclude_none=True)
        if isinstance(args, Lookup):
            return lookup(args.keywords)
        if not isinstance(args, (Target, Search)):
            return self.coverage
        search = isinstance(args, Search)
        companies = []
        for label in [args.company] if search else args.companies:
            match = self.directory.resolve(label)
            if match.status != "unique":
                return {"error": "库外公司" if match.status == "unknown" else "公司名称歧义", "company": label}
            companies.append(match.companies[0])
        years = sorted(set(args.years if search else args.periods))
        if any(not set(years).issubset(self.by_company.get(c, {})) for c in companies):
            return {"error": "所选公司与年度组合存在截止日内无可用年报的情况", **self.coverage}
        if search:
            return self.search(args, companies[0], years)
        if len(set(companies)) != len(companies):
            return {"error": "duplicate_company"}
        if isinstance(args, Template):
            return self.analysis(args, companies, years)
        return self.compute(args, companies, years)

    def search(self, args, company, years):
        ids = {self.by_company[company][y] for y in years} & self.allowed
        if not ids:
            return {"error": "no_eligible_document"}
        hits, fresh, skipped = [], {}, 0
        for channel, fn in (("tables", self.store.search_tables), ("prose", self.store.search_prose)):
            if args.channel in (channel, "both"):
                for row in fn(args.query, args.top_k, allowed_doc_ids=ids):
                    if row.chunk.get("doc_id") not in ids or row.chunk.get("company") != company:
                        return {"error": "scope_violation"}
                    chunk_id = row.chunk["chunk_id"]
                    if not access.safe_chunk(row.chunk):
                        continue
                    if chunk_id in self.seen_chunks or chunk_id in fresh:
                        skipped += 1
                        continue
                    hits.append(dict(excerpt(row.chunk), source_report_year=self.report_years[row.chunk["doc_id"]]))
                    scope = row.chunk.get("effective_statement_scope") or row.chunk.get("statement_scope")
                    fresh[chunk_id] = dict(hits[-1], company=company, source=self.catalog[row.chunk["doc_id"]]["source"],
                                           scope=scope if scope in ("parent", "consolidated") else "unspecified")
        self.ledger.hits.update(fresh)
        self.seen_chunks.update(fresh)
        return dict(company=company, allowed_doc_ids=sorted(ids), hits=hits, duplicates_skipped=skipped)

    def analysis(self, args, companies, years):
        if (args.template == "peer_comparison") != (len(companies) > 1):
            return {"error": "template_company_count"}
        request = AnalysisRequest(args.template, tuple(companies), tuple(years), args.scope,
                                  self.cutoff, self.version, execution_mode="calc_only")
        result = AnalysisEngine(self.root).run(request).to_dict()
        receipt = result["dag_execution_receipt"]
        nodes = {n["node_id"]: n for n in receipt.get("dag_nodes", [])}
        sources = self.source_map(receipt, companies)
        if sources is None:
            return {"error": "scope_violation"}
        claims, rows = [], []
        for claim in result["audited_claims"]:
            refs = claim["citations"]
            if any(x.get("doc_id") not in self.allowed for x in refs):
                return {"error": "scope_violation"}
            if claim["verification_status"] == "verified":
                pages = list(dict.fromkeys(
                    f"{self.report_years[x['doc_id']]}年报p.{x['physical_page']}" for x in refs))
                entry = [claim["periods"], claim["statement"], pages]
                if len(companies) > 1:
                    entry.insert(0, claim["company"])
                claims.append(entry)
                if claim["kind"] in {"disclosed_fact", "computed_metric"}:
                    for key in claim["node_ids"]:
                        node = nodes[key]
                        if node["status"] == "verified":
                            label = dict(metric=node["label"], periods=claim["periods"],
                                         company=claim["company"], operation="value")
                            rows.append(result_row(label, node, sources, False))
        self.ledger.register(rows, args.scope)
        response = dict(status=result["status"], claims=claims, scope=args.scope, verified_rows=rows,
                        operands=[{k: row[k] for k in ("id", "company", "metric", "data_year", "value", "unit")}
                                  for row in rows])
        if len(companies) == 1:
            response["company"] = companies[0]
        if result["coverage_gaps"]:
            response["gaps"] = gaps(result["coverage_gaps"])
        return response

    def source_map(self, solved, companies):
        sources = {}
        for row in solved.get("observations_used", []):
            if row["doc_id"] not in self.allowed or row["company"] not in companies:
                return None
            sources[row["observation_id"]] = (int(row["period_end"][:4]),
                                              self.report_years[row["doc_id"]], row["physical_page"],
                                              row["doc_id"], row["chunk_id"])
        return sources

    def compute(self, args, companies, years):
        metrics, derived = args.metrics, args.derived_formulas
        ops = list(dict.fromkeys(args.operations))
        if not (metrics or derived) or len(companies)*len(years)*(len(metrics)+len(derived)) > 80:
            return {"error": "select_1_to_80_company_period_metrics"}
        if set(metrics) - METRIC_LABELS.keys() or set(derived) - set(FORMULAS):
            return {"error": "unknown_metric_or_formula", "metrics": METRIC_LABELS, "derived_formulas": FORMULAS}
        if len(years) < 2 and set(ops) - {"value"}:
            return {"error": "comparison_requires_two_periods"}
        b = df.FormulaBuilder()
        labels = {}
        for company in companies:
            for metric in dict.fromkeys(metrics + derived):
                previous = None
                for year in years:
                    if metric in metrics:
                        label = METRIC_LABELS[metric] if metric in EXACT_METRIC_LABELS else None
                        node = b.fact(company, year, metric, args.scope, label)
                    else:
                        exclusions = {}
                        if df.NAMES.get(metric, metric) in {"wc_cash_impact", *df.TURNOVER} or metric.lower() in df.DAYS:
                            exclusions = df.working_capital_exclusions(
                                self.path, kb_version_id=self.version, documents=self.catalog, company=company,
                                year=year, scope=args.scope, as_of_date=self.cutoff)
                        node = df.add_formula(b, company, year, args.scope, metric, exclusions=exclusions)
                    for op in ops:
                        if op == "value":
                            key, span = node, [year]
                        elif previous:
                            code = {"difference": "SUBTRACT", "yoy": "YOY", "percentage_point": "PERCENTAGE_POINT"}[op]
                            key, span = b.add(code, node, previous), [prior_year, year]
                        else:
                            continue
                        labels[key] = dict(company=company, periods=span, metric=metric, operation=op)
                    previous, prior_year = node, year
        b.outputs = list(labels)
        solved = execute_dag(self.path, b.finish("trend_calc", self.cutoff), kb_version_id=self.version,
                             documents=self.catalog, as_of_date=self.cutoff)
        sources = self.source_map(solved, companies)
        if sources is None:
            return {"error": "scope_violation"}
        single = len(companies) == 1
        outputs = [result_row(labels[n["node_id"]], n, sources, single)
                   for n in solved["dag_nodes"] if n["node_id"] in labels and n["status"] == "verified"]
        self.ledger.register(outputs, args.scope, companies[0] if single else None)
        result = dict(status=solved["status"], scope=args.scope, outputs=[compact_row(r) for r in outputs],
                      verified_rows=outputs)
        if single:
            result["company"] = companies[0]
        if len(outputs) < len(labels):
            result["unavailable_outputs"] = len(labels) - len(outputs)
        if solved["coverage_gaps"]:
            result["gaps"] = gaps(solved["coverage_gaps"])
        if error := solved.get("type_check", {}).get("error_code"):
            result["type_error"] = error
        return result
