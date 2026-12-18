"""Two-stage anti-hallucination financial fact version & restatement diff.

Stage 1 performs deterministic, Decimal-exact diffing over snapshot-bound
``facts.sqlite`` observations (either snapshot-to-snapshot or intra-snapshot
restatement scanning). Stage 2 optionally runs bounded, verbatim-verified LLM
semantic assessment over retrieved explanatory passages without ever mutating
Stage 1 numbers.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from decimal import Decimal
import json
import os
from pathlib import Path
import re

from .. import access
from ..data.company_identity import CompanyDirectory
from ..generation.answer_service import FLASH_BASE_URL, default_deepseek_model
from ..generation.calculator import _decimal_text, parse_decimal
from ..generation.llm_client import OpenAIChatClient, OpenAIChatConfig
from ..retrieval.index_identity import read_index_identity
from ..retrieval.parent_document import parse_pages
from ..retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig
from .fact_executor import (
    _SCOPE_LABELS,
    _clean_label,
    _incompatible_captions,
    _match_period,
    _pick_observation,
    _precedence,
    _source,
    _time_context,
)
from .fact_store import connect_fact_store
from .query_plan import METRIC_LABELS, _date


DIFF_SCHEMA = "financial.fact_version_diff.v1"
_SCOPES = ("consolidated", "parent")
_JSON_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)
_SYSTEM_PROMPT = (
    "你是严谨的金融财报审计助手。你将收到阶段一由程序精确算出的财务指标版本差异表，"
    "以及来自目标公司年报的原文片段（编号为 [资料1]、[资料2] 等）。\n"
    "严格遵守以下抗幻觉规则：\n"
    "1. 绝对不要重新计算、修改或质疑阶段一给出的任何金额、差值或变动幅度。\n"
    "2. 仅依据提供的 [资料N] 说明变动原因；不得编造未出现在资料中的原因。\n"
    "3. 若资料中包含明确原因，cause_status 设为 \"disclosed\"，并在 citations 中给出对应的 ref（整数）与"
    "逐字摘自该资料的 quote（必须与原文完全一致）。\n"
    "4. 若资料中未找到明确原因，cause_status 设为 \"not_disclosed\"，citations 为空列表。\n"
    "5. 仅输出合法 JSON，格式为：\n"
    "{\"executive_summary\": \"...\", \"item_assessments\": "
    "[{\"diff_id\": \"...\", \"cause_status\": \"disclosed|not_disclosed\", "
    "\"explanation\": \"...\", \"citations\": [{\"ref\": 1, \"quote\": \"...\"}]}]}"
)


def _normalize_ws(text: str) -> str:
    return "".join(str(text or "").split())


def _load_snapshot(kb_root: str | Path, kb_version: str | None, *, as_of_date: str | None = None):
    identity = read_index_identity(kb_root, kb_version=kb_version)
    facts_path = identity.get("financial_facts_path")
    if not facts_path or not Path(facts_path).is_file():
        raise ValueError(f"快照 {identity.get('kb_version_id') or kb_version} 缺少可核验的财务事实库 facts.sqlite")
    snapshot_dir = Path(identity["snapshot_dir"])
    catalog_path = snapshot_dir / "catalog.json"
    if not catalog_path.is_file():
        raise ValueError(f"快照 {identity.get('kb_version_id') or kb_version} 缺少 catalog.json")
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    catalog = {key: doc for key, doc in catalog.items() if access.permitted(doc["company"])}
    version_id = identity["kb_version_id"]
    scope = tuple(access.companies() or ())
    clause = "" if access.companies() is None else "AND company IN (" + ",".join("?" for _ in scope) + ") "
    with closing(connect_fact_store(facts_path)) as conn:
        rows = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM fact_observations WHERE kb_version_id = ? "
                + clause + "ORDER BY company, period_end, metric_code, statement_scope, observation_id",
                (version_id, *scope),
            )
        ]
    docs, governance = _time_context(catalog, as_of_date, None)
    return identity, catalog, docs, governance, rows


def _resolve_company_filter(company: str | None, doc_maps: list[dict[str, dict]]) -> str | None:
    if not company or not company.strip():
        return None
    target = company.strip()
    merged = [doc for mapping in doc_maps for doc in mapping.values()]
    if not merged:
        return target
    match = CompanyDirectory(merged).resolve(target)
    return match.companies[0] if match.status == "unique" else target


def _validate_filters(*, as_of_date: str | None, metric_code: str | None,
                      statement_scope: str | None, period_year: int | None):
    if as_of_date is not None:
        _date(as_of_date)
    if metric_code is not None and metric_code not in METRIC_LABELS:
        raise ValueError(f"不支持的财务指标代码：{metric_code}")
    if statement_scope is not None and statement_scope not in _SCOPES:
        raise ValueError(f"不支持的报表口径：{statement_scope}")
    if period_year is not None and (type(period_year) is not int or not (2000 <= period_year <= 2099)):
        raise ValueError(f"无效的报告年份：{period_year}")


def _observation_view(row: dict | None) -> dict | None:
    if row is None:
        return None
    citation = row.get("citation") or {}
    return {
        "observation_id": row["observation_id"],
        "doc_id": row["doc_id"],
        "source": row.get("source") or citation.get("source") or "",
        "report_version": row["report_version"],
        "version_rank": row["version_rank"],
        "filing_date": row.get("filing_date"),
        "source_role": row["source_role"],
        "metric_label_raw": row["metric_label_raw"],
        "raw_value": row["raw_value"],
        "unit": row["unit"],
        "currency": row["currency"],
        "normalized_value_yuan": row["normalized_value_yuan"],
        "physical_page": row["physical_page"],
        "chunk_id": row["chunk_id"],
        "table_title": row["table_title"],
        "row_label": row["row_label"],
        "col_index": row["col_index"],
        "col_header": row["col_header"],
        "raw_row_quote": row["raw_row_quote"],
        "verification_status": row["verification_status"],
    }


def _compute_pair_diff(
    *,
    company: str,
    metric_code: str,
    period_year: int,
    statement_scope: str,
    base: dict | None,
    target: dict | None,
    restatement_kind: str | None = None,
) -> dict:
    diff_id = f"{company}|{metric_code}|{period_year}|{statement_scope}"
    if restatement_kind:
        diff_id = f"{diff_id}|{restatement_kind}"
    item = {
        "diff_id": diff_id,
        "company": company,
        "metric_code": metric_code,
        "metric_label": METRIC_LABELS.get(metric_code, metric_code),
        "period_year": period_year,
        "statement_scope": statement_scope,
        "statement_scope_label": _SCOPE_LABELS.get(statement_scope, statement_scope),
        "change_type": "unchanged",
        "direction": None,
        "delta_yuan": None,
        "pct_change": None,
        "pct_change_unit": None,
        "pct_change_unavailable_reason": None,
        "caption_mismatch": False,
        "delta_unavailable_reason": None,
        "base": _observation_view(base),
        "target": _observation_view(target),
    }
    if restatement_kind is not None:
        item["restatement_kind"] = restatement_kind

    if base is None and target is not None:
        item["change_type"] = "added"
        return item
    if base is not None and target is None:
        item["change_type"] = "removed"
        return item
    if base is None or target is None:
        return item

    if _incompatible_captions((base, target)):
        item["change_type"] = "modified"
        item["caption_mismatch"] = True
        item["delta_unavailable_reason"] = (
            f"原始科目不一致（{_clean_label(base['metric_label_raw'])} vs "
            f"{_clean_label(target['metric_label_raw'])}），不直接计算差值"
        )
        return item

    base_val = parse_decimal(base["normalized_value_yuan"])
    target_val = parse_decimal(target["normalized_value_yuan"])
    delta = target_val - base_val

    if delta == 0:
        item["change_type"] = "unchanged"
        item["direction"] = "unchanged"
        item["delta_yuan"] = "0"
        if base_val != 0:
            item["pct_change"] = "0"
            item["pct_change_unit"] = "%"
        else:
            item["pct_change_unavailable_reason"] = "基期数值为 0，不计算百分比变动"
        return item

    item["change_type"] = "modified"
    item["delta_yuan"] = _decimal_text(delta)
    if base_val * target_val < 0:
        item["direction"] = "sign_flip"
    elif delta > 0:
        item["direction"] = "increase"
    else:
        item["direction"] = "decrease"

    if base_val == 0:
        item["pct_change"] = None
        item["pct_change_unit"] = None
        item["pct_change_unavailable_reason"] = "基期数值为 0，不计算百分比变动"
    else:
        pct = (delta / base_val.copy_abs()) * Decimal(100)
        item["pct_change"] = _decimal_text(pct, 2)
        item["pct_change_unit"] = "%"
    return item


def _authoritative_cells(rows: list[dict], docs: dict, governance: dict, *,
                         company_filter: str | None, metric_filter: str | None,
                         scope_filter: str | None, year_filter: int | None) -> dict[tuple, dict]:
    by_cell = defaultdict(list)
    keys = set()
    for row in rows:
        if row["statement_scope"] not in _SCOPES:
            continue
        year = int(row["period_end"][:4])
        if company_filter and row["company"] != company_filter:
            continue
        if metric_filter and row["metric_code"] != metric_filter:
            continue
        if scope_filter and row["statement_scope"] != scope_filter:
            continue
        if year_filter is not None and year != year_filter:
            continue
        by_cell[row["company"], year, row["metric_code"]].append(row)
        keys.add((row["company"], year, row["metric_code"], row["statement_scope"]))

    selected = {}
    for company, year, metric, scope in sorted(keys):
        obs, _ = _pick_observation(by_cell, docs, governance, company, year, metric, scope, None)
        if obs is not None:
            selected[company, year, metric, scope] = obs
    return selected


def _pick_doc_observation(rows: list[dict], doc: dict, metric: str) -> dict | None:
    verified = [row for row in rows if row["verification_status"] == "verified"
                and row["currency"] in {"CNY", "RMB"} and row["normalized_value_yuan"] is not None]
    if not verified:
        return None
    best_key = max(_precedence(row, doc, metric, None) for row in verified)
    best = [row for row in verified if _precedence(row, doc, metric, None) == best_key]
    values = {row["normalized_value_yuan"] for row in best}
    if len(values) != 1:
        return None
    chosen = min(best, key=lambda item: (item["physical_page"], item["col_index"], item["observation_id"]))
    return _source(chosen, doc)


def _summarize(all_items: list[dict]) -> dict:
    counts = {"modified": 0, "added": 0, "removed": 0, "unchanged": 0}
    companies, metrics = set(), set()
    for item in all_items:
        ctype = item["change_type"]
        if ctype in counts:
            counts[ctype] += 1
        if ctype != "unchanged":
            companies.add(item["company"])
            metrics.add(item["metric_code"])
    return {
        **counts,
        "total_compared": len(all_items),
        "changed_total": counts["modified"] + counts["added"] + counts["removed"],
        "companies_affected": sorted(companies),
        "metrics_affected": sorted(metrics),
    }


def _collect_explanatory_evidence(
    changed_items: list[dict],
    *,
    kb_root: str | Path,
    target_identity: dict,
    docs: dict,
    governance: dict,
    as_of_date: str | None = None,
    retriever=None,
    retrieval_mode: str = "bm25",
    max_analysis_items: int = 10,
) -> tuple[list[dict], list[dict], dict[int, str]]:
    """Retrieve target-company explanatory passages strictly within the target snapshot."""
    owned_retriever = None
    active_ids = set(governance["active_doc_ids"])
    items = changed_items[:max_analysis_items]
    references: list[dict] = []
    ref_bodies: dict[int, str] = {}
    seen_chunks: dict[str, int] = {}

    try:
        if retriever is None:
            directory = Path(target_identity["snapshot_dir"])
            owned_retriever = RoutedRetriever(RoutedRetrieverConfig(
                index_dir=str(directory),
                index_type="flat",
                bm25_path=str(directory / "bm25.pkl"),
                retrieval_mode=retrieval_mode,
            ))
            active_retriever = owned_retriever
        else:
            active_retriever = retriever

        with active_retriever.routing_options(retrieval_mode=retrieval_mode):
            for item in items:
                company = item["company"]
                allowed_docs = {
                    doc_id for doc_id, doc in docs.items()
                    if doc_id in active_ids and doc["companies"] == [company]
                }
                if not allowed_docs:
                    continue
                target_doc_id = (item.get("target") or {}).get("doc_id")
                if target_doc_id in allowed_docs:
                    search_docs = {target_doc_id}
                    target_year = docs[target_doc_id].get("report_year")
                    year_hint = f"{target_year}年 " if target_year else ""
                else:
                    search_docs = allowed_docs
                    year_hint = f"{item['period_year']}年 "
                query = (
                    f"{company} {year_hint}{item['metric_label']} "
                    "重述 追溯调整 会计政策变更 准则解释 前期差错更正 变动原因 说明"
                )
                routed = active_retriever.retrieve(
                    query, question_type="fact", allowed_doc_ids=search_docs, as_of_date=as_of_date,
                )
                hits = list(routed.results)
                if not hits and search_docs != allowed_docs:
                    routed = active_retriever.retrieve(
                        query, question_type="fact", allowed_doc_ids=allowed_docs, as_of_date=as_of_date,
                    )
                    hits = list(routed.results)
                kept_for_item = 0
                for hit in hits:
                    chunk = hit.chunk
                    doc_id = chunk.get("doc_id")
                    if doc_id not in allowed_docs:
                        continue
                    chunk_id = chunk.get("chunk_id") or f"{doc_id}:{chunk.get('pages')}"
                    text = str(chunk.get("text") or "").strip()
                    if not text:
                        continue
                    if chunk_id not in seen_chunks:
                        ref_num = len(references) + 1
                        seen_chunks[chunk_id] = ref_num
                        doc = docs[doc_id]
                        source = doc.get("stored_pdf") or doc.get("source") or chunk.get("source") or ""
                        references.append({
                            "ref_id": f"资料{ref_num}",
                            "ref": ref_num,
                            "doc_id": doc_id,
                            "source": source,
                            "pages": parse_pages(chunk.get("pages") or []),
                            "chunk_id": chunk_id,
                            "company": company,
                        })
                        ref_bodies[ref_num] = text
                    kept_for_item += 1
                    if kept_for_item >= 3:
                        break
    finally:
        if owned_retriever is not None:
            owned_retriever.close()
    return items, references, ref_bodies


def _build_stage2_messages(items: list[dict], references: list[dict], ref_bodies: dict[int, str]) -> list[dict]:
    diff_lines = ["阶段一精确差分结果（禁止修改数值）："]
    for item in items:
        base_val = item["base"]["normalized_value_yuan"] if item["base"] else "无"
        target_val = item["target"]["normalized_value_yuan"] if item["target"] else "无"
        diff_lines.append(
            f"- diff_id={item['diff_id']} | 公司={item['company']} | 指标={item['metric_label']} | "
            f"年份={item['period_year']} | 口径={item['statement_scope_label']} | 变更类型={item['change_type']} | "
            f"基期={base_val}元 | 目标={target_val}元 | 差值={item['delta_yuan']}元 | 变动幅度={item['pct_change']}%"
        )

    evidence_lines = ["目标快照原文片段："]
    for ref in references:
        pages = ",".join(map(str, ref["pages"])) if ref["pages"] else "未知"
        evidence_lines.append(
            f"[资料{ref['ref']}] source={ref['source']} doc_id={ref['doc_id']} company={ref['company']} pages={pages}\n"
            f"{ref_bodies[ref['ref']]}"
        )

    user_content = "\n".join(diff_lines) + "\n\n" + "\n\n".join(evidence_lines)
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _parse_json_object(raw_text: str) -> dict:
    cleaned = str(raw_text or "").strip()
    match = _JSON_FENCE.match(cleaned)
    if match:
        cleaned = match.group(1).strip()
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("LLM 输出须为 JSON 对象")
    return data


def _verify_stage2_output(raw_payload: dict, items: list[dict], references: list[dict],
                          ref_bodies: dict[int, str]) -> tuple[str, str, list[dict], list[dict]]:
    by_id = {item["diff_id"]: item for item in items}
    ref_map = {ref["ref"]: ref for ref in references}
    verified_assessments: list[dict] = []
    rejected_claims: list[dict] = []
    seen_ids: set[str] = set()

    raw_items = raw_payload.get("item_assessments")
    if not isinstance(raw_items, list):
        rejected_claims.append({"reason": "invalid_schema", "detail": "item_assessments 缺失或不是列表"})
        raw_items = []

    for entry in raw_items:
        if not isinstance(entry, dict):
            rejected_claims.append({"reason": "invalid_item", "detail": "评估条目不是对象"})
            continue
        diff_id = str(entry.get("diff_id") or "")
        if diff_id not in by_id:
            rejected_claims.append({"diff_id": diff_id, "reason": "unknown_diff_id",
                                    "detail": "模型引用了阶段一不存在的 diff_id，已拦截"})
            continue
        if diff_id in seen_ids:
            continue
        seen_ids.add(diff_id)

        item = by_id[diff_id]
        cause_status = str(entry.get("cause_status") or "not_disclosed")
        explanation = str(entry.get("explanation") or "").strip()
        citations = entry.get("citations") if isinstance(entry.get("citations"), list) else []

        if cause_status != "disclosed":
            verified_assessments.append({
                "diff_id": diff_id,
                "company": item["company"],
                "metric_code": item["metric_code"],
                "period_year": item["period_year"],
                "cause_status": "not_disclosed",
                "explanation": "未在检索到的附注/正文证据中找到明确变更原因。",
                "verified_citations": [],
            })
            continue

        verified_citations = []
        for citation in citations:
            if not isinstance(citation, dict):
                continue
            ref_num = citation.get("ref")
            quote = str(citation.get("quote") or "").strip()
            if type(ref_num) is not int or ref_num not in ref_map:
                rejected_claims.append({"diff_id": diff_id, "reason": "invalid_ref",
                                        "detail": f"引用编号 {ref_num} 超出检索资料范围"})
                continue
            ref_info = ref_map[ref_num]
            if ref_info["company"] != item["company"]:
                rejected_claims.append({"diff_id": diff_id, "reason": "cross_company_citation",
                                        "detail": f"引用 {ref_info['ref_id']} 属于其他公司，已拦截"})
                continue
            norm_quote = _normalize_ws(quote)
            norm_body = _normalize_ws(ref_bodies[ref_num])
            if not norm_quote or norm_quote not in norm_body:
                rejected_claims.append({"diff_id": diff_id, "reason": "unverified_quote",
                                        "detail": f"引用原文未在 {ref_info['ref_id']} 中逐字出现"})
                continue
            verified_citations.append({
                "ref_id": ref_info["ref_id"],
                "doc_id": ref_info["doc_id"],
                "source": ref_info["source"],
                "pages": ref_info["pages"],
                "quote": quote,
            })

        if verified_citations:
            verified_assessments.append({
                "diff_id": diff_id,
                "company": item["company"],
                "metric_code": item["metric_code"],
                "period_year": item["period_year"],
                "cause_status": "disclosed",
                "explanation": explanation or "见已核验原文摘录。",
                "verified_citations": verified_citations,
            })
        else:
            rejected_claims.append({"diff_id": diff_id, "reason": "unverified_citation",
                                    "detail": "模型宣称存在明确原因但无一通过原文逐字锚定，已降级拦截"})
            verified_assessments.append({
                "diff_id": diff_id,
                "company": item["company"],
                "metric_code": item["metric_code"],
                "period_year": item["period_year"],
                "cause_status": "unverified_rejected",
                "explanation": "模型给出的原因未能通过原文逐字核验，已拦截。",
                "verified_citations": [],
            })

    summary_text = str(raw_payload.get("executive_summary") or "").strip()
    if rejected_claims:
        status = "partial_rejected"
    else:
        status = "verified"
    return status, summary_text, verified_assessments, rejected_claims


def assess_diff_semantics(
    changed_items: list[dict],
    *,
    kb_root: str | Path,
    target_identity: dict,
    docs: dict,
    governance: dict,
    as_of_date: str | None = None,
    dry_run: bool = False,
    llm_client=None,
    retriever=None,
    retrieval_mode: str = "bm25",
    max_analysis_items: int = 10,
) -> dict:
    """Stage 2: bounded semantic attribution over immutable Stage 1 diff items."""
    if not changed_items:
        return {
            "status": "no_changes",
            "generation_requests": 0,
            "model": None,
            "executive_summary": "所选范围内未发现财务指标数值变动。",
            "item_assessments": [],
            "rejected_claims": [],
            "references": [],
            "usage": None,
        }

    items, references, ref_bodies = _collect_explanatory_evidence(
        changed_items,
        kb_root=kb_root,
        target_identity=target_identity,
        docs=docs,
        governance=governance,
        as_of_date=as_of_date,
        retriever=retriever,
        retrieval_mode=retrieval_mode,
        max_analysis_items=max_analysis_items,
    )
    messages = _build_stage2_messages(items, references, ref_bodies)
    if dry_run:
        return {
            "status": "dry_run",
            "generation_requests": 0,
            "model": None,
            "executive_summary": "已准备阶段一精确差分与阶段二原文片段，dry-run 未调用生成模型。",
            "item_assessments": [],
            "rejected_claims": [],
            "references": references,
            "messages": messages,
            "usage": None,
        }

    if not references:
        return {
            "status": "no_evidence",
            "generation_requests": 0,
            "model": None,
            "executive_summary": "未在目标快照中检索到可用于原因研判的原文片段。",
            "item_assessments": [
                {
                    "diff_id": item["diff_id"],
                    "company": item["company"],
                    "metric_code": item["metric_code"],
                    "period_year": item["period_year"],
                    "cause_status": "not_disclosed",
                    "explanation": "未在检索到的附注/正文证据中找到明确变更原因。",
                    "verified_citations": [],
                }
                for item in items
            ],
            "rejected_claims": [],
            "references": [],
            "usage": None,
        }

    client = llm_client
    if client is None:
        client = OpenAIChatClient(OpenAIChatConfig(
            api_key=os.getenv("DEEPSEEK_API_KEY", ""),
            base_url=os.getenv("OPENAI_BASE_URL", FLASH_BASE_URL),
            model=default_deepseek_model(),
            temperature=0.0,
        ))
    response = client.generate_response(messages, response_format={"type": "json_object"})
    content = str(response.choices[0].message.content or "").strip()
    usage_obj = getattr(response, "usage", None)
    usage = (
        {
            "prompt_tokens": getattr(usage_obj, "prompt_tokens", None),
            "completion_tokens": getattr(usage_obj, "completion_tokens", None),
            "total_tokens": getattr(usage_obj, "total_tokens", None),
        }
        if usage_obj is not None else None
    )
    model_name = getattr(getattr(client, "config", None), "model", None)
    try:
        parsed = _parse_json_object(content)
    except ValueError as exc:
        return {
            "status": "error",
            "generation_requests": 1,
            "model": model_name,
            "executive_summary": f"阶段二模型返回非预期 JSON，已保留阶段一精确差分：{exc}",
            "item_assessments": [],
            "rejected_claims": [{"reason": "invalid_json", "detail": str(exc)}],
            "references": references,
            "usage": usage,
        }

    status, summary_text, assessments, rejected = _verify_stage2_output(parsed, items, references, ref_bodies)
    return {
        "status": status,
        "generation_requests": 1,
        "model": model_name,
        "executive_summary": summary_text,
        "item_assessments": assessments,
        "rejected_claims": rejected,
        "references": references,
        "usage": usage,
    }


def diff_kb_snapshots(
    kb_root: str | Path,
    *,
    base_kb_version: str,
    target_kb_version: str | None = None,
    as_of_date: str | None = None,
    company: str | None = None,
    metric_code: str | None = None,
    statement_scope: str | None = None,
    period_year: int | None = None,
    changed_only: bool = True,
    with_analysis: bool = False,
    dry_run: bool = False,
    llm_client=None,
    retriever=None,
    retrieval_mode: str = "bm25",
    max_analysis_items: int = 10,
) -> dict:
    """Stage 1 + optional Stage 2 diff between two immutable KB snapshots."""
    _validate_filters(
        as_of_date=as_of_date, metric_code=metric_code,
        statement_scope=statement_scope, period_year=period_year,
    )
    base_id, base_cat, base_docs, base_gov, base_rows = _load_snapshot(
        kb_root, base_kb_version, as_of_date=as_of_date,
    )
    target_id, target_cat, target_docs, target_gov, target_rows = _load_snapshot(
        kb_root, target_kb_version, as_of_date=as_of_date,
    )
    resolved_company = _resolve_company_filter(company, [base_docs, target_docs])

    base_cells = _authoritative_cells(
        base_rows, base_docs, base_gov,
        company_filter=resolved_company, metric_filter=metric_code,
        scope_filter=statement_scope, year_filter=period_year,
    )
    target_cells = _authoritative_cells(
        target_rows, target_docs, target_gov,
        company_filter=resolved_company, metric_filter=metric_code,
        scope_filter=statement_scope, year_filter=period_year,
    )

    all_items = [
        _compute_pair_diff(
            company=comp, metric_code=metric, period_year=year, statement_scope=scope,
            base=base_cells.get((comp, year, metric, scope)),
            target=target_cells.get((comp, year, metric, scope)),
        )
        for comp, year, metric, scope in sorted(set(base_cells) | set(target_cells))
    ]
    summary = _summarize(all_items)
    changed_items = [item for item in all_items if item["change_type"] != "unchanged"]
    visible_items = changed_items if changed_only else all_items

    result = {
        "schema": DIFF_SCHEMA,
        "mode": "snapshot_diff",
        "base_kb_version_id": base_id["kb_version_id"],
        "target_kb_version_id": target_id["kb_version_id"],
        "as_of_date": as_of_date,
        "filters": {
            "company": resolved_company,
            "metric_code": metric_code,
            "statement_scope": statement_scope,
            "period_year": period_year,
            "changed_only": changed_only,
        },
        "summary": summary,
        "diff_items": visible_items,
        "semantic_analysis": None,
    }
    if with_analysis:
        result["semantic_analysis"] = assess_diff_semantics(
            changed_items,
            kb_root=kb_root,
            target_identity=target_id,
            docs=target_docs,
            governance=target_gov,
            as_of_date=as_of_date,
            dry_run=dry_run,
            llm_client=llm_client,
            retriever=retriever,
            retrieval_mode=retrieval_mode,
            max_analysis_items=max_analysis_items,
        )
    return result


def scan_snapshot_restatements(
    kb_root: str | Path,
    *,
    kb_version: str | None = None,
    as_of_date: str | None = None,
    company: str | None = None,
    metric_code: str | None = None,
    statement_scope: str | None = None,
    period_year: int | None = None,
    changed_only: bool = True,
    with_analysis: bool = False,
    dry_run: bool = False,
    llm_client=None,
    retriever=None,
    retrieval_mode: str = "bm25",
    max_analysis_items: int = 10,
) -> dict:
    """Scan one snapshot for explicit filing restatements and comparative-column restatements."""
    _validate_filters(
        as_of_date=as_of_date, metric_code=metric_code,
        statement_scope=statement_scope, period_year=period_year,
    )
    identity, catalog, docs, governance, rows = _load_snapshot(kb_root, kb_version, as_of_date=as_of_date)
    resolved_company = _resolve_company_filter(company, [docs])

    by_doc_cell = defaultdict(list)
    for row in rows:
        if row["statement_scope"] not in _SCOPES or row["doc_id"] not in docs:
            continue
        year = int(row["period_end"][:4])
        if not _match_period(row, row["metric_code"], year):
            continue
        if resolved_company and row["company"] != resolved_company:
            continue
        if metric_code and row["metric_code"] != metric_code:
            continue
        if statement_scope and row["statement_scope"] != statement_scope:
            continue
        if period_year is not None and year != period_year:
            continue
        by_doc_cell[row["doc_id"], row["company"], year, row["metric_code"], row["statement_scope"]].append(row)

    doc_obs = {}
    for (doc_id, comp, year, metric, scope), cell_rows in by_doc_cell.items():
        obs = _pick_doc_observation(cell_rows, docs[doc_id], metric)
        if obs is not None:
            doc_obs[doc_id, comp, year, metric, scope] = obs

    active_ids = set(governance["active_doc_ids"])
    all_items: list[dict] = []
    seen_pairs: set[tuple] = set()

    # 1) Explicit filing restatements (supersedes_doc_id links in catalog)
    for target_id, target_doc in sorted(docs.items()):
        if target_id not in active_ids:
            continue
        for base_id in target_doc.get("supersedes_doc_id") or []:
            if base_id not in docs:
                continue
            target_keys = {key[1:] for key in doc_obs if key[0] == target_id}
            base_keys = {key[1:] for key in doc_obs if key[0] == base_id}
            for comp, year, metric, scope in sorted(target_keys & base_keys):
                pair_key = (base_id, target_id, comp, year, metric, scope)
                seen_pairs.add(pair_key)
                all_items.append(_compute_pair_diff(
                    company=comp, metric_code=metric, period_year=year, statement_scope=scope,
                    base=doc_obs[base_id, comp, year, metric, scope],
                    target=doc_obs[target_id, comp, year, metric, scope],
                    restatement_kind="filing_restatement",
                ))

    # 2) Comparative-column retrospective restatements across consecutive annual reports
    by_cell_docs = defaultdict(list)
    for (doc_id, comp, year, metric, scope), obs in doc_obs.items():
        if doc_id in active_ids:
            by_cell_docs[comp, year, metric, scope].append((doc_id, obs))

    for (comp, year, metric, scope), entries in sorted(by_cell_docs.items()):
        primaries = [
            (doc_id, obs) for doc_id, obs in entries
            if obs["source_role"] == "primary_period"
        ]
        comparatives = [
            (doc_id, obs) for doc_id, obs in entries
            if obs["source_role"] == "comparative_period"
            and (docs[doc_id].get("report_year") or 0) > year
        ]
        if not primaries or not comparatives:
            continue
        primaries.sort(key=lambda pair: (docs[pair[0]].get("version_rank", 1), pair[1].get("filing_date") or "", pair[0]))
        comparatives.sort(key=lambda pair: (docs[pair[0]].get("report_year") or 0,
                                            docs[pair[0]].get("version_rank", 1),
                                            pair[1].get("filing_date") or "", pair[0]))
        base_id, base_obs = primaries[-1]
        target_id, target_obs = comparatives[-1]
        pair_key = (base_id, target_id, comp, year, metric, scope)
        if base_id == target_id or pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)
        all_items.append(_compute_pair_diff(
            company=comp, metric_code=metric, period_year=year, statement_scope=scope,
            base=base_obs, target=target_obs, restatement_kind="comparative_restatement",
        ))

    summary = _summarize(all_items)
    changed_items = [item for item in all_items if item["change_type"] != "unchanged"]
    visible_items = changed_items if changed_only else all_items

    result = {
        "schema": DIFF_SCHEMA,
        "mode": "restatement_scan",
        "base_kb_version_id": identity["kb_version_id"],
        "target_kb_version_id": identity["kb_version_id"],
        "as_of_date": as_of_date,
        "filters": {
            "company": resolved_company,
            "metric_code": metric_code,
            "statement_scope": statement_scope,
            "period_year": period_year,
            "changed_only": changed_only,
        },
        "summary": summary,
        "diff_items": visible_items,
        "semantic_analysis": None,
    }
    if with_analysis:
        result["semantic_analysis"] = assess_diff_semantics(
            changed_items,
            kb_root=kb_root,
            target_identity=identity,
            docs=docs,
            governance=governance,
            as_of_date=as_of_date,
            dry_run=dry_run,
            llm_client=llm_client,
            retriever=retriever,
            retrieval_mode=retrieval_mode,
            max_analysis_items=max_analysis_items,
        )
    return result
