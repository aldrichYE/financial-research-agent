"""Compose bounded fact results with verified original-document explanations."""
from __future__ import annotations

import json
from pathlib import Path
import re
import time

from .. import access
from .dag_executor import refusal
from .dag_ir import PlannerMode
from .dag_planner import plan_dag_query
from .exact_cache import FACT_CACHE, bind_external_registry, fact_cache_enabled, fact_cache_key
from .fact_executor import execute_plan
from .metric_registry import EXPLANATION_METRIC_ALIASES as _METRIC_ALIAS
from .query_plan import build_query_plan
from ..retrieval.evidence import assess_query_coverage


_SCOPE = {"consolidated": "合并", "parent": "母公司", "unspecified": "未注明"}
_CAUSE = re.compile(r"主要[是为系因]|(?:主要|变动|增加|增长|下降|减少)原因|(?:系|由于).+所致|由于|受.+影响|所致")
_SENTENCE = re.compile(r"[^。！？；]+[。！？；]?")
# Match the full caption first so 非流动资产 cannot justify 流动资产.
_EXPLANATION_TERM = re.compile("|".join(map(re.escape, sorted(
    {alias for aliases in _METRIC_ALIAS.values() for alias in aliases},
    key=lambda alias: (-len(alias), alias),
))))


def run_fact_query(identity, query, question_type, *, as_of_date=None, version_registry=None,
                   cache_namespace=None, planner_mode: PlannerMode = "rules"):
    path = identity.get("financial_facts_path")
    if not path or question_type not in {"auto", "fact", "compare"}:
        return None
    counts = identity["financial_facts"]["counts"]
    if not counts["observations"]:
        return None
    started = time.perf_counter()
    catalog_path = Path(identity["snapshot_dir"]) / "catalog.json"
    catalog_bytes = catalog_path.read_bytes()
    catalog = json.loads(catalog_bytes.decode("utf-8"))
    if planner_mode == "legacy_single":
        plan = build_query_plan(query, documents=catalog, as_of_date=as_of_date)
    elif planner_mode == "rules":
        outcome = plan_dag_query(query, documents=catalog, as_of_date=as_of_date)
        if outcome.status == "rejected":
            result = refusal(outcome.plan, outcome.type_check, identity["kb_version_id"], as_of_date)
            return {**result, "planner_mode": planner_mode,
                    "elapsed_ms": round((time.perf_counter() - started) * 1000, 3)}
        plan = outcome.plan
    else:
        raise ValueError("未知财务规划模式")
    if plan is None:
        return None
    key = None
    if access.companies() is None and cache_namespace is not None and identity.get("is_managed_kb") and fact_cache_enabled():
        if binding := bind_external_registry(version_registry):
            pinned_registry, registry_digest, registry_source = binding
            key = fact_cache_key(identity, plan, catalog_bytes, registry_digest, cache_namespace, planner_mode=planner_mode)
            if key is not None:
                if (cached := FACT_CACHE.get(key)) is not None:
                    return {**cached, "exact_cache": {"status": "hit", "fact_executor_called": False},
                            "elapsed_ms": round((time.perf_counter() - started) * 1000, 3)}
                version_registry = pinned_registry
    result = execute_plan(path, plan, kb_version_id=identity["kb_version_id"], documents=catalog,
                          as_of_date=as_of_date, version_registry=version_registry)
    result["planner_mode"] = planner_mode
    if key is not None:
        if registry_source and "governance" in result:
            result["governance"]["version_registry_source"] = registry_source
        stored = FACT_CACHE.put(key, result, identity, catalog)
        result["exact_cache"] = {"status": "miss", "fact_executor_called": True, "stored": stored}
    return {**result, "elapsed_ms": round((time.perf_counter() - started) * 1000, 3)}


def explanation_coverage(retriever, target, *, as_of_date, version_registry):
    """Intersect the query service's own scope with the SQL-selected reports."""
    coverage = assess_query_coverage(target["query"], getattr(retriever, "metadata", []),
                                     inventory=getattr(retriever, "documents", None),
                                     as_of_date=as_of_date, version_registry=version_registry,
                                     version_metadata=getattr(retriever, "version_metadata", None))
    candidates = set(target["allowed_doc_ids"])
    governance = coverage.get("governance")
    if governance:
        candidates.intersection_update(governance["active_doc_ids"])
    company_ids = {doc["doc_id"] for doc in coverage["documents"] if doc["companies"] == [target["company"]]}
    allowed = sorted(candidates & company_ids)
    coverage["matched_doc_ids"] = allowed
    coverage["matched_company_doc_ids"] = {target["company"]: allowed}
    if not allowed:
        coverage.update(allow_context=False, code="no_effective_report_version",
                        message="同版本及披露时点内无可用于解释的目标公司报告。")
    return coverage


def _statement_fact(row, ref):
    raw = row["raw_value"]
    currency = row["currency"]
    period = row["period_end"]
    if row["period_type"] == "annual":
        period = f"{period[:4]}年度"
    return {"label": row["metric_label_raw"], "company": row["company"], "period": period,
            "scope": _SCOPE[row["statement_scope"]], "value": raw, "unit": row["unit"],
            "currency": currency, "quote": row["raw_row_quote"], "ref": ref,
            "observation_id": row["observation_id"]}


def _proven_explanations(target, narrative):
    if not narrative or not target:
        return []
    refs = {int(ref["ref_id"][2:]): ref for ref in narrative.get("references", [])
            if ref["ref_id"].startswith("资料") and ref["doc_id"] in target["allowed_doc_ids"]}
    aliases = (term for key in target["metrics"] for term in _METRIC_ALIAS.get(key, ()))
    terms = set(target["metric_labels"]).union(aliases)
    proofs = []
    seen = set()
    for item in narrative.get("analysis", []):
        if item.get("kind") != "source_fact":
            continue
        for ref, quote in zip(item["refs"], item["quotes"], strict=True):
            if ref not in refs:
                continue
            for match in _SENTENCE.finditer(quote):
                sentence = match[0].strip()
                normalized = "".join(sentence.split())
                key = ref, normalized
                if (key not in seen and _CAUSE.search(normalized)
                        and any(match[0] in terms for match in _EXPLANATION_TERM.finditer(normalized))):
                    seen.add(key)
                    # The signed sentence is a continuous slice of the anchored quote.
                    proofs.append({"kind": "source_fact", "point": sentence, "refs": [ref], "quotes": [sentence]})
    return proofs


def compose_fact_answer(result, solved, *, narrative=None, execution=None, explanation_error=False, dry_run=False):
    target = solved["narrative_target"]
    wanted = solved["narrative_required"]
    proofs = _proven_explanations(target, narrative)
    narrative_ids = {f"资料{ref}" for row in proofs for ref in row["refs"]}
    narrative_refs = [ref for ref in (narrative or {}).get("references", []) if ref["ref_id"] in narrative_ids]
    context_refs = execution["formatted"].references if execution else []
    first_id = max((int(ref["ref_id"][2:]) for ref in context_refs if ref["ref_id"].startswith("资料")), default=0)
    ref_ids, structured_refs = {}, []
    for row in solved["observations_used"]:
        key = row["observation_id"]
        if key in ref_ids:
            continue
        ref = first_id + len(structured_refs) + 1
        ref_ids[key] = ref
        structured_refs.append({"ref_id": f"资料{ref}", "doc_id": row["doc_id"], "source": row["source"],
                                "pages": [row["physical_page"]], "chunk_id": row["chunk_id"],
                                "company": row["company"], "statement_scope": row["statement_scope"],
                                "evidence_type": "financial_fact", "observation_id": key,
                                "table_title": row["table_title"], "row_label": row["row_label"],
                                "col_index": row["col_index"], "col_header": row["col_header"]})
    facts = [_statement_fact(row, ref_ids[row["observation_id"]]) for row in solved["observations_used"]]
    calculations = [
        {**row, "operands": [{**operand, "ref": ref_ids[operand["observation_id"]]} if operand else None
                             for operand in row["operands"]]}
        for row in solved["calculations"]
    ]
    gaps = list(solved["coverage_gaps"])
    if not wanted:
        explanation_status = "not_requested"
    elif not target:
        explanation_status = "target_unresolved"
        if not any(gap["code"] == "no_explanation_target" for gap in gaps):
            gaps.append({"code": explanation_status, "message": "可比证据不足，无法确定唯一的原文解释对象。"})
    elif not target["allowed_doc_ids"]:
        explanation_status = "no_explanation_period_report"
        years = "、".join(f"{year}年" for year in target["explanation_periods"])
        gaps.append({"code": explanation_status, "company": target["company"],
                     "message": f"本快照无可用于解释的{target['company']}{years}有效年报。"})
    elif proofs:
        explanation_status = "verified"
    elif dry_run:
        explanation_status = "dry_run"
    elif explanation_error:
        explanation_status = "unavailable"
        gaps.append({"code": explanation_status, "message": "原文解释路径未完成，已保留核验通过的财务事实。"})
    else:
        explanation_status = "not_disclosed"
        gaps.append({"code": explanation_status, "message": "本次核验的原文未披露可确认的明确原因。"})
    status = solved["status"]
    # Single-step answers also deliver the verified operands as independent facts.
    if status == "not_found" and facts and (solved.get("dag_plan") or {}).get("single_plan"):
        status = "partial"
    if status == "answered" and (gaps or explanation_status == "dry_run"):
        status = "partial"
    layer = {**solved, "status": status, "coverage_gaps": gaps, "calculations": calculations,
             "structured_reference_ids": [ref["ref_id"] for ref in structured_refs],
             "dual_engine": {"requested": wanted, "status": explanation_status, "kb_version_id": solved["kb_version_id"],
                             "as_of_date": solved["as_of_date"], "query": target["query"] if target else None,
                             "arithmetic_periods": target["arithmetic_periods"] if target else solved["plan"]["periods"],
                             "explanation_periods": target["explanation_periods"] if target else [],
                             "allowed_doc_ids": target["allowed_doc_ids"] if target else [],
                             "reference_ids": [ref["ref_id"] for ref in narrative_refs],
                             "searched": execution is not None,
                             "document_answer_engine": (narrative or {}).get("answer_engine")}}
    if narrative:
        result.update({key: narrative[key] for key in ("messages", "model", "finish_reason", "usage", "generation_requests")
                       if key in narrative})
    missing = list(dict.fromkeys(gap["message"] for gap in gaps))
    if explanation_status == "dry_run":
        missing.append("已准备同快照解释证据。dry-run 阶段未生成原文解释。")
    result.update(status=status, answer_engine="financial_facts", generation_mode="financial_facts",
                  facts=facts, calculations=calculations, analysis=proofs, missing=missing,
                  references=[*structured_refs, *narrative_refs], fact_layer=layer)
    result["answer"] = render_fact_answer(result)
    return result


def _text(value):
    return re.sub(r"([\\\[\]<>*_])", r"\\\1", " ".join(str(value).split()))


def render_fact_answer(result, *, include_gaps=True):
    lines = []
    if result["facts"]:
        lines.append("### 可追溯财务事实")
        for row in result["facts"]:
            lines.append("- " + _text(f"{row['company']} · {row['period']} · {row['scope']} · "
                                      f"{row['label']} {row['value']}{row['unit']}") + f" [资料{row['ref']}]")
    verified = [row for row in result["calculations"] if row["status"] == "verified"]
    if verified:
        lines.append("### 确定性计算")
        for row in verified:
            label = row.get("company") or "、".join(row.get("companies", []))
            citations = "".join(f"[资料{ref}]" for ref in dict.fromkeys(term["ref"] for term in row["operands"]))
            if "node_id" in row:
                label = f"{row['node_id']} · {label} {row['period']}年 {row['label']}"
            basis = f"（口径 `{row['basis_spec']}`）" if row.get("basis_spec") else ""
            lines.append(f"- {_text(label)} {_text(row['formula'])}{basis} {citations}")
    if ranking := result["fact_layer"].get("ranking"):
        lines.append("### 库内可比结果")
        for row in ranking:
            ids = row.get("source_observation_ids", [row["observation"]["observation_id"]])
            citations = "".join(f"[{ref['ref_id']}]" for ref in result["references"] if ref.get("observation_id") in ids)
            lines.append(f"- {row['rank']}. {_text(row['company'])} {row['period']}年 "
                         f"{_text(row['value'])} {_text(row['unit'])} {citations}")
    if result["analysis"]:
        lines.append("### 财报原文解释")
        for row in result["analysis"]:
            citation = "".join(f"[资料{ref}]" for ref in row["refs"])
            lines.append(f"- {_text(row['point'])} {citation}")
    if include_gaps and result["missing"]:
        lines.append("### 覆盖范围与缺口")
        lines.extend(f"- {_text(gap)}" for gap in result["missing"])
    return "\n\n".join(lines)


def restatement_evidence(observations, chunks):
    """Attach verbatim adjustments only when the same filing reconciles all three amounts."""
    from decimal import Decimal

    comparisons = []
    for row in observations:
        if not row.get("differs_from_original") or not row.get("original_citation"):
            continue
        if not row.get("scale_to_cny_yuan"):
            continue
        delta = ((Decimal(row["normalized_value_yuan"]) - Decimal(row["original_value_yuan"]))
                 / Decimal(row["scale_to_cny_yuan"]))
        after = Decimal(row["normalized_value_yuan"]) / Decimal(row["scale_to_cny_yuan"])
        item = dict(original=row["original_citation"], revised=row["citation"],
                    delta=str(delta), unit=row["unit"], company=row["company"])
        for chunk in chunks:
            if chunk.get("doc_id") != row["doc_id"] or not access.safe_chunk(chunk):
                continue
            text = chunk.get("text", "")
            prefix, sep, section = text.partition(row["period_end"][:4] + "年 |")
            if not sep or "追溯调整" not in prefix or row["metric_label_raw"] not in "".join(prefix.split()):
                continue
            for line in section.splitlines():
                fields = [s.strip().replace(",", "") for s in line.split("|") if s.strip()]
                if len(fields) != 4 or fields[0] != row["metric_label_raw"]:
                    continue
                values = [re.sub(r"^\(([\d.]+)\)$", r"-\1", v) for v in fields[1:]]
                if all(re.fullmatch(r"-?\d+(?:\.\d+)?", v) for v in values) and (
                        list(map(Decimal, values)) == [after - delta, delta, after]):
                    item["note"] = dict(doc_id=row["doc_id"], pages=chunk["pages"],
                                        chunk_id=chunk["chunk_id"], quote=text[:text.index(line, len(prefix))+len(line)])
                    break
            if "note" in item:
                break
        comparisons.append(item)
    return comparisons
