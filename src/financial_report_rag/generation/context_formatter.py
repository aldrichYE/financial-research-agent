"""把 routed 检索结果整理成可放入 prompt 的上下文。"""

from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

from .. import access
from financial_report_rag.parsing.mineru_source import file_sha256
from financial_report_rag.retrieval.parent_document import SearchLikeResult, structure_rejection
from financial_report_rag.retrieval.evidence import (
    _query_statement_scope, count_context_tokens, has_complete_evidence_text, is_native_evidence,
    legacy_evidence_text, resolve_chunk_evidence,
)


@dataclass
class ContextFormatConfig:
    """控制进入 LLM 的上下文数量和长度。"""

    max_contexts: int = 8
    max_chars_per_context: int = 1800
    max_total_chars: int = 9000
    child_hit_max_chars: int = 1200
    snippet_window_chars: int = 1200
    max_snippets_per_context: int = 2
    evidence_resolver: object | None = None
    evidence_scope: dict | None = None
    tokenizer: object | None = None
    token_budget: int | None = None
    native_readback: bool = True


@dataclass
class FormattedContext:
    """保存单条证据文本和引用信息。"""

    index: int
    source: str
    pages: list[int]
    chunk_id: str
    score: float
    text: str
    evidence_ref: dict | None = None
    fact_ids: list[str] = field(default_factory=list)
    doc_id: str = ""
    effective_statement_scope: str | None = None
    table_granularity: str | None = None
    statement_name: str | None = None
    inherited_from_page: int | None = None


@dataclass
class FormattedContexts:
    """保存 prompt 上下文文本和结构化引用。"""

    text: str
    references: list[dict]
    contexts: list[FormattedContext]
    skipped: list[dict] = field(default_factory=list)
    token_count: int | None = None
    trace: dict = field(default_factory=dict)


def _trace_chunk(chunk: dict) -> dict:
    explicit = isinstance(chunk.get("embedding_text"), str) and bool(chunk["embedding_text"].strip())
    return {"chunk_id": str(chunk.get("chunk_id") or ""), "chunk": deepcopy(chunk),
            "text": str(chunk.get("text") or ""),
            "embedding_text": chunk["embedding_text"] if explicit else str(chunk.get("text") or ""),
            "encoding_scope": "runtime_parent_context" if chunk.get("parent_id") else "index_chunk",
            "embedding_text_origin": "embedding_text" if explicit else "text_fallback"}


def format_contexts(
    results: list[SearchLikeResult],
    config: ContextFormatConfig | None = None,
    query: str = "",
    question_type: str = "",
    *,
    document_sources: dict[str, list[str]] | None = None,
) -> FormattedContexts:
    """把检索结果转换成带编号的资料块。"""
    config = config or ContextFormatConfig()
    tokenizer = config.tokenizer or getattr(config.evidence_resolver, "tokenizer", None)
    if config.token_budget is not None:
        if type(config.token_budget) is not int or config.token_budget <= 0:
            raise ValueError("token_budget must be a positive integer")
        count_context_tokens("", tokenizer)
    contexts: list[FormattedContext] = []
    skipped: list[dict] = []
    seen: set[str] = set()
    total_chars = 0
    current_tokens = 0 if config.token_budget is not None else None
    legacy_sources = {}
    included_inputs = results[:config.max_contexts]
    trace = {"schema": "financial.context_trace.v1", "query": query, "question_type": question_type,
             "config": {item.name: deepcopy(getattr(config, item.name)) for item in fields(config)
                        if item.name not in {"evidence_resolver", "tokenizer"}},
             "input_results": [{**_trace_chunk(result.chunk), "rank": result.rank, "score": float(result.score),
                                "context_input_rank": getattr(result, "_context_input_rank", result.rank),
                                "restore_input_rank": hasattr(result, "_context_input_rank")} for result in results],
             "input_slice": {"limit": config.max_contexts,
                             "included_ids": [str(r.chunk.get("chunk_id") or "") for r in included_inputs],
                             "excluded_ids": [str(r.chunk.get("chunk_id") or "") for r in results[len(included_inputs):]],
                             "code": "input_result_limit"}, "candidates": []}
    origins = []
    candidates = _context_candidates(results, config.max_contexts, trace=origins)

    def budget_snapshot():
        return {"tokens": current_tokens, "body_chars": total_chars, "contexts": len(contexts),
                "token_budget": config.token_budget,
                "remaining_tokens": config.token_budget - current_tokens if config.token_budget is not None else None,
                "max_total_chars": config.max_total_chars,
                "remaining_chars": max(0, config.max_total_chars - total_chars) if config.max_total_chars > 0 else None}

    for ordinal, (result, chunk) in enumerate(candidates):
        chunk_id = str(chunk.get("chunk_id") or "")
        event = {**_trace_chunk(chunk), **origins[ordinal], "candidate_index": ordinal,
                 "rank": result.rank, "score": float(result.score),
                 "context_input_rank": getattr(result, "_context_input_rank", result.rank),
                 "before_text": None, "after_text": None, "trims": [],
                 "budget_before": budget_snapshot(), "budget_after": budget_snapshot()}
        trace["candidates"].append(event)

        def skip(details):
            skipped.append({"chunk_id": chunk_id, **details})
            event.update(decision="skipped", **deepcopy(details), budget_after=budget_snapshot())

        if not access.safe_chunk(chunk):
            skip({"code": "untrusted_evidence", "reason": "隔离含不可信指令或无权访问的证据"})
            continue
        if len(contexts) >= config.max_contexts:
            skip({"code": "context_count_limit"})
            continue
        native = is_native_evidence(chunk)
        structured_table = not native and chunk.get("table_kind") == "data" and bool(chunk.get("effective_statement_scope"))
        structure_error = structure_rejection(chunk, _query_statement_scope(query), query) if structured_table else None
        if structure_error:
            skip({"code": structure_error})
            continue
        whole = has_complete_evidence_text(chunk)
        evidence_ref = None
        fact_ids = list(chunk.get("fact_ids") or [])
        if native and config.native_readback:
            resolved = resolve_chunk_evidence(
                chunk, config.evidence_resolver, config.evidence_scope,
                config.token_budget or 32768,
            )
            event["resolution"] = deepcopy(resolved)
            if not resolved["ok"]:
                skip(resolved["failure"])
                continue
            evidence = resolved["evidence"]
            text, key = evidence["text"], evidence["dedup_key"]
            evidence_ref = evidence["chunk_ref"]
            fact_ids = evidence.get("fact_ids", fact_ids)
        else:
            text = build_context_text(chunk, query=query, question_type=question_type, config=config)
            key = "chunk:" + chunk_id
        if text and access.injection(text):
            event.pop("resolution", None)
            skip({"code": "untrusted_evidence", "reason": "回读证据包含不可信指令"})
            continue
        event.update(before_text=text, after_text=text, dedup_key=key, native=native, whole_evidence=whole)
        if not text:
            skip({"code": "missing_evidence_text"})
            continue
        if key in seen:
            skip({"code": "duplicate_evidence"})
            continue
        if structured_table:
            limits = []
            if config.max_chars_per_context > 0:
                limits.append(config.max_chars_per_context)
            if config.max_total_chars > 0:
                limits.append(config.max_total_chars - total_chars)
            limit = min(limits, default=len(text))
            if len(text) > limit:
                preserved, rows = retain_financial_rows(text, query, limit)
                if not preserved:
                    skip({"code": "financial_table_headers_and_row_over_budget"})
                    continue
                event["trims"].append({"code": "retained_complete_financial_rows", "before_chars": len(text),
                                       "after_chars": len(preserved), "retained_line_numbers": rows})
                text = event["after_text"] = preserved
        if config.max_chars_per_context > 0 and len(text) > config.max_chars_per_context:
            if whole:
                skip({"code": "whole_evidence_char_budget"})
                continue
            before_chars = len(text)
            text = text[: config.max_chars_per_context].strip()
            event["trims"].append({"code": "per_context_char_limit", "before_chars": before_chars, "after_chars": len(text)})
            event["after_text"] = text
        if config.max_total_chars > 0 and total_chars + len(text) > config.max_total_chars:
            remaining = config.max_total_chars - total_chars
            if whole:
                skip({"code": "whole_evidence_total_char_budget"})
                continue
            if remaining <= 100:
                skip({"code": "ordinary_context_total_char_budget"})
                continue
            before_chars = len(text)
            text = text[:remaining].strip()
            event["trims"].append({"code": "total_char_limit", "before_chars": before_chars, "after_chars": len(text)})
            event["after_text"] = text
        record = (getattr(config.evidence_resolver, "records", {}).get((evidence_ref or {}).get("doc_id"), {})
                  if evidence_ref is not None else {})
        verified_pages = (evidence_ref or {}).get("physical_pages") or ([evidence_ref["physical_page"]]
                          if evidence_ref and "physical_page" in evidence_ref else None)
        source = record.get("pdf_path") or chunk.get("source")
        pages = parse_pages(verified_pages or chunk.get("pages") or [])
        if not source and not native and chunk.get("kind") == "table_rows" and document_sources is not None:
            doc_id, digest = chunk.get("doc_id"), chunk.get("source_sha256")
            document_version = (doc_id, digest)
            if document_version not in legacy_sources:
                legacy_sources[document_version] = _verified_legacy_source(document_sources.get(doc_id, []), digest)
            source = legacy_sources[document_version]
            if source:
                pages = sorted(set(pages).union(parse_pages(chunk.get("context_pages"))))
            event["source_resolution"] = "verified_pdf" if source else "no_matching_registered_pdf"
        context = FormattedContext(
            index=len(contexts) + 1,
            source=str(source or chunk.get("doc_id") or ""),
            pages=pages,
            chunk_id=chunk_id,
            score=float(result.score),
            text=text,
            evidence_ref=evidence_ref,
            fact_ids=fact_ids,
            doc_id=str(chunk.get("doc_id") or "") if document_sources is not None else "",
            effective_statement_scope=chunk.get("effective_statement_scope"),
            table_granularity=chunk.get("table_granularity"),
            statement_name=chunk.get("statement_name"),
            inherited_from_page=chunk.get("inherited_from_page"),
        )
        if config.token_budget is not None:
            proposed_tokens = count_context_tokens(render_context_text(contexts + [context]), tokenizer)
            event["tokens_if_included"] = proposed_tokens
            if proposed_tokens > config.token_budget:
                skip({"code": "joined_context_over_budget", "tokens_if_included": proposed_tokens})
                continue
        seen.add(key)
        contexts.append(context)
        total_chars += len(text)
        if config.token_budget is not None:
            current_tokens = proposed_tokens
        event.update(decision="selected", code="selected", budget_after=budget_snapshot(),
                     reference=context_reference(context))
        if config.max_total_chars > 0 and total_chars >= config.max_total_chars:
            for remaining_ordinal in range(ordinal + 1, len(candidates)):
                remaining_result, remaining_chunk = candidates[remaining_ordinal]
                trace["candidates"].append({**_trace_chunk(remaining_chunk), **origins[remaining_ordinal],
                    "candidate_index": remaining_ordinal, "rank": remaining_result.rank, "score": float(remaining_result.score),
                    "context_input_rank": getattr(remaining_result, "_context_input_rank", remaining_result.rank),
                    "before_text": None, "after_text": None, "trims": [], "decision": "not_considered",
                    "code": "total_char_budget_break", "budget_before": budget_snapshot(), "budget_after": budget_snapshot()})
            break

    text = render_context_text(contexts)
    token_count = count_context_tokens(text, tokenizer) if tokenizer is not None and text else (0 if tokenizer is not None else None)
    trace.update(selected_ids=[context.chunk_id for context in contexts], skipped=deepcopy(skipped),
                 final_tokens=token_count, final_body_chars=total_chars, final_rendered_chars=len(text))
    return FormattedContexts(
        text=text,
        references=[context_reference(context) for context in contexts],
        contexts=contexts,
        skipped=skipped,
        token_count=token_count,
        trace=trace,
    )


def _verified_legacy_source(paths: list[str], digest: str | None) -> str | None:
    """Resolve only registered PDF paths whose bytes match the saved table."""
    if not digest:
        return None
    project_root = Path(__file__).resolve().parents[3]
    for source in paths:
        path = project_root / source  # Matches the UI's project-relative source paths.
        try:
            if path.suffix.lower() == ".pdf" and path.is_file() and file_sha256(path) == digest:
                return source
        except OSError:
            continue
    return None


def _context_candidates(results: list[SearchLikeResult], max_contexts: int, *, trace: list | None = None):
    """Consider ranked child hits before optional parent neighbors.

    Input retrieval results and final cited blocks both remain limited by
    max_contexts. Parent expansion keeps complete hits separate, so an oversized
    parent never causes an otherwise fitting original B hit to disappear.
    """
    primary, optional = [], []
    selected = results[:max_contexts]
    restore_child_ranks = any(hasattr(result, "_context_input_rank") for result in selected)
    for result in selected:
        chunk = result.chunk
        protected = chunk.get("parent_evidence")
        input_rank = getattr(result, "_context_input_rank", result.rank)
        def origin(kind, detail):
            return {"origin": kind, "origin_detail": detail, "parent_chunk_id": str(chunk.get("chunk_id") or ""),
                    "original_hit_rank": input_rank}
        if not isinstance(protected, list):
            primary.append((input_rank, result, chunk, origin("primary", "input_result")))
            continue
        hits = [hit for hit in chunk.get("child_hits", []) if isinstance(hit, dict)]
        hit_ids = {hit.get("chunk_id") for hit in hits}
        for hit in hits:
            # Use the actual child object. Copying the parent would accidentally
            # inherit a protected embedding_text, unrelated hits or references.
            rank = hit.get("_context_hit_rank", input_rank)
            score = hit.get("_context_hit_score", result.score)
            primary.append((rank, replace(result, score=score), hit,
                            {**origin("primary", "parent_child_hit"), "original_hit_rank": rank}))
        prose = chunk.get("parent_prose_text", "")
        ordinary = {"chunk_id": str(chunk.get("chunk_id", "")) + "-prose",
                    "doc_id": chunk.get("doc_id"), "source": chunk.get("source"),
                    "pages": chunk.get("pages", []), "text": prose, "chunk_type": "parent_prose"}
        if not hits and prose:
            primary.append((input_rank, result, ordinary, origin("primary", "parent_prose_without_child")))
        for neighbor in protected:
            if isinstance(neighbor, dict) and neighbor.get("chunk_id") not in hit_ids:
                optional.append((result, neighbor, origin("neighbor", "protected_parent_evidence")))
        prose_neighbors = chunk.get("parent_prose")
        if isinstance(prose_neighbors, list):
            optional.extend((result, neighbor, origin("neighbor", "parent_prose")) for neighbor in prose_neighbors
                            if isinstance(neighbor, dict) and neighbor.get("chunk_id") not in hit_ids)
        elif hits and prose and prose not in {str(hit.get("text", "")).strip() for hit in hits}:
            optional.append((result, ordinary, origin("neighbor", "parent_prose_fallback")))
    # This restores original hit order after page-parent dedup; it does not
    # modify the retrieval results, fused scores or candidate ordering.
    if restore_child_ranks:
        primary.sort(key=lambda entry: entry[0])
    combined = [(result, chunk, source) for _, result, chunk, source in primary] + optional
    if trace is not None:
        trace.extend(source for _, _, source in combined)
    return [(result, chunk) for result, chunk, _ in combined]


_VALUE_CELL = re.compile(r"[（(]?[+-]?(?:[￥¥])?\d[\d,]*(?:\.\d+)?(?:%|千元|万元|亿元|元|人|股)?[）)]?")
_UNITS_OR_SCOPE = re.compile(r"单位[：:]|以人民币.*为单位|币种[：:]|口径[：:]")
_SCOPE_LABELS = {"consolidated": "合并", "parent": "母公司"}
_GRANULARITY_LABELS = {"company_summary": "公司级汇总", "entity_detail": "附注实体明细"}


def financial_context_header(context):
    parts = []
    if context.effective_statement_scope in _SCOPE_LABELS:
        parts.append(f"scope={_SCOPE_LABELS[context.effective_statement_scope]}")
    if context.table_granularity in _GRANULARITY_LABELS:
        parts.append(f"granularity={_GRANULARITY_LABELS[context.table_granularity]}")
    if context.statement_name:
        parts.append(f"statement={context.statement_name}")
    if context.inherited_from_page is not None:
        parts.append(f"inherited_from_page={context.inherited_from_page}")
    return " " + " ".join(parts) if parts else ""


def retain_financial_rows(text: str, query: str, limit: int) -> tuple[str, list[int]]:
    """Choose original full lines with their markdown headers and unit anchors."""
    lines = text.splitlines()
    row_ids = [index for index, line in enumerate(lines) if line.lstrip().startswith("|")]
    if not row_ids:
        return "", []
    first_row = row_ids[0]
    separators = {index for index in row_ids
                  if re.fullmatch(r"[\s|:\-]+", lines[index]) and "-" in lines[index]}
    if not separators:
        return "", []
    # Multiple grids in one legacy block need their own preamble and column
    # alignment. Keep them intact or skip the block when their budget is tight.
    if len(separators) != 1:
        return "", []
    divider = next(iter(separators))
    required = set(range(divider + 1))
    values = []
    for index in row_ids:
        if index <= divider:
            continue
        cells = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
        if any(_VALUE_CELL.fullmatch(cell) for cell in cells):
            values.append(index)
        elif not values:
            required.add(index)
    required.update(index for index in range(first_row, len(lines)) if _UNITS_OR_SCOPE.search(lines[index]))
    if not values:
        return "", []
    terms = extract_query_terms(query)
    hits = {index: sum(term_weight(term) for term in matched_terms(lines[index], terms)) for index in values}
    relevant = [index for index in values if hits[index] > 0]
    ranked = sorted(relevant or values, key=lambda index: (-hits[index], index))
    included = False
    occupied = sum(len(lines[index]) + 1 for index in required)
    for index in ranked:
        if occupied + len(lines[index]) <= limit:
            occupied += len(lines[index]) + 1
            required.add(index)
            included = True
    kept = sorted(required)
    return ("\n".join(lines[index] for index in kept), [index + 1 for index in kept]) if included else ("", [])


def render_context_text(contexts: list[FormattedContext]) -> str:
    """渲染 LLM 可读的资料块文本。"""
    blocks: list[str] = []
    for context in contexts:
        source_name = Path(context.source).name if context.source else ""
        page_text = ",".join(str(page) for page in context.pages) if context.pages else "-"
        blocks.append(
            "\n".join(
                [
                    f"[资料{context.index}] source={source_name} pages={page_text} score={context.score:.4f}"
                    + financial_context_header(context),
                    context.text,
                ]
            )
        )
    return "\n\n".join(blocks)


def context_reference(context: FormattedContext) -> dict:
    """生成结构化引用，便于后续保存到 JSONL。"""
    reference = {
        "ref_id": f"资料{context.index}",
        "source": context.source,
        "pages": context.pages,
        "chunk_id": context.chunk_id,
        "score": context.score,
    }
    reference.update({key: getattr(context, key) for key in (
        "effective_statement_scope", "table_granularity", "statement_name", "inherited_from_page")
        if getattr(context, key) is not None})
    if context.doc_id:
        reference["doc_id"] = context.doc_id
    if context.evidence_ref is not None:
        reference["native_evidence_ref"] = context.evidence_ref
    if context.fact_ids:
        reference["fact_ids"] = context.fact_ids
    return reference


def build_context_text(chunk: dict, query: str, question_type: str, config: ContextFormatConfig) -> str:
    """把 child 命中片段、相关片段和父页上下文合并成一条证据。"""
    if "_agent_display_text" in chunk:
        # This is the verbatim body from an earlier formatted, source-bound block.
        # The ordinary context budgets and citation verification still apply.
        return chunk["_agent_display_text"]
    if has_complete_evidence_text(chunk) or (chunk.get("effective_statement_scope") and chunk.get("table_kind") == "data"):
        return legacy_evidence_text(chunk)
    parent_text = normalize_text(str(chunk.get("text") or ""))
    if not parent_text:
        return ""
    if question_type in {"compare", "summary"}:
        return parent_text

    blocks: list[str] = []
    child_texts = collect_child_hit_texts(chunk, config.child_hit_max_chars)
    if child_texts:
        blocks.append("【命中片段】\n" + "\n\n".join(child_texts))

    snippets = query_snippets(parent_text, query=query, config=config)
    if snippets:
        blocks.append("【相关片段】\n" + "\n\n".join(snippets))

    if not should_skip_parent_context(question_type, child_texts, snippets, parent_text):
        blocks.append("【父页上下文】\n" + parent_text)

    return "\n\n".join(dedupe_keep_order(blocks)).strip()


def collect_child_hit_texts(chunk: dict, max_chars: int) -> list[str]:
    """从 parent chunk 中取回原始命中的 child 文本。"""
    child_texts: list[str] = []
    for hit in chunk.get("child_hits") or []:
        if not isinstance(hit, dict):
            continue
        if has_complete_evidence_text(hit):
            child_texts.append(legacy_evidence_text(hit))
            continue
        text = normalize_text(str(hit.get("text") or ""))
        if not text:
            continue
        child_texts.append(text[:max_chars].strip())
    return dedupe_keep_order(child_texts)


def should_skip_parent_context(question_type: str, child_texts: list[str], snippets: list[str], parent_text: str) -> bool:
    """事实题证据已足够集中时，减少父页全文干扰。"""
    if question_type != "fact":
        return False
    focused_chars = sum(len(text) for text in child_texts + snippets)
    return focused_chars >= min(1600, max(600, len(parent_text) // 3))


def query_snippets(parent_text: str, query: str, config: ContextFormatConfig) -> list[str]:
    """围绕查询词抽取父页中的高相关片段，避免从页首截断丢证据。"""
    terms = extract_query_terms(query)
    if not terms:
        return []

    candidates = score_lines(parent_text, terms)
    if not candidates:
        return []

    snippets: list[str] = []
    used_ranges: list[tuple[int, int]] = []
    for _, start, end in candidates:
        snippet_start, snippet_end = expand_range(parent_text, start, end, config.snippet_window_chars)
        if overlaps_existing(snippet_start, snippet_end, used_ranges):
            continue
        snippet = parent_text[snippet_start:snippet_end].strip()
        if snippet:
            snippets.append(snippet)
            used_ranges.append((snippet_start, snippet_end))
        if len(snippets) >= config.max_snippets_per_context:
            break
    return snippets


def extract_query_terms(query: str) -> list[str]:
    """从问题中抽取公司、年份、季度和指标词。"""
    normalized = normalize_for_match(query)
    terms: list[str] = []

    for term in re.findall(r"[A-Za-z]+(?:/[A-Za-z]+)?|\d{4}[A-Za-z]?|\d{2}Q[1-4]|Q[1-4]", query):
        terms.append(normalize_for_match(term))

    metric_terms = [
        "P/E",
        "P/B",
        "PE",
        "PB",
        "有息负债",
        "产品销售收入",
        "归母净利润",
        "归属母公司净利润",
        "营业总收入",
        "营业收入",
        "主营收入",
        "营收",
        "净利润",
        "毛利率",
        "销售毛利率",
        "研发费用",
    ]
    for term in metric_terms:
        normalized_term = normalize_for_match(term)
        if normalized_term and normalized_term in normalized:
            terms.append(normalized_term)

    terms.extend(metric_synonyms(normalized))

    for segment in re.findall(r"[\u4e00-\u9fff]{2,}", query):
        cleaned = strip_question_words(segment)
        if len(cleaned) >= 2:
            terms.append(normalize_for_match(cleaned))
        if len(cleaned) >= 6:
            for size in (4, 5, 6):
                for index in range(0, len(cleaned) - size + 1):
                    terms.append(normalize_for_match(cleaned[index : index + size]))

    return [term for term in dedupe_keep_order(terms) if term and term not in stop_terms()]


def metric_synonyms(normalized_query: str) -> list[str]:
    """补充财报常见指标别名，避免同义口径漏抽相关片段。"""
    synonyms: list[str] = []
    if "归母净利润" in normalized_query or "归属母公司净利润" in normalized_query:
        synonyms.extend(["归母净利润", "归属母公司净利润", "归属于母公司净利润"])
    if "pb" in normalized_query or "p/b" in normalized_query or "市净率" in normalized_query:
        synonyms.extend(["pb", "p/b", "市净率"])
    if "pe" in normalized_query or "p/e" in normalized_query or "市盈率" in normalized_query:
        synonyms.extend(["pe", "p/e", "市盈率"])
    if "营收" in normalized_query or "营业收入" in normalized_query:
        synonyms.extend(["营收", "营业收入", "营业总收入", "主营收入", "产品销售收入"])
    return [normalize_for_match(term) for term in synonyms]


def strip_question_words(text: str) -> str:
    """去掉问题中的泛化问法，保留实体和指标词。"""
    for word in ("多少", "是多少", "预计", "实现", "截至", "根据", "公司", "哪个", "哪家", "相比", "更高"):
        text = text.replace(word, "")
    return text.strip()


def stop_terms() -> set[str]:
    """返回 query 片段中的低价值停用词。"""
    return {
        "多少",
        "是多少",
        "公司",
        "预计",
        "实现",
        "截至",
        "根据",
        "哪个",
        "哪家",
        "相比",
        "更高",
        "资料",
        "现有",
    }


def score_lines(text: str, terms: list[str]) -> list[tuple[float, int, int]]:
    """按查询词覆盖度给每一行打分。"""
    candidates: list[tuple[float, int, int]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        raw = line.strip()
        start = offset
        end = offset + len(line)
        offset = end
        if not raw:
            continue
        matched = matched_terms(raw, terms)
        if not matched:
            continue
        score = sum(term_weight(term) for term in matched)
        if re.search(r"\d", raw):
            score += 0.5
        candidates.append((score, start, end))
    candidates.sort(key=lambda item: (item[0], item[2] - item[1]), reverse=True)
    return candidates


def matched_terms(text: str, terms: list[str]) -> list[str]:
    """返回某行覆盖的查询词。"""
    normalized = normalize_for_match(text)
    return [term for term in terms if term in normalized]


def term_weight(term: str) -> float:
    """重要指标词和时间词权重更高。"""
    if re.search(r"\d", term):
        return 2.0
    if term in {"pe", "pb", "p/e", "p/b", "有息负债", "产品销售收入", "归母净利润", "归属母公司净利润"}:
        return 2.5
    if len(term) >= 5:
        return 1.5
    return 1.0


def expand_range(text: str, start: int, end: int, max_chars: int) -> tuple[int, int]:
    """围绕命中行扩展固定长度窗口。"""
    center = (start + end) // 2
    snippet_start = max(0, center - max_chars // 2)
    snippet_end = min(len(text), snippet_start + max_chars)
    snippet_start = max(0, snippet_end - max_chars)
    snippet_start = adjust_to_line_start(text, snippet_start)
    snippet_end = adjust_to_line_end(text, snippet_end)
    return snippet_start, snippet_end


def adjust_to_line_start(text: str, index: int) -> int:
    """尽量从完整行开头截取。"""
    if index <= 0:
        return 0
    line_start = text.rfind("\n", 0, index)
    return 0 if line_start < 0 else line_start + 1


def adjust_to_line_end(text: str, index: int) -> int:
    """尽量在完整行末尾结束。"""
    if index >= len(text):
        return len(text)
    line_end = text.find("\n", index)
    return len(text) if line_end < 0 else line_end


def overlaps_existing(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    """避免重复抽取高度重叠的片段。"""
    for used_start, used_end in ranges:
        overlap = max(0, min(end, used_end) - max(start, used_start))
        if overlap >= min(end - start, used_end - used_start) * 0.5:
            return True
    return False


def normalize_for_match(text: str) -> str:
    """生成匹配用文本，去掉空白并统一大小写和符号。"""
    return (
        text.lower()
        .replace("，", ",")
        .replace("％", "%")
        .replace("／", "/")
        .replace(" ", "")
        .replace("\n", "")
        .strip()
    )


def normalize_text(text: str) -> str:
    """压缩空白，但保留段落换行。"""
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def parse_pages(value: object) -> list[int]:
    """解析 1-based 页码列表。"""
    if not isinstance(value, list):
        return []
    pages: list[int] = []
    for page in value:
        try:
            page_int = int(page)
        except (TypeError, ValueError):
            continue
        if page_int not in pages:
            pages.append(page_int)
    return pages


def dedupe_keep_order(texts: list[str]) -> list[str]:
    """按原顺序去掉重复文本。"""
    seen: set[str] = set()
    deduped: list[str] = []
    for text in texts:
        if text in seen:
            continue
        seen.add(text)
        deduped.append(text)
    return deduped
