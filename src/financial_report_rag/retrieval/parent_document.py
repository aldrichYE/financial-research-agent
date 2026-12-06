"""QAnything 风格的父子文档回填。"""

from __future__ import annotations

import re
from collections import defaultdict
from copy import deepcopy
from typing import Literal

from .hybrid_retriever import HybridSearchResult
from .reranker import RerankResult
from .vector_store import SearchResult
from .evidence import has_complete_evidence_text, is_native_evidence, legacy_evidence_text

ParentMode = Literal["none", "page", "window"]
SearchLikeResult = SearchResult | HybridSearchResult | RerankResult


_MAIN_STATEMENT = re.compile(
    r"^(?:[（(]?[一二三四五六七八九十0-9]+[)）、.．])?(合并|母公司|公司)"
    r"(资产负债表|利润表|现金流量表|(?:所有者|股东)权益变动表)(?:[（(]续[）)])?$")
_NOTES = re.compile(r"^(?:[（(]?[一二三四五六七八九十0-9]+[)）、.．])?(?:财务报表附注|附注)[：:]?$")
_DETAIL = re.compile(r"被投资单位|客户名称|供应商名称|(?:合营|联营)企业[：:]?$")
_CASH_FLOW = re.compile(r"(?:经营|投资|筹资)活动.*(?:产生|现金|流量)")
_BALANCE = re.compile(r"^(?:[一二三四五六七八九十][、.])?(?:非流动负债|流动负债|非流动资产|流动资产)[：:]?$")
_CONTINUED = re.compile(r"^(?:[（(]续[）)]|续表|续上表)$")

_SUMMARY_HEADING = re.compile(
    r"^(?:[（(]?[一二三四五六七八九十0-9]+[)）、.．])?"
    r"(主要会计数据(?:(?:和|及|与)财务指标)?)(?:[（(]续[）)])?[：:]?$")
_PARENT_SUMMARY_OR_NOTES = re.compile(
    r"^(?:[（(]?[一二三四五六七八九十0-9]+[)）、.．])?(?:母公司|公司|单体)(?:口径)?"
    r"(?:主要会计数据.*|财务报表(?:主要)?项目(?:注释|说明)|财务报表附注)[：:]?$")
_NUMBERED_HEADING = re.compile(r"^[一二三四五六七八九十]+[、．.].+")
_CONSOLIDATED_CAPTIONS = {
    "归属于上市公司股东的净利润", "归属于上市公司股东的扣除非经常性损益的净利润",
    "归属于母公司股东的净利润", "归属于母公司所有者的净利润", "少数股东损益", "归属于上市公司股东的净资产",
}
_SUMMARY_CAPTIONS = {"营业收入", "总资产", "基本每股收益", "稀释每股收益", "加权平均净资产收益率",
                     "经营活动产生的现金流量净额"}
_CAPTION_UNIT = re.compile(r"[（(](?:人民币)?(?:元(?:/股)?|千元|万元|亿元|%)[）)]$")
_AMOUNT = re.compile(r"[（(]?[+-−]?[0-9][0-9,，]*(?:\.[0-9]+)?[%％]?[）)]?")


def _table_captions(lines):
    rows = []
    for line in lines:
        if not line.startswith("|"):
            continue
        cells = [cell for cell in line.strip("|").split("|") if cell]
        if cells and not all(re.fullmatch(r":?-+:?", cell) for cell in cells):
            rows.append(cells)
    for index, row in enumerate(rows):
        if not any(_AMOUNT.fullmatch(cell) for cell in row[1:]):
            continue
        label = row[0]
        yield _CAPTION_UNIT.sub("", label)
        # Some PDF grids place the rest of a wrapped caption into empty
        # following rows. Never join across a second row carrying amounts.
        for trailing in rows[index + 1:index + 3]:
            if len(trailing) != 1 or not re.match(r"[（(\u3400-\u9fff]", trailing[0]):
                break
            label += trailing[0]
            yield _CAPTION_UNIT.sub("", label)


def _summary_evidence_scope(lines, preamble, page, previous_summary, title):
    captions = set(_table_captions(lines))
    group_caption = bool(captions & _CONSOLIDATED_CAPTIONS)
    preceding = {}
    if previous_summary and not title and not any(_NUMBERED_HEADING.fullmatch(line) for line in preamble):
        header_page, name, columns = previous_summary
        current_columns = next((line.count("|") - 1 for line in lines if line.startswith("|")), 0)
        compatible = columns == current_columns or not columns and group_caption
        continuation = group_caption or bool(captions & _SUMMARY_CAPTIONS)
        if 0 < page - header_page <= 2 and compatible and continuation:
            preceding = {"statement_name": name, "inherited_from_page": header_page}
    if group_caption or preceding:
        return {"effective_statement_scope": "consolidated", **preceding}
    return {}


def _normalized_lines(chunk):
    return [re.sub(r"\s+", "", line) for line in str(chunk.get("text") or "").splitlines() if line.strip()]


def _statement_heading(chunk):
    for line in _normalized_lines(chunk):
        if line.startswith("|"):
            break
        match = _MAIN_STATEMENT.fullmatch(line)
        if match:
            return ("consolidated" if match[1] == "合并" else "parent", match[1] + match[2], match[2])
    return None


def _opening_cells(chunk):
    rows = [line for line in _normalized_lines(chunk) if line.startswith("|")]
    return [cell for row in rows[:6] for cell in row.split("|") if cell]


def _continuation_families(chunk):
    cells = _opening_cells(chunk)
    if any(_CASH_FLOW.search(cell) for cell in cells):
        return {"现金流量表"}
    if any(_BALANCE.fullmatch(cell) for cell in cells):
        return {"资产负债表"}
    if any(_CONTINUED.fullmatch(cell) for cell in [*_normalized_lines(chunk)[:8], *cells]):
        return {"资产负债表", "利润表", "现金流量表", "所有者权益变动表", "股东权益变动表"}
    return set()


def _entity_details(chunk, preceding_prose):
    if any(_DETAIL.search(cell) for cell in _opening_cells(chunk)):
        return True
    headings = {re.sub(r"\s+", "", line) for line in str(chunk.get("table_context") or "").splitlines()
                if len(line.strip()) >= 5}
    if not headings:
        return False
    # A split PDF grid can lose its first column. Only associate an entity
    # header from the same page and matching section, never from another note.
    for item in preceding_prose:
        lines = _normalized_lines(item)
        for index, line in enumerate(lines):
            if line in headings and any(_DETAIL.search(part) for part in lines[index + 1:index + 9]):
                return True
    return False


def _structural_annotations(chunks):
    by_document = defaultdict(list)
    for order, chunk in enumerate(chunks):
        pages = parse_pages(chunk.get("pages"))
        if pages and chunk.get("doc_id"):
            by_document[chunk["doc_id"]].append((pages[0], order, chunk))
    annotations, evidence_scopes = {}, {}
    for items in by_document.values():
        last_heading = None
        last_summary = None
        page_prose = defaultdict(list)
        for page, _, chunk in sorted(items):
            heading = _statement_heading(chunk)
            if heading:
                last_heading = (page, heading)
            elif any(_NOTES.fullmatch(line) for line in _normalized_lines(chunk)[:8]):
                last_heading = None
            lines = _normalized_lines(chunk)
            first_table = next((index for index, line in enumerate(lines) if line.startswith("|")), len(lines))
            preamble = lines[:first_table]
            title = next((match[1] for line in preamble if (match := _SUMMARY_HEADING.fullmatch(line))), None)
            table_context = _normalized_lines({"text": chunk.get("table_context")})
            explicit_parent = bool((heading and heading[0] == "parent")
                                   or any(_PARENT_SUMMARY_OR_NOTES.fullmatch(line) for line in (*preamble, *table_context)))
            if heading or any(_NOTES.fullmatch(line) for line in preamble) or explicit_parent:
                last_summary = None
            elif title:
                columns = lines[first_table].count("|") - 1 if first_table < len(lines) else 0
                if columns or not last_summary or last_summary[0] != page:
                    last_summary = (page, title, columns)
            if chunk.get("table_kind") != "data":
                page_prose[page].append(chunk)
                continue
            scope = chunk.get("statement_scope") or "unspecified"
            structure = {"effective_statement_scope": scope, "table_granularity": "company_summary"}
            if _entity_details(chunk, page_prose[page]):
                structure["table_granularity"] = "entity_detail"
            elif scope == "unspecified" and last_heading:
                header_page, (inherited_scope, name, family) = last_heading
                if page - header_page <= 2 and (heading or family in _continuation_families(chunk)):
                    structure.update(effective_statement_scope=inherited_scope, statement_name=name)
                    if page != header_page:
                        structure["inherited_from_page"] = header_page
            elif heading:
                structure["statement_name"] = heading[1]
            key = (chunk["doc_id"], chunk.get("chunk_id"))
            annotations[key] = structure
            if (structure["effective_statement_scope"] == "unspecified"
                    and structure["table_granularity"] == "company_summary" and not explicit_parent):
                evidence_scope = _summary_evidence_scope(lines, preamble, page, last_summary, title)
                if evidence_scope:
                    evidence_scopes[key] = evidence_scope
    return annotations, evidence_scopes


_DETAIL_INTENT = re.compile(r"逐项|各项|各家|明细|构成|被投资单位|供应商|客户名称|前[五十]大")
_CAUSAL_INTENT = re.compile(r"原因|为何|为什么|解释|驱动|何以")


def structure_rejection(chunk, statement_scope, query):
    """An inherited parent statement and an unidentified entity detail are not group evidence."""
    if chunk.get("effective_statement_scope") == "parent":
        if statement_scope == "consolidated_default" and chunk.get("inherited_from_page") is not None:
            return "inherited_parent_scope"
        if statement_scope == "consolidated_default" and "合并" in query:
            return "incompatible_parent_scope"
    if (chunk.get("table_granularity") == "entity_detail" and _CAUSAL_INTENT.search(query)
            and not _DETAIL_INTENT.search(query)):
        # An explicitly named entity can still be queried. Unlabeled numeric
        # slices from an entity schedule do not explain issuer-level movement.
        for cell in str(chunk.get("text") or "").split("|"):
            name = cell.strip()
            if 4 <= len(name) <= 40 and name.endswith(("公司", "集团", "合伙企业")) and name in query:
                return None
        return "entity_detail_for_issuer_cause"
    return None


class ParentDocumentStore:
    """基于已有 child chunk 元数据构建轻量 parent 文档库。"""

    def __init__(self, chunks: list[dict], *, structured=False):
        """按 source/page 为 child chunk 建立页级索引。"""
        self.page_chunks: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
        self.annotations, self.evidence_scopes = _structural_annotations(chunks) if structured else ({}, {})
        for order, chunk in enumerate(chunks):
            chunk = self.annotate(chunk)
            source = str(chunk.get("source") or chunk.get("doc_id") or "")
            for page in parse_pages(chunk.get("pages") or []):
                copied = deepcopy(chunk)
                copied["_parent_order"] = order
                self.page_chunks[source][page].append(copied)
        for pages in self.page_chunks.values():
            for page_chunks in pages.values():
                page_chunks.sort(key=lambda item: (item.get("_parent_order", 0), str(item.get("chunk_id") or "")))

    def annotate(self, chunk: dict) -> dict:
        structure = self.annotations.get((chunk.get("doc_id"), chunk.get("chunk_id")))
        return {**chunk, **structure} if structure else chunk

    def annotate_evidence_scope(self, chunk: dict) -> dict:
        """Fill report scope in evidence only, after candidate and sibling selection."""
        scope = self.evidence_scopes.get((chunk.get("doc_id"), chunk.get("chunk_id")))
        return {**chunk, **scope} if scope else chunk

    def make_parent_chunk(
        self,
        child_chunk: dict,
        mode: ParentMode = "page",
        window_pages: int = 0,
        max_chars: int = 0,
    ) -> dict:
        """把命中的 child chunk 回填为 page/window 级 parent chunk。"""
        if mode == "none" or is_native_evidence(child_chunk):
            # Native tables have explicit row/table parents; page expansion would
            # replace their identity and mix unrelated tables before readback.
            return deepcopy(child_chunk)

        source = str(child_chunk.get("source") or child_chunk.get("doc_id") or "")
        child_pages = parse_pages(child_chunk.get("pages") or [])
        if not source or not child_pages:
            return deepcopy(child_chunk)

        parent_pages = self._parent_pages(source, child_pages, mode, window_pages)
        parent_text = self._join_pages(source, parent_pages)
        if not parent_text:
            return deepcopy(child_chunk)

        complete = has_complete_evidence_text(child_chunk)
        anchor_text = legacy_evidence_text(child_chunk) if complete else str(child_chunk.get("text") or "")
        if not complete:
            parent_text = trim_around_anchor(parent_text, anchor_text, max_chars=max_chars)
        parent_id = make_parent_id(source, parent_pages, mode)
        parent_chunk = deepcopy(child_chunk)
        parent_chunk.update(
            {
                "chunk_id": parent_id,
                "parent_id": parent_id,
                "child_chunk_id": child_chunk.get("chunk_id"),
                "pages": parent_pages,
                "text": parent_text,
                "chunk_type": f"parent_{mode}",
                "has_table": self._parent_has_table(source, parent_pages),
            }
        )
        metadata = dict(parent_chunk.get("metadata") or {})
        metadata.update(
            {
                "parent_mode": mode,
                "parent_window_pages": window_pages if mode == "window" else 0,
                "child_chunk_id": child_chunk.get("chunk_id"),
            }
        )
        if complete:
            parent_chunk["embedding_text"] = parent_text
            parent_chunk["evidence_text"] = parent_text
        parent_chunk["metadata"] = metadata
        parent_chunk["child_hits"] = [child_hit_metadata(self.annotate_evidence_scope(child_chunk))]
        # Keep protected evidence as objects. The formatter budgets each original
        # hit first, then optional neighbors, and never treats a whole parent
        # page as one indivisible table/B block.
        protected, prose_neighbors = [], []
        seen_ids = set()
        for page in parent_pages:
            for item in self.page_chunks.get(source, {}).get(page, []):
                key = str(item.get("chunk_id") or "")
                if key in seen_ids:
                    continue
                if has_complete_evidence_text(item):
                    protected.append(child_hit_metadata(item))
                else:
                    prose_neighbors.append(child_hit_metadata(item))
                seen_ids.add(key)
        if child_chunk.get("effective_statement_scope") and child_chunk.get("table_kind") == "data":
            scope = child_chunk["effective_statement_scope"]
            granularity = child_chunk.get("table_granularity")
            # Keep same-scope numeric siblings ahead of prose, and exclude
            # other financial statements/notes from the sibling expansion.
            protected = [item for item in protected
                         if item.get("table_kind") != "data" or (
                             item.get("effective_statement_scope") == scope
                             and item.get("table_granularity") == granularity
                             and (not child_chunk.get("statement_name")
                                  or item.get("statement_name") in (None, child_chunk["statement_name"])))]
            protected.sort(key=lambda item: (
                item.get("table_kind") != "data", not bool(set(child_pages) & set(parse_pages(item.get("pages"))))))
        if protected:
            parent_chunk["parent_evidence"] = [self.annotate_evidence_scope(item) for item in protected]
            parent_chunk["parent_prose"] = prose_neighbors
            parent_chunk["parent_prose_text"] = self._join_pages(source, parent_pages, prose_only=True)
        return parent_chunk

    def _parent_pages(self, source: str, child_pages: list[int], mode: ParentMode, window_pages: int) -> list[int]:
        """根据 parent 模式决定应该回填哪些页。"""
        available = self.page_chunks.get(source, {})
        if mode == "page":
            return sorted(page for page in set(child_pages) if page in available)
        start = min(child_pages) - max(0, window_pages)
        end = max(child_pages) + max(0, window_pages)
        return sorted(page for page in available if start <= page <= end)

    def _join_pages(self, source: str, pages: list[int], prose_only: bool = False) -> str:
        """把 parent 页内的 child chunk 重新拼接成上下文。"""
        page_texts: list[str] = []
        for page in pages:
            chunks = self.page_chunks.get(source, {}).get(page, [])
            texts = [legacy_evidence_text(chunk) for chunk in chunks
                     if not is_native_evidence(chunk) and legacy_evidence_text(chunk)
                     and not (prose_only and has_complete_evidence_text(chunk))]
            if not texts:
                continue
            page_text = "\n".join(dedupe_keep_order(texts))
            if len(pages) > 1:
                page_text = f"[第 {page} 页]\n{page_text}"
            page_texts.append(page_text)
        return "\n\n".join(page_texts).strip()

    def _parent_has_table(self, source: str, pages: list[int]) -> bool:
        """判断 parent 覆盖范围内是否包含表格。"""
        return any(
            bool(chunk.get("has_table"))
            for page in pages
            for chunk in self.page_chunks.get(source, {}).get(page, [])
        )


def expand_results_to_parents(
    results: list[SearchLikeResult],
    parent_store: ParentDocumentStore,
    mode: ParentMode,
    window_pages: int = 0,
    max_chars: int = 0,
    top_k: int | None = None,
) -> list[SearchLikeResult]:
    """把召回结果中的 child chunk 去重回填为 parent chunk。"""
    if mode == "none":
        return results[:top_k] if top_k else list(results)

    expanded: list[SearchLikeResult] = []
    parent_positions: dict[str, int] = {}
    for result in results:
        parent_chunk = parent_store.make_parent_chunk(
            result.chunk,
            mode=mode,
            window_pages=window_pages,
            max_chars=max_chars,
        )
        parent_id = str(parent_chunk.get("parent_id") or parent_chunk.get("chunk_id") or "")
        hit = child_hit_metadata(parent_store.annotate_evidence_scope(result.chunk))
        hit["_context_hit_rank"] = result.rank
        hit["_context_hit_score"] = result.score
        if parent_id in parent_positions:
            existing = expanded[parent_positions[parent_id]].chunk
            existing.setdefault("child_hits", []).append(hit)
            continue
        if "child_hits" in parent_chunk:
            parent_chunk["child_hits"] = [hit]
        parent_positions[parent_id] = len(expanded)
        copied = copy_result_with_chunk(result, parent_chunk)
        # Parent dedup renumbers result ranks below. Preserve input rank only
        # for evidence budgeting; candidate ordering/scores remain unchanged.
        copied._context_input_rank = result.rank
        expanded.append(copied)
        if top_k is not None and len(expanded) >= top_k:
            break

    rerank_positions(expanded)
    return expanded


def copy_result_with_chunk(result: SearchLikeResult, chunk: dict) -> SearchLikeResult:
    """复制检索结果，同时替换为 parent chunk。"""
    if isinstance(result, RerankResult):
        return RerankResult(
            score=result.score,
            rank=result.rank,
            chunk=chunk,
            retrieval_score=result.retrieval_score,
            retrieval_rank=result.retrieval_rank,
            rerank_score=result.rerank_score,
        )
    if isinstance(result, HybridSearchResult):
        return HybridSearchResult(
            score=result.score,
            rank=result.rank,
            chunk=chunk,
            vector_score=result.vector_score,
            bm25_score=result.bm25_score,
            vector_rank=result.vector_rank,
            bm25_rank=result.bm25_rank,
            vector_norm=result.vector_norm,
            bm25_norm=result.bm25_norm,
        )
    return SearchResult(score=result.score, rank=result.rank, chunk=chunk)


def rerank_positions(results: list[SearchLikeResult]) -> None:
    """按当前顺序重新写入 rank。"""
    for rank, result in enumerate(results, start=1):
        result.rank = rank


def parse_pages(value: object) -> list[int]:
    """解析 chunk 中的 1-based 页码。"""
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
    return sorted(pages)


def make_parent_id(source: str, pages: list[int], mode: ParentMode) -> str:
    """生成稳定的 parent chunk id。"""
    page_text = "-".join(str(page) for page in pages)
    safe_source = source.replace("/", "_").replace("\\", "_")
    return f"parent-{mode}-{safe_source}-p{page_text}"


def child_hit_metadata(chunk: dict) -> dict:
    """记录 parent 来源于哪些 child chunk 命中。"""
    # Native readback needs the complete immutable chunk contract, including
    # renderer/source hashes. Do not reduce a neighbor to an unverified string.
    return {key: deepcopy(value) for key, value in chunk.items()
            if key not in {"_parent_order", "parent_evidence", "parent_prose", "parent_prose_text", "child_hits"}}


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


def trim_around_anchor(text: str, anchor: str, max_chars: int = 0) -> str:
    """在过长 parent 中尽量保留命中的 child 附近上下文。"""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    anchor = anchor.strip()
    anchor_at = text.find(anchor[: min(len(anchor), 80)]) if anchor else -1
    if anchor_at < 0:
        return text[:max_chars].rstrip()
    start = max(0, anchor_at - max_chars // 3)
    end = min(len(text), start + max_chars)
    start = max(0, end - max_chars)
    return text[start:end].strip()
