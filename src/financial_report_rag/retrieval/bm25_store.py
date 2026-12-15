"""基于 rank_bm25 的中文关键词检索。"""

from __future__ import annotations

import pickle
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from math import log1p
from pathlib import Path
from threading import Lock
from typing import Iterable, Literal

import numpy as np
from rank_bm25 import BM25Okapi

from .evidence import is_native_evidence
from .vector_store import SearchResult

TokenizerName = Literal["jieba", "fallback"]

MIXED_TOKEN_RE = re.compile(
    r"[a-zA-Z0-9]+(?:[._/\-][a-zA-Z0-9]+)*|[\u4e00-\u9fff]+|[%]+|[^\s]"
)
CHINESE_RE = re.compile(r"^[\u4e00-\u9fff]+$")


@dataclass
class BM25BuildInfo:
    chunk_count: int
    token_count: int
    tokenizer: str
    include_source: bool


# Wording used in investor questions and the corresponding printed statement captions.
_ACCOUNT_CAPTIONS = (
    (("营收", "营业收入"), ("营业收入", "营业总收入")),
    (("归母净利润", "归母利润"), ("归属于上市公司股东的净利润", "归属于母公司所有者的净利润")),
    (("扣非净利润", "扣非归母净利润"), ("归属于上市公司股东的扣除非经常性损益的净利润",)),
    (("总资产", "资产总额"), ("总资产", "资产总计")),
    (("流动资产",), ("流动资产合计",)),
    (("非流动资产",), ("非流动资产合计",)),
    (("净资产",), ("归属于上市公司股东的净资产", "所有者权益合计")),
    (("所有者权益", "股东权益"), ("所有者权益合计", "股东权益合计")),
    (("总负债", "负债总额"), ("负债合计",)),
    (("流动负债",), ("流动负债合计",)),
    (("非流动负债",), ("非流动负债合计",)),
    (("经营现金流", "经营性现金流", "经营活动现金流量净额", "经营活动现金流净额", "经营活动现金流"),
     ("经营活动产生的现金流量净额",)),
    (("投资现金流", "投资性现金流", "投资活动现金流量净额", "投资活动现金流净额", "投资活动现金流"),
     ("投资活动产生的现金流量净额",)),
    (("筹资现金流", "融资现金流", "筹资活动现金流量净额", "筹资活动现金流净额", "筹资活动现金流"),
     ("筹资活动产生的现金流量净额",)),
    (("研发人数", "研发人员", "研发人力"), ("研发人员数量",)),
    (("研发费用", "研发支出"), ("研发投入", "研发费用")),
    (("毛利",), ("毛利率", "营业收入", "营业成本")),
    (("每股盈利", "每股收益"), ("基本每股收益", "稀释每股收益")),
    (("应收款", "应收账款"), ("应收账款",)),
    (("资本开支", "资本支出"), ("购建固定资产、无形资产和其他长期资产支付的现金",)),
)
_NARRATIVE_CAPTIONS = (
    ("业务范围", "業務範圍", "主营业务", "主營業務", "主要业务", "主要業務", "报告期内公司从事的主要业务",
     "主要从事", "principal activities", "principal business", "business scope", "business overview"),
    ("经营范围", "經營範圍", "注册经营范围", "營業執照", "registered business scope", "scope of operations"),
    ("商业模式", "商業模式", "经营模式", "經營模式", "business model"),
    ("核心竞争力", "核心競爭力", "竞争优势", "競爭優勢", "core competencies", "competitive advantages"),
    ("风险因素", "風險因素", "主要风险", "主要風險", "可能面对的风险", "risk factors", "principal risks"),
)


def narrative_terms(query):
    text = query.casefold()
    return [term for group in _NARRATIVE_CAPTIONS if any(word in text for word in group) for term in group]


_POLICY_QUERY = re.compile(r"会计政策|会计估计|准则|核算方法|计量|确认(?:条件|标准|方法)|折旧(?:年限|方法|政策)|摊销")
_POLICY_HEADING = re.compile(r"^(?:[（(]?[一二三四五六七八九十百0-9]+[)）.、． ]*)?"
                             r"(?:重要|主要)?会计(?:政策(?:及会计估计|和会计估计)?|估计)(?:[（(]续[）)])?$")
_POLICY_END = re.compile(r"(?:[一二三四五六七八九十]+[、.．])?"
                         r"(?:税项|税收|合并财务报表(?:主要)?项目(?:注释|说明)|公司财务报表主要项目注释)"
                         r"|第[一二三四五六七八九十]+节.{1,22}")
_POLICY_CLAUSE = re.compile(r"(?:[（(]?[一二三四五六七八九十百0-9]+[)）.、．]*)?"
                            r"(?:其他重要的会计政策和会计估计|(?:重要)?会计政策(?:和会计估计)?(?:的)?变更"
                            r"|.{2,18}的确认依据和计量方法)")
_NUMERIC_CELL = re.compile(r"[（(]?[+-]?[￥¥]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)\s*"
                           r"(?:%|‰|千元|万元|亿元|元|人|股|倍)?[)）]?")


def expand_bm25_query(query: str) -> str:
    additions = []
    for aliases, captions in _ACCOUNT_CAPTIONS:
        if any(alias in query for alias in aliases):
            additions.extend(term for term in captions if term not in query and term not in additions)
    additions.extend(term for term in narrative_terms(query) if term not in query.casefold())
    return " ".join([query, *additions])


def classify_table_rows(rows) -> str:
    """Keep sparse financial schedules as data; move text-heavy grids without numeric columns."""
    data_cells = []
    for row in rows:
        cells = [unicodedata.normalize("NFKC", str(value or "")).strip() for value in row]
        nonempty = [cell for cell in cells if cell]
        if not nonempty:
            continue
        # Serial numbers in the first column are common in resolutions and audit grids.
        data_cells.extend(cell for index, cell in enumerate(cells) if cell and
                          not (index == 0 and re.fullmatch(r"\d{1,3}[.、]?", cell)))
    if not data_cells:
        return "data"
    long_prose = [cell for cell in data_cells if len(cell) >= 30 and re.search(r"[\u4e00-\u9fff]", cell)]
    numeric = sum(bool(_NUMERIC_CELL.fullmatch(cell)) for cell in data_cells)
    if long_prose and numeric <= len(data_cells) * .08 and sum(map(len, long_prose)) >= .55 * sum(map(len, data_cells)):
        return "narrative"
    return "data"


def is_table_chunk(chunk: dict) -> bool:
    kind = chunk.get("table_kind")
    if kind in ("narrative", "data"):
        return kind == "data"
    structured = (bool(chunk.get("has_table")) or chunk.get("chunk_type") in ("table", "table_fact")
                  or chunk.get("kind") in ("table_rows", "table") or is_native_evidence(chunk))
    if not structured:
        return False
    # Old indexes can contain the same printed grid without the new classification.
    lines = (s.strip() for s in chunk.get("text", "").splitlines())
    rows = [line[1:-1].split("|") for line in lines if line.startswith("|") and line.endswith("|")
            and not re.fullmatch(r"[| :\-]+", line)]
    return classify_table_rows(rows) != "narrative"


def _policy_prose_rows(rows):
    """Mark explicit policy text and pages bounded by printed headings in the same PDF.

    A partial legacy corpus may omit headings or page identities. In that case
    rely on the printed clause itself, without guessing the end of the section.
    """
    marked = set()
    markers = defaultdict(set)
    locations = []
    for index, chunk in enumerate(rows):
        lines = ["".join(line.split()) for line in chunk.get("text", "").splitlines()]
        begins = any(_POLICY_HEADING.fullmatch(line) for line in lines)
        ends = any(_POLICY_END.fullmatch(line) for line in lines)
        if not ends and (begins or any(_POLICY_CLAUSE.fullmatch(line) for line in lines)):
            marked.add(index)
        doc = chunk.get("doc_id") or chunk.get("source")
        pages = chunk.get("pages")
        if not doc or not isinstance(pages, (list, tuple)) or len(pages) != 1 or not isinstance(pages[0], int):
            continue
        page = pages[0]
        locations.append((index, doc, page))
        if begins or ends:
            markers[doc].add((page, ends))

    spans = defaultdict(list)
    for doc, events in markers.items():
        start = None
        for page, ends in sorted(events):
            if ends:
                if start is not None:
                    spans[doc].append((start, page))
                start = None
            elif start is None:
                start = page
    marked.update(index for index, doc, page in locations if any(
        start < page < end for start, end in spans.get(doc, ())))
    return sorted(marked)


_ROW_NUMBER = re.compile(r"^(?:(?:[一二三四五六七八九十百0-9]+[、.]|\([一二三四五六七八九十0-9]+\))\s*)+")
_CHANGE_COLUMN = re.compile(r"(?:变动|变化|增减|差异)(?:原因|说明)")
_CAUSAL_QUESTION = re.compile(r"为何|为什么|原因|何以|缘由|归因|所致|哪.*(?:增加|减少)")


def _printed_row_labels(chunk):
    """Index printed first-column captions independently of mentions in notes or other columns."""
    labels = set()
    explanation = False
    for line in chunk.get("text", "").splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|") if cell.strip()]
        if not cells:
            continue
        explanation |= any(len(cell) <= 12 and _CHANGE_COLUMN.search(cell) is not None for cell in cells)
        if len(cells) > 1 and not any(_NUMERIC_CELL.fullmatch(cell) for cell in cells[1:]):
            continue
        # Printed units and accounting sign conventions are annotations to the row caption.
        label = unicodedata.normalize("NFKC", cells[0]).replace(" ", "")
        label = _ROW_NUMBER.sub("", label).removeprefix("其中:").removeprefix("加:").removeprefix("减:")
        label = re.sub(r"\([^()]*\)$", "", label)
        if re.fullmatch(r"[\u3400-\u9fff]{3,32}", label):
            labels.add(label)
    return labels, explanation


class _PostingBM25(BM25Okapi):
    """Compute the same Okapi scores without probing every document for each term."""

    def __init__(self, corpus):
        super().__init__(corpus)
        groups = defaultdict(lambda: ([], []))
        for row, terms in enumerate(self.doc_freqs):
            for term, count in terms.items():
                rows, counts = groups[term]
                rows.append(row)
                counts.append(count)
        doc_lengths = np.asarray(self.doc_len)
        length_factor = self.k1 * (1 - self.b + self.b * doc_lengths / self.avgdl)
        self._postings = {}
        for term, (rows, counts) in groups.items():
            positions = np.asarray(rows, dtype=np.intp)
            frequency = np.asarray(counts)
            contribution = (self.idf.get(term) or 0) * (
                frequency * (self.k1 + 1) / (frequency + length_factor[positions]))
            self._postings[term] = positions, contribution

    def get_scores(self, query):
        scores = np.zeros(self.corpus_size)
        for term in query:
            if term in self._postings:
                positions, contribution = self._postings[term]
                scores[positions] += contribution
        return scores


class _ChannelBM25(_PostingBM25):
    def _calc_idf(self, document_frequencies):
        # Positive BM25 IDF keeps matching terms in a small lane meaningful,
        # even when the lane consists of just one table.
        self.idf = {
            term: log1p((self.corpus_size - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequencies.items()
        }


class BM25Store:
    """保存 BM25 语料、分词结果，并提供关键词检索。"""

    def __init__(
        self,
        chunks: list[dict],
        tokenized_corpus: list[list[str]],
        tokenizer: TokenizerName = "jieba",
        include_source: bool = False,
    ):
        """初始化 BM25 索引对象。"""
        if len(chunks) != len(tokenized_corpus):
            raise ValueError("chunks 和 tokenized_corpus 数量必须一致")
        self.chunks = chunks
        self.tokenized_corpus = tokenized_corpus
        self.tokenizer = tokenizer
        self.include_source = include_source
        self.bm25 = _PostingBM25(tokenized_corpus) if chunks else None
        self._table_rows = []
        self._policy_rows: list[int] = []
        self._channels: dict[bool, tuple[list[dict], BM25Okapi] | None] = {}
        self._channel_lock = Lock()

    @classmethod
    def from_chunks(
        cls,
        chunks: Iterable[dict],
        tokenizer: TokenizerName = "jieba",
        include_source: bool = False,
    ) -> "BM25Store":
        """从 chunk 元数据构建 BM25 检索器。"""
        validate_tokenizer_name(tokenizer)
        rows = [chunk for chunk in chunks if chunk.get("text", "").strip()]
        tokenized = [
            tokenize_for_search(chunk_search_text(chunk, include_source=include_source), tokenizer=tokenizer)
            for chunk in rows
        ]
        return cls(rows, tokenized, tokenizer=tokenizer, include_source=include_source)

    def save(self, path: Path) -> None:
        """把 BM25 语料和分词结果保存到磁盘。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "chunks": self.chunks,
            "tokenized_corpus": self.tokenized_corpus,
            "tokenizer": self.tokenizer,
            "include_source": self.include_source,
        }
        with path.open("wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path: Path) -> "BM25Store":
        """从磁盘读取 BM25 索引。"""
        with path.open("rb") as f:
            payload = pickle.load(f)
        return cls(
            payload["chunks"],
            payload["tokenized_corpus"],
            tokenizer=payload.get("tokenizer", "jieba"),
            include_source=payload.get("include_source", False),
        )

    def build_info(self) -> BM25BuildInfo:
        """生成 BM25 索引的登记信息。"""
        token_count = sum(len(tokens) for tokens in self.tokenized_corpus)
        return BM25BuildInfo(
            chunk_count=len(self.chunks),
            token_count=token_count,
            tokenizer=self.tokenizer,
            include_source=self.include_source,
        )

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """执行 BM25 检索并返回排序后的 chunk。"""
        if not self.chunks:
            return []
        query_tokens = tokenize_for_search(query, tokenizer=self.tokenizer)
        if not query_tokens:
            return []
        scores = np.asarray(self.bm25.get_scores(query_tokens), dtype="float32")
        top_k = max(0, min(top_k, len(scores)))
        if top_k == 0:
            return []
        indices = np.argsort(scores)[::-1][:top_k]
        return [
            SearchResult(score=float(scores[idx]), rank=rank, chunk=self.chunks[int(idx)])
            for rank, idx in enumerate(indices, start=1)
        ]


    def search_prose(self, query: str, top_k: int = 5, *, allowed_doc_ids: set[str] | None = None) -> list[SearchResult]:
        return self._search_channel(query, top_k, allowed_doc_ids, table=False)

    def search_tables(self, query: str, top_k: int = 5, *, allowed_doc_ids: set[str] | None = None) -> list[SearchResult]:
        return self._search_channel(query, top_k, allowed_doc_ids, table=True)

    def _search_channel(self, query, top_k, allowed_doc_ids, *, table):
        if top_k <= 0 or allowed_doc_ids == set():
            return []
        tokens = list(dict.fromkeys(tokenize_for_search(query, tokenizer=self.tokenizer)))
        if not tokens:
            return []
        if table not in self._channels:
            with self._channel_lock:
                if table not in self._channels:
                    self._prepare_channel(table)
        channel = self._channels[table]
        if channel is None:
            return []
        rows, bm25 = channel
        scores = np.asarray(bm25.get_scores(tokens), dtype="float32")
        if table:
            # A caption that matches the question points to a row of the printed
            # schedule. The same term in a column header or the narrative preamble does not.
            focus = re.sub(r"[（(]不含[^（）()]*[）)]", "", query).replace(" ", "")
            asks_cause = bool(_CAUSAL_QUESTION.search(query))
            for i, (labels, explanation) in enumerate(self._table_rows):
                if any(label in focus for label in labels):
                    scores[i] *= 2.0 if asks_cause and explanation else 1.5
        elif not _POLICY_QUERY.search(query):
            scores[self._policy_rows] *= 0.55
            if "报告期内公司从事的主要业务" in query:
                for i, row in enumerate(rows):
                    if allowed_doc_ids is not None and row.get("doc_id") not in allowed_doc_ids:
                        continue
                    body = "".join(row.get("text", "").split()).casefold()
                    if any(term in body for term in ("报告期内公司从事的主要业务", "主要從事", "主要从事",
                                                      "principalactivities", "principallyengaged")):
                        scores[i] += 12
                    if "报告期内公司从事的主要业务" in body and "主要从事" in body:
                        scores[i] += 12
        results, seen = [], set()
        for idx in np.argsort(scores)[::-1]:
            chunk = rows[idx]
            if allowed_doc_ids is not None and chunk.get("doc_id") not in allowed_doc_ids:
                continue
            if table and scores[idx] <= 0:
                break
            key = chunk.get("chunk_id")
            if key in seen:
                continue
            if key:
                seen.add(key)
            results.append(SearchResult(float(scores[idx]), len(results) + 1, chunk))
            if len(results) == top_k:
                break
        return results

    def _prepare_channel(self, table):
        selected = [(chunk, terms) for chunk, terms in zip(self.chunks, self.tokenized_corpus, strict=True)
                    if is_table_chunk(chunk) == table]
        rows = [chunk for chunk, _ in selected]
        if table:
            self._table_rows = [_printed_row_labels(chunk) for chunk in rows]
        else:
            self._policy_rows = _policy_prose_rows(rows)
        corpus = [terms for _, terms in selected]
        self._channels[table] = (rows, _ChannelBM25(corpus)) if any(corpus) else None


def chunk_search_text(chunk: dict, include_source: bool = False) -> str:
    """组合一个 chunk 中适合 BM25 检索的文本字段。"""
    if isinstance(chunk.get("bm25_text"), str) and chunk["bm25_text"].strip():
        text = chunk["bm25_text"]
        if chunk.get("table_kind"):
            # Preserve printed column positions in the evidence, not in the BM25 length norm.
            text = "\n".join(" ".join(cell.strip() for cell in line.split("|") if cell.strip())
                             if line.startswith("|") else line for line in text.splitlines()
                             if not re.fullmatch(r"[| :\-]+", line))
        return str(chunk.get("source") or "") + "\n" + text if include_source else text
    metadata = chunk.get("metadata") or {}
    parts = [
        str(metadata.get("title") or ""),
        str(chunk.get("text") or ""),
    ]
    if include_source:
        parts.insert(0, str(chunk.get("source") or ""))
    return "\n".join(part for part in parts if part.strip())


def tokenize_for_search(text: str, tokenizer: TokenizerName = "jieba") -> list[str]:
    """按 Chatchat 思路使用 jieba 搜索分词。"""
    if tokenizer == "jieba":
        try:
            import jieba
        except ImportError as exc:
            raise RuntimeError("未安装 jieba，请先运行 `pip install jieba`。") from exc
        return [token.strip().lower() for token in jieba.lcut_for_search(text) if token.strip()]
    if tokenizer == "fallback":
        return fallback_tokenize(text)
    raise ValueError(f"不支持的 tokenizer：{tokenizer}")


def validate_tokenizer_name(tokenizer: TokenizerName) -> None:
    """检查分词器名称和依赖是否可用。"""
    if tokenizer == "jieba":
        try:
            import jieba  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("未安装 jieba，请先运行 `pip install jieba`。") from exc
        return
    if tokenizer == "fallback":
        return
    raise ValueError(f"不支持的 tokenizer：{tokenizer}")


def fallback_tokenize(text: str) -> list[str]:
    """显式选择 fallback 时，用字符 ngram 处理中文关键词。"""
    tokens: list[str] = []
    for token in MIXED_TOKEN_RE.findall(text.lower()):
        token = token.strip()
        if not token:
            continue
        tokens.append(token)
        if CHINESE_RE.match(token):
            tokens.extend(_ngrams(token, 2))
            tokens.extend(_ngrams(token, 3))
    return tokens


def _ngrams(text: str, n: int) -> list[str]:
    """生成中文短语 ngram，提升未分词环境下的关键词命中率。"""
    if len(text) <= n:
        return []
    return [text[i : i + n] for i in range(len(text) - n + 1)]
