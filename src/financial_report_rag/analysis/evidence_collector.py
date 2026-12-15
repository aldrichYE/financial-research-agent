"""Annual-report evidence, collected inside the caller's snapshot lease."""
from contextlib import closing
from pathlib import Path
import re

from ..facts.answer_path import _CAUSE
from ..facts.query_plan import document_rows
from ..retrieval.parent_document import parse_pages
from ..retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig, RoutedRetrievalConfig

NOTE = "将净利润调节为经营活动现金流量"
TOPICS = {
    "profitability": ("营业收入", "营业成本", "毛利率", "净利润"),
    "cashflow_wc": ("经营活动现金流量净额", "应收", "存货", "应付"),
}


def _compact(chunk):
    return "".join(chunk["text"].split())


def _discussion(chunks):
    """Locate actual section headings, skipping the table of contents."""
    starts, ends = [], []
    for chunk in chunks:
        text = _compact(chunk)
        if re.search("第[一二三四五六七八九十]+节管理层讨论与分析", text):
            starts.append(chunk["pages"][0])
        if re.search("第[一二三四五六七八九十]+节公司治理", text):
            ends.append(chunk["pages"][0])
    if not starts:
        # Short reports may have only an unnumbered heading and no next section.
        return [c for c in chunks if "管理层讨论与分析" in
                {"".join(line.split()) for line in c["text"].splitlines()}]
    start = max(starts)
    end = min((page for page in ends if page > start), default=start)
    return [c for c in chunks if start <= c["pages"][0] < end]


def collect_evidence(result, identity, documents, retrieval_mode):
    resolved = result.request_resolved
    directory = Path(identity["snapshot_dir"])
    config = RoutedRetrieverConfig(index_dir=str(directory), bm25_path=str(directory / "bm25.pkl"),
                                   retrieval_mode=retrieval_mode, rerank_mode="off")
    refs, calls, fallbacks = {}, 0, []
    with closing(RoutedRetriever(config, RoutedRetrievalConfig(fact_top_k=18))) as reader:
        for doc in document_rows(documents):
            key = doc["doc_id"]
            if key not in resolved["allowed_doc_ids"] or doc["companies"] != [resolved["company"]]:
                continue
            year = int(doc["report_period"]["end"][:4])
            if year not in resolved["periods"]:
                continue
            chunks = [c for c in reader.metadata if c["doc_id"] == key and c.get("pages")]
            discussion = _discussion(chunks)

            def search(query):
                nonlocal calls
                calls += 1
                hits = reader.retrieve(query, allowed_doc_ids={key}, as_of_date=result.as_of_date)
                return {p for h in hits.results if h.chunk.get("doc_id") == key for p in h.chunk["pages"]}

            def add(chunk, dimension, section):
                chunk_key = (key, chunk["chunk_id"])
                if chunk_key in refs:
                    refs[chunk_key]["dimensions"].append(dimension)
                    return
                number = len(result.references) + len(refs) + 1
                pages = parse_pages(chunk["pages"])
                source = doc.get("stored_pdf") or doc.get("source") or chunk["source"]
                refs[chunk_key] = dict(
                    ref_id=f"资料{number}", ref=number, doc_id=key, period=year,
                    company=resolved["company"], source=Path(source).name,
                    pages=pages, physical_page=pages[0], chunk_id=chunk["chunk_id"],
                    dimensions=[dimension], section=section, text=chunk["text"],
                )

            hits = search("现金流量表补充资料 " + NOTE)
            note = next((c for c in chunks if hits.intersection(c["pages"]) and NOTE in _compact(c)), None)
            if note is None:
                # Table-channel pruning can hide the exact title. Stay in the same registered PDF.
                fallbacks.append(key)
                note = next((c for c in chunks if NOTE in _compact(c)), None)
            if note:
                add(note, "cashflow_wc", "现金流量表补充资料")
            for dimension, topics in TOPICS.items():
                hits = search("管理层讨论与分析 " + " ".join(topics) + " 变动原因 主要系")
                candidates = []
                for chunk in discussion:
                    if not hits.intersection(chunk["pages"]):
                        continue
                    text = _compact(chunk).replace("产生的", "")
                    count = sum(term in text for term in topics)
                    if count:
                        candidates.append((bool(_CAUSE.search(text)), count, chunk))
                candidates.sort(key=lambda row: row[:2], reverse=True)
                for _, _, chunk in candidates[:2]:
                    add(chunk, dimension, "MD&A")
    return list(refs.values()), dict(retrieval_calls=calls, exact_title_fallbacks=fallbacks, retrieval_mode=retrieval_mode)
