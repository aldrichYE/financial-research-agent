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


_NET_CASH = "经营活动产生的现金流量净额"
_WORKING_CAPITAL = re.compile("存货的减少|经营性应收|经营性应付")
_ADJUSTMENT = re.compile(
    rf"^[|]*(?:加[：:])?(?:{_WORKING_CAPITAL.pattern}"
    r"|递延所得税|固定资产折旧|资产减值|信用减值|"
    rf"无形资产摊销|财务费用|投资损失|使用权资产折旧|长期待摊费用摊销|{_NET_CASH})"
)
_NEXT_SECTION = re.compile(
    r"不涉及现金(?:收支)?的重大投资|现金[及和]现金等价物净变动|"
    r"^[|]*(?:附注)?(?:[（(][一二三四五六七八九十百\d]+[）)][.．]?|[一二三四五六七八九十百\d]+[、.．])"
    r"(?!现金流量表补充资料|将净利润)[\u4e00-\u9fff]", re.M
)


def _note_lines(chunk):
    return "\n".join("".join(line.split()) for line in chunk["text"].splitlines())


def _cashflow_notes(chunks, start):
    """Read one reconciliation in document order, including split text/table extraction."""
    anchor = chunks[start]
    yield anchor
    page = anchor["pages"][0]
    text = _compact(anchor).split(NOTE, 1)[1]
    if _NET_CASH in text:
        # A prose summary can precede the actual detail table on the same page.
        if not _WORKING_CAPITAL.search(text) and start + 1 < len(chunks):
            detail = chunks[start + 1]
            if (detail.get("chunk_type") == "table" and detail["pages"] == anchor["pages"]
                    and NOTE in _compact(detail) and _WORKING_CAPITAL.search(_compact(detail))):
                yield detail
        return
    if _NEXT_SECTION.search(_note_lines(anchor).partition(NOTE)[2]):
        return

    context = anchor.get("table_context")
    for i in range(start + 1, min(start + 4, len(chunks))):
        chunk = chunks[i]
        if not all(page <= p <= page + 2 for p in chunk["pages"]):
            break
        # Page prose may be emitted before a merged table spanning both pages.
        if context and chunk.get("chunk_type") == "text" and i + 1 < len(chunks):
            following = chunks[i + 1]
            if (following.get("table_context") == context and page in following["pages"]
                    and chunk["pages"][0] > page and chunk["pages"][0] in following["pages"]):
                continue
        lines = _note_lines(chunk)
        body = _NEXT_SECTION.split(lines, 1)[0]
        if not any(_ADJUSTMENT.match(line) and "。" not in line for line in body.splitlines()):
            break
        yield chunk
        if _NET_CASH in body.replace("\n", "") or body != lines:
            break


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


_PROFIT_ITEM = re.compile(
    r"营业总?收入|营业成本|主营业务(?:收入|成本|利润)|营收|毛利率?|净利润|营业利润|利润总额"
    r"|财务费用|销售费用|管理费用|(?:收入|利润)(?=亏损|同比|增长|下降)|盈利能力"
)
_CHANGE = re.compile(r"同比|增幅|降幅|较上年|变动|增长|增加|减少|下降|下滑|提升|改善|上升|降低|向好|保持")
CAUSE_PATTERN = re.compile(
    _CAUSE.pattern + r"|导致|带动|得益于|受益于|凭借|依托于|拉动|受.{1,32}影响|公司因|原因(?:说明)?"
)
_SUMMARY = re.compile("主要会计数据|财务指标|经营情况|经营概述")
_UNRELATED = re.compile(r"研发人员|占营业收入|非主营|现金流|现金净流量|乡村振兴|详见|行业利润")


def _profit_score(chunk):
    # Only score text visible to the narrator. Keep table rows and sentences separate.
    text = chunk["text"][:1800]
    text = re.sub(r"□\s*适用\s*[√☑\uf052]\s*不适用", "不适用", text)
    best = 0
    for line in re.split(r"[。；;]|不适用|\n(?= *\|)", text):
        line = "".join(line.split()).replace("|", "")
        for item in _PROFIT_ITEM.finditer(line):
            nearby = line[max(0, item.start() - 120):item.end() + 80]
            if _UNRELATED.search(nearby) or not _CHANGE.search(nearby):
                continue
            if CAUSE_PATTERN.search(nearby) and not re.search(r"原因(?:说明)?[：:]?$", nearby):
                score = 3 if item.group() in TOPICS["profitability"] else 2
                best = max(best, 1 if item.group().endswith("费用") else score)
    return best


def _profit_evidence(chunks, discussion, search):
    hits = search("营业收入 营业成本 毛利率 变动原因 收入和成本分析 盈利能力")
    hits |= search("利润表 净利润 归属于上市公司股东的净利润 变动原因 主要系")
    discussion_ids = {c["chunk_id"] for c in discussion}
    start = min((c["pages"][0] for c in discussion), default=None)
    # Summary headings and their explanations can be split across chunks.
    summary_pages = {page for c in chunks if (start is None or c["pages"][0] < start)
                     and _SUMMARY.search(_compact(c)) for page in c["pages"]}
    candidates = []
    for chunk in chunks:
        front = start is None or chunk["pages"][0] < start
        if front:
            if not summary_pages.intersection(chunk["pages"]):
                continue
        elif chunk["chunk_id"] not in discussion_ids:
            continue
        score = _profit_score(chunk)
        if score:
            clean = not re.search("现金流量净额|研发人员|乡村振兴", _compact(chunk))
            candidates.append((score, clean, bool(hits.intersection(chunk["pages"])), chunk, front))
    candidates.sort(key=lambda row: row[:3], reverse=True)
    # Use expense explanations only when no direct operating/profit driver is disclosed.
    for index, (score, _, _, chunk, front) in enumerate(candidates):
        if score == 1 and index:
            break
        yield chunk, "财务摘要与经营情况" if front else "MD&A"


def collect_evidence(result, identity, documents, retrieval_mode):
    resolved = result.request_resolved
    directory = Path(identity["snapshot_dir"])
    config = RoutedRetrieverConfig(index_dir=str(directory), bm25_path=str(directory / "bm25.pkl"),
                                   retrieval_mode=retrieval_mode, rerank_mode="off")
    refs, calls, fallbacks = {}, 0, []
    profit_counts = {}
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
            start = next((i for i, c in enumerate(chunks) if NOTE in _compact(c)), None)
            if start is None or not hits.intersection(chunks[start]["pages"]):
                fallbacks.append(key)
            if start is not None:
                for note in _cashflow_notes(chunks, start):
                    add(note, "cashflow_wc", "现金流量表补充资料")
            for chunk, section in _profit_evidence(chunks, discussion, search):
                if profit_counts.get(year, 0) >= 3:
                    break
                add(chunk, "profitability", section)
                profit_counts[year] = profit_counts.get(year, 0) + 1

            topics = TOPICS["cashflow_wc"]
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
                add(chunk, "cashflow_wc", "MD&A")
    return list(refs.values()), dict(retrieval_calls=calls, exact_title_fallbacks=fallbacks, retrieval_mode=retrieval_mode)
