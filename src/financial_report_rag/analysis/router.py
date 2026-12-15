"""Conservative annual financial analysis intent."""
import re

from ..data.company_identity import CompanyDirectory, normalize_name
from ..facts.fact_executor import _time_context
from ..facts.query_plan import ALL_COVERED, _cutoff, _recognized_periods, _NON_ANNUAL, document_rows
from ..retrieval.evidence import _query_statement_scope
from ..retrieval.query_rewrite import correct_financial_typos
from .schema import AnalysisRequest
from .templates import dupont_roe, peer_comparison
from .templates.profitability_cashflow import TEMPLATE_ID

_PROFIT = re.compile("盈利|利润|赚钱|毛利|净利")
_CASH = re.compile("现金流|经营现金|回款|现金含量|含金量|净现比|营运资本|现金质量")
_INTENT = re.compile("分析|诊断|评估|评价|质量|背离|匹配|含金量|如何|怎么样|咋样|看看|解读|趋势|能力")
_RECENT = re.compile(r"(?:最近|近|过去)\s*([一二两三四五六七八九十]|\d{1,2})\s*年")
_PEER = re.compile(r"横向(?:财务)?(?:对比|比较|分析)|对标|(?:综合(?:财务)?|财务(?:综合)?|同行)(?:对比|比较)"
                   r"|对比矩阵")
_ALL = re.compile(r"(?:库内|三家|3家|所有覆盖|全部覆盖|已覆盖)(?:的)?(?:车企|公司)")
_DUPONT = re.compile(r"杜邦|权益乘数|roe\s*(?:的)?(?:变化|变动)?\s*(?:拆解|分解|拆分|归因)|(?:拆解|分解|拆分)\s*roe|roe.*(?:驱动|贡献)")
_RESEARCH_TOPICS = re.compile(
    r"盈利|研发投入|现金流|营运|偿债|杜邦|成长|规模|杠杆|效率|结构|质量")
_TOPIC_MODIFIERS = re.compile(r"核心|主要|整体|全面|能力|[各多]?维度")
# Only accept a complete issuer list. Unknown names and individual metric requests
# must not silently turn into a panel for the subset we could resolve.
_PANEL_WORDS = re.compile(
    r"请|帮我|看看|做|进行|一下|一个|一份|给我|对比?|把|将|和|与|及|跟|vs|的|在|从|到|至|年(?:度|报)?|最近|过去|近|"
    r"合并|报表|口径|财务|综合|指标|表现|情况|分析|比较|矩阵|同行|多公司|横向|全方位|之间|分别|怎么样|如何|如下|"
    r"[一二两三四五六七八九十]|[\d\s、,。?!:()—–~/-]")


def _panel_companies(text, directory, peer):
    owner = _PEER.sub(" ", text) if peer else re.sub(
        r"杜邦|权益乘数|roe|拆解|分解|拆分|变化|变动|驱动|贡献|归因|归母|净利率|总资产|周转率|杠杆|"
        r"三因素|体系|模型|为什么|主要|哪个|因素|影响|导致|来自|净资产收益率", " ", text)
    all_covered = peer and bool(_ALL.search(owner))
    if all_covered:
        owner = _ALL.sub(" ", owner)
    # Separate a topic directly following an alias, but check the original residue below.
    subjects = _TOPIC_MODIFIERS.sub(" ", _RESEARCH_TOPICS.sub(" ", owner))
    match = directory.match_query(re.sub(
        r"进行|做|横向|综合|财务|过去|分析|最近|近|从|跟|之间|用|如何|怎么样", " ", subjects))
    expected = "unknown" if all_covered else "multiple" if peer else "unique"
    if match.status != expected:
        return None
    aliases = {a for c in match.companies for a in directory.aliases_for(c)}
    for alias in sorted(aliases, key=len, reverse=True):
        owner = owner.replace(alias, " ")
    # R&D investment alone is a lookup, even with a comparison verb.
    if peer and set(_RESEARCH_TOPICS.findall(owner)) == {"研发投入"}:
        return None
    owner = _TOPIC_MODIFIERS.sub(" ", _RESEARCH_TOPICS.sub(" ", owner))
    if not peer:
        owner = re.sub("是|由|还|或|呢|看|用|中|法", "", owner)
    if re.search(r"\d{5,}", owner) or _PANEL_WORDS.sub("", owner):
        return None
    return (ALL_COVERED,) if all_covered else match.companies


def _quality_companies(text, directory):
    owner = re.sub("过去|分析|诊断|评估|评价|含金量|经营活动|经营", " ", _CASH.sub(" ", _PROFIT.sub(" ", text)))
    match = directory.match_query(owner)
    if match.status != "unique":
        return None
    for alias in sorted(directory.aliases_for(match.companies[0]), key=len, reverse=True):
        owner = owner.replace(alias, " @ ")
    # A second unregistered issuer must not silently disappear from a joint request.
    residue = re.sub(r"母公司|经营活动|经营|能力|质量|匹配|表现|归因|变动|背离|情况|最近|近", " ", owner)
    if re.search(r"公司|集团|@\s*[与和及、]\s*[a-z\u4e00-\u9fff]{2,}|[a-z\u4e00-\u9fff]{2,}[与和、]\s*@", residue):
        return None
    return match.companies


def route_analysis_query(query, documents, *, as_of_date=None, kb_version=None,
                         execution_mode="calc_plus_evidence", retrieval_mode="bm25"):
    text = normalize_name(query)
    if _NON_ANNUAL.search(text) or re.search("多少|几元|哪家|预测", text):
        return None
    scope = _query_statement_scope(text)
    if scope == "both":
        return None
    quality = (_PROFIT.search(text) and _CASH.search(text) and _INTENT.search(text)
               and not re.search("对比|多家公司|同行", text))
    peer = bool(_PEER.search(text))
    dupont = bool(_DUPONT.search(text))
    if not (quality or peer or dupont):
        return None
    directory = CompanyDirectory(document_rows(documents))
    template = TEMPLATE_ID
    companies = _quality_companies(text, directory) if quality else None
    try:
        text, cutoff = _cutoff(re.sub(r"as_of_date\s*[=:]\s*", "截至", text), as_of_date)
        if re.search(r"截至|截止|as_of_date", text):
            return None
        if not companies and (peer or dupont):
            companies = _panel_companies(text, directory, peer)
            template = peer_comparison.TEMPLATE_ID if peer else dupont_roe.TEMPLATE_ID
            execution_mode = "calc_only"
        if not companies:
            return None
        if template != TEMPLATE_ID:
            # Normalize spaces in short years only after removing the disclosure cutoff.
            text = re.sub(r"(?<!\d)(\d{2})\s+(?=年)", r"\1", text)
            text = re.sub(r"(?<=\d)\s+([-—–~至到、,])", r"\1", text)
        recent = _RECENT.search(text)
        text = _RECENT.sub(" ", text)
        text = re.sub(r"(?<!\d)(\d{2})(?=\s*[-—–~至到、,]\s*\d{2,4})", r"20\1", text)
        text = re.sub(r"(?<=\d)([-—–~至到、,])\s*(\d{2})(?!\d)", r"\g<1>20\2", text)
        text, _ = correct_financial_typos(text)
        years = _recognized_periods(text)
        years.update(int(y) for y in re.findall(r"(?<!\d)(20\d{2})(?!\d)", text))
        if recent:
            if years:
                return None
            n = recent[1].replace("两", "二")
            count = int(n) if n.isdigit() else "一二三四五六七八九十".index(n) + 1
            docs, governance = _time_context(documents, cutoff, None)
            available = [int(d["report_period"]["end"][:4]) for k, d in docs.items()
                         if k in governance["active_doc_ids"]
                         and (companies == (ALL_COVERED,) or d["companies"][0] in companies)
                         and ((d.get("report_period") or {}).get("end") or "").endswith("-12-31")]
            if not available or not 1 <= count <= 30:
                return None
            years = set(range(max(available) - count + 1, max(available) + 1))
    except ValueError:
        return None
    return AnalysisRequest(template, companies, tuple(sorted(years)) or None,
                           "parent" if scope == "parent_explicit" else "consolidated",
                           cutoff, kb_version, execution_mode, retrieval_mode)
