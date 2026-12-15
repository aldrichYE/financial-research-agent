"""Conservative annual single-issuer analysis intent."""
import re

from ..data.company_identity import CompanyDirectory, normalize_name
from ..facts.fact_executor import _time_context
from ..facts.query_plan import _cutoff, _recognized_periods, _NON_ANNUAL, document_rows
from ..retrieval.evidence import _query_statement_scope
from ..retrieval.query_rewrite import correct_financial_typos
from .schema import AnalysisRequest
from .templates.profitability_cashflow import TEMPLATE_ID

_PROFIT = re.compile("盈利|利润|赚钱|毛利|净利")
_CASH = re.compile("现金流|经营现金|回款|现金含量|含金量|净现比|营运资本|现金质量")
_INTENT = re.compile("分析|诊断|评估|评价|质量|背离|匹配|含金量|如何|怎么样|咋样|看看|解读|趋势|能力")
_RECENT = re.compile(r"(?:最近|近|过去)([一二两三四五六七八九十]|\d{1,2})年")


def route_analysis_query(query, documents, *, as_of_date=None, kb_version=None,
                         execution_mode="calc_plus_evidence", retrieval_mode="bm25"):
    text = normalize_name(query)
    if not (_PROFIT.search(text) and _CASH.search(text) and _INTENT.search(text)):
        return None
    if _NON_ANNUAL.search(text) or re.search("多少|几元|对比|哪家|多家公司|同行|预测", text):
        return None
    scope = _query_statement_scope(text)
    if scope == "both":
        return None
    directory = CompanyDirectory(document_rows(documents))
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
    try:
        text, cutoff = _cutoff(re.sub(r"as_of_date\s*[=:]\s*", "截至", text), as_of_date)
        if re.search(r"截至|截止|as_of_date", text):
            return None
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
                         if k in governance["active_doc_ids"] and d["companies"] == list(match.companies)
                         and d["report_period"]["end"].endswith("-12-31")]
            if not available or not 1 <= count <= 30:
                return None
            years = set(range(max(available) - count + 1, max(available) + 1))
    except ValueError:
        return None
    return AnalysisRequest(TEMPLATE_ID, match.companies, tuple(sorted(years)) or None,
                           "parent" if scope == "parent_explicit" else "consolidated",
                           cutoff, kb_version, execution_mode, retrieval_mode)
