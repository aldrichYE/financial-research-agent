"""Deterministic financial query planning without widening the issuer scope."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone

from ..data.company_identity import CompanyDirectory
from ..facts.metric_registry import (
    AMOUNT_FILTER_RE as _AMOUNT,
    KNOWN_RATIOS as _KNOWN_RATIOS,
    MARKET_SCOPE_RE as _MARKET,
    METRIC_LABELS,
    RANK_INTENT_RE as _RANK,
)
from .bm25_store import _ACCOUNT_CAPTIONS, expand_bm25_query, narrative_terms
from .evidence import _report_routing, _report_year_mentions

# High-confidence financial & issuer typos. Never alters numbers, periods, or valid terms.
_TYPO_MAP = {
    "比雅迪": "比亚迪",
    "比亞迪": "比亚迪",
    "毕亚迪": "比亚迪",
    "上汽极团": "上汽集团",
    "长案汽车": "长安汽车",
    "净利闰": "净利润",
    "归母净利闰": "归母净利润",
    "营业收人": "营业收入",
    "营业务收入": "营业收入",
    "营业务成本": "营业成本",
    "营业城本": "营业成本",
    "现今流量": "现金流量",
    "现今流": "现金流",
    "现金流量净鹅": "现金流量净额",
    "资产总记": "资产总计",
    "总资惨": "总资产",
    "研发废用": "研发费用",
}
_TYPOS = re.compile("|".join(map(re.escape, sorted(_TYPO_MAP, key=len, reverse=True))))
_SHORT_YEAR = re.compile(r"(?<![0-9第近前])(2[0-9])年")


def correct_financial_typos(query: str) -> tuple[str, list[dict[str, str]]]:
    """Deterministically correct unambiguous financial typos and return an audit trail."""
    if not isinstance(query, str) or not query:
        return query, []
    applied: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def replace(match: re.Match[str]) -> str:
        wrong = match.group(0)
        right = _TYPO_MAP[wrong]
        pair = (wrong, right)
        if pair not in seen:
            seen.add(pair)
            applied.append({"from": wrong, "to": right})
        return right

    corrected = _TYPOS.sub(replace, query)

    def expand_year(match: re.Match[str]) -> str:
        wrong = match.group(0)
        right = f"20{match.group(1)}年"
        pair = (wrong, right)
        if pair not in seen:
            seen.add(pair)
            applied.append({"from": wrong, "to": right})
        return right

    return _SHORT_YEAR.sub(expand_year, corrected), applied


# Use unambiguous investor abbreviations here. The broader caption additions
# stay on the lexical side, where they cannot change the requested metric.
_CANONICAL = {
    "扣非归母净利润": "归属于上市公司股东的扣除非经常性损益的净利润",
    "扣非净利润": "归属于上市公司股东的扣除非经常性损益的净利润",
    "归母净利润": "归属于上市公司股东的净利润",
    "归母利润": "归属于上市公司股东的净利润",
    "营收": "营业收入",
    "经营性现金流": "经营活动产生的现金流量净额",
    "研发人数": "研发人员数量",
}
_ALIASES = re.compile("|".join(map(re.escape, sorted(_CANONICAL, key=len, reverse=True)))
                      + r"(?![率量])")
_EXPLANATION = re.compile(r"原因|为什么|为何|解释|驱动|有何影响")
_COMPOUND = re.compile(r"占比|构成|变化|变动|增减|同比")
_SPLIT = re.compile(r"[，,；;。？?]|(?:并|以及)(?:简要)?(?:说明|解释|分析|列出)|(?:及其|和)原因")


@dataclass(frozen=True)
class Subquery:
    purpose: str
    query: str
    company: str | None = None


_METRIC_NAMES = {label: label for label in (
    *METRIC_LABELS.values(), *_KNOWN_RATIOS,
    *(word for group in _ACCOUNT_CAPTIONS for part in group for word in part),
    "毛利率", "现金流", "现金流量", "利润总额", "投资收益", "员工人数",
)}
_METRIC_NAMES.update({**_CANONICAL, "总资产": "资产总计", "总负债": "负债合计"})
_METRIC_PATTERN = re.compile("|".join(map(re.escape, sorted(_METRIC_NAMES, key=lambda s: (-len(s), s)))))
_PERIOD_SUFFIX = re.compile(
    r"\s*(?:[Qq]\s*([1-4])(?!\d)|第?([一二三四1-4])季(?:度|报)?|([上下]半年|半年度|中报))"
)
_SCOPE_PATTERN = re.compile(r"(合并|母公司|单体)(?:报表|口径)?")
_OVERVIEW_TOPIC = re.compile(
    r"经营(?:和财务)?(?:情况|表现|状况|概况|概览)|财务(?:与经营)?(?:情况|表现|状况|概况|概览)"
    r"|整体表现|综合分析|全面分析|年报总结|核心亮点|主营业务.*?风险|业务[、和及与]+盈利[、和及与]+风险"
)
_GENERIC_OVERVIEW = re.compile(r"怎么样|表现如何|概况|概览|总结|分析一下|财报|年报")
_UNIVERSE = re.compile(
    r"(?:库内|本库|知识库(?:内)?|资料库(?:内)?)(?:(?:的)?(?:所有|全部|各家)?(?:车企|汽车企业|公司|企业))"
    r"|各家车企|所有车企|全部车企|(?P<count>三|3)家车企"
)
_NARROW = re.compile(
    r"原因|为什么|为何|解释|驱动|同比|环比|增速|增长|下降|差额|差值|差异|复合|占比|除以|比值|计算|明细"
)
_NOISE = re.compile(
    r"请问|帮我|我想|看一下|看看|查一下|查询|查查|给我|提供|想看|一下|如何|怎么样|有多少|多少"
    r"|是什么|有哪些|各自|分别|有何|年末|年底|期末|财报|年报|报表|财务|经营|业绩|业务|表现"
    r"|情况|状况|概览|概况|总结|分析|对比|比较|车企|汽车|公司|企业|行业|整体|全面|综合"
    r"|主营业务|盈利|风险|展望|挑战|亮点|报告|年度|口径|然后|还有|请|看|查|那|的|是|呢|吗|和|与|及"
    r"|\bvs\b|[\s？?，,。！!、；;：:\-—/（）()“”`「」]+", re.I
)
_ASPECTS = (
    ("broad_profitability", "营业收入 归属于上市公司股东的净利润 毛利率 盈利能力"),
    ("broad_cashflow_balance", "经营活动产生的现金流量净额 资产总计 负债合计 资产负债率"),
    ("broad_business_mda", "管理层讨论与分析 主营业务 分行业 分产品 研发投入 经营情况"),
    ("broad_risk_outlook", "可能面对的风险 未来发展 展望"),
)
_SCOPES = ("合并口径", "母公司口径")
_SLOT_LABELS = {"company": "公司", "year": "年份或报告期间", "metric_or_topic": "指标或分析主题"}


LATEST = re.compile(r"最新一年|最近一期|最新财报|本期(?!金额|发生额)")
CALENDAR = re.compile(r"今年|当年|去年|上年(?!同期|度|末)")
BUSINESS = re.compile(r"业务范围|業務範圍|(?<!registered )business scope", re.I)


def calendar_years(query, cutoff):
    year = int(str(cutoff)[:4]) if cutoff else datetime.now(timezone(timedelta(hours=8))).year
    changes = []
    # In a dated report comparison, 上年/当年 are anaphoric, not a request for today's year.
    anchored = any(_report_year_mentions(query))

    def expand(hit):
        if anchored and (hit[0] == "上年" and query[:hit.start()].endswith(("比", "较"))
                         or hit[0] == "当年" and not query[:hit.start()].endswith(("和", "与", "、"))):
            return hit[0]
        value = str(year - int(hit[0] in {"去年", "上年"})) + "年"
        changes.append({"from": hit[0], "to": value})
        return value
    return CALENDAR.sub(expand, query), changes


def implicit_subject(query):
    """Do not assign an unfamiliar issuer to a default company."""
    _, residue = extract_broad_slots(query)
    if _RANK.search(query) or _AMOUNT.search(query) or _MARKET.search(query) or _UNIVERSE.search(query):
        return False
    for word in sorted(narrative_terms(query), key=len, reverse=True):
        residue = re.sub(re.escape(word), "", residue, flags=re.I)
    residue = re.sub(r"其(?!他|中)|它|本公司|该公司|这份(?:财报|年报|报告)|这家(?:公司)?|我想看|想了解|有哪些|主要|那|收入结构|未来|发展|经营计划|风险因素|第[一二三四]个|都看看|未来的吧|^[1-4](?:和[1-4])?$", "", LATEST.sub("", residue))
    return bool(query.strip() and not broad_slot_residue(residue))


def valid_periods(documents, company):
    periods = {}
    for doc in documents:
        if doc.get("companies") != [company]:
            continue
        start, end = _registered_period(doc)
        if not start or not end:
            continue
        annual = (date.fromisoformat(end) - date.fromisoformat(start)).days >= 360
        marker = "" if annual else {"03-31": "Q1", "06-30": "上半年" if start.endswith("01-01") else "Q2",
                                   "09-30": "Q3", "12-31": "Q4"}.get(end[5:])
        if marker is not None:
            periods.setdefault(end[:4]+"年"+marker, []).append(doc["doc_id"])
    return periods


def pure_narrative(query):
    return bool(narrative_terms(query) and not (_METRIC_PATTERN.search(query) or _NARROW.search(query)
                or re.search(r"收入|利[润潤]|成本|金额|金額|多少|占比|比率|盈利|revenue|profit|margin|ratio|amount|cost", query, re.I)))


def extract_broad_slots(query: str) -> tuple[dict, str]:
    """Extract explicit slots and keep unrecognized words for caller-side guards."""
    query = unicodedata.normalize("NFKC", query)
    text = _METRIC_PATTERN.sub(" ", query)
    metrics = list(dict.fromkeys(_METRIC_NAMES[hit[0]] for hit in _METRIC_PATTERN.finditer(query)))
    # A beneficiary in a financial caption does not specify a statement scope.
    text = re.sub(r"归属于?母公司(?:普通股股东|所有者|股东)", " ", text)
    scopes = list(dict.fromkeys(_SCOPES[hit[1] != "合并"] for hit in _SCOPE_PATTERN.finditer(text)))
    text = _SCOPE_PATTERN.sub(" ", text)
    periods = []
    for hit in reversed(list(_report_year_mentions(text))):
        suffix = _PERIOD_SUFFIX.match(text, hit.end())
        end = suffix.end() if suffix else hit.end()
        periods.insert(0, f"{hit[1]}年" + (suffix[0].strip() if suffix else ""))
        text = text[:hit.start()] + " " + text[end:]
    topic = _OVERVIEW_TOPIC.search(text)
    return {"company": [], "year": list(dict.fromkeys(periods)), "scope": scopes, "metric": metrics,
            "broad_topic": "经营与财务表现" if topic else None}, text


def broad_slot_residue(text: str) -> str:
    return _NOISE.sub("", text)


def explicit_broad_universe(query: str) -> bool:
    """A whole-universe topic, with no unknown issuer or unrelated qualifier."""
    _, residue = extract_broad_slots(query)
    return bool((_UNIVERSE.search(residue) or _MARKET.search(residue))
                and not broad_slot_residue(_MARKET.sub("", _UNIVERSE.sub("", residue))))


def _active_documents(coverage):
    governance = coverage.get("governance") or {}
    active = set(governance.get("active_doc_ids", ())) if governance.get("enabled") else None
    return [doc for doc in coverage.get("documents", ())
            if (active is None or doc.get("doc_id") in active) and len(doc.get("companies", ())) == 1]


def _registered_period(doc):
    periods = doc.get("periods", ())
    return periods[0] if len(periods) == 1 else ("", "")


def _period_marker(suffix):
    if suffix is None:
        return ""
    if suffix[3]:
        return "下半年" if suffix[3] == "下半年" else "上半年"
    marker = suffix[1] or suffix[2]
    return f"Q{int(marker) if marker.isdigit() else '一二三四'.index(marker) + 1}"


def matches_broad_period(period: str, registered: str) -> bool:
    match = re.fullmatch(r"(20\d{2})(?:\s*年度?)?(.*)", period.strip())
    if not match or not registered.startswith(match[1]):
        return False
    suffix = _PERIOD_SUFFIX.fullmatch(match[2])
    report_marker = _period_marker(_PERIOD_SUFFIX.fullmatch(registered[5:]))
    if match[2].strip() and suffix is None and match[2].strip() not in {"末", "年底", "年末", "度"}:
        return False
    return _period_marker(suffix) == report_marker


def _period_documents(documents, periods):
    """Bind broad expansion to actual registered reports and their explicit periods."""
    by_period = {}
    for doc in documents:
        start, end = _registered_period(doc)
        if not start or not end or not end[:4].isdigit():
            continue
        year = int(end[:4])
        # Full fiscal years, including reports with non-calendar fiscal year ends.
        annual = (date.fromisoformat(end) - date.fromisoformat(start)).days >= 360
        for period in periods or [f"{year}年"]:
            if not period.startswith(f"{year}年"):
                continue
            marker = _period_marker(_PERIOD_SUFFIX.fullmatch(period[5:]))
            if not marker:
                matches = annual
            elif marker in {"上半年", "下半年"}:
                first_half = marker == "上半年"
                matches = start.endswith("-01-01" if first_half else "-07-01") and end.endswith(
                    "-06-30" if first_half else "-12-31")
            else:
                matches = (start[5:], end[5:]) == (
                    ("01-01", "03-31"), ("04-01", "06-30"), ("07-01", "09-30"), ("10-01", "12-31")
                )[int(marker[1]) - 1]
            if matches:
                by_period.setdefault(period, []).append(doc["doc_id"])
    if not periods and by_period:
        latest = max(by_period)
        return {latest: by_period[latest]}
    return by_period


def _clarification(slots, documents, companies, years, *, ambiguous=False):
    missing = ["company"]
    if not slots["year"] and not slots.get("pending_query"):
        missing.append("year")
    if not slots["metric"] and not slots["broad_topic"]:
        missing.append("metric_or_topic")
    labels = "、".join(_SLOT_LABELS[name] for name in missing)
    reason = f"公司名称匹配到多个发行人，请指定完整公司名称。还需确认：{labels}。" if ambiguous else f"问题缺少：{labels}。"
    scope = "与".join(slots["scope"])
    metrics = "、".join(slots["metric"])
    suggestions, alternatives = [], []
    for company in companies:
        docs = [doc for doc in documents if doc["companies"] == [company]]
        registered = sorted({end[:4] for doc in docs if (end := _registered_period(doc)[1])}, reverse=True)
        choices = slots["year"] or [f"{year}年" for year in registered] or [""]
        for period in choices:
            subject = f"{company}{period}{scope}"
            if period and not _period_documents(docs, [period]):
                continue
            if metrics:
                suggestions.append(f"{subject}{metrics}是多少？")
                if not scope:
                    alternatives.extend(f"{subject}{explicit}{metrics}是多少？" for explicit in _SCOPES)
            else:
                suggestions.append(f"分析{subject}的{slots['broad_topic'] or '整体经营情况'}")
                if not slots["broad_topic"]:
                    alternatives.extend([f"{subject}研发投入是多少？", f"{subject}营业收入是多少？"])
        if slots["year"] and registered and not _period_documents(docs, slots["year"]):
            subject = f"{company}{registered[0]}年{scope}"
            alternatives.append(f"{subject}{metrics}是多少？" if metrics else
                                f"分析{subject}的{slots['broad_topic'] or '整体经营情况'}")
    suggestions = list(dict.fromkeys(suggestions + alternatives))[:4]
    available = {"companies": companies, "years": years, "scopes": list(_SCOPES)}
    year_text = "、".join(f"{year}年" for year in years) or "当前未登记可确认的年份"
    reply = f"{companies[0]}{f' {years[-1]}年' if years and 'year' in missing else ''}"
    prompt = (f"{reason}\n\n当前知识库覆盖公司：{'、'.join(companies)}。报告年份：{year_text}。"
              f"可指定合并口径或母公司口径。开启多轮会话后，可直接回复缺少的细节，例如「{reply}」。")
    return {"needed": True, "code": "clarification_required", "reason": reason,
            "missing_slots": missing, "partial_slots": slots, "available_scope": available,
            "prompt": prompt, "suggested_queries": suggestions}


@dataclass(frozen=True)
class BroadQueryAnalysis:
    mode: str = "specific"
    clarification: dict | None = None
    subqueries: list[Subquery] = field(default_factory=list)
    assumed_defaults: list[str] = field(default_factory=list)
    follow_up_suggestions: list[str] = field(default_factory=list)
    coverage_note: str | None = None
    companies: list[str] = field(default_factory=list)
    company_doc_ids: dict[str, list[str]] = field(default_factory=dict)
    missing_coverage: list[str] = field(default_factory=list)
    report_periods: dict[str, list[str]] = field(default_factory=dict)

    def metadata(self):
        return {"mode": self.mode, "expanded_subqueries": [asdict(sub) for sub in self.subqueries],
                "assumed_defaults": self.assumed_defaults, "follow_up_suggestions": self.follow_up_suggestions,
                "coverage_note": self.coverage_note, "missing_coverage": self.missing_coverage,
                "report_periods": self.report_periods}


def analyze_broad_query(query: str, coverage: dict, *, question_type="auto") -> BroadQueryAnalysis:
    if not coverage.get("allow_context", True) and coverage.get("code") != "company_ambiguous":
        return BroadQueryAnalysis()
    query = unicodedata.normalize("NFKC", query)
    slots, residue = extract_broad_slots(query)
    documents = _active_documents(coverage)
    companies = sorted({doc["companies"][0] for doc in documents})
    matched = list(coverage.get("matched_companies", ()))
    ranking = bool(slots["metric"] and (_RANK.search(query) or _AMOUNT.search(query)
                                       or re.search(r"哪[一几]?家|筛选|筛出|排序|^[前]列", query)))
    universe = explicit_broad_universe(query)
    universe_mentioned = bool(_UNIVERSE.search(query) or _MARKET.search(query))
    if ranking:
        return BroadQueryAnalysis()
    if not matched and companies and not universe_mentioned:
        ambiguous = coverage.get("company_match_status") == "ambiguous"
        if ambiguous or implicit_subject(query) or narrative_terms(query) or (
                coverage.get("allow_context", True) and query.strip() and not broad_slot_residue(residue)):
            if narrative_terms(query) or LATEST.search(query) or re.search("收入结构|经营计划|展望", query):
                slots["broad_topic"] = next(iter(narrative_terms(query)), None)
                slots["pending_query"] = query if implicit_subject(query) else slots["broad_topic"] or "经营表现"
            years = sorted({int(end[:4]) for doc in documents for _, end in doc.get("periods", ())
                            if end and end[:4].isdigit()})
            return BroadQueryAnalysis("clarification_needed",
                                      clarification=_clarification(slots, documents, companies, years, ambiguous=ambiguous))
    if not coverage.get("allow_context", True):
        return BroadQueryAnalysis()
    if not matched and universe:
        if (hit := _UNIVERSE.search(query)) and hit["count"] and len(companies) != 3:
            return BroadQueryAnalysis()
        matched = companies
    if not matched or any(company not in companies for company in matched):
        return BroadQueryAnalysis()
    # Verify the remainder before expanding a known issuer alongside a possible
    # outside issuer, named subsidiary, or unrelated topic.
    directory = CompanyDirectory(documents)
    residue = re.sub("|".join(map(re.escape, sorted(
        {alias for company in matched for alias in directory.aliases_for(company)}, key=lambda s: (-len(s), s)
    ))) or r"(?!)", " ", residue.casefold())
    residue = _MARKET.sub("", _UNIVERSE.sub("", residue))
    overview = not broad_slot_residue(residue) and not (slots["metric"] and _NARROW.search(query)) and (
        slots["broad_topic"] or not slots["metric"] and _GENERIC_OVERVIEW.search(query))
    if not overview and (len(matched) != 1 or not slots["metric"] or _NARROW.search(query)
                         or broad_slot_residue(residue) or _GENERIC_OVERVIEW.search(query)
                         or question_type == "summary"):
        return BroadQueryAnalysis()
    periods = slots["year"]
    scopes = slots["scope"]
    defaults = []
    if not periods:
        defaults.append("未指定年份，默认优先检索最新已披露年度年报")
    if not scopes:
        defaults.append("未指定报表口径，默认优先合并口径")
    if not overview and not defaults:
        return BroadQueryAnalysis()
    note = "比较范围为当前知识库中有有效登记的公司，覆盖范围有限。" if universe else None
    suggestions, subqueries, groups, gaps, report_periods = [], [], {}, [], {}
    scope = "与".join(scopes) or "合并口径"
    for company in matched:
        docs = [doc for doc in documents if doc["companies"] == [company]]
        eligible = coverage.get("matched_company_doc_ids", {}).get(company)
        if eligible is not None:
            docs = [doc for doc in docs if doc["doc_id"] in eligible]
        by_period = _period_documents(docs, periods)
        missing_periods = [period for period in periods if period not in by_period]
        if not periods and not by_period:
            missing_periods = ["最新年度"]
        gaps.extend(f"当前知识库缺少{company}{period}的可用报告。" for period in missing_periods)
        if not by_period:
            continue
        groups[company] = sorted({doc_id for ids in by_period.values() for doc_id in ids})
        report_periods[company] = sorted(by_period)
        subject = f"{company} {'、'.join(sorted(by_period))} {scope}"
        if overview:
            subqueries.extend(Subquery(purpose, f"{subject} {terms}", company) for purpose, terms in _ASPECTS
                              if purpose != "broad_risk_outlook" or re.search(r"风险|展望|挑战|总结|全面|经营", query))
        suggestions.extend([f"{subject}的营业收入和归母净利润是多少？", f"{subject}的经营活动现金流量净额是多少？"]
                           if overview else [f"{subject}{'、'.join(slots['metric'])}是多少？"])
        if scope == "合并口径":
            suggestions.append(f"{company}{max(by_period)}母公司口径营业收入是多少？")
    return BroadQueryAnalysis("broad_overview" if overview else "default_scoped", subqueries=subqueries,
                              assumed_defaults=defaults, follow_up_suggestions=suggestions[:4], coverage_note=note,
                              companies=matched, company_doc_ids=groups, missing_coverage=gaps,
                              report_periods=report_periods)


def bind_broad_coverage(coverage: dict, analysis: BroadQueryAnalysis) -> dict:
    if analysis.mode != "broad_overview":
        return coverage
    groups = analysis.company_doc_ids
    _, excluded, weights = _report_routing(groups, _active_documents(coverage), coverage["requested_years"], False)
    return {**coverage, "matched_companies": analysis.companies, "matched_company_doc_ids": groups,
            "matched_doc_ids": sorted({doc_id for ids in groups.values() for doc_id in ids}),
            "report_year_weights": weights, "excluded_older_doc_ids": excluded,
            "broad_query": analysis.metadata(),
            **({} if groups else {"allow_context": False, "code": "outside_registered_report_periods",
                                  "message": " ".join(analysis.missing_coverage)})}


@dataclass(frozen=True)
class QueryRewritePlan:
    main_rewrite: str
    subqueries: list[Subquery]
    synonym_expansions: list[str]
    sanitized_query: str
    bm25_query: str
    typo_corrections: tuple[dict[str, str], ...] = ()
    broad_mode: str = "specific"
    assumed_defaults: list[str] = field(default_factory=list)
    follow_up_suggestions: list[str] = field(default_factory=list)


def plan_query(query: str, coverage: dict, kind: str) -> QueryRewritePlan:
    query, typo_corrections = correct_financial_typos(query)
    uncovered = coverage["uncovered_years"]
    sanitized = query
    for mention in reversed(list(_report_year_mentions(query))):
        if int(mention[1]) not in uncovered:
            continue
        quarter = re.match(r"\s*(?:q\s*[1-4](?!\d)|第?[一二三四1-4]季度|[一二三四]季报)", query[mention.end():], re.I)
        end = mention.end() + (quarter.end() if quarter else 0)
        sanitized = sanitized[:mention.start()] + " " + sanitized[end:]
    normalized = " ".join(unicodedata.normalize("NFKC", sanitized).split())
    main = _ALIASES.sub(lambda match: _CANONICAL[match[0]], normalized)
    lexical = expand_bm25_query(sanitized)
    additions = lexical[len(sanitized):].strip().split()
    additions.extend(value for key, value in _CANONICAL.items()
                     if key in normalized and value in main and value not in additions)
    subqueries = []
    companies = coverage.get("matched_companies", [])
    broad = coverage.get("broad_query")
    if broad is None:
        analysis = analyze_broad_query(query, coverage, question_type=kind)
        broad = analysis.metadata()
    if coverage.get("follow_up_topics") and len(companies) == 1:
        subqueries = [Subquery(topic, expand_bm25_query(part), companies[0])
                      for topic, part in zip(coverage["follow_up_topics"], query.split("；"), strict=True)]
    elif broad["mode"] == "broad_overview":
        subqueries = [Subquery(**sub) for sub in broad["expanded_subqueries"]]
    elif kind == "compare" and len(companies) >= 2:
        directory = CompanyDirectory(coverage.get("documents", []))
        for company in companies[:3]:
            other_aliases = {alias for other in companies if company != other for alias in directory.aliases_for(other)}
            # English stock codes must be whole tokens. Chinese short names are
            # resolved by CompanyDirectory before this plan is constructed.
            aliases = sorted(other_aliases, key=lambda alias: (-len(alias), alias))
            isolated = main
            for alias in aliases:
                pattern = re.escape(alias)
                if alias.isascii():
                    pattern = rf"(?<![A-Za-z0-9]){pattern}(?![A-Za-z0-9])"
                isolated = re.sub(pattern, " ", isolated, flags=re.IGNORECASE)
            isolated = re.sub(r"\b(?:vs|versus)\b|对比|相比", " ", isolated, flags=re.IGNORECASE)
            subqueries.append(Subquery("company", f"{company} {' '.join(isolated.split())}", company))
    elif _EXPLANATION.search(main) or _COMPOUND.search(main):
        parts = [part.strip() for part in _SPLIT.split(main) if part.strip()]
        subject = re.sub(r"为什么|为何|原因|解释", "", parts[0] if parts else main).strip()
        subqueries = [Subquery("metric", f"{subject} 金额 期末余额 合计"),
                      Subquery("explanation" if _EXPLANATION.search(main) else "composition",
                               f"{subject} {'变动原因 说明' if _EXPLANATION.search(main) else '明细 构成'}")]
    return QueryRewritePlan(
        main, subqueries, additions, sanitized,
        " ".join([sanitized, *additions]).strip(),
        tuple(typo_corrections), broad["mode"], broad["assumed_defaults"], broad["follow_up_suggestions"],
    )
