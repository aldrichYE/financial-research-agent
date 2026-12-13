"""Conservative, deterministic planning for the audited annual fact layer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from decimal import localcontext
import re
import unicodedata

from ..data.company_identity import CompanyDirectory, normalize_name
from ..generation.calculator import parse_decimal
from ..retrieval.evidence import FORWARD_LOOKING, _query_statement_scope, _report_year_mentions


ALL_COVERED = "ALL_COVERED"
METRIC_LABELS = {
    "revenue": "营业收入",
    "operating_cost": "营业成本",
    "operating_profit": "营业利润",
    "total_profit": "利润总额",
    "net_profit": "净利润",
    "net_profit_attributable": "归属于母公司所有者的净利润",
    "total_assets": "资产总计",
    "current_assets": "流动资产合计",
    "non_current_assets": "非流动资产合计",
    "total_liabilities": "负债合计",
    "current_liabilities": "流动负债合计",
    "non_current_liabilities": "非流动负债合计",
    "total_equity": "所有者权益合计",
    "equity_attributable": "归属于母公司所有者权益合计",
    "operating_cash_flow": "经营活动产生的现金流量净额",
    "investing_cash_flow": "投资活动产生的现金流量净额",
    "financing_cash_flow": "筹资活动产生的现金流量净额",
    "rd_expense": "研发费用",
    "selling_expense": "销售费用",
    "admin_expense": "管理费用",
    "finance_expense": "财务费用",
}
_ALIASES = {
    **{label: code for code, label in METRIC_LABELS.items()},
    "营收": "revenue", "营业总收入": "revenue",
    "营业总成本": "operating_cost",
    "归母净利润": "net_profit_attributable", "归母利润": "net_profit_attributable",
    "归属于母公司股东的净利润": "net_profit_attributable",
    "归属于上市公司股东的净利润": "net_profit_attributable",
    "总资产": "total_assets", "资产合计": "total_assets",
    "流动资产": "current_assets", "非流动资产": "non_current_assets",
    "总负债": "total_liabilities", "负债总计": "total_liabilities",
    "流动负债": "current_liabilities", "非流动负债": "non_current_liabilities",
    "所有者权益": "total_equity", "股东权益": "total_equity", "股东权益合计": "total_equity",
    "归母所有者权益": "equity_attributable", "归母股东权益": "equity_attributable",
    "归属于母公司股东权益合计": "equity_attributable",
    "经营活动现金流量净额": "operating_cash_flow", "经营活动现金流净额": "operating_cash_flow",
    "经营现金流量净额": "operating_cash_flow", "经营现金流净额": "operating_cash_flow",
    "经营性现金流": "operating_cash_flow", "经营现金流": "operating_cash_flow",
    "投资活动现金流量净额": "investing_cash_flow", "投资活动现金流净额": "investing_cash_flow",
    "投资现金流量净额": "investing_cash_flow", "投资现金流净额": "investing_cash_flow",
    "投资性现金流": "investing_cash_flow", "投资现金流": "investing_cash_flow",
    "筹资活动现金流量净额": "financing_cash_flow", "筹资活动现金流净额": "financing_cash_flow",
    "筹资现金流量净额": "financing_cash_flow", "筹资现金流净额": "financing_cash_flow",
    "融资现金流": "financing_cash_flow", "筹资现金流": "financing_cash_flow",
}
_METRIC = re.compile("|".join(map(re.escape, sorted(_ALIASES, key=len, reverse=True))))
_EXACT_LABELS = {
    "revenue": frozenset({"营业收入", "营业总收入"}),
    "operating_cost": frozenset({"营业成本", "营业总成本"}),
}
_INTENTS = {"lookup", "compare", "trend_calc", "screen_rank", "hybrid_explain"}
_OPERATIONS = {"none", "diff", "yoy", "cagr", "ratio", "rank", "filter"}
_COMPARATORS = {"gt", "ge", "lt", "le", "eq"}
_SCOPES = {"consolidated", "parent"}
_YEAR_RANGE = re.compile(r"(?<!\d)(20\d{2})(?:\s*年度?)?\s*[-—–~至到]\s*(20\d{2})(?!\d)")
_NON_ANNUAL = re.compile(r"(?<![a-z])q\s*[1-4](?!\d)|第?[一二三四1-4]季度|季报|半年|中报|[一二三四]季", re.I)
_CUTOFF = re.compile(r"(?:截至|截止(?:至|到)?|以)\s*(?:(20\d{2})-(\d{2})-(\d{2})"
                     r"|(20\d{2})年(\d{1,2})月(\d{1,2})日)(?:前|为时点)?")
_MARKET = re.compile(r"全市场|全行业|全a股|全部a股|所有上市公司|所有车企|中国车企|全球车企|全国车企", re.I)
_COVERED = re.compile(r"(?:库内|本库|知识库|资料库|现有(?:资料|年报|报告)|覆盖范围内|已覆盖|全部覆盖|全部公司)")
_WHY = re.compile(r"为什么|为何|原因|解释|驱动")
_TREND = re.compile(r"同比|比上年|较上年|增长(?:率|多少)?|增幅|降幅|下降|增减|涨跌")
_CAGR = re.compile(r"cagr|复合(?:年度?)?增长率?|年均复合增长率?", re.I)
_DIFF = re.compile(r"差额|差值|相差|差多少|差了多少")
_RANK = re.compile(r"top\s*\d+|前\s*[0-9一二三四五六七八九十]+\s*(?:名|家)?|排名|排行|排序|最高|最低|最弱|最强|最大|最小|榜单", re.I)
_TOP = re.compile(r"top\s*(\d+)|前\s*(\d+|十[一二三四五六七八九]?|[一二三四五六七八九]十[一二三四五六七八九]?|[一二三四五六七八九])\s*(?:名|家|位)?", re.I)
_ASC = re.compile(r"最低|最小|最弱|末位|升序|从低到高|由小到大|从小到大")
_HIGHEST = re.compile(r"最高|最大|最强|领先|第一")
_COMPARE = re.compile(r"对比|比较|相比|差异|各自|分别|vs", re.I)
_RATIO = re.compile(r"比率|占比|除以|占.{0,25}的(?:比例|百分比)|比值")
_KNOWN_RATIOS = {
    "资产负债率": ("total_liabilities", "total_assets"),
    "净利率": ("net_profit", "revenue"),
    "流动比率": ("current_assets", "current_liabilities"),
    "流动负债占比": ("current_liabilities", "total_liabilities"),
    "研发费用率": ("rd_expense", "revenue"),
    "销售费用率": ("selling_expense", "revenue"),
    "管理费用率": ("admin_expense", "revenue"),
}
_NARRATIVE_TAIL = re.compile(r"[,，;；?？]?\s*(?:(?:并|以及|再|同时|顺带)\s*(?:请)?(?:结合(?:年报)?(?:原文)?|根据(?:年报)?(?:原文)?)?(?:说明|解释|分析)|[，,]\s*(?:为什么|为何))")
_AMOUNT = re.compile(r"(不少于|不低于|至少|大于等于|不超过|不高于|至多|小于等于|"
                     r"超过|高于|大于|低于|小于|少于|等于|≥|≤|[<>]=?|=)"
                     r"\s*([+-]?(?:\d[\d,]*\.?\d*|\.\d+))\s*(人民币)?\s*(百[万萬]|[亿億千萬万])?\s*元?")
_CMP_WORDS = {**dict.fromkeys(("大于", "超过", "高于", ">"), "gt"),
              **dict.fromkeys(("不少于", "不低于", "至少", "大于等于", ">=", "≥"), "ge"),
              **dict.fromkeys(("低于", "小于", "少于", "<"), "lt"),
              **dict.fromkeys(("不超过", "不高于", "至多", "小于等于", "<=", "≤"), "le"),
              **dict.fromkeys(("等于", "="), "eq")}
_UNIT_POWER = {None: 0, "千": 3, "万": 4, "萬": 4, "百万": 6, "百萬": 6, "亿": 8, "億": 8}
_UNKNOWN_TOPIC = re.compile(r"扣(?:除)?非|非经常性损益|研发投入|研发人员|分[部产地项]|子公司|"
                            r"业务构成|毛利率|经营活动现金流入|经营活动现金流出")
_FILLER = re.compile(
    r"(?:从高到低|由高到低|从低到高|由低到高|从大到小|由大到小|从小到大|由小到大|降序|升序|"
    r"选择|筛选出?|筛出|帮我|我想|请问?|请|给出|查(?:看|询)?|显示|找出|有多少|有哪(?:些|家)|"
    r"有几家|哪个|哪一家|哪家|哪些|情况|各自|分别|多少|什么|列出|明细|"
    r"在|中|里|的|是|和|及|与|比|占|从|到|至|以及|按|以|为|值|金额|数值|均|"
    r"逐年|每年|每期|各年|期间|年报|年底|年末|年度?|期末|末期|报告|报表|口径|合并|母公司|单体|"
    r"是否|进行|财务|财报|车企|公司|企业|汽车|制造商|行业|上市|表现|经营|变化|两家|一家|各家|所有|全部|"
    r"可比|范围|截至|前|次|名|家|位|等|各|排名|之后|之前|以上|以下|"
    r"[0-9\s、,;.!?？。，；：:\-–—/~()（）])")


def _valid_year(value):
    return type(value) is int and 2000 <= value <= 2099


def _date(value):
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError("as_of_date 须使用 YYYY-MM-DD")
    return value


@dataclass(frozen=True)
class FormulaSpec:
    numerator: str | None = None
    denominator: str | None = None
    start_period: int | None = None
    end_period: int | None = None
    n: int | None = None
    threshold: str | None = None
    comparator: str | None = None
    descending: bool = True
    metric_labels: tuple[tuple[str, str], ...] = ()
    absolute: bool = False
    narrative_selection: str | None = None

    def __post_init__(self):
        labels = self.metric_labels
        if isinstance(labels, Mapping):
            labels = labels.items()
        labels = tuple(tuple(pair) for pair in labels)
        if any(len(pair) != 2 or pair[1] not in _EXACT_LABELS.get(pair[0], ()) for pair in labels):
            raise ValueError("非法原始科目筛选条件")
        if len(dict(labels)) != len(labels):
            raise ValueError("原始科目筛选条件冲突")
        object.__setattr__(self, "metric_labels", labels)
        if any(metric is not None and metric not in METRIC_LABELS for metric in (self.numerator, self.denominator)):
            raise ValueError("公式指标超出白名单")
        if any(period is not None and not _valid_year(period) for period in (self.start_period, self.end_period)):
            raise ValueError("公式起止年度无效")
        if (self.start_period is None) != (self.end_period is None):
            raise ValueError("公式应同时声明起止年度")
        if self.start_period is not None and self.start_period >= self.end_period:
            raise ValueError("公式起始年度须早于截止年度")
        if self.n is not None and (type(self.n) is not int or self.start_period is None or
                                   self.n != self.end_period - self.start_period):
            raise ValueError("公式间隔须等于截止年度减起始年度")
        if type(self.descending) is not bool or type(self.absolute) is not bool:
            raise ValueError("公式排序及差值选项格式无效")
        if self.narrative_selection not in (None, "highest", "lowest"):
            raise ValueError("解释对象选择条件无效")
        if (self.threshold is None) != (self.comparator is None):
            raise ValueError("阈值和比较操作须同时给出")
        if self.threshold is not None:
            if self.comparator not in _COMPARATORS:
                raise ValueError("非法筛选比较操作")
            parse_decimal(self.threshold)

    def to_dict(self):
        return {**asdict(self), "metric_labels": dict(self.metric_labels)}


@dataclass(frozen=True)
class FinancialQueryPlan:
    intent: str
    companies: tuple[str, ...]
    metrics: tuple[str, ...]
    periods: tuple[int, ...]
    statement_scope: str = "consolidated"
    as_of_date: str | None = None
    operation: str = "none"
    formula_spec: FormulaSpec = field(default_factory=FormulaSpec)
    top_n: int | None = None
    market_scope_requested: bool = False
    needs_narrative_explanation: bool = False

    def __post_init__(self):
        companies = (ALL_COVERED,) if self.companies == ALL_COVERED else tuple(self.companies)
        periods, metrics = tuple(self.periods), tuple(self.metrics)
        formula = self.formula_spec
        if isinstance(formula, Mapping):
            formula = FormulaSpec(**formula)
        if (not companies or len(companies) > 100 or
                any(not isinstance(name, str) or not name.strip() or len(name) > 120 for name in companies) or
                len(set(companies)) != len(companies) or ALL_COVERED in companies and companies != (ALL_COVERED,)):
            raise ValueError("公司白名单须为唯一主体列表，或 ALL_COVERED")
        if not metrics or len(set(metrics)) != len(metrics) or not set(metrics) <= METRIC_LABELS.keys():
            raise ValueError("指标白名单无效")
        if (not periods or len(periods) > 30 or any(not _valid_year(period) for period in periods) or
                len(set(periods)) != len(periods)):
            raise ValueError("须指定 1 到 30 个不同年度")
        if self.intent not in _INTENTS or self.operation not in _OPERATIONS or self.statement_scope not in _SCOPES:
            raise ValueError("查询意图、操作或报表口径超出白名单")
        if self.as_of_date is not None:
            _date(self.as_of_date)
        if self.top_n is not None and (type(self.top_n) is not int or not 1 <= self.top_n <= 100):
            raise ValueError("Top N 须在 1 到 100 之间")
        if type(self.market_scope_requested) is not bool or type(self.needs_narrative_explanation) is not bool:
            raise ValueError("查询标志格式无效")
        if (not isinstance(formula, FormulaSpec) or not set(dict(formula.metric_labels)) <= set(metrics) or
                any(metric is not None and metric not in metrics for metric in (formula.numerator, formula.denominator))):
            raise ValueError("公式引用未登记指标")
        if (formula.start_period is not None and
                {formula.start_period, formula.end_period} - set(periods)):
            raise ValueError("公式期间超出计划期间")
        if (self.operation == "ratio" and (not formula.numerator or not formula.denominator or
                formula.numerator == formula.denominator)):
            raise ValueError("比率须明确不同的分子和分母指标")
        if self.operation == "cagr" and (formula.n is None or len(metrics) > 1 and formula.numerator is None):
            raise ValueError("CAGR 须明确指标和年度间隔")
        if self.operation == "yoy" and not any(year - 1 in periods for year in periods):
            raise ValueError("同比须包含连续的两个年度")
        if self.operation == "diff" and formula.denominator is None and len(periods) == 1 and len(companies) != 2:
            raise ValueError("差值应指定两个公司、年度或财务指标")
        if (self.operation == "filter") != (formula.threshold is not None):
            raise ValueError("仅筛选计划可声明阈值")
        if self.operation in {"rank", "filter"} and len(metrics) > 1 and formula.numerator is None:
            raise ValueError("排序和筛选须明确一个主指标")
        if self.market_scope_requested and self.operation not in {"rank", "filter"}:
            raise ValueError("全市场范围仅用于排序或筛选")
        if self.top_n is not None and self.operation not in {"rank", "filter"}:
            raise ValueError("Top N 仅用于排序或筛选")
        object.__setattr__(self, "companies", companies)
        object.__setattr__(self, "periods", tuple(sorted(periods)))
        object.__setattr__(self, "metrics", metrics)
        object.__setattr__(self, "formula_spec", formula)

    def to_dict(self):
        return {**asdict(self), "companies": list(self.companies), "metrics": list(self.metrics),
                "periods": list(self.periods), "formula_spec": self.formula_spec.to_dict()}


def document_rows(documents):
    """Normalize KB catalog and legacy directory rows without losing provenance."""
    result = []
    for entry in documents.values() if isinstance(documents, Mapping) else documents:
        company = entry.get("company")
        names = entry.get("companies") or ([company] if company else [])
        aliases = entry.get("aliases") or []
        result.append({**entry, "companies": list(names), "aliases": list(aliases)})
    return result


def _cutoff(query, as_of_date):
    matches = list(_CUTOFF.finditer(query))
    if len(matches) > 1:
        raise ValueError("只支持一个报告披露截止日期")
    cutoff = _date(as_of_date) if as_of_date is not None else None
    if matches:
        match = matches[0]
        user_date = date(*(int(item) for item in (match.groups()[:3] if match[1] else match.groups()[3:]))).isoformat()
        if cutoff is not None and cutoff != user_date:
            raise ValueError("问句与固定截止日期冲突")
        cutoff, query = user_date, query[:match.start()] + " " + query[match.end():]
    return query, cutoff


def _recognized_periods(query):
    ranges = list(_YEAR_RANGE.finditer(query))
    years = {int(match[1]) for match in _report_year_mentions(query)}
    for match in ranges:
        start, end = map(int, match.groups())
        if start > end or end - start >= 30:
            raise ValueError("年度区间无效")
        years.update(range(start, end + 1))
    return years


def _name_residue(query, directory, companies):
    residue = normalize_name(query)
    aliases = {alias for company in companies for alias in directory.aliases_for(company)}
    for alias in sorted(aliases, key=len, reverse=True):
        residue = residue.replace(alias, " ")
    for label in sorted(_KNOWN_RATIOS, key=len, reverse=True):
        residue = residue.replace(label, " ")
    for expression in (_MARKET, _COVERED, _METRIC, _WHY, _CAGR, _TREND, _DIFF, _COMPARE, _TOP, _RANK,
                       _RATIO, _AMOUNT, _FILLER):
        residue = expression.sub(" ", residue)
    return residue.strip()


def _top_count(query):
    match = _TOP.search(query)
    if not match:
        return None
    token = match[1] or match[2]
    if token.isascii():
        return int(token)
    digits = {key: i for i, key in enumerate("零一二三四五六七八九")}
    if "十" in token:
        left, right = token.split("十")
        return 10 * digits.get(left, 1) + digits.get(right, 0)
    return digits[token]


def _metrics(query):
    metric_hits = list(_METRIC.finditer(query))
    codes = list(dict.fromkeys(_ALIASES[item[0]] for item in metric_hits))
    exact = {}
    for item in metric_hits:
        metric = _ALIASES[item[0]]
        label = item[0]
        if label in _EXACT_LABELS.get(metric, ()):
            if metric in exact and exact[metric] != label:
                raise ValueError("同一标准指标指向不同原始科目")
            exact[metric] = label
    named = [pair for name, pair in _KNOWN_RATIOS.items() if name in query]
    if named:
        if len(named) != 1 or set(codes) - set(named[0]):
            raise ValueError("存在多个可能的比率口径")
        codes = list(named[0])
    return tuple(codes), exact


def _operation(query, metrics, periods, formula):
    filter_match = _AMOUNT.search(query)
    if filter_match:
        if (_TREND.search(query) or _CAGR.search(query) or _RATIO.search(query)
                or any(label in query for label in _KNOWN_RATIOS)
                or query[filter_match.end():].lstrip().startswith(("%", "美元", "港元", "港币"))):
            raise ValueError("筛选阈值须绑定到一个直接披露的财务金额")
        comparator, value, _, unit = filter_match.groups()
        with localcontext() as ctx:
            ctx.prec = 220
            threshold = format(parse_decimal(value).scaleb(_UNIT_POWER[unit]), "f")
        return "filter", replace(formula, comparator=_CMP_WORDS[comparator], threshold=threshold)
    if any(name in query for name in _KNOWN_RATIOS) or _RATIO.search(query):
        if len(metrics) != 2:
            raise ValueError("比率分母无法确定")
        return "ratio", replace(formula, denominator=metrics[1])
    if _CAGR.search(query):
        if len(periods) < 2:
            raise ValueError("CAGR 缺少起止年度")
        start, end = min(periods), max(periods)
        return "cagr", replace(formula, start_period=start, end_period=end, n=end - start)
    if _TREND.search(query):
        if len(periods) == 1 and re.search(r"同比|较上年|比上年", query):
            periods.add(next(iter(periods)) - 1)
        if len(periods) > 1 and any(year - 1 in periods for year in periods):
            return "yoy", formula
        raise ValueError("增长计算缺少明确的年度间隔")
    if _DIFF.search(query):
        return "diff", replace(formula, denominator=metrics[1] if len(metrics) == 2 else None,
                               absolute="相差" in query)
    if _RANK.search(query):
        return "rank", formula
    return "none", formula


def build_query_plan(query: str, *, documents, as_of_date=None) -> FinancialQueryPlan | None:
    """Return a plan for a wholly recognized annual fact question, else defer to RAG."""
    text = unicodedata.normalize("NFKC", query).strip()
    try:
        text, cutoff = _cutoff(text, as_of_date)
        narrative = bool(_WHY.search(text))
        query_head = _NARRATIVE_TAIL.split(text, maxsplit=1)[0]
        if not query_head or FORWARD_LOOKING.search(query_head) or _NON_ANNUAL.search(query_head) or _UNKNOWN_TOPIC.search(query_head):
            return None
        periods = _recognized_periods(query_head)
        metrics, labels = _metrics(query_head)
        scope = _query_statement_scope(query_head)
        if not periods or not metrics or scope == "both":
            return None
        market = bool(_MARKET.search(query_head))
        directory = CompanyDirectory(document_rows(documents))
        owner_text = _METRIC.sub(" ", query_head)
        for name in _KNOWN_RATIOS:
            owner_text = owner_text.replace(name, " ")
        match = directory.match_query(owner_text)
        names = match.companies
        if match.status == "ambiguous" or _name_residue(query_head, directory, names):
            return None
        if names and not market:
            normalized = normalize_name(query_head)
            companies = tuple(sorted(names, key=lambda name: min(
                (normalized.find(alias) for alias in directory.aliases_for(name) if alias in normalized),
                default=len(normalized))))
        elif market or _COVERED.search(query_head) or _RANK.search(query_head) and not names:
            companies = (ALL_COVERED,)
        else:
            return None
        selection = "lowest" if _ASC.search(text) else "highest" if _HIGHEST.search(text) else None
        formula = FormulaSpec(numerator=metrics[0], descending=not bool(_ASC.search(query_head)),
                              metric_labels=labels, narrative_selection=selection)
        operation, formula = _operation(query_head, metrics, periods, formula)
        if operation in {"diff", "yoy", "cagr"} and len(metrics) > 2:
            return None
        if operation == "diff" and len(periods) == 1 and len(companies) != 2 and len(metrics) != 2:
            return None
        if narrative:
            intent = "hybrid_explain"
        elif operation in {"rank", "filter"}:
            intent = "screen_rank"
        elif operation in {"diff", "yoy", "cagr", "ratio"}:
            intent = "trend_calc"
        else:
            intent = "compare" if len(companies) > 1 or _COMPARE.search(query_head) else "lookup"
        return FinancialQueryPlan(intent, companies, metrics, tuple(periods),
                                  "parent" if scope == "parent_explicit" else "consolidated",
                                  cutoff, operation, formula, _top_count(query_head), market, narrative)
    except (ValueError, TypeError):
        return None
