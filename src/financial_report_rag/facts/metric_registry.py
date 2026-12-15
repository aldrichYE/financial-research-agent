"""Zero-dependency single source of truth for canonical financial metrics.

All fact extraction, query planning, fact execution, explanation anchoring,
query rewriting, and financial graph modules should derive their standard
metric metadata, temporal semantics, and aliases from this leaf module.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal

TemporalKind = Literal["flow", "stock"]
StatementFamily = Literal["利润表", "资产负债表", "现金流量表"]


@dataclass(frozen=True)
class MetricSpec:
    code: str
    canonical_label: str
    statement_family: StatementFamily
    temporal_kind: TemporalKind
    dimension: str = "money"
    extractor_labels: tuple[str, ...] = ()
    query_aliases: tuple[str, ...] = ()
    explanation_aliases: tuple[str, ...] = ()
    exact_labels: tuple[str, ...] = ()


_SPECS: tuple[MetricSpec, ...] = (
    MetricSpec(
        code="revenue",
        canonical_label="营业收入",
        statement_family="利润表",
        temporal_kind="flow",
        extractor_labels=("营业收入", "营业总收入"),
        query_aliases=("营收", "营业总收入"),
        exact_labels=("营业收入", "营业总收入"),
    ),
    MetricSpec(
        code="operating_cost",
        canonical_label="营业成本",
        statement_family="利润表",
        temporal_kind="flow",
        extractor_labels=("营业成本", "营业总成本"),
        query_aliases=("营业总成本",),
        exact_labels=("营业成本", "营业总成本"),
    ),
    MetricSpec(
        code="operating_profit",
        canonical_label="营业利润",
        statement_family="利润表",
        temporal_kind="flow",
        extractor_labels=("营业利润",),
    ),
    MetricSpec(
        code="total_profit",
        canonical_label="利润总额",
        statement_family="利润表",
        temporal_kind="flow",
        extractor_labels=("利润总额",),
    ),
    MetricSpec(
        code="net_profit",
        canonical_label="净利润",
        statement_family="利润表",
        temporal_kind="flow",
        extractor_labels=("净利润",),
    ),
    MetricSpec(
        code="net_profit_attributable",
        canonical_label="归属于母公司所有者的净利润",
        statement_family="利润表",
        temporal_kind="flow",
        extractor_labels=(
            "归属于母公司股东的净利润",
            "归属于母公司所有者的净利润",
            "归属于上市公司股东的净利润",
        ),
        query_aliases=(
            "归母净利润",
            "归母利润",
            "归属于母公司股东的净利润",
            "归属于上市公司股东的净利润",
        ),
    ),
    *(MetricSpec(code, label, "资产负债表", "stock", extractor_labels=(label,))
      for code, label in (
          ("accounts_receivable", "应收账款"), ("inventory", "存货"), ("accounts_payable", "应付账款"),
          ("notes_receivable", "应收票据"), ("receivables_financing", "应收款项融资"),
          ("notes_payable", "应付票据"), ("contract_liabilities", "合同负债"),
      )),
    MetricSpec(
        code="total_assets",
        canonical_label="资产总计",
        statement_family="资产负债表",
        temporal_kind="stock",
        extractor_labels=("资产总计", "总资产"),
        query_aliases=("总资产", "资产合计"),
    ),
    MetricSpec(
        code="current_assets",
        canonical_label="流动资产合计",
        statement_family="资产负债表",
        temporal_kind="stock",
        extractor_labels=("流动资产合计",),
        query_aliases=("流动资产",),
    ),
    MetricSpec(
        code="non_current_assets",
        canonical_label="非流动资产合计",
        statement_family="资产负债表",
        temporal_kind="stock",
        extractor_labels=("非流动资产合计",),
        query_aliases=("非流动资产",),
    ),
    MetricSpec(
        code="total_liabilities",
        canonical_label="负债合计",
        statement_family="资产负债表",
        temporal_kind="stock",
        extractor_labels=("负债合计", "负债总计"),
        query_aliases=("总负债", "负债总计"),
    ),
    MetricSpec(
        code="current_liabilities",
        canonical_label="流动负债合计",
        statement_family="资产负债表",
        temporal_kind="stock",
        extractor_labels=("流动负债合计",),
        query_aliases=("流动负债",),
    ),
    MetricSpec(
        code="non_current_liabilities",
        canonical_label="非流动负债合计",
        statement_family="资产负债表",
        temporal_kind="stock",
        extractor_labels=("非流动负债合计",),
        query_aliases=("非流动负债",),
    ),
    MetricSpec(
        code="total_equity",
        canonical_label="所有者权益合计",
        statement_family="资产负债表",
        temporal_kind="stock",
        extractor_labels=("所有者权益合计", "所有者权益(或股东权益)合计", "股东权益合计"),
        query_aliases=("所有者权益", "股东权益", "股东权益合计"),
    ),
    MetricSpec(
        code="equity_attributable",
        canonical_label="归属于母公司所有者权益合计",
        statement_family="资产负债表",
        temporal_kind="stock",
        extractor_labels=("归属于母公司所有者权益合计", "归属于母公司所有者权益(或股东权益)合计", "归属于母公司股东权益合计"),
        query_aliases=("归母所有者权益", "归母股东权益", "归属于母公司股东权益合计"),
        explanation_aliases=("归属于上市公司股东的净资产", "归母净资产"),
    ),
    MetricSpec(
        code="operating_cash_flow",
        canonical_label="经营活动产生的现金流量净额",
        statement_family="现金流量表",
        temporal_kind="flow",
        extractor_labels=("经营活动(使用)/产生的现金流量净额", "经营活动产生的现金流量净额", "经营活动现金流量净额"),
        query_aliases=(
            "经营活动现金流量净额",
            "经营活动现金流净额",
            "经营现金流量净额",
            "经营现金流净额",
            "经营性现金流",
            "经营现金流",
        ),
        explanation_aliases=("经营活动现金流",),
    ),
    MetricSpec(
        code="investing_cash_flow",
        canonical_label="投资活动产生的现金流量净额",
        statement_family="现金流量表",
        temporal_kind="flow",
        extractor_labels=("投资活动使用的现金流量净额", "投资活动产生的现金流量净额", "投资活动现金流量净额"),
        query_aliases=(
            "投资活动现金流量净额",
            "投资活动现金流净额",
            "投资现金流量净额",
            "投资现金流净额",
            "投资性现金流",
            "投资现金流",
        ),
        explanation_aliases=("投资活动现金流",),
    ),
    MetricSpec(
        code="financing_cash_flow",
        canonical_label="筹资活动产生的现金流量净额",
        statement_family="现金流量表",
        temporal_kind="flow",
        extractor_labels=("筹资活动(使用)/产生的现金流量净额", "筹资活动产生/(使用)的现金流量净额",
                          "筹资活动产生的现金流量净额", "筹资活动现金流量净额"),
        query_aliases=(
            "筹资活动现金流量净额",
            "筹资活动现金流净额",
            "筹资现金流量净额",
            "筹资现金流净额",
            "融资现金流",
            "筹资现金流",
        ),
        explanation_aliases=("筹资活动现金流",),
    ),
    MetricSpec(
        code="rd_expense",
        canonical_label="研发费用",
        statement_family="利润表",
        temporal_kind="flow",
        extractor_labels=("研发费用",),
    ),
    MetricSpec(
        code="selling_expense",
        canonical_label="销售费用",
        statement_family="利润表",
        temporal_kind="flow",
        extractor_labels=("销售费用",),
    ),
    MetricSpec(
        code="admin_expense",
        canonical_label="管理费用",
        statement_family="利润表",
        temporal_kind="flow",
        extractor_labels=("管理费用",),
    ),
    MetricSpec(
        code="finance_expense",
        canonical_label="财务费用",
        statement_family="利润表",
        temporal_kind="flow",
        extractor_labels=("财务费用",),
    ),
)

METRIC_SPECS: dict[str, MetricSpec] = {spec.code: spec for spec in _SPECS}
METRIC_LABELS: dict[str, str] = {spec.code: spec.canonical_label for spec in _SPECS}
METRIC_CODES: frozenset[str] = frozenset(METRIC_SPECS)

EXTRACTOR_METRIC_LABELS: dict[str, str] = {
    label: spec.code for spec in _SPECS for label in spec.extractor_labels
}

STATEMENT_FAMILY_METRICS: dict[str, frozenset[str]] = {
    family: frozenset(spec.code for spec in _SPECS if spec.statement_family == family)
    for family in ("资产负债表", "利润表", "现金流量表")
}

STOCK_METRIC_CODES: frozenset[str] = frozenset(
    spec.code for spec in _SPECS if spec.temporal_kind == "stock"
)
FLOW_METRIC_CODES: frozenset[str] = frozenset(
    spec.code for spec in _SPECS if spec.temporal_kind == "flow"
)

QUERY_METRIC_ALIASES: dict[str, str] = {
    **{spec.canonical_label: spec.code for spec in _SPECS},
    **{alias: spec.code for spec in _SPECS for alias in spec.query_aliases},
}

EXACT_METRIC_LABELS: dict[str, frozenset[str]] = {
    spec.code: frozenset(spec.exact_labels) for spec in _SPECS if spec.exact_labels
}

EXPLANATION_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    spec.code: tuple(
        dict.fromkeys(
            (
                spec.canonical_label,
                *spec.extractor_labels,
                *spec.query_aliases,
                *spec.explanation_aliases,
            )
        )
    )
    for spec in _SPECS
}

KNOWN_RATIOS: dict[str, tuple[str, str]] = {
    "资产负债率": ("total_liabilities", "total_assets"),
    "净利率": ("net_profit", "revenue"),
    "流动比率": ("current_assets", "current_liabilities"),
    "流动负债占比": ("current_liabilities", "total_liabilities"),
    "研发费用率": ("rd_expense", "revenue"),
    "销售费用率": ("selling_expense", "revenue"),
    "管理费用率": ("admin_expense", "revenue"),
}

# Graph lineage and caption normalization stay aligned with the frozen graph.sqlite v1 schema.
GRAPH_CANONICAL_METRIC_LINEAGE: dict[str, tuple[str, ...]] = {
    "毛利率": ("营业收入", "营业成本"),
    "毛利": ("营业收入", "营业成本"),
    "营业利润率": ("营业利润", "营业收入"),
    "净利率": ("净利润", "营业收入"),
    "销售净利率": ("净利润", "营业收入"),
    "净资产收益率": ("归属于上市公司股东的净利润", "归属于上市公司股东的净资产"),
    "ROE": ("归属于上市公司股东的净利润", "归属于上市公司股东的净资产"),
    "资产负债率": ("负债合计", "资产总计"),
    "研发费用率": ("研发费用", "营业收入"),
    "销售费用率": ("销售费用", "营业收入"),
    "管理费用率": ("管理费用", "营业收入"),
    "期间费用": ("销售费用", "管理费用", "研发费用", "财务费用"),
    "净现比": ("经营活动产生的现金流量净额", "净利润"),
    "流动比率": ("流动资产合计", "流动负债合计"),
}

GRAPH_ACCOUNT_ALIASES: dict[str, str] = {
    "营业总收入": "营业收入",
    "研发支出": "研发费用",
    "归母净利润": "归属于上市公司股东的净利润",
    "归属于母公司股东的净利润": "归属于上市公司股东的净利润",
    "归属于母公司所有者的净利润": "归属于上市公司股东的净利润",
    "归母净资产": "归属于上市公司股东的净资产",
    "归属于母公司所有者权益合计": "归属于上市公司股东的净资产",
    "归属于母公司股东权益合计": "归属于上市公司股东的净资产",
    "归属于母公司所有者的权益合计": "归属于上市公司股东的净资产",
    "归属于母公司股东的权益合计": "归属于上市公司股东的净资产",
    "归属于母公司股东的净资产": "归属于上市公司股东的净资产",
    "总资产": "资产总计",
    "资产合计": "资产总计",
    "总负债": "负债合计",
    "负债总计": "负债合计",
    "经营活动现金流量净额": "经营活动产生的现金流量净额",
    "营收": "营业收入",
    "营收总额": "营业收入",
}

# Shared leaf regexes used by both query_plan and retrieval.query_rewrite to avoid circular imports.
MARKET_SCOPE_RE = re.compile(
    r"全市场|全行业|全a股|全部a股|所有上市公司|所有车企|中国车企|全球车企|全国车企", re.I
)
RANK_INTENT_RE = re.compile(
    r"top\s*\d+|前\s*[0-9一二三四五六七八九十]+\s*(?:名|家)?|排名|排行|排序|最高|最低|最弱|最强|最大|最小|榜单",
    re.I,
)
AMOUNT_FILTER_RE = re.compile(
    r"(不少于|不低于|至少|大于等于|不超过|不高于|至多|小于等于|"
    r"超过|高于|大于|低于|小于|少于|等于|≥|≤|[<>]=?|=)"
    r"\s*([+-]?(?:\d[\d,]*\.?\d*|\.\d+))\s*(人民币)?\s*(百[万萬]|[亿億千萬万])?\s*元?"
)


def get_metric_spec(code: str) -> MetricSpec:
    return METRIC_SPECS[code]
