"""Frozen graph schema and deterministic accounting terminology."""

from __future__ import annotations

import re
import unicodedata


GRAPH_STORE_NAME = "graph.sqlite"
GRAPH_STORE_SCHEMA_VERSION = 1
GRAPH_MANIFEST_SCHEMA = "financial.graph_store.v1"
NODE_TYPES = ("company", "statement_item", "note_section", "metric", "entity")
EDGE_TYPES = ("CITES_NOTE", "NOTE_DETAIL_CHUNK", "METRIC_COMPONENT", "HAS_ENTITY_RELATION", "REPORTED_IN_ITEM")

CREATE_SCHEMA = f"""
CREATE TABLE graph_nodes (
    node_id TEXT PRIMARY KEY NOT NULL,
    node_type TEXT NOT NULL CHECK (node_type IN {NODE_TYPES}),
    kb_version_id TEXT NOT NULL,
    doc_id TEXT,
    company TEXT NOT NULL,
    report_year INTEGER,
    canonical_key TEXT NOT NULL,
    label TEXT NOT NULL,
    chunk_id TEXT,
    physical_page INTEGER CHECK (physical_page IS NULL OR physical_page >= 1),
    source_sha256 TEXT,
    metadata_json TEXT NOT NULL,
    CHECK (doc_id IS NOT NULL OR node_type IN ('metric', 'company')),
    CHECK (doc_id IS NULL OR report_year IS NOT NULL AND chunk_id IS NOT NULL
           AND physical_page IS NOT NULL AND source_sha256 IS NOT NULL)
) STRICT;
CREATE TABLE graph_edges (
    edge_id TEXT PRIMARY KEY NOT NULL,
    src_node_id TEXT NOT NULL,
    dst_node_id TEXT NOT NULL,
    edge_type TEXT NOT NULL CHECK (edge_type IN {EDGE_TYPES}),
    kb_version_id TEXT NOT NULL,
    doc_id TEXT,
    company TEXT NOT NULL,
    report_year INTEGER,
    weight REAL NOT NULL,
    chunk_id TEXT,
    physical_page INTEGER CHECK (physical_page IS NULL OR physical_page >= 1),
    source_sha256 TEXT,
    evidence_quote TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    CHECK (doc_id IS NOT NULL OR edge_type = 'METRIC_COMPONENT'),
    CHECK (doc_id IS NULL OR report_year IS NOT NULL AND chunk_id IS NOT NULL
           AND physical_page IS NOT NULL AND source_sha256 IS NOT NULL)
) STRICT;
CREATE INDEX graph_nodes_key ON graph_nodes (node_type, canonical_key);
CREATE INDEX graph_nodes_doc ON graph_nodes (doc_id, node_type);
CREATE INDEX graph_edges_src ON graph_edges (src_node_id, edge_type);
CREATE INDEX graph_edges_dst ON graph_edges (dst_node_id, edge_type);
CREATE INDEX graph_edges_doc ON graph_edges (doc_id, edge_type);
"""

CANONICAL_METRIC_LINEAGE: dict[str, tuple[str, ...]] = {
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

ACCOUNT_ALIASES = {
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

CHINESE_DIGITS = "一二三四五六七八九"
CHINESE_NUMERAL_CHARS = CHINESE_DIGITS + "十百零〇"
_DIGIT = f"[{CHINESE_DIGITS}]"
_TENS = re.compile(fr"(?P<tens>{_DIGIT})?十(?P<ones>{_DIGIT})?")
_HUNDREDS = re.compile(fr"(?P<hundreds>{_DIGIT})百(?:(?:[零〇](?P<ones>{_DIGIT}))|(?P<tens>{_DIGIT}十{_DIGIT}?))?")
_PREFIX = re.compile(fr"^(?:(?:[{CHINESE_NUMERAL_CHARS}0-9]+[、.]|[(][{CHINESE_NUMERAL_CHARS}0-9]+[)])|(?:加|减|其中):)")
_TRAILING_ORDINAL = re.compile(fr"[{CHINESE_NUMERAL_CHARS}]+、$")
_TRAILING_NOTE = re.compile(fr"(?:[0-9]+|[(][{CHINESE_NUMERAL_CHARS}0-9]+[)])$")
_ROW_QUALIFIER = re.compile(r"\((?:.*?以.*?号填列|(?:人民币)?(?:元|千元|万元|亿元))\)$")


def parse_chinese_numeral(token: str) -> int | None:
    """Read a positive Arabic numeral or a standard Chinese numeral through 999."""
    token = unicodedata.normalize("NFKC", token).strip(" 、()\t\n")
    if re.fullmatch(r"[0-9]+", token):
        try:
            return int(token) or None
        except ValueError:
            return None
    if len(token) == 1 and token in CHINESE_DIGITS:
        return CHINESE_DIGITS.index(token) + 1
    if match := _TENS.fullmatch(token):
        tens, ones = match.groups()
        return (CHINESE_DIGITS.index(tens) + 1 if tens else 1) * 10 + (
            CHINESE_DIGITS.index(ones) + 1 if ones else 0)
    if match := _HUNDREDS.fullmatch(token):
        hundreds, ones, tens = match.groups()
        return (CHINESE_DIGITS.index(hundreds) + 1) * 100 + (
            CHINESE_DIGITS.index(ones) + 1 if ones else parse_chinese_numeral(tens) if tens else 0)
    return None


def normalize_account_label(label: str) -> str:
    """Normalize row captions while retaining economically distinct line items."""
    label = re.sub(r"\s+", "", unicodedata.normalize("NFKC", label)).strip("|*：:.，,")
    while match := _PREFIX.match(label):
        label = label[match.end():]
    label = _TRAILING_NOTE.sub("", label)
    label = _TRAILING_ORDINAL.sub("", label)
    label = _ROW_QUALIFIER.sub("", label).strip("：:、.，,")
    # Some extracted PDF rows put the punctuation for 减 / 加 after the caption.
    if label.startswith(("减营业", "加营业", "减所得税")):
        label = label[1:]
    return ACCOUNT_ALIASES.get(label, label)
