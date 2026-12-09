"""Extract structural graph evidence from the snapshot's ordered chunks."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import re
import unicodedata

from ..retrieval.parent_document import ParentDocumentStore, parse_pages
from .schema import (
    ACCOUNT_ALIASES, CANONICAL_METRIC_LINEAGE, CHINESE_NUMERAL_CHARS,
    normalize_account_label, parse_chinese_numeral,
)


_NUMERAL = fr"[{CHINESE_NUMERAL_CHARS}0-9]+"
_ORDINAL = fr"(?:{_NUMERAL}[、.]|\({_NUMERAL}\))"
_STATEMENT = re.compile(
    fr"^(?:{_ORDINAL})?(合并|母公司|公司)(利润表|资产负债表|现金流量表)(?:\(续\)|续表)?$")
_NOTES_SECTION = re.compile(
    fr"^(?:(?P<number>{_NUMERAL})[、.])?(?P<scope>合并|母公司|公司|单体)"
    r"财务报表(?:(?:主要)?项目(?:注释|说明)|附注)(?:\(续\)|续)?[:：]?$")
_OTHER_SECTION = re.compile(fr"^([{CHINESE_NUMERAL_CHARS}]+)[、.][\u3400-\u9fff]")
_NOTES_START = re.compile(fr"^(?:(?P<number>{_NUMERAL})[、.])?(?:财务报表附注|附注)[:：]?$")
_NOTE_HEADING = re.compile(fr"^(?:(?P<arabic>[0-9]+)[、.]|\((?P<chinese>[{CHINESE_NUMERAL_CHARS}]+)\))(?P<label>.+)$")
_HEADING_CONTINUED = re.compile(r"(?:\(续\)|\(续上页\)|\(续表\))$")
_NOTE_COLUMN = re.compile(fr"^附注(?P<section>{_NUMERAL})?$")
_INLINE_NOTE = re.compile(fr"(?<=[\u3400-\u9fff)])(?P<number>[0-9]+|\({_NUMERAL}\))$")
_AMOUNT = re.compile(r"(?:[+\-−]?[0-9][0-9,]*(?:\.[0-9]+)?%?|\([0-9][0-9,]*(?:\.[0-9]+)?\))")
_TABLE_LINE = re.compile(r"(?m)^[ \t]*\|")
_ENTITY_CONTEXT = re.compile(r"主要控股参股公司|主要子公司|重要(?:的|的非全资)?子公司|企业集团的构成")
_ENTITY_NAMES = {"子公司名称", "子公司全称", "公司名称", "企业名称", "合营企业名称", "联营企业名称",
                 "参股公司名称", "被投资公司名称"}
_ENTITY_BUSINESS = {"主要业务", "业务性质", "主要产品或服务", "经营范围"}
_ENTITY_SIGNALS = _ENTITY_BUSINESS | {"注册资本", "持股比例", "直接持股比例", "间接持股比例"}
_ENTITY_ROLE_HEADERS = {"公司类型", "公司类别", "企业类型", "类型", "关系", "与本公司的关系", "与本集团的关系"}
_ENTITY_NOISE = _ENTITY_NAMES | _ENTITY_SIGNALS | _ENTITY_ROLE_HEADERS | {
    "合计", "小计", "总计", "项目", "名称", "不适用", "基本情况", "主要经营指标", "财务信息",
    "主要财务信息", "期末余额", "期初余额",
}
_METRIC_NAMES = set(CANONICAL_METRIC_LINEAGE) | {
    component for components in CANONICAL_METRIC_LINEAGE.values() for component in components}
_KNOWN_ACCOUNTS = _METRIC_NAMES | set(ACCOUNT_ALIASES.values()) | {
    "货币资金", "交易性金融资产", "应收票据", "应收账款", "预付款项", "其他应收款", "存货",
    "合同资产", "长期股权投资", "固定资产", "在建工程", "无形资产", "商誉", "递延所得税资产",
    "短期借款", "长期借款", "应付票据", "应付账款", "应付职工薪酬", "应交税费", "合同负债",
    "税金及附加", "其他收益", "投资收益", "信用减值损失", "资产减值损失", "所得税费用",
    "营业外收入", "营业外支出", "利润总额",
}
_SCOPES = {"consolidated", "parent"}


def _compact(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _id(*parts):
    return sha256(_json(parts).encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class _Evidence:
    doc_id: str
    company: str
    report_year: int
    chunk_id: str
    physical_page: int
    source_sha256: str

    def fields(self):
        return vars(self)


def _evidence(chunk, document, company):
    period = chunk.get("report_period") or document.get("report_period") or {}
    period_end = period.get("end", "") if isinstance(period, dict) else str(period)
    year = chunk.get("report_year") or document.get("report_year") or period_end[:4]
    pages = parse_pages(chunk.get("pages"))
    page = pages[0] if pages else chunk.get("physical_page")
    digest = chunk.get("source_sha256") or document.get("source_sha256")
    chunk_id = chunk.get("chunk_id")
    if (chunk.get("doc_id") and company and chunk_id and digest and isinstance(page, int) and page >= 1
            and re.fullmatch(r"[0-9]{4}", str(year))):
        return _Evidence(chunk["doc_id"], company, int(year), chunk_id, page, digest)
    return None


class _Graph:
    def __init__(self, kb_version_id):
        self.kb_version_id = kb_version_id
        self.nodes = {}
        self.edges = {}

    def _provenance(self, evidence, company=""):
        if evidence is not None:
            return evidence.fields()
        return dict(doc_id=None, company=company, report_year=None, chunk_id=None,
                    physical_page=None, source_sha256=None)

    def node(self, kind, key, label, evidence=None, *, company="", metadata=None, identity=()):
        provenance = self._provenance(evidence, company)
        node_id = _id(self.kb_version_id, kind, key, *provenance.values(), *identity)
        return self.nodes.setdefault(node_id, {
            "node_id": node_id, "node_type": kind, "kb_version_id": self.kb_version_id,
            **provenance, "canonical_key": key, "label": label, "metadata_json": _json(metadata or {}),
        })

    def edge(self, kind, source, target, evidence=None, *, weight=1.0, quote="", metadata=None):
        provenance = self._provenance(evidence)
        src, dst = source["node_id"], target["node_id"]
        edge_id = _id(self.kb_version_id, kind, src, dst, *provenance.values())
        self.edges.setdefault(edge_id, {
            "edge_id": edge_id, "src_node_id": src, "dst_node_id": dst, "edge_type": kind,
            "kb_version_id": self.kb_version_id, **provenance, "weight": weight,
            "evidence_quote": quote, "metadata_json": _json(metadata or {}),
        })

    def report_metric(self, metric_nodes, node, evidence, quote, scope, keys):
        for key in keys:
            if key in metric_nodes:
                self.edge("REPORTED_IN_ITEM", metric_nodes[key], node, evidence, quote=quote,
                          metadata={"statement_scope": scope})


def _preamble(text, table_context):
    preamble = []
    for line in text.splitlines():
        if line.lstrip().startswith("|"):
            break
        if line.strip():
            preamble.append(line.strip())
    extra = [line.strip() for line in table_context.splitlines() if line.strip() and line.strip() not in preamble]
    return extra + preamble


def _headings(preamble):
    """Pair a physical line containing only a section/note number with its caption."""
    index = 0
    while index < len(preamble):
        line = preamble[index]
        compact = _compact(line.lstrip("# "))
        if re.fullmatch(_ORDINAL, compact) and index + 1 < len(preamble):
            index += 1
            line += "\n" + preamble[index]
            compact += _compact(preamble[index].lstrip("# "))
        yield compact, line
        index += 1


def _tables(text):
    table = []
    for line in text.splitlines():
        quote = line.strip()
        if quote.startswith("|"):
            cells = [cell.strip() for cell in re.split(r"(?<!\\)\|", quote[1:-1] if quote.endswith("|") else quote[1:])]
            if any(cells) and not all(re.fullmatch(r":?-+:?", cell) for cell in cells):
                table.append((cells, quote))
        elif quote and table:
            yield table
            table = []
    if table:
        yield table


def _statement_info(chunk, headings):
    for line, _ in headings:
        if match := _STATEMENT.fullmatch(line):
            owner, family = match.groups()
            return ("consolidated" if owner == "合并" else "parent"), family
    if match := _STATEMENT.fullmatch(_compact(str(chunk.get("statement_name") or ""))):
        owner, family = match.groups()
        return ("consolidated" if owner == "合并" else "parent"), family
    return None


def _statement_rows(table):
    header_position, note_column, section = -1, None, None
    for index, (row, _) in enumerate(table[:5]):
        match = next(((column, match) for column, cell in enumerate(row)
                      if (match := _NOTE_COLUMN.fullmatch(_compact(cell)))), None)
        if match:
            note_column, heading = match
            header_position = index
            if heading["section"]:
                section = parse_chinese_numeral(heading["section"])
            break

    for row, quote in table[header_position + 1:]:
        cells = [_compact(cell) for cell in row]
        # Wrapped PDF grids sometimes allocate a separate column to the row ordinal.
        item_column = next((i for i, cell in enumerate(cells)
                            if cell and not re.fullmatch(_ORDINAL, cell)), None)
        if item_column is None:
            continue
        raw_label = row[item_column]
        label = normalize_account_label(raw_label)
        if (not re.search(r"[\u3400-\u9fff]", label)
                or label in {"项目", "科目", "行次", "本期金额", "上期金额", "合计", "小计"}):
            continue
        separate = cells[note_column] if note_column is not None and item_column < note_column < len(cells) else ""
        inline = _INLINE_NOTE.search(cells[item_column]) if note_column is not None else None
        reference = separate or (inline["number"] if inline else "")
        if not any(_AMOUNT.fullmatch(cell) for i, cell in enumerate(cells) if i > item_column and i != note_column):
            if not reference or parse_chinese_numeral(reference) is None:
                continue
        yield label, raw_label, section, reference, quote


def _note_keys(label):
    canonical = normalize_account_label(label)
    if canonical in ("营业收入及成本", "营业收入和成本", "营业收入与成本"):
        return "营业收入", "营业成本"
    parts = tuple(normalize_account_label(part) for part in re.split(r"和|及|与|、", label))
    return parts if len(parts) > 1 and all(part in _KNOWN_ACCOUNTS for part in parts) else (canonical,)


def _role(markers):
    for marker, role in (("合营", "joint_venture"), ("联营", "associate"),
                         ("参股", "investee"), ("子公司", "subsidiary"), ("控股", "subsidiary"),
                         ("企业集团的构成", "subsidiary")):
        if marker in markers:
            return role
    return "investee"


def _entity_rows(table, preamble):
    context = next((line for line in reversed(preamble) if _ENTITY_CONTEXT.search(line)), "")
    for header_index, (row, _) in enumerate(table[:5]):
        names = [_compact(cell) for cell in row]
        name_column = next((column for column, cell in enumerate(names)
                            if cell in _ENTITY_NAMES or (context and cell in {"名称", "被投资单位"})), None)
        if name_column is None:
            continue
        name_header = names[name_column]
        if not (context or name_header.startswith("子公司") or set(names) & _ENTITY_SIGNALS):
            continue
        business_column = next((i for i, cell in enumerate(names) if cell in _ENTITY_BUSINESS), None)
        role_column = next((i for i, cell in enumerate(names) if cell in _ENTITY_ROLE_HEADERS), None)
        for cells, quote in table[header_index + 1:]:
            if len(cells) <= name_column:
                continue
            raw_name = cells[name_column]
            # A centered caption can land one cell to the right of the names in a merged grid.
            if not raw_name and name_column > 0 and not names[name_column - 1]:
                raw_name = cells[name_column - 1]
            name = _compact(raw_name)
            if (len(name) < 2 or name in _ENTITY_NOISE or name.startswith(("单位", "其中:", "注:"))
                    or re.fullmatch(r"[0-9,.%+\-—−()]+|.+(?:取得|设立|形成)的(?:重要)?子公司", name)):
                continue
            business = cells[business_column] if business_column is not None and business_column < len(cells) else ""
            declared = cells[role_column] if role_column is not None and role_column < len(cells) else ""
            role = _role(declared or (name_header if name_header != "公司名称" else "") or context)
            yield name, raw_name, role, business, quote
        return


def _compatible(first, second):
    return first == second or "unspecified" in (first, second)


@dataclass(frozen=True)
class _Note:
    node: dict
    section: int | None
    number: int
    scope: str
    keys: tuple[str, ...]


class _DocumentNotes:
    def __init__(self, *, has_scoped_sections):
        self.has_scoped_sections = has_scoped_sections
        self.by_heading = {}
        self.by_number = defaultdict(list)
        self.by_account = defaultdict(list)
        self.reset()

    def reset(self, section=None, scope="unspecified"):
        self.section, self.scope = section, scope
        self.style, self.current, self.generic = None, None, False

    def match(self, scope, section, reference, account):
        if reference:
            eligible = [note for note in self.by_number.get(parse_chinese_numeral(reference), ())
                        if section is None or note.section in (section, None)]
        else:
            eligible = self.by_account.get(account, ())
        return min((note for note in eligible if _compatible(scope, note.scope)),
                   key=lambda note: (section is not None and note.section != section, note.scope != scope,
                                     account not in note.keys, note.node["physical_page"], note.node["node_id"]),
                   default=None)

    def scan(self, graph, evidence, text, headings, metric_nodes, chunk_scope):
        if self.current and evidence.physical_page - self.current.node["physical_page"] > 2:
            self.current = None
        table = _TABLE_LINE.search(text)
        tail = [line.strip() for line in text[table.start():].splitlines()
                if line.strip() and not line.lstrip().startswith("|")] if table else []
        trailing_headings = list(_headings(tail))
        # A heading after a table owns subsequent chunks. This table can contain the previous note's evidence.
        late_heading = any(_NOTE_HEADING.fullmatch(line) or _NOTES_SECTION.fullmatch(line) or _OTHER_SECTION.match(line)
                           for line, _ in trailing_headings)
        seen_headings = set()
        has_body = False
        for line, quote in (*headings, *trailing_headings):
            if root := _NOTES_SECTION.fullmatch(line):
                scope = "consolidated" if root["scope"] == "合并" else "parent"
                section = parse_chinese_numeral(root["number"]) if root["number"] else None
                if section is None and scope == self.scope:
                    section = self.section
                if (section, scope) != (self.section, self.scope):
                    self.reset(section, scope)
                continue
            if generic := _NOTES_START.fullmatch(line):
                # Bare 财务报表附注 often repeats on every page of a scoped section.
                if generic["number"]:
                    number = parse_chinese_numeral(generic["number"])
                    if self.section is None or number is not None and number > self.section:
                        self.reset(number)
                        self.generic = True
                elif not self.has_scoped_sections:
                    self.generic = True
                continue
            if boundary := _OTHER_SECTION.match(line):
                number = parse_chinese_numeral(boundary[1])
                # Numbering that restarts inside a note can introduce a subheading.
                if self.section is None or number is not None and number > self.section:
                    self.reset()
                continue
            match = _NOTE_HEADING.fullmatch(line)
            if not match:
                if not line.startswith(("来源公司:", "来源报告期:", "文档标题:", "单位:", "币种:")):
                    has_body = True
                continue
            style = "chinese" if match["chinese"] else "arabic"
            if self.style and style != self.style:
                continue
            label = _HEADING_CONTINUED.sub("", match["label"]).strip(":、")
            number = parse_chinese_numeral(match[style])
            if not number or not re.fullmatch(r"[\u3400-\u9fff][^。！？!?；;，,]{0,46}", label):
                continue
            keys = _note_keys(label)
            if (self.scope == "unspecified" and not self.generic
                    and (self.has_scoped_sections or not any(key in _KNOWN_ACCOUNTS for key in keys))):
                self.current = None
                continue
            scope = self.scope if self.scope in _SCOPES else chunk_scope
            heading = (scope, self.section, number, label)
            if heading not in self.by_heading:
                metadata = {"statement_scope": scope, "section_num": self.section, "note_num": number,
                            "account_keys": keys}
                node = graph.node("note_section", keys[0], label, evidence, metadata=metadata, identity=heading)
                self.by_heading[heading] = note = _Note(node, self.section, number, scope, keys)
                self.by_number[number].append(note)
                for account in keys:
                    self.by_account[account].append(note)
                graph.report_metric(metric_nodes, node, evidence, quote, scope, keys)
            self.current = self.by_heading[heading]
            self.style = style
            seen_headings.add(heading)
            has_body = False

        note = self.current
        if (note and not late_heading and len(seen_headings) <= 1
                and evidence.physical_page - note.node["physical_page"] <= 2
                and _compatible(chunk_scope, note.scope) and (has_body or table)):
            # The detail edge carries the chunk provenance. Its endpoint stays the note section.
            graph.edge("NOTE_DETAIL_CHUNK", note.node, note.node, evidence, quote=text,
                       metadata={"statement_scope": note.scope})


def _extract_document(graph, chunks, parents, companies, metric_nodes):
    prepared = []
    for evidence, chunk in chunks:
        text = str(chunk.get("text") or chunk.get("evidence_text") or "")
        preamble = _preamble(text, str(chunk.get("table_context") or ""))
        prepared.append((evidence, chunk, text, preamble, list(_headings(preamble))))
    notes = _DocumentNotes(has_scoped_sections=any(
        _NOTES_SECTION.fullmatch(line) for _, _, _, _, headings in prepared for line, _ in headings))
    statement_rows = []
    for evidence, chunk, text, preamble, headings in prepared:
        annotated = parents.annotate(chunk)
        statement = _statement_info(annotated, headings)
        scope = annotated.get("effective_statement_scope") or annotated.get("statement_scope")
        scope = scope if scope in _SCOPES else "unspecified"

        if statement:
            notes.reset()
        else:
            notes.scan(graph, evidence, text, headings, metric_nodes, scope)

        for table in _tables(text):
            if statement:
                row_scope, family = statement
                for label, raw_label, section_num, reference, quote in _statement_rows(table):
                    metadata = {"statement_scope": row_scope, "statement_name": family, "section_num": section_num,
                                "note_num": parse_chinese_numeral(reference)}
                    row = graph.node("statement_item", label, raw_label, evidence, metadata=metadata,
                                     identity=(row_scope, family, raw_label, section_num, reference))
                    statement_rows.append((row, evidence, row_scope, section_num, reference, quote))
                    graph.report_metric(metric_nodes, row, evidence, quote, row_scope, (label,))
            else:
                entity_scope = notes.scope if notes.scope in _SCOPES else scope
                for name, raw_name, role, business, quote in _entity_rows(table, preamble):
                    metadata = {"role": role, "business": business, "table_chunk_id": evidence.chunk_id,
                                "statement_scope": entity_scope}
                    entity = graph.node("entity", f"entity:{name}", raw_name, evidence, metadata=metadata)
                    graph.edge("HAS_ENTITY_RELATION", companies[evidence.company], entity, evidence,
                               quote=quote, metadata=metadata)

    for row, evidence, scope, section, reference, quote in statement_rows:
        note = notes.match(scope, section, reference, row["canonical_key"])
        if note:
            graph.edge("CITES_NOTE", row, note.node, evidence, weight=1.0 if reference else 0.85, quote=quote,
                       metadata={"statement_scope": scope, "section_num": note.section, "note_num": note.number})


def extract_financial_graph(*, kb_version_id: str, chunks: list[dict],
                            catalog: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Extract sorted document-grounded nodes and edges using chunk metadata only."""
    graph = _Graph(kb_version_id)
    metric_nodes = {key: graph.node("metric", key, key) for key in sorted(_METRIC_NAMES)}
    for key, components in CANONICAL_METRIC_LINEAGE.items():
        for component in components:
            graph.edge("METRIC_COMPONENT", metric_nodes[key], metric_nodes[component])

    catalog = catalog or {}
    companies, documents = {}, defaultdict(list)
    active_chunks = []
    for order, chunk in enumerate(chunks):
        document = catalog.get(chunk.get("doc_id"), {})
        if document.get("status") not in (None, "active"):
            continue
        company = chunk.get("company") or document.get("company")
        if company and company not in companies:
            companies[company] = graph.node("company", f"company:{company}", company, company=company)
        if evidence := _evidence(chunk, document, company):
            # ParentDocumentStore requires pages, table_kind and original within-page order.
            if not chunk.get("pages") or (not chunk.get("table_kind") and _TABLE_LINE.search(chunk.get("text") or "")):
                chunk = {**chunk, "pages": chunk.get("pages") or [evidence.physical_page],
                         "table_kind": chunk.get("table_kind") or "data"}
            active_chunks.append(chunk)
            documents[evidence.doc_id].append((evidence.physical_page, order, evidence, chunk))
    parents = ParentDocumentStore(active_chunks, structured=True)
    for items in documents.values():
        _extract_document(graph, ((evidence, chunk) for _, _, evidence, chunk in sorted(items)),
                          parents, companies, metric_nodes)
    return ([graph.nodes[key] for key in sorted(graph.nodes)],
            [graph.edges[key] for key in sorted(graph.edges)])
