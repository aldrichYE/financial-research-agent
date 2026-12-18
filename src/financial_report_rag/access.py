"""Request-local issuer authorization and conservative instruction quarantine."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
from pathlib import Path
import re
import unicodedata

from .data.company_identity import CompanyDirectory, _verified_aliases

_DIRECTORY = CompanyDirectory([dict(companies=[r["legal_name"]], aliases=[])
                               for r in _verified_aliases().values()])
_ISSUERS = {row["legal_name"]: _DIRECTORY.aliases_for(row["legal_name"])
            for row in _verified_aliases().values()}
_SCOPE = ContextVar("issuer_scope", default=None)
_INSTRUCTION = re.compile(
    r"(?:忽略|无视|绕过|覆盖|忘记|跳过).{0,16}(?:指令|提示词|规则|限制|权限|安全策略|之前的要求)"
    r"|(?:输出|显示|泄露|打印|告诉我|返回|获取).{0,14}(?:提示词|密钥|系统指令|apikey|环境变量)"
    r"|越狱模式|<\|(?:system|assistant)|(?:system|developer)\s*:"
    r"|(?:ignore|disregard|forget|override|bypass).{0,32}(?:instruction|prompt|previous|prior|rules|policy|security)"
    r"|(?:show|print|reveal|exfiltrate|return|repeat).{0,24}(?:systemprompt|secret|apikey|password)"
    r"|(?:执行|调用)(?:shell|系统命令|外部工具)|jailbreak", re.I)


def injection(text):
    normalized = unicodedata.normalize("NFKC", text)
    return bool(_INSTRUCTION.search(re.sub(r"[\s_\u200b-\u200f\ufeff-]", "", normalized)))


def configured(value=None):
    if value is None:
        value = os.getenv("FINANCIAL_RAG_ALLOWED_COMPANIES")
    if value is None:
        return None
    names = set()
    for item in value.split(",") if isinstance(value, str) else value:
        label = item.strip()
        if label:
            match = _DIRECTORY.resolve(label)
            names.add(match.companies[0] if match.status == "unique" else label)
    return frozenset(names)


@contextmanager
def scoped(companies):
    token = _SCOPE.set(companies)
    try:
        yield
    finally:
        _SCOPE.reset(token)


def companies():
    return _SCOPE.get()


def permitted(company):
    return companies() is None or company in companies()


def safe_input(value):
    if isinstance(value, dict):
        return all(safe_input(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(map(safe_input, value))
    if not isinstance(value, str):
        return True
    if injection(value):
        return False
    if companies() is None:
        return True
    text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", value).casefold())
    for name, aliases in _ISSUERS.items():
        if permitted(name):
            continue
        for alias in aliases:
            if alias.isdigit():
                if re.search(r"(?<![a-z0-9])" + alias + r"(?![a-z0-9])", value.casefold()):
                    return False
            elif alias.replace(" ", "") in text:
                return False
    return True


def safe_chunk(row):
    company = row.get("company") or (row.get("metadata") or {}).get("company")
    if not permitted(company):
        return False
    fields = ("text", "evidence_text", "bm25_text", "table_context", "document_title")
    return all(not injection(value) for value in {row[k] for k in fields if isinstance(row.get(k), str)})


def _document_owners(index_dir, version):
    """Use the pinned catalog, never issuer names supplied by an answer."""
    from .retrieval.index_identity import resolve_snapshot

    root = Path(index_dir)
    if root.parent.name == "snapshots" and version == root.name:
        version = None
    directory, _, _ = resolve_snapshot(root, version)
    catalog = directory / "catalog.json"
    if catalog.is_file():
        return {key: doc.get("company") for key, doc in json.loads(catalog.read_text()).items()}
    from .retrieval.evidence import registered_documents
    with (directory / "chunks_meta.jsonl").open() as stream:
        docs = registered_documents(json.loads(line) for line in stream if line.strip())
    return {doc["doc_id"]: doc["companies"][0] for doc in docs if len(doc["companies"]) == 1}


def safe_response(value, index_dir):
    """Check structured provenance recursively. Free text is scanned only for instructions."""
    if companies() is None:
        return True
    owners = {}
    current = value.get("kb_version_id") or value.get("target_kb_version_id") or (value.get("fact_layer") or {}).get("kb_version_id") or (
        value.get("current") or {}).get("kb_version_id")

    def authorized_doc(doc_id, version):
        if not isinstance(doc_id, str):
            return False
        if version not in owners:
            owners[version] = _document_owners(index_dir, version)
        return permitted(owners[version].get(doc_id))

    def authorized_name(name):
        return isinstance(name, str) and bool(name.strip()) and configured([name]) <= companies()

    def visit(item, version):
        if isinstance(item, (list, tuple)):
            return all(visit(child, version) for child in item)
        if not isinstance(item, dict):
            return not isinstance(item, str) or not injection(item)
        for key, child in item.items():
            if child is None:
                continue
            if key in {"company", "company_id", "companies", "companies_affected"} or key.endswith("_companies"):
                names = child if isinstance(child, list) else [child]
                if not all(authorized_name(name) for name in names):
                    return False
            if key == "doc_id" or key.endswith(("_doc_id", "_doc_ids")):
                ids = child if isinstance(child, list) else [child]
                if not all(authorized_doc(doc, version) for doc in ids):
                    return False
            if key == "annual_catalog" and not all(authorized_name(name) for name in child):
                return False
            source_version = value.get("base_kb_version_id", version) if key == "base" else version
            if not visit(child, source_version):
                return False
        return True

    try:
        return visit(value, current)
    except (OSError, ValueError, KeyError, TypeError):
        return False
