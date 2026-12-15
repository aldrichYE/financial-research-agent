"""Exact issuer identities from registered reports and source-verified aliases."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import unicodedata


_QUERY_NAME_BOUNDARY = re.compile(
    r"的|在|于|与|和|及|相比|比较|对比|分别|各自|哪个|哪家|谁|vs(?=\s|[^a-z]|$)"
    r"|今年|去年|当年|上年|最新|本期|业务范围|業務範圍|主营业务|经营范围|商业模式|核心竞争力|风险|最近|近(?=[一二三四五六七八九十0-9])|年报|季报|财报|母公司|单体|合并|营业(?:总)?收入|营收|净利润|研发人员|研发投入|经营活动|现金流"
    r"|经营(?:情况|表现|状况|概况|概览)|财务(?:情况|表现|状况|概况|概览)|整体表现|怎么样|表现如何|概况|概览"
)


def normalize_name(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


@lru_cache(maxsize=1)
def _verified_aliases() -> dict:
    path = Path(__file__).with_name("company_registry.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["schema"] != "financial.verified_company_aliases.v1":
        raise ValueError("Unknown company registry version")
    return {normalize_name(row["legal_name"]): row for row in payload["companies"]}


@dataclass(frozen=True)
class CompanyMatch:
    status: str
    companies: tuple[str, ...] = ()


class CompanyDirectory:
    def __init__(self, documents):
        self._legal = {}
        self._aliases = defaultdict(set)
        verified = _verified_aliases()
        active = set()
        for doc in documents:
            for name in doc["companies"]:
                key = normalize_name(name)
                self._legal[key] = name
                self._aliases[key].add(name)
                self._aliases[normalize_name(re.sub(r"(?:股份有限公司|有限责任公司|有限公司)$", "", name))].add(name)
                if key in verified:
                    active.add(key)
                    for alias in verified[key]["aliases"] + verified[key].get("search_aliases", []):
                        self._aliases[normalize_name(alias)].add(name)
            # A key from a record with conflicting legal names cannot assign ownership.
            if len(doc["companies"]) == 1:
                for alias in doc["aliases"]:
                    self._aliases[normalize_name(alias)].add(doc["companies"][0])
        self._aliases.pop("", None)
        version_data = [sorted((alias, sorted(names)) for alias, names in self._aliases.items()),
                        [verified[key] for key in sorted(active)]]
        self.sha256 = hashlib.sha256(json.dumps(version_data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def aliases_for(self, name: str) -> set[str]:
        """Return only aliases that identify this issuer by themselves."""
        return {alias for alias, companies in self._aliases.items() if companies == {name}}

    def resolve(self, label: str) -> CompanyMatch:
        alias = normalize_name(label)
        if alias in self._legal:
            return CompanyMatch("unique", (self._legal[alias],))
        names = tuple(sorted(self._aliases.get(alias, ())))
        return CompanyMatch({0: "unknown", 1: "unique"}.get(len(names), "ambiguous"), names)

    def match_query(self, query: str, *, target: str = "") -> CompanyMatch:
        text = normalize_name(query)
        covered = set()
        companies = set()
        ambiguous = False
        for alias in sorted(self._aliases, key=lambda value: (-len(value), value)):
            for match in re.finditer(re.escape(alias), text):
                start, end = match.span()
                left, tail = text[:start], text[end:]
                if alias[0].isascii() and re.search(r"[a-z0-9]$", left):
                    continue
                if alias.isdigit() and re.fullmatch(r"(19|20)\d\d", alias) and tail.startswith("年"):
                    continue
                if alias.isdigit() and re.match(r"\d", tail) and not re.match(r"(?:19|20)\d{2}\s*(?:年|q[1-4])", tail):
                    continue
                if tail and re.match(r"[a-z\u4e00-\u9fff]", tail) and not _QUERY_NAME_BOUNDARY.match(tail):
                    if not target or not tail.startswith(normalize_name(target)):
                        continue
                span = set(range(start, end))
                if covered & span:
                    continue
                covered.update(span)
                resolved = self.resolve(alias)
                ambiguous |= resolved.status == "ambiguous"
                companies.update(resolved.companies)
        status = "ambiguous" if ambiguous else {0: "unknown", 1: "unique"}.get(len(companies), "multiple")
        return CompanyMatch(status, tuple(sorted(companies)))

    def same_company(self, left: str, right: str) -> bool:
        if not left or not right:
            return False
        a, b = self.resolve(left), self.resolve(right)
        if a.status == "unique" or b.status == "unique":
            return a.status == b.status == "unique" and a.companies == b.companies
        return a.status == b.status == "unknown" and normalize_name(left) == normalize_name(right)
