"""Inherit only recognized issuer, reporting period, scope and metric slots."""
import re

from ..data.company_identity import CompanyDirectory, _verified_aliases, normalize_name
from ..retrieval.bm25_store import _ACCOUNT_CAPTIONS
from ..retrieval.evidence import _report_year_mentions

_METRICS = tuple(sorted({*("净利润", "营业成本", "毛利率", "投资收益", "员工人数", "研发投入", "现金流量净额"),
                         *(term for group in _ACCOUNT_CAPTIONS for part in group for term in part)},
                        key=lambda s: (-len(s), s)))
_METRIC_RE = re.compile("|".join(map(re.escape, _METRICS)))
_QUARTER = re.compile(r"\s*(?:[Qq]\s*[1-4](?!\d)|第?[一二三四1-4]季度|[一二三四]季报|上半年|半年度)")
_SCOPE = re.compile(r"归属于?母公司(?:普通股股东|所有者|股东)|(母公司(?:口径)?|单体(?:口径)?|合并(?:口径)?)")
_POINTER = re.compile(r"这两家|这两家公司|前者|后者|该公司|该企业|这家公司|这家|它")
_FILLER = re.compile(
    r"(?:^|\s*)(?:那么?|请问|那么请问|那请问|再问|改回|切回|切换(?:为|到|成)?|换(?:成|为|回)|改(?:成|为)|再看|只看|还是|仍然|仍看|继续看|看下|看看|查下|查一下)\s*"
    r"|(?:又?是?多少|有什么区别|情况如何|呢|怎么样|是多少|是什么|的|口径|对比|比较|各自|分别|和|与|[？?，,。\s])+"
)
_COMPARE = re.compile(r"相比|比较|对比|\bvs\b|与|和", re.I)


def _directory(documents):
    if documents is not None:
        return CompanyDirectory(documents)
    return CompanyDirectory([{"companies": [row["legal_name"]], "aliases": []} for row in _verified_aliases().values()])


def _extract(text, directory):
    periods = []
    leftovers = text
    for match in reversed(list(_report_year_mentions(text))):
        suffix = _QUARTER.match(text[match.end():])
        end = suffix.end() + match.end() if suffix else match.end()
        periods.insert(0, text[match.start():end].strip())
        leftovers = leftovers[:match.start()] + " " + leftovers[end:]
    matches = list(_METRIC_RE.finditer(text))
    metrics = list(dict.fromkeys(match[0] for match in matches))
    target = metrics[0] if metrics else ""
    companies = directory.match_query(text, target=target).companies
    if not companies:
        probe = _FILLER.sub(" ", leftovers).strip()
        if probe:
            companies = directory.match_query(probe, target=target).companies
    normalized = normalize_name(text)

    def position(company):
        return min((normalized.find(alias) for alias in directory.aliases_for(company) if alias in normalized),
                   default=len(normalized))

    scopes = list(dict.fromkeys("合并口径" if match[1].startswith("合并") else "母公司口径"
                               for match in _SCOPE.finditer(text) if match[1]))
    slots = {"company": sorted(companies, key=position), "year": list(dict.fromkeys(periods)),
             "scope": scopes, "metric": metrics}
    leftovers = _METRIC_RE.sub(" ", leftovers)
    leftovers = _SCOPE.sub(lambda match: " " if match[1] else match[0], leftovers)
    leftovers = _POINTER.sub(" ", leftovers)
    for company in companies:
        for alias in sorted(directory.aliases_for(company), key=len, reverse=True):
            pattern = re.escape(alias)
            if alias.isascii():
                pattern = rf"(?<![A-Za-z0-9]){pattern}(?![A-Za-z0-9])"
            leftovers = re.sub(pattern, " ", leftovers, flags=re.IGNORECASE)
    return slots, leftovers.strip()


def contextualize_query(question, history, max_turns=3, *, documents=None):
    """No model output is read. An ambiguous or free-form question stays intact."""
    query = question.strip()
    directory = _directory(documents)
    slots, residue = _extract(query, directory)
    result = {"rewritten": False, "original_query": query, "standalone_query": query,
              "inherited_slots": {}, "history_turns_used": [], "resolved_slots": slots}
    pointer = _POINTER.search(query)
    company_switch_followup = bool(slots["company"] and not pointer and not slots["metric"])
    if (max_turns <= 0
            or (slots["company"] and not company_switch_followup)
            or len(slots["metric"]) > 1
            or not (pointer or slots["company"] or slots["year"] or slots["scope"] or slots["metric"])
            or _FILLER.sub("", residue).strip()):
        return result

    for turn in reversed(list(history)[-max_turns:]):
        prior = turn.get("standalone_query") or turn.get("original_query") or ""
        if turn.get("status") in {"error", "not_found"} or not isinstance(prior, str):
            continue
        previous, _ = _extract(prior, directory)
        if not previous["company"]:
            continue
        when = pointer[0] if pointer else ""
        inherited = {}
        if not slots["company"]:
            owners = previous["company"]
            if when in {"前者", "后者", "这两家", "这两家公司"}:
                if len(owners) != 2 or not _COMPARE.search(prior):
                    return result
                if when in {"前者", "后者"}:
                    owners = [owners[when == "后者"]]
            elif len(owners) != 1:
                return result
            inherited["company"] = owners
        for name in ("year", "scope", "metric"):
            if not slots[name] and len(previous[name]) == 1:
                inherited[name] = previous[name]
        if not inherited:
            return result
        combined = {**slots, **inherited}
        if not combined["year"] or not combined["metric"]:
            return result
        subjects = "与".join(combined["company"])
        period = "、".join(combined["year"])
        scope = "与".join(combined["scope"])
        metric = combined["metric"][0]
        verb = "有何差异？" if len(combined["company"]) > 1 else "是多少？"
        return {**result, "rewritten": True, "standalone_query": f"{subjects}{period}{scope}{metric}{verb}",
                "inherited_slots": inherited, "history_turns_used": [turn["turn_id"]] if turn.get("turn_id") else [],
                "resolved_slots": combined}
    return result
