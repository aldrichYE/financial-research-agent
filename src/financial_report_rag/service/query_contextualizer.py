"""Inherit only recognized issuer, reporting period, scope and metric slots."""
import re

from ..data.company_identity import CompanyDirectory, _verified_aliases, normalize_name
from ..retrieval.bm25_store import _ACCOUNT_CAPTIONS
from ..retrieval.evidence import _report_year_mentions
from ..retrieval.query_rewrite import broad_slot_residue, extract_broad_slots

_METRICS = tuple(sorted({*("净利润", "营业成本", "毛利率", "投资收益", "员工人数", "研发投入", "现金流量净额"),
                         *(term for group in _ACCOUNT_CAPTIONS for part in group for term in part)},
                        key=lambda s: (-len(s), s)))
_METRIC_RE = re.compile("|".join(map(re.escape, _METRICS)))
_QUARTER = re.compile(r"\s*(?:[Qq]\s*[1-4](?!\d)|第?[一二三四1-4]季度|[一二三四]季报|上半年|半年度)")
_SCOPE = re.compile(r"归属于?母公司(?:普通股股东|所有者|股东)|(母公司(?:口径)?|单体(?:口径)?|合并(?:口径)?)")
_POINTER = re.compile(r"这两家|这两家公司|前者|后者|该公司|该企业|这家公司|这家|它")
_FILLER = re.compile(r"^(?:那么?|请问|那么请问|那请问|再问)?\s*|(?:又?是?多少|有什么区别|情况如何|呢|怎么样|是多少|是什么|的|口径|对比|比较|各自|分别|和|与|[？?，,。\s])+$")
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
    return slots, leftovers.strip()


def _complete_clarification(query, directory, result, turn):
    card = turn.get("clarification") or {}
    if card.get("needed") is not True:
        return None
    slots, residue = extract_broad_slots(query)
    matched = directory.match_query(query, target=next(iter(result["resolved_slots"]["metric"]), ""))
    if matched.status == "ambiguous":
        return None
    text = normalize_name(query)
    aliases = {}
    for company in matched.companies:
        candidates = sorted(directory.aliases_for(company), key=lambda s: (-len(s), s))
        for alias in candidates:
            if alias in text:
                aliases[company] = (text.index(alias), alias)
                break
    ordered = sorted(aliases, key=aliases.get)
    slots["company"] = ordered
    # The reply is already sufficient to stand alone.
    if ordered and slots["year"] and (slots["metric"] or slots["broad_topic"]):
        return None
    residue = normalize_name(residue)
    for company in ordered:
        for alias in sorted(directory.aliases_for(company), key=lambda s: (-len(s), s)):
            residue = residue.replace(alias, " ")
    if broad_slot_residue(residue) or not any(slots.values()):
        return None
    # Preserve the prior request when this is a slot-only reply. The follow-up
    # can change a specific metric to an overview (or the other way around).
    previous = card.get("partial_slots") or {}
    inherited = {name: previous[name] for name in slots if not slots[name] and previous.get(name)}
    if slots["metric"]:
        inherited.pop("broad_topic", None)
    if slots["broad_topic"]:
        inherited.pop("metric", None)
    combined = {**slots, **inherited}
    subject = "与".join(aliases.get(company, (0, company))[1] for company in combined["company"])
    scope = "与".join(combined["scope"])
    anchor = f"{subject}{'、'.join(combined['year'])}{scope}"
    if combined["metric"]:
        verb = "有何差异？" if len(combined["company"]) > 1 else "是多少？"
        standalone = f"{anchor}{'、'.join(combined['metric'])}{verb}"
    elif combined["broad_topic"] or combined["company"]:
        standalone = f"分析{anchor}的{combined['broad_topic'] or '整体财务与经营表现'}"
    else:
        standalone = f"{anchor}财报"
    return {**result, "rewritten": standalone != query, "clarification_completed": True,
            "standalone_query": standalone, "inherited_slots": inherited,
            "history_turns_used": [turn["turn_id"]] if turn.get("turn_id") else [],
            "resolved_slots": combined}


def contextualize_query(question, history, max_turns=3, *, documents=None):
    """No model output is read. An ambiguous or free-form question stays intact."""
    query = question.strip()
    directory = _directory(documents)
    slots, residue = _extract(query, directory)
    result = {"rewritten": False, "original_query": query, "standalone_query": query,
              "inherited_slots": {}, "history_turns_used": [], "resolved_slots": slots}
    recent = list(history)[-max_turns:] if max_turns > 0 else []
    if recent and (recent[-1].get("clarification") or {}).get("needed") is True:
        return _complete_clarification(query, directory, result, recent[-1]) or result
    pointer = _POINTER.search(query)
    if (max_turns <= 0 or slots["company"] or len(slots["metric"]) > 1
            or not (pointer or slots["year"] or slots["scope"] or slots["metric"])
            or _FILLER.sub("", residue).strip()):
        return result

    for turn in reversed(recent):
        prior = turn.get("standalone_query") or turn.get("original_query") or ""
        if turn.get("status") in {"error", "not_found"} or not isinstance(prior, str):
            continue
        previous, _ = _extract(prior, directory)
        if not previous["company"]:
            continue
        when = pointer[0] if pointer else ""
        owners = previous["company"]
        if when in {"前者", "后者", "这两家", "这两家公司"}:
            if len(owners) != 2 or not _COMPARE.search(prior):
                return result
            if when in {"前者", "后者"}:
                owners = [owners[when == "后者"]]
        elif len(owners) != 1:
            return result
        inherited = {"company": owners}
        for name in ("year", "scope", "metric"):
            if not slots[name] and len(previous[name]) == 1:
                inherited[name] = previous[name]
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
