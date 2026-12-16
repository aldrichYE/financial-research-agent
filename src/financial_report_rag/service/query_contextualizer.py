"""Resolve report follow-ups from bounded, version-filtered turn metadata."""
from collections import deque
import re

from ..data.company_identity import CompanyDirectory, _verified_aliases, normalize_name
from ..retrieval.bm25_store import _ACCOUNT_CAPTIONS
from ..retrieval.evidence import _report_year_mentions
from ..retrieval.query_rewrite import LATEST, broad_slot_residue, extract_broad_slots, implicit_subject

_METRICS = tuple(sorted({*("净利润", "营业成本", "毛利率", "投资收益", "员工人数", "研发投入", "现金流量净额"),
                         *(term for group in _ACCOUNT_CAPTIONS for part in group for term in part)},
                        key=lambda s: (-len(s), s)))
_METRIC_RE = re.compile("|".join(map(re.escape, _METRICS)))
_TRACKED_METRIC_RE = re.compile("|".join(map(re.escape, sorted(
    {*_METRICS, "研发费用", "自由现金流", "现金流"}, key=lambda s: (-len(s), s)))))
_QUARTER = re.compile(r"\s*(?:[Qq]\s*[1-4](?!\d)|第?[一二三四1-4]季度|[一二三四]季报|上半年|半年度)")
_SCOPE = re.compile(r"归属于?母公司(?:普通股股东|所有者|股东)|(母公司(?:口径)?|单体(?:口径)?|合并(?:口径)?)")
_POINTER = re.compile(r"这两家公司|这两家|前者|后者|该公司|该企业|这家公司|这家|它|其(?!中|他|余|实)|本公司|这份(?:年报|财报|报告)")
_FILLER = re.compile(
    r"(?:^|\s*)(?:那么?|请问|那么请问|那请问|再问|改回|切回|切换(?:为|到|成)?|换(?:成|为|回)|改(?:成|为)|再看|只看|还是|仍然|仍看|继续看|看下|看看|查下|查一下)\s*"
    r"|(?:又?是?多少|有什么区别|情况如何|呢|怎么样|是多少|是什么|的|口径|对比|比较|各自|分别|和|与|[？?，,。\s])+"
)
_COMPARE = re.compile(r"相比|比较|对比|\bvs\b|与|和", re.I)
_COMPARE_INTENT = re.compile(r"相比|比较|对比|差异|谁.{0,12}(?:更|较)|\bvs\b", re.I)
_PARAMETER = re.compile(r"(?:这个|那个|该|上述|刚才的)(?:参数|指标|数字|数值|数据|结论|结果|风险|要点)")
_SUBTOPIC = re.compile(r"^(?:那[么]?[，,\s]*)?(?:其中|针对(?:上述|上面|刚才的)|基于(?:上述|上面|刚才的))")
_ORDINAL = re.compile(r"第\s*([1-9]\d{0,2}|[一二两三四五六七八九十]{1,3})\s*(?:条|项|点|个(?:风险|要点|措施|原因)?)")
_CONCEPT = re.compile(r"^(?:请问|那(?:么)?[，,\s]*)?(?:什么(?:是|叫)|如何理解)|"
                      r"(?:的定义|是什么|是什么意思|是指什么|的计算公式|怎么(?:算|计算)|如何计算|"
                      r"有什么区别|有何区别)[？?。\s]*$")
_REPORT_ANCHOR = re.compile(r"(?:财报|年报|季报|报告)(?:里|中|所称|显示)|(?:这份|该份)(?:财报|年报|季报|报告)|披露")
_SHORT_YEAR = re.compile(r"(?<!\d)(?:[12]\d|3[0-5])(?=\s*年(?!期|以[上下]|前|后|来|间))")
_RELATIVE_YEAR = re.compile(r"明年|下一(?:个)?(?:财年|年度)|下个财年")
_PREVIOUS_YEAR = re.compile(r"(?:那(?:么)?[，, ]*)?上一(?:个财年|年度|年)(?:呢|是多少)?[？?。]*")
_CHANGE_REASON = re.compile(r"(?:那么?)?的?(?:为什么|为何)?的?(?:会)?(?:同比)?"
                            r"(?:下降|增长|下滑|减少|上升|变动)(?:了|的原因是什么|的原因)?[？?。]*")
_CAUSE = re.compile(r"为什么|为何|原因|主要靠|驱动")
_CHANGE = re.compile(r"变化|变动|上升|提升|增长|下降|下滑|涨跌")
_ANALYSIS = re.compile(r"怎么分析|如何分析|推断|影响|说明了什么|" + _CAUSE.pattern)
_SUMMARY = re.compile(r"总结|汇总|概览|概况|纪要|综述|核心亮点")
_QUALITATIVE_TOPIC = re.compile(
    r"业务范围|業務範圍|主营业务|经营范围|收入结构|商业模式|核心竞争力|供应链风险|经营风险|市场风险|流动性风险|信用风险|汇率风险|合规风险|政策风险|财务风险|"
    r"竞争风险|战略规划|发展战略|经营战略|经营计划|应对措施|重大事项|管理层讨论|"
    r"员工构成|股权结构|公司治理|会计政策|分红政策|风险|战略|展望"
)
_THEME = re.compile(r"盈利能力|经营亮点|整体表现|经营表现|主营业务|财务表现|成本下降|成本上升")
_FOLLOWUP = re.compile(r"^(?:那|那么|再问)|呢[？?。]?$")
_FOREIGN_SCOPE = re.compile(r"全市场|全行业|整个行业|所有(?:公司|车企|企业)|[\w·]{2,}(?:集团|有限公司|股份公司)")
_REFERENCE_MARKER = re.compile(r"\[\s*资料\s*\d+\s*\]")
_TOPIC_LIMIT = 80
_POINT_QUERY_LIMIT = 160


def _expand_years(query):
    def expand(match):
        if re.search(r"(?:近|过去|未来|连续|历时|长达|成立)\s*$", query[:match.start()]):
            return match[0]
        return "20" + match[0]

    return _SHORT_YEAR.sub(expand, query)


def is_concept_question(query, slots):
    return (not any(slots[key] for key in ("company", "year", "scope"))
            and not (_POINTER.search(query) or _PARAMETER.search(query) or _SUBTOPIC.search(query)
                     or _ORDINAL.search(query) or _REPORT_ANCHOR.search(query))
            and bool(_CONCEPT.search(query)))


def topic_metadata(query, metrics=(), *, question_type=None, narrative=False, inference=False):
    """Use the validated answer shape and recognizable themes in the question."""
    qualitative = _QUALITATIVE_TOPIC.search(query)
    theme = _THEME.search(query)
    label = (qualitative or theme)[0] if qualitative or theme else "、".join(metrics)[:_TOPIC_LIMIT]
    if question_type == "compare" or _COMPARE_INTENT.search(query):
        return "compare", (label + "对比") if label else "财务对比"
    if question_type == "summary" or _SUMMARY.search(query):
        return "summary", label or "财报总结"
    if _ANALYSIS.search(query):
        anchor = metrics[0] if metrics and not qualitative else label
        suffix = "分析"
        if _CAUSE.search(query):
            suffix = "变动原因" if _CHANGE.search(query) else "原因"
        return "analysis", (anchor + suffix)[:_TOPIC_LIMIT] if anchor else "财报分析"
    if qualitative:
        return "qualitative", label
    if narrative:
        return ("analysis", label or "财报分析") if inference else ("qualitative", label or "财报披露")
    return "fact", label or "财报事实"


def _ord_value(token):
    if token.isascii():
        return int(token)
    digits = {character: number for number, character in enumerate("零一二三四五六七八九")}
    digits["两"] = 2
    if "十" in token:
        first, last = token.split("十", 1)
        return (digits.get(first, 1) * 10 + digits.get(last, 0)) if len(first) <= 1 and len(last) <= 1 else 0
    return digits.get(token, 0)


def _directory(documents):
    if documents is not None:
        return CompanyDirectory(documents)
    return CompanyDirectory([{"companies": [row["legal_name"]], "aliases": []} for row in _verified_aliases().values()])


def _extract(text, directory, *, track_topic=False):
    metric_pattern = _TRACKED_METRIC_RE if track_topic else _METRIC_RE
    periods = []
    leftovers = text
    for match in reversed(list(_report_year_mentions(text))):
        suffix = _QUARTER.match(text[match.end():])
        end = suffix.end() + match.end() if suffix else match.end()
        periods.insert(0, text[match.start():end].strip())
        leftovers = leftovers[:match.start()] + " " + leftovers[end:]
    matches = list(metric_pattern.finditer(text))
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
    leftovers = metric_pattern.sub(" ", leftovers)
    leftovers = _SCOPE.sub(lambda match: " " if match[1] else match[0], leftovers)
    leftovers = _POINTER.sub(" ", leftovers)
    for company in companies:
        for alias in sorted(directory.aliases_for(company), key=len, reverse=True):
            pattern = re.escape(alias)
            if alias.isascii():
                pattern = rf"(?<![A-Za-z0-9]){pattern}(?![A-Za-z0-9])"
            leftovers = re.sub(pattern, " ", leftovers, flags=re.IGNORECASE)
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
    if previous.get("pending_query") and subject and not slots["metric"] and not slots["broad_topic"]:
        pending = _POINTER.sub("", previous["pending_query"])
        pending = re.sub(r"^(?:我想看|请问|那)", "", pending)
        if slots["year"]:
            pending = LATEST.sub("", re.sub(r"20\d\d年", "", pending))
        standalone = f"{subject}{'、'.join(slots['year'])}{scope}{pending}"
        combined.update(_extract(standalone, directory, track_topic=True)[0])
    elif combined["metric"]:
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


def _referenced_point(number, finding, slots, directory):
    point = next((item for item in (finding.get("payload") or {}).get("points", ())
                  if item["ordinal"] == number), None)
    owners = set(slots["company"])
    years = {int(year[:4]) for year in slots["year"]}
    if (not point or owners != set(point.get("company", ()))
            or not set(point.get("periods", ())) <= years):
        return None
    text = _REFERENCE_MARKER.sub("", point["text"][:_POINT_QUERY_LIMIT]).strip("。！？!? ")
    mentions, _ = _extract(_expand_years(text), directory, track_topic=True)
    if set(mentions["company"]) - owners or mentions["year"] or _REPORT_ANCHOR.search(text):
        return ""
    return text


def _resolve_follow_up_reply(query, turn, directory):
    card = turn.get("follow_up") or {}
    options = card.get("options") or []
    if not card.get("active") or not options:
        return None
    reply = re.sub(r"[\s，,。！!？?]", "", query)
    selected = [option for option in options if option["query"] == query]
    if not selected and re.fullmatch(r"(?:全部|都)(?:看看|看|要|查一下|展开)?(?:吧)?", reply):
        selected = options
    elif not selected and re.fullmatch(r"(?:好的?|可以)?(?:先看|选|展开|看)?第?[1-4一二三四]个?(?:选项)?"
                                      r"(?:[和与、及]第?[1-4一二三四]个?(?:选项)?)*吧?", reply):
        numbers = {_ord_value(token) for token in re.findall("[1-4一二三四]", reply)}
        selected = [option for option in options if option["ordinal"] in numbers]
        if len(selected) != len(numbers):
            return None
    elif not selected:
        for option in options:
            if any(re.fullmatch(r"(?:我想|想|再|先|就)?(?:看|查|了解|看看|说说)?" + re.escape(word) +
                                r"(?:的|那个|这一项)?(?:吧|呢|好了)?", reply)
                   for word in [option["label"], *option["keywords"]]):
                selected.append(option)
        if len(selected) != 1:
            return None
    snapshot = card["context_snapshot"]
    for option in selected:
        if list(directory.match_query(option["query"]).companies) != snapshot["companies"]:
            return None
    standalone = "；".join(option["query"] for option in selected)
    slots, _ = _extract(standalone, directory, track_topic=True)
    kind, topic = topic_metadata(standalone, slots["metric"])
    slots.update(finding_type=kind, topic=topic, root_goal=topic, active_focus=topic)
    result = {"standalone_query": standalone, "resolved_slots": slots,
              "inherited_slots": {key: slots[key] for key in ("company", "year", "scope")}}
    result.update(original_query=query, rewritten=query != standalone,
                  history_turns_used=[turn["turn_id"]] if turn.get("turn_id") else [],
                  selected_topics=[item["topic"] for item in selected],
                  answered_topics=card.get("answered_topics", []))
    return result


def contextualize_query(question, history, max_turns=3, *, documents=None, track_topic=True):
    """Preserve the user's intent while inheriting only unambiguous report slots."""
    original = question.strip()
    query = _expand_years(original) if track_topic else original
    directory = _directory(documents)
    slots, residue = _extract(query, directory, track_topic=track_topic)
    result = {"rewritten": query != original, "original_query": original, "standalone_query": query,
              "inherited_slots": {}, "history_turns_used": [], "resolved_slots": slots}
    last_year = track_topic and bool(_PREVIOUS_YEAR.fullmatch(_SCOPE.sub("", query).strip().replace(" ", "")))
    reason = bool(track_topic and len(slots["metric"]) == 1 and not slots["company"] and
                  _CAUSE.search(query) and _CHANGE_REASON.fullmatch(re.sub(r"\s+", "", residue)))
    if track_topic:
        kind, topic = topic_metadata(query, slots["metric"])
        slots.update(finding_type=kind, topic=topic, root_goal=topic, active_focus=topic)
        if not reason and is_concept_question(query, slots) and not _QUALITATIVE_TOPIC.search(query):
            return result
    recent = deque(history, maxlen=max(0, max_turns))
    if not recent:
        return {**result, "needs_scope": True} if last_year or reason else result
    if track_topic and (selection := _resolve_follow_up_reply(query, recent[-1], directory)):
        return selection
    if recent and (recent[-1].get("clarification") or {}).get("needed") is True:
        completed = _complete_clarification(query, directory, result, recent[-1])
        if completed and track_topic:
            kind, topic = topic_metadata(completed["standalone_query"], completed["resolved_slots"]["metric"])
            completed["resolved_slots"].update(finding_type=kind, topic=topic, root_goal=topic, active_focus=topic)
        return completed or ({**result, "needs_scope": True} if last_year or reason else result)
    pointer = _POINTER.search(query)
    ordinals = list(_ORDINAL.finditer(query)) if track_topic else []
    if len(ordinals) > 1:
        return result
    ordinal = next(iter(ordinals), None)
    parameter = _PARAMETER.search(query) if track_topic else None
    subtopic = _SUBTOPIC.search(query) if track_topic else None
    topical = track_topic and bool((_QUALITATIVE_TOPIC.search(query) or LATEST.search(query))
                                   and implicit_subject(query))
    free = track_topic and bool(reason or topical or ordinal or parameter or subtopic or (
        pointer and (_ANALYSIS.search(query) or _QUALITATIVE_TOPIC.search(query) or slots["metric"])
        and not re.search(r"(?:为什么|为何)(?:会)?这样[？?。]*$", query)))
    company_switch_followup = bool(slots["company"] and not pointer and not slots["metric"])
    simple = last_year or (len(slots["metric"]) <= 1
              and bool(pointer or slots["company"] or slots["year"] or slots["scope"] or slots["metric"])
              and not _FILLER.sub("", residue).strip())
    if ((slots["company"] and not company_switch_followup) or not (simple or free)
            or _FOREIGN_SCOPE.search(query)
            or directory.match_query(query).status == "ambiguous"):
        return result

    for turn in reversed(recent):
        prior = turn.get("standalone_query") or turn.get("original_query") or ""
        if not isinstance(prior, str):
            continue
        previous = turn.get("continuation_slots")
        if not previous:
            previous, _ = _extract(_expand_years(prior) if track_topic else prior, directory,
                                   track_topic=track_topic)
        if track_topic and is_concept_question(prior, previous):
            if last_year or reason:
                return {**result, "needs_scope": True}
            break
        verified = turn.get("finding") or {}
        verified_slots = turn.get("verified_slots") or {}
        if verified_slots and (not previous["company"] or set(previous["company"]) == set(verified_slots["company"])):
            previous = {**previous, **{key: verified_slots[key] for key in ("company", "year") if not previous[key]}}
        if last_year or reason:
            years = previous["year"]
            explicit_pair = pointer and pointer[0] in {"前者", "后者", "这两家", "这两家公司"}
            if (turn.get("status") not in ("answered", "partial")
                    or len(previous["company"]) != (2 if explicit_pair else 1)
                    or (not slots["year"] and len(years) != 1)
                    or (last_year and (len(previous["metric"]) != 1 or len(previous["scope"]) > 1
                                       or not re.fullmatch(r"20\d\d年(?:度)?", years[0])))):
                return {**result, "needs_scope": True}
            if last_year:
                # Reconstructing a scalar question must not discard a ratio,
                # business segment, interim period, or explanation request.
                _, remainder = _extract(_expand_years(prior), directory, track_topic=True)
                simple_tail = _FILLER.sub("", remainder).strip()
                continuation = turn.get("continuation_slots") and _PREVIOUS_YEAR.fullmatch(prior)
                if not continuation and simple_tail not in ("", "元", "万元", "亿元", "千元"):
                    return {**result, "needs_scope": True}
                previous = {**previous, "year": [f"{int(years[0][:4]) - 1}年"]}
        if not previous["company"]:
            continue
        if turn.get("status") in {"error", "not_found"}:
            break
        when = pointer[0] if pointer else ""
        inherited = {}
        if not slots["company"]:
            owners = previous["company"]
            if when in {"前者", "后者", "这两家", "这两家公司"}:
                if len(owners) != 2 or not (_COMPARE.search(prior) or previous.get("finding_type") == "compare"):
                    return result
                if when in {"前者", "后者"}:
                    owners = [owners[when == "后者"]]
            elif len(owners) != 1:
                return result
            inherited["company"] = owners
        for name in ("year", "scope", "metric"):
            if (name == "year" and LATEST.search(query)) or (name == "metric" and topical):
                continue
            if not slots[name] and len(previous[name]) == 1:
                inherited[name] = previous[name]
        if not inherited:
            return result
        combined = {**slots, **inherited}
        if (not combined["year"] and not topical) or (not free and not combined["metric"]):
            return result
        subjects = "与".join(combined["company"])
        period = "、".join(combined["year"])
        scope = "与".join(combined["scope"])
        prior_kind, prior_topic = topic_metadata(prior, previous["metric"])
        prior_topic = previous.get("active_focus") or verified.get("topic") or prior_topic
        prior_kind = previous.get("finding_type") or verified.get("finding_type") or prior_kind
        if free and (not simple or topical):
            detail = _POINTER.sub("", query)
            topic_anchor = prior_topic if subtopic else ""
            if parameter:
                detail = _PARAMETER.sub(prior_topic, detail)
            if ordinal:
                # Numbered references bind to the preceding verified answer.
                number = _ord_value(ordinal[1])
                point = _referenced_point(number, verified, combined, directory)
                if point is None:
                    return result
                detail = detail.replace(ordinal[0], f"「{point or prior_topic}」", 1)
                topic_anchor = prior_topic
                result["referenced_point"] = number
            if (relative := _RELATIVE_YEAR.search(detail)) and not slots["year"]:
                if len(combined["year"]) != 1:
                    return result
                year = int(combined["year"][0][:4]) + 1
                detail = detail.replace(relative[0], f"{year}年")
                combined["target_year"] = [f"{year}年"]
                standalone = f"基于{subjects}{period}{scope}报告披露和展望，{detail}"
            else:
                anchor = f"{subjects}{'' if slots['year'] else period}{'' if slots['scope'] else scope}"
                standalone = f"{anchor} {topic_anchor} {detail}".replace("  ", " ").strip()
        else:
            metric = combined["metric"][0]
            verb = "有何差异？" if len(combined["company"]) > 1 else "是多少？"
            standalone = f"{subjects}{period}{scope}{metric}{verb}"
        if track_topic:
            kind, topic = topic_metadata(query, slots["metric"])
            if not slots["metric"] and (parameter or (subtopic and not _THEME.search(query))
                                         or not free or (ordinal and kind == "fact")):
                topic = prior_topic
                if kind == "fact" and free:
                    kind = prior_kind
            combined.update(finding_type=kind, topic=topic, active_focus=topic,
                            root_goal=previous.get("root_goal") or prior_topic)
        return {**result, "rewritten": True, "standalone_query": standalone,
                "inherited_slots": inherited, "history_turns_used": [turn["turn_id"]] if turn.get("turn_id") else [],
                "resolved_slots": combined}
    return result
