"""Resolve explicit research context without treating memory as financial evidence."""
from dataclasses import dataclass
from decimal import localcontext
from functools import lru_cache
import json
from pathlib import Path
import re

from ..facts.query_plan import (
    METRIC_LABELS, _COVERED, _KNOWN_RATIOS, _MARKET, _METRIC, _NARRATIVE_TAIL,
    _cutoff, _name_residue, document_rows,
)
from ..generation.calculator import parse_decimal
from ..retrieval.evidence import FORWARD_LOOKING, _report_year_mentions, registered_documents
from .query_contextualizer import _directory, _extract, _FILLER, _METRIC_RE, _POINTER, contextualize_query


CONTEXT_MODES = ("stateless", "session_working", "profile_memory")
_SCOPES = {"parent": "母公司口径", "consolidated": "合并口径"}
_DISPLAY_UNITS = {"auto", "yuan", "yi_yuan"}
_DISPLAY_LABELS = {"yuan": "元", "yi_yuan": "亿元"}
_AMOUNT_SCALES = {"元": 0, "千元": 3, "万元": 4, "百万元": 6, "亿元": 8}
_DEFAULT_METRIC_LABELS = {**METRIC_LABELS, "revenue": "营收"}
_WATCHLIST = re.compile(r"我(?:所)?关注的(?:公司|企业|车企)|我的关注清单")
_RECAP = re.compile(r"(?:recap|(?:请)?(?:汇总|总结|回顾|复盘|列出)(?:一下)?(?:本|当前|这个)会话(?:中|里)?(?:的)?"
                    r"(?:已核验|经核验)(?:的)?(?:发现|结论|结果)(?:[和与及](?:发现|结论|结果))?)[。！？!?]?$", re.I)
_UPDATE_PREFIX = r"(?:后面|以后|接下来|本会话)(?:的查询)?都?\s*"
_UPDATES = (
    (re.compile(_UPDATE_PREFIX + r"(?:按|用)\s*(?P<scope>母公司|单体|合并)(?:口径)?(?:\s*(?:查询|看|查))?"), "statement_scope"),
    (re.compile(_UPDATE_PREFIX + r"(?:按\s*)?截至\s*(?P<date>20\d{2}-(?:\d{2})-\d{2}|20\d{2}年\d{1,2}月\d{1,2}日)(?:\s*(?:查询|看|查))?"), "as_of_date"),
    (re.compile(r"取消(?:财务报表|报表)?口径限制"), "statement_scope"),
    (re.compile(r"取消(?:披露)?(?:截止日期|截止日|时点)限制"), "as_of_date"),
)
_DISPLAY_REQUEST = re.compile(r"(?:[，,；;]\s*|\s+|^)(?:请)?(?:用|按|以)\s*(亿元|元)(?:为单位)?(?:展示|显示|呈现|列示)")
_UNIVERSE = re.compile(r"(?:各家|每家|全部|所有)(?:公司|车企|企业)|整个行业|全体公司")
_FOLLOWUP = re.compile(r"^(?:那|那么|再问)|呢[？?。]?$")


class ContextModeError(ValueError):
    """The requested context settings cannot be combined safely."""


@dataclass
class ContextResolution:
    rewrite: dict
    as_of_date: str | None
    receipt: dict
    updates: dict
    display_unit: str
    shortcut: dict | None = None


def select_context_mode(mode, *, session_id=None, profile_id=None):
    if mode is None:
        mode = "session_working" if session_id else "stateless"
    if mode not in CONTEXT_MODES:
        raise ContextModeError("context_mode 须为 stateless、session_working 或 profile_memory")
    if mode == "profile_memory":
        from .memory_store import validate_profile_id

        try:
            validate_profile_id(profile_id)
        except ValueError as exc:
            raise ContextModeError("profile_memory 需要有效的 profile_id") from exc
    return mode


@lru_cache(maxsize=8)
def _read_documents(directory, catalog, identity_id):
    if catalog and Path(catalog).is_file():
        return document_rows(json.loads(Path(catalog).read_text(encoding="utf-8")))
    chunks = Path(directory) / "chunks_meta.jsonl" if directory else None
    if chunks and chunks.is_file():
        with chunks.open(encoding="utf-8") as rows:
            return registered_documents(json.loads(row) for row in rows if row.strip())
    return None


def _read_identity_documents(identity):
    snapshot = identity.get("snapshot_dir")
    return _read_documents(identity.get("index_dir"), str(Path(snapshot) / "catalog.json") if snapshot else None,
                           identity.get("identity_id"))


def _remembered_issuer_names(labels, directory):
    names = []
    for label in labels or ():
        if isinstance(label, str):
            match = directory.resolve(label)
            if match.status == "unique":
                names.append(match.companies[0])
    return list(dict.fromkeys(names))


def _updates(query):
    for pattern, field in _UPDATES:
        match = pattern.match(query)
        if not match or (match.end() < len(query) and query[match.end()] not in "，,。；;！!？? \t"):
            continue
        groups = match.groupdict()
        value = None
        if groups.get("scope"):
            value = "consolidated" if groups["scope"] == "合并" else "parent"
        elif groups.get("date"):
            _, value = _cutoff("截至" + groups["date"], None)
        return query[match.end():].lstrip("，,。；;！!？? \t"), {field: value}
    return query, {}


def _summary_lines(findings, stale):
    labels = {"kb_version_changed": "知识库版本已变更", "as_of_date_changed": "披露截止日已变更"}
    lines = ["本会话已核验发现"] if findings else ["当前版本与披露截止日下没有可汇总的已核验发现。"]
    for finding in findings:
        summaries = "；".join(finding.get("verified_summary") or ())
        locations = "；".join(
            f"{Path(ref['source']).name} 第{'、'.join(map(str, ref['pages']))}页"
            for ref in finding.get("references", ()) if ref.get("source") and ref.get("pages"))
        lines.append(f"- {summaries}（run_id={finding['run_id']}；{locations}）")
    for item in stale:
        lines.append(f"- 发现 {item['finding_id']}（run_id={item['run_id']}）因{labels[item['stale_reason']]}失效，须按当前条件重查。")
    return "\n".join(lines)


def recap_session_findings(findings, current_kb_version_id, current_as_of_date):
    from .memory_store import evaluate_findings

    assessed = evaluate_findings(findings, current_kb_version_id, current_as_of_date)
    valid = [item for item in assessed if item["status"] == "valid"]
    stale = [{key: item[key] for key in ("finding_id", "run_id", "stale_reason")}
             for item in assessed if item["status"] == "stale"]
    references = [{**reference, "finding_id": item["finding_id"], "run_id": item["run_id"]}
                  for item in valid for reference in item.get("references", ())]
    missing = (["部分或全部发现已失效，须按当前条件重查。"] if stale else
               [] if valid else ["本会话尚无已核验发现。"])
    return {"status": ("partial" if stale else "answered") if valid else "not_found",
            "answer": _summary_lines(valid, stale), "missing": missing, "findings": valid,
            "stale_findings": stale, "references": references, "kb_version_id": current_kb_version_id,
            "as_of_date": current_as_of_date}


def _finding_turns(findings, directory):
    turns = []
    for finding in findings:
        companies = _remembered_issuer_names(finding.get("company"), directory)
        years = [f"{period}年" for period in (finding.get("periods") or ()) if type(period) is int and 2000 <= period <= 2099]
        metrics = [METRIC_LABELS.get(label, label) for label in (finding.get("metrics") or ())
                   if isinstance(label, str) and (label in METRIC_LABELS or _METRIC_RE.fullmatch(label))]
        if companies:
            scope = _SCOPES.get(finding.get("statement_scope"), "")
            hint = f"{'与'.join(companies)} {'、'.join(years)} {scope} {'、'.join(metrics)}"
            turns.append({"turn_id": finding.get("turn_id"), "standalone_query": hint})
    return turns


def _history_turns(history, pin, cutoff):
    recent = list(history)[-3:]
    for index, turn in enumerate(recent):
        original = turn.get("original_query")
        if turn.get("kb_version_id") != pin or turn.get("as_of_date") != cutoff or not isinstance(original, str):
            continue
        try:
            original, _ = _cutoff(original, cutoff)
        except ValueError:
            continue
        yield {"turn_id": turn.get("turn_id"), "original_query": original, "status": turn.get("status"),
               "clarification": turn.get("clarification") if index == len(recent) - 1 else None}


def _beyond_inventory(query, rows):
    if not rows or FORWARD_LOOKING.search(query):
        return False
    years = [int(match[1]) for match in _report_year_mentions(query)]
    if not years:
        return False
    ends = []
    for row in rows:
        candidates = [period[1] for period in row.get("periods", ()) if len(period) == 2]
        if end := (row.get("report_period") or {}).get("end"):
            candidates.append(end)
        if not candidates or any(not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value)
                                 for value in candidates):
            return False
        ends.extend(int(value[:4]) for value in candidates)
    return min(years) > max(ends)


def resolve_context(query, mode, *, memory=None, identity=None, as_of_date=None, session_id=None):
    """Apply only trusted slots, keeping both original query and effective research scope."""
    from .memory_store import evaluate_findings

    memory, identity = memory or {}, identity or {}
    mode = select_context_mode(mode, session_id=session_id, profile_id=memory.get("profile_id"))
    active = mode != "stateless"
    profile_id = memory.get("profile_id") if mode == "profile_memory" else None
    profile = dict(memory.get("profile") or {}) if profile_id else {}
    if profile.get("default_display_unit") == "auto":
        profile.pop("default_display_unit")
    constraints = dict(memory.get("constraints") or {}) if active else {}
    receipt = {"constraints_applied": [], "profile_fields_applied": [], "valid_finding_ids": [],
               "stale_finding_ids": [], "overridden_fields": [], "skipped_fields": []}

    def choose(field, profile_field, explicit):
        options = [("constraints_applied", field, constraints.get(field)),
                   ("profile_fields_applied", profile_field, profile.get(profile_field))]
        selected = explicit
        for applied, name, value in options:
            if value is None or value == []:
                continue
            if selected is None:
                selected = value
                receipt[applied].append(name)
            else:
                receipt["overridden_fields"].append(name)
        return selected

    original = query.strip()
    try:
        body, updates = _updates(original) if active else (original, {})
        if session_id:
            constraints.update(updates)
        body, cutoff = _cutoff(body, as_of_date)
        body = body.strip()
        cutoff = choose("as_of_date", None, cutoff)
        _, cutoff = _cutoff("", cutoff)
    except ValueError as exc:
        raise ContextModeError(str(exc)) from exc

    pin = identity.get("kb_version_id")
    findings = memory.get("findings", ()) if active else ()
    assessed = evaluate_findings(findings, pin, cutoff) if findings else []
    valid = [item for item in assessed if item["status"] == "valid"]
    receipt["valid_finding_ids"] = [item["finding_id"] for item in valid]
    receipt["stale_finding_ids"] = [item["finding_id"] for item in assessed if item["status"] == "stale"]
    audit = {"context_mode": mode, "profile_id": profile_id, "memory_applied": receipt,
             "effective_as_of_date": cutoff}

    shortcut = None
    display = "auto"
    rows = None
    early_recap = recap_session_findings(findings, pin, cutoff) if active and _RECAP.fullmatch(body) else None
    if early_recap is not None:
        shortcut = {"code": "memory_recap", **{key: early_recap[key] for key in ("status", "answer", "missing", "references")},
                    "recap": early_recap}
    elif updates and not body:
        message = "已更新当前会话的持久约束。" if session_id else "设置持久约束需要先开启会话。"
        shortcut = {"code": "memory_constraint", "status": "answered" if session_id else "not_found",
                    "answer": message, "missing": [] if session_id else [message], "references": []}
    if shortcut is None:
        documents = memory.get("documents")
        if documents is not None:
            rows = document_rows(documents)
        elif active or (identity.get("snapshot_dir") and any(_report_year_mentions(body))):
            rows = _read_identity_documents(identity)
    rewrite = contextualize_query(original if shortcut else body, (), documents=rows)
    if shortcut is None:
        directory = _directory(rows)
        history = list(_history_turns(memory.get("history", ()), pin, cutoff)) if active else []
        completed = contextualize_query(body, history[-1:], documents=rows) if (
            history and history[-1].get("clarification")) else None
        follow_up = completed and completed.get("clarification_completed")
        query_for_rewrite, display = _apply_slots(completed["standalone_query"] if follow_up else body,
                                                 memory, rows, directory, choose, receipt, active)
        if query_for_rewrite is None:
            message = "当前快照中没有可唯一识别的关注公司，请指定库内公司。"
            shortcut = {"code": "memory_watchlist_unresolved", "status": "not_found", "answer": message,
                        "missing": [message], "references": []}
        else:
            rewrite = ({**completed, "standalone_query": query_for_rewrite} if follow_up else
                       contextualize_query(query_for_rewrite, history, documents=rows))
            if not rewrite["rewritten"] and (_POINTER.search(body) or _FOLLOWUP.search(body)) and valid:
                turns = _finding_turns((item for item in valid if not item.get("profile_derived")), directory)
                rewrite = contextualize_query(query_for_rewrite, turns, documents=rows)

    if shortcut is None and _beyond_inventory(rewrite["standalone_query"], rows):
        message = "所问报告期间晚于当前知识库中已登记报告的覆盖范围。"
        shortcut = {"code": "outside_registered_report_periods", "status": "not_found", "answer": message,
                    "missing": [message], "references": []}
    rewrite["original_query"] = original
    rewrite["rewritten"] = rewrite["standalone_query"] != original
    return ContextResolution(rewrite, cutoff, audit, updates if session_id else {}, display, shortcut)


def _apply_slots(body, memory, rows, directory, choose, receipt, active):
    display_match = _DISPLAY_REQUEST.search(body)
    requested_unit = (("yuan" if display_match[1] == "元" else "yi_yuan") if display_match
                      else memory.get("display_unit"))
    if requested_unit is not None and requested_unit not in _DISPLAY_UNITS:
        raise ContextModeError("display_unit 须为 auto、yuan 或 yi_yuan")
    display = choose("display_unit", "default_display_unit", requested_unit) or "auto"
    if display_match:
        body = body[:display_match.start()] + body[display_match.end():]
    slots, residue = _extract(body, directory)
    call_scope = memory.get("statement_scope")
    if call_scope is not None and call_scope not in _SCOPES:
        raise ContextModeError("statement_scope 须为 parent 或 consolidated")
    scope = choose("statement_scope", "default_statement_scope", slots["scope"] or call_scope)
    placeholder = _WATCHLIST.search(body) if active else None
    market = bool(_MARKET.search(body) or _COVERED.search(body) or _UNIVERSE.search(body))
    simple = not market and (not _FILLER.sub("", residue).strip()
                             or not _name_residue(body, directory, slots["company"]))
    inferred_owner = (not slots["company"] and rows is not None and
                      (placeholder or (simple and (slots["year"] or slots["metric"])
                                       and not (_POINTER.search(body) or _FOLLOWUP.search(body)))))
    owners = choose("focus_companies", "watchlist_companies", None if inferred_owner else slots["company"] or False)
    companies = _remembered_issuer_names(owners, directory) if owners else []
    if (placeholder and not slots["company"]) or (inferred_owner and companies):
        if not companies:
            for key in ("constraints_applied", "profile_fields_applied"):
                for field in ("focus_companies", "watchlist_companies"):
                    if field in receipt[key]:
                        receipt[key].remove(field)
                        receipt["skipped_fields"].append(field)
            return None, display
        subject = "与".join(companies)
        body = _WATCHLIST.sub(subject, body) if placeholder else f"{subject} {body}"
    explicit_metric = bool(slots["metric"] or _METRIC.search(body) or any(label in body for label in _KNOWN_RATIOS))
    metrics = choose("metrics", "default_metrics", True if explicit_metric else None)
    additions = []
    if metrics and not explicit_metric and simple and slots["year"] and (slots["company"] or companies):
        labels = [_DEFAULT_METRIC_LABELS[code] for code in metrics if code in _DEFAULT_METRIC_LABELS]
        if labels:
            additions.append("、".join(labels))
        else:
            receipt["skipped_fields"].append("default_metrics")
    elif metrics and not explicit_metric:
        receipt["skipped_fields"].append("default_metrics")
    if not slots["scope"] and scope in _SCOPES:
        additions.insert(0, _SCOPES[scope])
    if additions:
        narrative = _NARRATIVE_TAIL.search(body)
        # Keep the issuer and reporting period at the beginning for existing
        # citation scope checks, without injecting scope into the prose clause.
        boundary = narrative.start() if narrative else len(body.rstrip("。？！!?"))
        body = f"{body[:boundary]} {' '.join(additions)}{body[boundary:]}"
    for field in receipt["skipped_fields"]:
        for key in ("constraints_applied", "profile_fields_applied"):
            if field in receipt[key]:
                receipt[key].remove(field)
    return body.strip(), display


def display_amounts(result, display_unit):
    """Return exact display-only CNY conversions from signed facts."""
    if display_unit not in _DISPLAY_LABELS or result.get("status") not in {"answered", "partial"}:
        return []
    target = _DISPLAY_LABELS[display_unit]
    converted = []
    for fact in result.get("facts", ()):
        original_unit = fact.get("unit")
        if not isinstance(original_unit, str) or fact.get("currency") not in {None, "", "CNY", "人民币"}:
            continue
        unit = original_unit.removeprefix("人民币").strip(" （）()")
        if unit not in _AMOUNT_SCALES or unit == target:
            continue
        try:
            number = parse_decimal(fact["value"])
            with localcontext() as context:
                context.prec = max(50, len(number.as_tuple().digits))
                scaled = format(number.scaleb(_AMOUNT_SCALES[unit] - _AMOUNT_SCALES[target]), "f")
        except (ArithmeticError, KeyError, TypeError, ValueError):
            continue
        converted.append({**{key: fact[key] for key in ("observation_id", "ref", "label", "company", "period") if key in fact},
                          "original_value": fact["value"], "original_unit": original_unit,
                          "display_value": scaled, "display_unit": target})
    return converted
