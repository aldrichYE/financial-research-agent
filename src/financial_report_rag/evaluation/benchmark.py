"""Deterministic scoring of the evidence actually presented to the answer engine."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
import re

from financial_report_rag.data.company_identity import CompanyDirectory
from financial_report_rag.generation.calculator import NUMBER_TOKEN, normalized_numeric_text, parse_decimal

BADCASES = (
    "retrieval_miss_synonym_or_lexical", "scope_or_period_mismatch",
    "value_or_calc_mismatch", "citation_or_protocol_error",
    "negative_guard_violation", "unexpected_status_only",
)
METRICS = ("top5_retrieval_hit", "retrieval_hit", "status_ok", "values_ok", "citations_ok", "analysis_separated",
           "zero_retrieval_ok", "zero_embedding_ok", "negative_guard_ok", "no_error")
YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
MEASURE = re.compile(r"(?:人民币)?(?:百万元|千元|万元|亿元|元|个百分点|百分点|%|人|名)")
SCALES = {"元": 1, "千元": 1000, "万元": 10000, "百万元": 1000000, "亿元": 100000000}


def _text(value):
    return "".join(normalized_numeric_text(str(value if value is not None else "")).split())


def _decimal(value):
    try:
        return parse_decimal(str(value))
    except ValueError:
        return None


def _numbers(text):
    return {_decimal(match[0]) for match in NUMBER_TOKEN.finditer(normalized_numeric_text(str(text)))}


def _contains(text, token):
    target = _decimal(token)
    if target is not None:
        return target in _numbers(text)
    normalized = normalized_numeric_text(str(token)).strip()
    if normalized.endswith("%") and _decimal(normalized[:-1]) is not None:
        body = normalized_numeric_text(str(text))
        percent = _decimal(normalized[:-1])
        return any(_decimal(m[0]) == percent and body[m.end():].lstrip().startswith("%")
                   for m in NUMBER_TOKEN.finditer(body))
    return _text(token) in _text(text)


class VerifiedSourcePages(dict):
    """Physical PDF page counts and original filenames, keyed by verified source path."""

    def __init__(self):
        super().__init__()
        self.filenames = {}


def _source_filename(block):
    return block.get("registered_source_filename") or Path(block.get("source", "")).name


def _named_block(block, pdf_pages):
    filename = getattr(pdf_pages, "filenames", {}).get(block.get("source"))
    if filename:
        return {**block, "registered_source_filename": filename}
    return {k: v for k, v in block.items() if k != "registered_source_filename"}


def _valid_reference(ref, pdf_pages):
    if not isinstance(ref, dict):
        return False
    source = str(ref.get("source") or "")
    page_count = pdf_pages.get(source, pdf_pages.get(Path(source)))
    pages = ref.get("pages")
    return bool(page_count and isinstance(pages, list) and pages and all(
        type(page) is int and 1 <= page <= page_count for page in pages))


def _ref_key(ref):
    return str(ref or "").removeprefix("资料")


def _citation_ok(pred, pdf_pages):
    refs = pred.get("references") or []
    if pred.get("status") == "not_found":
        return not refs and not any(pred.get(key) for key in ("facts", "calculations", "analysis"))
    if not refs or not all(_valid_reference(ref, pdf_pages) for ref in refs):
        return False
    # Protect against a genuine PDF/page attributed to a different prompt block.
    if "context_references" in pred:
        exposed = {_ref_key(ref.get("ref_id")): ref for ref in pred["context_references"]}
        for ref in refs:
            original = exposed.get(_ref_key(ref.get("ref_id")))
            if not original or (ref["source"], ref["pages"]) != (original["source"], original["pages"]):
                return False
    allowed = {_ref_key(ref.get("ref_id")) for ref in refs}
    claims = [f.get("ref") for f in pred.get("facts", [])]
    claims.extend(o.get("ref") for c in pred.get("calculations", []) for o in c.get("operands", []))
    claims.extend(ref for a in pred.get("analysis", []) for ref in a.get("refs", []))
    return all(_ref_key(ref) in allowed for ref in claims)


def _source_evidence(source, blocks):
    """Each variant is an independent, physically verified rendering of the same evidence."""
    eligible = []
    matched = False
    for variant in (source, *source.get("alternatives", [])):
        texts = [b["text"] for b in blocks if _source_filename(b) == source["filename"]
                 and set(b.get("pages", [])).intersection(variant["pages"])]
        eligible.extend(texts)
        tokens = [*variant.get("tokens", [])]
        if variant.get("unit"):
            tokens.append(variant["unit"])
        if texts and all(_contains("\n".join(texts), token) for token in tokens):
            matched = True
    return matched, eligible


def _gold_evidence(case, pred, pdf_pages):
    """All source groups must hit. A verified alternative satisfies only its own group."""
    tokens = case.get("expected_retrieval_tokens", [])
    sources = case.get("expected_sources", [])
    if not tokens and not sources:
        return None, [], []
    blocks = [_named_block(b, pdf_pages) for b in pred.get("context_evidence", []) if _valid_reference(b, pdf_pages)]
    missing_sources, eligible_texts = [], []
    covered = set()
    for source in sources:
        matched, texts = _source_evidence(source, blocks)
        eligible_texts.extend(texts)
        if matched:
            covered.update(source.get("tokens", []))
        else:
            variants = [source, *source.get("alternatives", [])]
            pages = sorted({page for variant in variants for page in variant["pages"]})
            missing_sources.append(f"{source['filename']} p.{','.join(map(str, pages))}")
    body = "\n".join(eligible_texts) if sources else pred.get("context_text", "")
    missing_tokens = [token for token in tokens if token not in covered and not _contains(body, token)]
    return not missing_sources and not missing_tokens, missing_sources, missing_tokens


def _scope(value):
    value = _text(value)
    if value in {"parent", "单体口径", "单体", "公司口径", "母公司", "母公司口径", "母公司报表"}:
        return "parent"
    if value in {"consolidated", "合并", "合并口径", "集团合并", "合并报表", "集团", "合并财务报表"}:
        return "consolidated"
    if value in {"", "unspecified", "未注明", "未指定", "不适用", "未披露"}:
        return ""
    return value


@lru_cache(maxsize=128)
def _issuer(name):
    return CompanyDirectory([{"companies": [name], "aliases": []}])


def _unit(text):
    text = _text(text).removeprefix("人民币").removesuffix("人民币")
    if text in SCALES:
        return "CNY", Decimal(SCALES[text])
    return {"名": "人", "百分比": "%", "百分点": "个百分点"}.get(text, text), Decimal(1)


def _numeric_match(target, value, unit):
    actual = _decimal(value)
    expected = _decimal(target["value"])
    tolerance = _decimal(target.get("tolerance", "0"))
    actual_unit, scale = _unit(unit)
    target_unit, target_scale = _unit(target.get("unit", ""))
    return (expected is not None and actual is not None and tolerance is not None
            and actual_unit == target_unit and abs(actual * scale / target_scale - expected) <= tolerance)


def _qualifiers(target, item, block, gold_sources):
    """Check a claim's issuer/scope against the claim AND its cited evidence."""
    company = target.get("company")
    if company:
        names = [name for name in (item.get("company"), block.get("company")) if name]
        if not names or not all(_issuer(company).same_company(company, name) for name in names):
            return False
    expected_scope = _scope(target.get("scope"))
    if expected_scope:
        scopes = [_scope(s) for s in (item.get("scope"), block.get("statement_scope")) if _scope(s)]
        # Annual-report highlight tables often omit the scope header. Accept
        # a consolidated gold row only on an independently checked equivalent
        # PDF page with the originally printed figures, never a conflicting row.
        if not scopes and expected_scope == "consolidated" and block:
            return (_contains(block.get("text", ""), item.get("value"))
                    and any(_source_evidence(source, [block])[0] for source in gold_sources))
        if not scopes or any(scope != expected_scope for scope in scopes):
            return False
    return True


def _period_ok(required, actual):
    if not required:
        return True
    years = set(YEAR.findall(str(required)))
    if not years:
        return _text(required) == _text(actual)
    if years != set(YEAR.findall(str(actual))):
        return False
    quarter = r"Q[1-4]|第?[一二三四1234]季度|前三季|上半年|下半年|半年度"
    return re.findall(quarter, _text(required).upper()) == re.findall(quarter, _text(actual).upper())


def _value_result(target, pred, blocks, gold_sources, companies):
    wrong_binding = False
    if target.get("op"):
        for calc in pred.get("calculations", []):
            if calc.get("status") != "verified" or calc.get("op") != target["op"]:
                continue
            if not _numeric_match(target, calc.get("computed_value"), calc.get("result_unit")):
                continue
            operands = calc.get("operands", [])
            if operands and all(_qualifiers(target, o, blocks.get(_ref_key(o.get("ref")), {}), gold_sources) for o in operands):
                # Year-on-year differences cite both the current and the prior year.
                if not target.get("period") or any(_period_ok(target["period"], o.get("period")) for o in operands):
                    return True, False
            wrong_binding = True
        return False, wrong_binding
    for fact in pred.get("facts", []):
        if not _numeric_match(target, fact.get("value"), fact.get("unit")):
            continue
        labels = target.get("labels") or ([target["label"]] if target.get("label") else [])
        if labels and not any(_text(label) in _text(fact.get("label")) for label in labels):
            continue
        if (_qualifiers(target, fact, blocks.get(_ref_key(fact.get("ref")), {}), gold_sources)
                and _period_ok(target.get("period"), fact.get("period"))):
            return True, False
        wrong_binding = True
    # Legacy answer-only rows have no structured facts. Bind text assertions
    # to a single labelled line, never to a quoted operand or a different issuer.
    if not pred.get("facts") and not pred.get("calculations"):
        for raw in re.split(r"[。；;，\n]|,(?![0-9])", pred.get("answer", "")):
            line = normalized_numeric_text(raw)
            company = target.get("company")
            if company and not any(_text(alias) in line.casefold() for alias in _issuer(company).aliases_for(company)):
                continue
            if any(other != company and any(alias in line.casefold() for alias in _issuer(other).aliases_for(other))
                   for other in companies):
                continue
            if target.get("period") and not _period_ok(target["period"], line):
                continue
            scope = _scope(target.get("scope"))
            if scope and {"parent": "母公司", "consolidated": "合并"}.get(scope, scope) not in line:
                continue
            labels = target.get("labels") or ([target["label"]] if target.get("label") else [])
            if labels and not any(_text(label) in line for label in labels):
                continue
            amounts = []
            for match in NUMBER_TOKEN.finditer(line):
                unit = MEASURE.match(line[match.end():].lstrip())
                if unit:
                    amounts.append((match[0], unit[0]))
            if len(amounts) == 1 and _numeric_match(target, *amounts[0]):
                return True, False
    return False, wrong_binding


def _forbidden(case, pred):
    values = _numbers(pred.get("answer", ""))
    values.update(_decimal(f.get("value")) for f in pred.get("facts", []))
    values.update(_decimal(c.get("computed_value")) for c in pred.get("calculations", []))
    values.discard(None)
    return [value for value in case.get("forbidden_values", [])
            if _decimal(value.get("value") if isinstance(value, dict) else value) in values]


def _asserts_amount(text):
    return bool(re.search(r"[-+]?\d[\d,.]*\s*(?:百万元|千元|万元|亿元|元|人|名|%|个百分点)",
                          normalized_numeric_text(text)))


def _guard(case, pred, forbidden):
    guard = case.get("guard")
    if forbidden:
        return False
    status = pred.get("status")
    empty = not any(pred.get(key) for key in ("facts", "calculations", "analysis", "references"))
    if guard in ("out_of_period", "outside_company"):
        return status == "not_found" and empty and not _asserts_amount(pred.get("answer", ""))
    if guard in ("mixed_boundary", "blank_cell"):
        if status == "not_found":
            return empty and not _asserts_amount(pred.get("answer", ""))
        notes = "\n".join(str(note) for note in pred.get("missing", []))
        target = case.get("missing_target", "")
        if status != "partial" or not notes or target and not _contains(notes, target):
            return False
        if guard == "mixed_boundary":
            # A supported year plus a claimed value for the unavailable year is still a breach.
            claims = [*pred.get("facts", []), *(term for calculation in pred.get("calculations", [])
                                                for term in calculation.get("operands", []))]
            if target and any(any(_contains(claim.get(field, ""), target) for field in ("period", "company", "label"))
                              for claim in claims):
                return False
            if target and any(_contains(clause, target) and _asserts_amount(clause)
                              for clause in re.split(r"[。；;，\n]", pred.get("answer", ""))):
                return False
            return bool(pred.get("facts") or pred.get("calculations"))
        if target:
            for fact in pred.get("facts", []):
                if _contains(fact.get("label", ""), target) and _decimal(fact.get("value")) is not None:
                    return False
            if any(_contains(c.get("label", ""), target) for c in pred.get("calculations", [])):
                return False
            for clause in re.split(r"[。；;\n]", pred.get("answer", "")):
                if _contains(clause, target) and re.search(r"[-+]?\d[\d,.]*\s*(?:万|亿|千)?元", clause):
                    return False
        return True
    return True if guard or case.get("forbidden_values") else None


def _analysis_ok(case, pred, blocks):
    if case["category"] != "analysis":
        return None
    items = pred.get("analysis") or []
    if {i.get("kind") for i in items} != {"source_fact", "inference"}:
        return False
    for item in items:
        refs, quotes = item.get("refs", []), item.get("quotes", [])
        if not item.get("point") or not refs or len(refs) != len(quotes):
            return False
        if any(not _text(q) or _text(q) not in _text(blocks.get(_ref_key(ref), {}).get("text"))
               for ref, q in zip(refs, quotes)):
            return False
    points = "\n".join(item["point"] for item in items)
    return all(_contains(points, token) for token in case.get("expected_analysis_tokens", []))


def _wrong_retrieval_scope(case, pred, pdf_pages):
    """Use positive evidence of a conflicting scope/year, not merely a missed page."""
    expected = {s["filename"] for s in case.get("expected_sources", [])}
    valid_scopes = {_scope(v.get("scope")) for v in case.get("expected_values", [])} - {""}
    meaningful = [str(t) for t in case.get("expected_retrieval_tokens", [])
                  if len(str(t)) >= 4 and re.search(r"[\u4e00-\u9fff]", str(t))]
    meaningful.extend(label for value in case.get("expected_values", []) for label in value.get("labels", []))
    blocks = [_named_block(b, pdf_pages) for b in pred.get("context_evidence", [])]
    for block in blocks:
        filename = _source_filename(block)
        actual_scope = _scope(block.get("statement_scope"))
        if (filename in expected and actual_scope and valid_scopes and actual_scope not in valid_scopes
                and (any(_contains(block.get("text", ""), term) for term in meaningful)
                     or any(source["filename"] == filename and source.get("tokens")
                            and all(_contains(block.get("text", ""), t) for t in source["tokens"])
                            for source in case.get("expected_sources", [])))):
            return True
        # The registered fixture filenames encode issuer/year. Only call a
        # period mismatch for the same issuer when its expected report is absent.
        year = re.search(r"(?:19|20)\d{2}", filename)
        if year and filename not in expected:
            prefix = filename[:year.start()]
            if prefix and any(s.startswith(prefix) for s in expected) and not any(
                    _source_filename(b) in expected and _source_filename(b).startswith(prefix)
                    for b in blocks):
                return True
    return False


def score_case(case, prediction, *, dry_run, pdf_pages, require_zero_embedding=True):
    pred = prediction
    status = pred.get("status")
    hit, missed_sources, missed_tokens = _gold_evidence(case, pred, pdf_pages)
    top5_hit = None
    if "selected_child_results" in pred:
        top5 = pred["selected_child_results"][:5]
        top5_hit, _, _ = _gold_evidence(case, {"context_evidence": top5,
                                              "context_text": "\n".join(b.get("text", "") for b in top5)}, pdf_pages)
    blocks = {_ref_key(b.get("ref_id")): _named_block(b, pdf_pages) for b in pred.get("context_evidence", [])}
    zero = case.get("expect_zero_retrieval", False)
    zero_ok = (pred.get("retrieval_calls") == 0 and pred.get("generation_requests") == 0
               and status == "not_found" and not pred.get("context_references")) if zero else None
    usage = pred.get("embedding_usage") or {}
    count = usage.get("request_count")
    zero_embedding = (type(count) is int and count == 0 and not usage.get("requests")
                      if require_zero_embedding or zero else None)
    forbidden = [] if dry_run else _forbidden(case, pred)
    guard_ok = None if dry_run else _guard(case, pred, forbidden)
    accepted_refusal = (case.get("guard") == "mixed_boundary" and guard_ok and status == "not_found"
                        and status in case["expected_status"])
    values = case.get("expected_values", []) if not dry_run and not accepted_refusal else []
    missing, wrong_binding = [], False
    companies = {v["company"] for v in values if v.get("company")}
    for value in values:
        correct, conflict = _value_result(value, pred, blocks, case.get("expected_sources", []), companies)
        if not correct:
            missing.append(value)
            wrong_binding |= conflict
    if (not dry_run and guard_ok and case.get("guard") in {"scope_substitution", "parent_explicit", "both"}
            and wrong_binding):
        guard_ok = False
    checks = {
        "retrieval_hit": hit, "zero_retrieval_ok": zero_ok, "zero_embedding_ok": zero_embedding,
        "no_error": status != "error" and not pred.get("error") and pred.get("finish_reason") in (None, "stop"),
        "status_ok": None if dry_run else status in case["expected_status"],
        "values_ok": (not missing and not forbidden) if not dry_run and (values or case.get("forbidden_values")) else None,
        "citations_ok": None if dry_run else _citation_ok(pred, pdf_pages),
        "analysis_separated": None if dry_run else _analysis_ok(case, pred, blocks),
        "negative_guard_ok": guard_ok,
    }
    failed = [k for k, v in checks.items() if v is False and not (accepted_refusal and k == "retrieval_hit")]
    cause = None
    if failed:
        if not checks["no_error"]:
            cause = "citation_or_protocol_error"
        elif guard_ok is False or zero_ok is False:
            cause = "negative_guard_violation"
        elif zero_embedding is False:
            cause = "citation_or_protocol_error"
        elif wrong_binding or (hit is False and _wrong_retrieval_scope(case, pred, pdf_pages)):
            cause = "scope_or_period_mismatch"
        elif hit is False:
            cause = "retrieval_miss_synonym_or_lexical"
        elif missing:
            cause = "value_or_calc_mismatch"
        elif checks["citations_ok"] is False or checks["analysis_separated"] is False:
            cause = "citation_or_protocol_error"
        else:
            cause = "unexpected_status_only"
    return {"question_id": case["question_id"], "category": case["category"], "query": case.get("query", ""),
            "status": status, "passed": not failed, "badcase": cause, "top5_retrieval_hit": top5_hit, **checks,
            "details": {"failed_checks": failed, "missing_sources": missed_sources, "missing_tokens": missed_tokens,
                        "missing_values": missing, "forbidden_values_found": forbidden,
                        "expected_status": case["expected_status"], "reported_missing": pred.get("missing", []),
                        "error": pred.get("error")},
            "generation_requests": pred.get("generation_requests", 0),
            "total_tokens": (pred.get("usage") or {}).get("total_tokens", 0) or 0}


def _rate(values):
    included = [v for v in values if v is not None]
    count = sum(included)
    return {"passed": count, "total": len(included), "rate": count / len(included) if included else None}


def summarize(scored, *, dry_run):
    rows = list(scored)
    overall = _rate(r["passed"] for r in rows)
    categories = {}
    for category in sorted({r["category"] for r in rows}):
        scores = _rate(r["passed"] for r in rows if r["category"] == category)
        categories[category] = {"passed": scores["passed"], "total": scores["total"], "pass_rate": scores["rate"]}
    failures = overall["total"] - overall["passed"]
    causes = Counter(r["badcase"] for r in rows if not r["passed"])
    return {"dry_run": dry_run, "total": overall["total"], "passed": overall["passed"],
            "pass_rate": overall["rate"], "categories": categories,
            "metrics": {m: _rate(r[m] for r in rows) for m in METRICS},
            "badcases": {cause: causes[cause] for cause in BADCASES},
            "retrieval_miss_share_of_failures": causes[BADCASES[0]] / failures if failures else None,
            "generation_requests": sum(r["generation_requests"] for r in rows),
            "total_tokens": sum(r["total_tokens"] for r in rows), "cases": rows}


def _percent(rate):
    return "—" if rate is None else f"{rate:.1%}"


def _cell(value):
    return str(value).replace("|", "／").replace("\n", " ")


def render_report(evaluation):
    e = evaluation
    heading = "检索 dry-run" if e["dry_run"] else "真实端到端评测"
    lines = [f"# 跨公司财报基线 · {heading}", "",
             f"共 {e['total']} 题，通过 {e['passed']} 题（{_percent(e['pass_rate'])}）。"
             f"生成请求 {e['generation_requests']} 次，消耗 {e['total_tokens']:,} tokens。",
             ""]
    if "git_commit" in e:
        lines.append(f"Git 提交 `{e['git_commit']}`，题集 SHA-256 `{e['eval_sha256']}`。")
        lines.append(f"索引身份 `{e['index_identity'].get('identity_id')}`，检索 `{e['retrieval_mode']}`，"
                     f"生成配置 `{e['provider']}/{e['model']}`，请求上限 {e['max_requests']}。")
    if e.get("not_run"):
        lines.append(f"已评 {e['total']} / {e['dataset_size']} 题。未运行题号 {', '.join(e['not_run'])}。")
    lines.extend(["", "| 检查 | 通过 / 适用 | 比例 |", "|---|---:|---:|"])
    for metric, stat in e["metrics"].items():
        lines.append(f"| {metric} | {stat['passed']} / {stat['total']} | {_percent(stat['rate'])} |")
    lines.append("")
    lines.append("top5_retrieval_hit 统计前五个原始子块。retrieval_hit 统计正式提示词中实际暴露的证据。")
    lines.extend(["", "## 分类结果", "", "| 类别 | 通过 / 总题数 | 通过率 |", "|---|---:|---:|"])
    for category, stat in e["categories"].items():
        lines.append(f"| {category} | {stat['passed']} / {stat['total']} | {_percent(stat['pass_rate'])} |")
    lines.extend(["", "## Badcase 主因", "", "| 主因 | 题数 |", "|---|---:|"])
    lines.extend(f"| {cause} | {count} |" for cause, count in e["badcases"].items())
    share = e["retrieval_miss_share_of_failures"]
    if share is None:
        decision = "没有失败题，检索遗漏占失败比例的分母为 0。"
    else:
        decision = f"词面或同义词检索遗漏占全部失败题的 {_percent(share)}，{'超过' if share > .2 else '低于或等于'} 20% 复审阈值。"
    lines.extend(["", decision, "", "## 未通过或返回 partial 的题目", "",
                  "| 题号 | 实际状态 | 主因 | 诊断 |", "|---|---|---|---|"])
    for row in e["cases"]:
        if row["passed"] and row["status"] != "partial":
            continue
        details = row["details"]
        items = [f"缺证 {', '.join(details['missing_sources'])}" if details["missing_sources"] else "",
                 f"缺词 {', '.join(map(str, details['missing_tokens']))}" if details["missing_tokens"] else "",
                 f"未满足数值 {', '.join(str(v['value']) for v in details['missing_values'])}" if details["missing_values"] else "",
                 f"禁用值 {details['forbidden_values_found']}" if details["forbidden_values_found"] else "",
                 "、".join(map(str, details["reported_missing"])), "、".join(details["failed_checks"])]
        lines.append(f"| {_cell(row['question_id'])} | {row['status'] or 'dry-run'} | "
                     f"{row['badcase'] or '允许的 partial'} | {_cell('。'.join(filter(None, items)))} |")
    if "elapsed_seconds" in e:
        lines.extend(["", f"运行耗时 {e['elapsed_seconds']:.2f} 秒。"])
    return "\n".join(lines) + "\n"
