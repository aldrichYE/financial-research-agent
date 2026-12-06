"""Local Chat Completions recognition for a frozen relation candidate set."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import time
from urllib.parse import urlsplit

from .llm_client import OpenAIChatClient, OpenAIChatConfig
from ..processing.document_relations import DECISIONS, KINDS, prediction

PROMPT_VERSION = "public_pdf_relations_zh_v2_compact"
SYSTEM = """核对公开年报原文的文档关系。只有原文、网格或明确范围支持时用 positive，有反证用 negative，缺证用 unknown。
原生标志、相邻、同名都不足为证。查表头重置、单位局部覆盖、脚注标记、跨页换表、合并与母公司口径。
解释须关联明确指标。同名不证明等价、相关或可比。只能引用本请求已给出的短 ID。
输出紧凑 JSON，不输出解释、数字、指标或额外字段。每个候选恰好一条：
{"decisions":[["c1","positive",["e1","e2"],[],"direct_source"]]}。
行顺序是 [候选ID, 判断, 支持证据ID列表, 反证ID列表, 理由代码]。
positive 的支持只列两端。negative 或 unknown 的反证最多列两项。"""
GUIDANCE = {
    "independent": "本请求只有一条待判断的关系。只为该关系输出一项判断。",
    "joint": "本请求的候选共享文档局部上下文。联合检查各关系是否相互协调，特别是续表、表头、单位、脚注与章节边界。",
}
REASONS = {"direct_source", "source_conflict", "insufficient_evidence", "scope_mismatch",
           "grid_binding", "explicit_marker", "boundary", "different_basis", "explicit_explanation"}


def object_hash(value):
    contents = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(contents.encode()).hexdigest()


def _card(e, id_map, required):
    id_ = id_map[e["element_id"]]
    text = e["raw_text"]
    parent = id_map.get(e.get("parent_id"))
    if isinstance(text, str) and len(text) > 160 and e["element_id"] not in required:
        text = text[:160]
    # A clipped view is a literal prefix with an explicit flag, not a summary.
    if e["element_type"] == "TableCell":
        meta = [parent, e.get("row_index"), e.get("column_index"), e.get("row_span"),
                e.get("column_span"), e["flags"].get("column_header"), e["flags"].get("row_header")]
    else:
        meta = [parent, e["flags"].get("nrows"), e["flags"].get("ncols")]
    bbox = [round(v, 1) for v in e["bbox"]] if e.get("bbox") else None
    return [id_, e["element_type"], e["physical_page"], bbox, e["reading_order"], meta,
            text, text != e["raw_text"]]


def _owner(e, elements):
    if e["element_type"] == "TableFragment":
        return e["element_id"]
    parent = elements.get(e.get("parent_id"))
    return parent["element_id"] if parent and parent["element_type"] == "TableFragment" else None


def _context(group, elements, by_table, by_page):
    required = {c[key] for c in group for key in ("source_id", "target_id")}
    selected = dict.fromkeys(sorted(required))
    nearby_text, grid_context = [], []
    for ref in sorted(required):
        e = elements[ref]
        table_id = _owner(e, elements)
        if table_id:
            selected[table_id] = None
            row, col = e.get("row_index"), e.get("column_index")
            cells = by_table.get(table_id, ())
            if row is None:
                near = [c for c in cells if c.get("row_index") == 0][:4]
            else:
                near = [c for c in cells if c.get("row_index") in {row, 0}
                        and c.get("column_index") in {0, col}][:4]
            grid_context.extend(near)
        if e["physical_page"] is not None:
            nearby_text.extend(sorted(
                (n for n in by_page.get((e["document_id"], e["physical_page"]), ())
                 if n["element_type"] in ("Heading", "UnitDeclaration", "Caption", "Footnote", "Paragraph")),
                key=lambda item: abs(item["reading_order"] - e["reading_order"]))[:2])

    for e in grid_context + nearby_text:
        selected[e["element_id"]] = None
    refs = list(selected)[:20]
    aliases = {ref: f"e{i}" for i, ref in enumerate(refs, 1)}
    return [_card(elements[ref], aliases, required) for ref in refs], aliases


def _messages(mode, group, evidence, evidence_aliases, candidate_aliases):
    relations = [[candidate_aliases[c["relation_id"]], c["relation_type"], evidence_aliases[c["source_id"]],
                  evidence_aliases[c["target_id"]]] for c in group]
    body = {"instruction": GUIDANCE[mode], "allowed_reason_codes": sorted(REASONS),
            "candidate_columns": ["id", "relation", "source", "target"], "candidates": relations,
            "observation_columns": ["id", "type", "physical_page", "bbox", "order", "native_grid_or_owner", "text", "prefix_only"],
            "cell_grid_columns": ["table_id", "row", "column", "row_span", "column_span", "parser_column_header", "parser_row_header"],
            "observations": evidence}
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(body, ensure_ascii=False, separators=(",", ":"))}]


def plan_requests(candidates, elements, *, model, max_per_decision=132, group_size=4, token_counter=None):
    buckets, by_page, by_table = defaultdict(list), defaultdict(list), defaultdict(list)
    for e in elements.values():
        if e["element_type"] == "TableCell":
            by_table[e.get("parent_id")].append(e)
        elif e["element_type"] not in {"Document", "Page", "TableRow"}:
            by_page[e["document_id"], e["physical_page"]].append(e)
    for c in candidates:
        src, dst = (elements[c[key]] for key in ("source_id", "target_id"))
        bucket = _owner(dst, elements) or _owner(src, elements) or dst["physical_page"]
        buckets[dst["document_id"], str(bucket)].append(c)
    requests = []
    for key, bucket in sorted(buckets.items()):
        ordered = sorted(bucket, key=lambda c: (elements[c["target_id"]]["reading_order"],
                                                c["target_id"], c["relation_type"], c["source_id"]))
        for offset in range(0, len(ordered), group_size):
            group = ordered[offset:offset + group_size]
            evidence, evidence_aliases = _context(group, elements, by_table, by_page)
            candidate_aliases = {c["relation_id"]: f"c{i}" for i, c in enumerate(group, 1)}
            context_hash = object_hash(evidence)
            group_id = object_hash([key, offset, context_hash])[:14]
            splits = [("independent", [c]) for c in group] + [("joint", group)]
            group_requests = []
            for mode, batch in splits:
                messages = _messages(mode, batch, evidence, evidence_aliases, candidate_aliases)
                prompt_tokens = (sum(token_counter(msg["content"]) for msg in messages) + 32
                                 if token_counter else None)
                request = {
                    "mode": mode, "group_id": group_id, "context_hash": context_hash,
                    "model": model, "prompt_version": PROMPT_VERSION, "temperature": 0.0,
                    "max_tokens": max_per_decision * len(batch), "prompt_tokens_estimated": prompt_tokens,
                    "candidate_ids": [c["relation_id"] for c in batch], "messages": messages,
                    "evidence_aliases": {value: key for key, value in evidence_aliases.items()},
                    "candidate_aliases": {candidate_aliases[c["relation_id"]]: c["relation_id"] for c in batch},
                    "response_format": {"type": "json_object"},
                    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}, "top_p": 1.0, "seed": 42},
                }
                group_requests.append(request)
            joint = group_requests[-1]
            independent = group_requests[:-1]
            joint["paired_output_cap"] = sum(r["max_tokens"] for r in independent)
            joint["paired_input_allowance_estimated"] = (
                sum(r["prompt_tokens_estimated"] for r in independent) if token_counter else None)
            if token_counter and joint["prompt_tokens_estimated"] > joint["paired_input_allowance_estimated"]:
                # A singleton has no joint comparison value. Its prompt still shares
                # the same evidence and cap, and the input difference is logged.
                joint["joint_instruction_overhead"] = (
                    joint["prompt_tokens_estimated"] - joint["paired_input_allowance_estimated"])
            for request in group_requests:
                request["request_id"] = object_hash(request)
                requests.append(request)
    return requests


def _parse_output(text, request, candidates):
    try:
        content = json.loads(text)
        if not isinstance(content, dict) or set(content) != {"decisions"} or not isinstance(content["decisions"], list):
            raise ValueError
    except (TypeError, json.JSONDecodeError, ValueError):
        return _errors(request, candidates, "invalid_json_or_schema")
    expected = request["candidate_ids"]
    occurrences = defaultdict(list)
    candidate_aliases = request["candidate_aliases"]
    for row in content["decisions"]:
        if not isinstance(row, list) or len(row) != 5 or not isinstance(row[0], str) or row[0] not in candidate_aliases:
            return _errors(request, candidates, "schema_or_candidate_id_mismatch")
        occurrences[candidate_aliases[row[0]]].append(row)
    result = []
    evidence = request["evidence_aliases"]
    for ref in expected:
        base = candidates[ref]
        rows = occurrences[ref]
        if len(rows) != 1:
            result.append(_error(request, base, "missing_or_duplicate_decision"))
            continue
        _, decision, refs, counters, reason = rows[0]
        if (not isinstance(decision, str) or decision not in DECISIONS or not isinstance(reason, str)
                or reason not in REASONS or not isinstance(refs, list) or not isinstance(counters, list)
                or not all(isinstance(r, str) for r in refs + counters)):
            result.append(_error(request, base, "invalid_decision_fields"))
            continue
        if not set(refs + counters) <= set(evidence):
            result.append(_error(request, base, "evidence_not_in_request"))
            continue
        item = prediction(base, decision, [evidence[r] for r in refs], [reason],
                          model=request["model"], prompt=PROMPT_VERSION)
        item.update(counter_refs=[evidence[r] for r in counters], request_id=request["request_id"])
        result.append(item)
    return result


def _error(request, candidate, code):
    item = prediction(candidate, None, [], [code], error=code, model=request["model"], prompt=PROMPT_VERSION,
                      status="unresolved")
    item["request_id"] = request["request_id"]
    return item


def _errors(request, candidates, code):
    return [_error(request, candidates[c], code) for c in request["candidate_ids"]]


def recognize(requests, candidates, *, endpoint, workers=2, receipt_callback=None):
    host = urlsplit(endpoint).hostname
    # Current experiments use the already configured loopback model, with no credentials.
    parsed = urlsplit(endpoint)
    if host not in ("127.0.0.1", "::1", "localhost") or parsed.username or parsed.password:
        raise ValueError("The frozen F01 provider must be a local loopback endpoint")

    def execute(request):
        started = time.monotonic()
        receipt = {"request_id": request["request_id"], "group_id": request["group_id"],
                   "mode": request["mode"], "api_calls": 1, "raw_response": None, "error": None}
        try:
            client = OpenAIChatClient(OpenAIChatConfig(
                api_key="local", base_url=endpoint, model=request["model"], temperature=request["temperature"],
                max_tokens=request["max_tokens"], max_retries=0, timeout=90))
            response = client.generate_response(request["messages"], response_format=request["response_format"],
                                                extra_body=request["extra_body"])
            receipt["raw_response"] = response.model_dump(mode="json")
            receipt["response_model"] = response.model
            receipt["usage"] = response.usage.model_dump(mode="json") if response.usage else None
            result = _parse_output(response.choices[0].message.content, request, candidates)
        except Exception as error:
            receipt["error"] = {"type": type(error).__name__, "http_status": getattr(error, "status_code", None)}
            result = _errors(request, candidates, "provider_or_response_error")
        receipt["elapsed_seconds"] = time.monotonic() - started
        receipt["valid_decisions"] = sum(row["technical_error"] is None for row in result)
        if receipt_callback:
            receipt_callback(receipt)
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [row for group in pool.map(execute, requests) for row in group]
