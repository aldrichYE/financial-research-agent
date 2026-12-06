"""Replayable F01 evaluation on frozen original PDF and native parse inputs."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time

from financial_report_rag.generation import relation_recognizer as model
from financial_report_rag.parsing import document_elements
from financial_report_rag.parsing.document_elements import load_docling, load_mineru
from financial_report_rag.processing import document_relations as rules

THRESHOLDS = {"candidate_recall": .95, "high_risk_precision": .98, "high_risk_recall": .9,
              "false_continuations": 0, "false_unit_inheritances": 0, "changed_values": 0,
              "fact_source_readback": 1.0}
ARMS = ("R0", "R1", "R2", "R3")


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _path(value, project_root):
    return str((project_root / value).resolve())


def load_dataset(path, project_root, locations=None):
    data = json.loads(path.read_text(encoding="utf-8"))
    locations = locations or {}
    if set(locations) - {case["case_id"] for case in data["cases"]}:
        raise ValueError("Asset locations specify an unknown case")
    seen = set()
    for case in data["cases"]:
        if case["case_id"] in seen:
            raise ValueError("Duplicate case id")
        seen.add(case["case_id"])
        paths = locations.get(case["case_id"], {})
        if set(paths) - {"pdf_path", "native_path", "b1_dir"}:
            raise ValueError("Asset locations may only specify input paths")
        case.update(paths)
        for field in ("pdf_path", "native_path", "b1_dir"):
            if case.get(field):
                case[field] = _path(case[field], project_root)
    ids = [item["id"] for item in data["labels"]]
    if len(ids) != len(set(ids)) or any(r["relation_type"] not in rules.KINDS or
                                      r["decision"] not in rules.DECISIONS for r in data["labels"]):
        raise ValueError("Invalid or duplicate gold labels")
    return data


def elements_from_cases(cases):
    elements, case_elements = {}, {}
    for case in cases:
        parser = load_mineru if case.get("parser") == "mineru" else load_docling
        options = {"pdf_sha256": case["pdf_sha256"], "native_sha256": case["native_sha256"]}
        if parser is load_mineru:
            options["physical_page_map"] = case["physical_page_map"]
        observations = parser(case["pdf_path"], case["native_path"], case["document_id"], case["pages"], **options)
        by_id = {e.element_id: {**e.to_dict(), "case_id": case["case_id"]} for e in observations}
        if set(elements) & set(by_id):
            raise ValueError("Overlapping case element identities")
        elements.update(by_id)
        case_elements[case["case_id"]] = by_id
    return elements, case_elements


def _bbox_overlap(a, b):
    if not a or not b:
        return 0.0
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _anchor(guard, by_case):
    case = by_case.get(guard["case_id"], {})
    page = guard["physical_page"]
    subset = [e for e in case.values() if e["physical_page"] == page]
    children = defaultdict(list)
    for e in subset:
        children[e.get("parent_id")].append(e)

    def text(e):
        return rules.compact(e["raw_text"])

    def matches(e, token):
        if token in text(e):
            return True
        if e["element_type"] in {"TableFragment", "TableRow"}:
            return any(token in text(child) for child in children[e["element_id"]])
        return False

    quote = rules.compact(guard["quote"])
    within = rules.compact(guard.get("within"))
    allowed_types = guard["element_type"]
    if isinstance(allowed_types, str):
        allowed_types = [allowed_types]
    hits = [e for e in subset if e["element_type"] in allowed_types and matches(e, quote)
            and (not within or matches(case.get(e.get("parent_id"), e), within))]
    if not hits:
        return None, "parser_element_missing"
    exact = [e for e in hits if text(e) == quote]
    if exact:
        hits = exact
    if guard.get("bbox"):
        sorted_hits = sorted(hits, key=lambda e: _bbox_overlap(e["bbox"], guard["bbox"]), reverse=True)
        if len(sorted_hits) > 1 and _bbox_overlap(sorted_hits[0]["bbox"], guard["bbox"]) > _bbox_overlap(sorted_hits[1]["bbox"], guard["bbox"]):
            return sorted_hits[0]["element_id"], "bbox_disambiguated"
    if "occurrence" in guard:
        sorted_hits = sorted(hits, key=lambda e: ((e["bbox"] or [0, 0])[1], (e["bbox"] or [0])[0],
                                                 e["reading_order"], e["element_id"]))
        position = guard["occurrence"]
        if type(position) is int and 0 <= position < len(sorted_hits):
            return sorted_hits[position]["element_id"], "occurrence_disambiguated"
        return None, "parser_occurrence_missing"
    if len(hits) != 1:
        return None, "parser_element_ambiguous"
    return hits[0]["element_id"], "matched"


def map_labels(labels, cases, by_case, candidates):
    import fitz

    case_map = {c["case_id"]: c for c in cases}
    cache = {}
    rows = []
    for label in labels:
        mapped = {}
        for side in ("source", "target"):
            anchor = label[side]
            case = case_map[anchor["case_id"]]
            pdf, page = case["pdf_path"], anchor["physical_page"]
            key = (pdf, page)
            if key not in cache:
                with fitz.open(pdf) as doc:
                    cache[key] = rules.compact(doc[page - 1].get_text())
            in_pdf = rules.compact(anchor["quote"]) in cache[key]
            ref, status = _anchor(anchor, by_case)
            mapped[side + "_id"] = ref
            mapped[side + "_mapping"] = status
            mapped[side + "_pdf_text_anchor_found"] = in_pdf
        ref = rules.candidate_id(label["relation_type"], mapped["source_id"], mapped["target_id"]) if mapped["source_id"] and mapped["target_id"] else None
        rows.append({**label, **mapped, "relation_id": ref, "entered_candidates": ref in candidates,
                     "company": case_map[label["source"]["case_id"]]["company"]})
    return rows


def ratio(n, d):
    return {"n": n, "N": d, "value": n / d if d else None}


def arm_state(arm, row):
    if row is None:
        return "unexecuted"
    if row.get("technical_error"):
        return "technical_error"
    decision, status = row["decision"], row["validation_status"]
    if decision == "positive":
        if arm == "R1" or status == "accepted":
            return "positive"
        if status == "rejected":
            return "rejected_positive"
        return "unresolved_positive"
    return decision


def _summary(arm, rows, predictions):
    states = [(item, arm_state(arm, predictions.get(item["relation_id"]))) for item in rows]
    tp = sum(r["decision"] == "positive" and s == "positive" for r, s in states)
    fp = sum(r["decision"] != "positive" and s == "positive" for r, s in states)
    pos = sum(r["decision"] == "positive" for r, _ in states)
    unknown = sum(r["decision"] == s == "unknown" for r, s in states)
    precision, recall = ratio(tp, tp + fp), ratio(tp, pos)
    observed = sum(s not in {"unexecuted", "technical_error"} for _, s in states)
    controls = sum(r["decision"] != "positive" for r, _ in states)
    return {"labels": len(rows), "positive_labels": pos, "candidate_recall": ratio(
                sum(r["decision"] == "positive" and r["entered_candidates"] for r in rows), pos),
            "precision": precision, "recall": recall,
            "micro_f1": ratio(2 * tp, pos + tp + fp),
            "unknown_precision": ratio(unknown, sum(s == "unknown" for r, s in states)),
            "unknown_recall": ratio(unknown, sum(r["decision"] == "unknown" for r, s in states)),
            "accepted_relation_coverage": ratio(tp + fp, len(rows)) if arm != "R1" else None,
            "proposal_coverage": ratio(tp + fp, len(rows)) if arm == "R1" else None,
            "technical_errors": sum(s == "technical_error" for _, s in states),
            "unexecuted": sum(s == "unexecuted" for _, s in states), "observed": ratio(observed, len(rows)),
            "parser_missing_or_ambiguous": sum(not r["source_id"] or not r["target_id"] for r in rows),
            "conflict_rate": ratio(sum("competing_supported_edges" in predictions.get(
                r["relation_id"], {}).get("reason_codes", []) for r in rows), len(rows)),
            "critical_false_acceptance_rate": ratio(sum(
                r["decision"] != "positive" and s == "positive" and r["relation_type"] in rules.HIGH_RISK
                for r, s in states), sum(r["decision"] != "positive" and r["relation_type"] in rules.HIGH_RISK for r, s in states)),
            "false_acceptances": fp, "nonpositive_controls": controls, "states": dict(Counter(s for _, s in states))}


def scores(labels, prediction_sets):
    def groups(rows, field):
        values = defaultdict(list)
        for row in rows:
            values[row[field]].append(row)
        return values

    relations, companies = groups(labels, "relation_type"), groups(labels, "company")
    bundles = defaultdict(list)
    for row in labels:
        if row.get("bundle"):
            bundles[row["bundle"]].append(row)
    all_ids = {r["id"]: r for r in labels}
    output = {}
    detail = []
    for arm, predictions in prediction_sets.items():
        lookup = {p["relation_id"]: p for p in predictions}
        overall = _summary(arm, labels, lookup)
        by_type = {name: _summary(arm, group, lookup) for name, group in sorted(relations.items())}
        f1 = [row["micro_f1"]["value"] for row in by_type.values() if row["micro_f1"]["value"] is not None]
        overall["macro_f1"] = ratio(sum(f1), len(f1))
        critical = _summary(arm, [r for r in labels if r["relation_type"] in rules.HIGH_RISK], lookup)
        states = {r["id"]: arm_state(arm, lookup.get(r["relation_id"])) for r in labels}
        approved = {r["id"]: states[r["id"]] == r["decision"] or (r["decision"] == "negative"
                    and states[r["id"]] == "rejected_positive") for r in labels}
        bundle_results = {}
        for name, group in bundles.items():
            members = {r["id"] for r in group}
            members.update(dep for r in group for dep in r.get("dependencies", []) if dep in all_ids)
            bundle_results[name] = {"label_ids": sorted(members), "passed": all(approved[id_] for id_ in members)}
        output[arm] = {"overall": overall, "by_relation_type": by_type, "by_company": {
                       name: _summary(arm, group, lookup) for name, group in sorted(companies.items())},
                       "high_risk": critical, "bundle_results": bundle_results,
                       "complete_bundle_rate": ratio(sum(b["passed"] for b in bundle_results.values()), len(bundles)),
                       "structural_edge_accuracy": {name: ratio(sum(approved[r["id"]] for r in group), len(group))
                       for name, group in sorted(relations.items())},
                       "false_continuations": sum(r["relation_type"] == "continues_to" and r["decision"] != "positive"
                                                  and states[r["id"]] == "positive" for r in labels),
                       "false_unit_inheritances": sum(r["relation_type"] == "unit_applies_to" and r["decision"] != "positive"
                                                      and states[r["id"]] == "positive" for r in labels)}
        detail.extend({"arm": arm, "label_id": r["id"], "expected": r["decision"], "effective": states[r["id"]],
                       "passed": approved[r["id"]], "relation_id": r["relation_id"], "mapping": {
                           "source": r["source_mapping"], "target": r["target_mapping"]},
                       "prediction": lookup.get(r["relation_id"])} for r in labels)
    return output, detail


def structure_scores(labels, structures, elements):
    types = {"row_label_of": "row_label_binding_accuracy",
             "column_header_of": "leaf_header_binding_accuracy", "parent_header_of": "parent_header_binding_accuracy",
             "unit_applies_to": "unit_scope_accuracy", "footnote_applies_to": "footnote_attachment_accuracy",
             "belongs_to": "section_attachment_accuracy", "same_metric_as": "metric_identity_accuracy"}
    result = {}
    expected_continuations = [r for r in labels if r["relation_type"] == "continues_to"
                              and r["source"]["element_type"] == "TableFragment"]
    for arm, structure in structures.items():
        bindings = {binding["cell_id"]: binding
                    for table in structure["logical_tables"] for binding in table["bindings"]}
        fragments = {ref: table["logical_table_id"] for table in structure["logical_tables"]
                     for ref in table["fragment_ids"]}
        outputs = {
            "row_label_of": {(b["row_label_id"], cell) for cell, b in bindings.items() if b["row_label_id"]},
            "column_header_of": {(b["header_path"][-1], cell) for cell, b in bindings.items() if b["header_path"]},
            "parent_header_of": {(e["source_id"], e["target_id"]) for e in structure["header_trees"] if
                                 e["relation_type"] == "parent_header_of"},
            "unit_applies_to": {(u, cell) for cell, b in bindings.items() for u in b["unit_ids"]} |
                {(u, ref) for table in structure["logical_tables"] for u in table["unit_ids"]
                 for ref in table["fragment_ids"] if len(table["fragment_ids"]) == 1},
            "footnote_applies_to": {(e["source_id"], e["target_id"]) for e in structure["footnote_mapping"]},
            "belongs_to": {(e["source_id"], e["target_id"]) for e in structure["section_hierarchy"]},
            "same_metric_as": {(e["source_id"], e["target_id"]) for e in structure.get("metric_relations", ())
                               if e["relation_type"] == "same_metric_as"},
        }
        metrics = {}
        for kind, name in types.items():
            known = [r for r in labels if r["relation_type"] == kind and r["decision"] != "unknown"]
            correct = sum(bool(r["source_id"] and r["target_id"]) and
                          (((r["source_id"], r["target_id"]) in outputs[kind]) == (r["decision"] == "positive"))
                          for r in known)
            metrics[name] = ratio(correct, len(known))
        score = sum(bool(r["source_id"] in fragments and r["target_id"] in fragments) and
                    ((fragments[r["source_id"]] == fragments[r["target_id"]]) == (r["decision"] == "positive"))
                    for r in expected_continuations if r["decision"] != "unknown")
        metrics["logical_table_same_group_on_benchmarked_pairs"] = ratio(
            score, sum(r["decision"] != "unknown" for r in expected_continuations))
        parents = {(r["source_id"], r["target_id"]) for r in labels
                   if r["relation_type"] == "parent_header_of" and r["decision"] == "positive"}
        paths = []
        for row in labels:
            if row["relation_type"] != "column_header_of" or row["decision"] != "positive":
                continue
            expected = [row["source_id"]]
            while len(related := [parent for parent, child in parents if child == expected[0] and parent not in expected]) == 1:
                expected.insert(0, related[0])
            actual = bindings.get(row["target_id"], {}).get("header_path", [])
            paths.append(actual == expected)
        metrics["header_path_exact_on_annotated_values"] = ratio(sum(paths), len(paths))
        result[arm] = metrics
    return result


def fact_scores(result, elements, arms):
    supported = sum(row.get("canonical_source_readback_facts", 0) for row in result.get("cases", []))
    output = {}
    for arm in arms:
        if arm == "R1":
            output[arm] = {"status": "not_executed_proposals_only",
                           "admission_coverage_in_reviewed_subscope": None, "canonical_reference_count": supported}
            continue
        facts = [f for f in result.get("facts", []) if f["arm"] == arm]
        original = [f["fact"]["value_raw"] == elements[f["frozen_value_id"]]["raw_text"] for f in facts]
        source = [f.get("source_readback") == "verified_by_formal_resolver" for f in facts]
        output[arm] = {"admission_coverage_in_reviewed_subscope": ratio(len(facts), supported),
                       "original_value_fidelity": ratio(sum(original), len(facts)),
                       "source_readback": ratio(sum(source), len(facts)),
                       "period_matches_reviewed_fact": ratio(sum(bool(f["fact"].get("metric_period_proof")) for f in facts), len(facts)),
                       "unit_matches_reviewed_fact": ratio(sum(bool(f["fact"].get("unit_evidence")) for f in facts), len(facts)),
                       "canonical_precision_in_reviewed_subscope": ratio(sum(a and b for a, b in zip(original, source, strict=True)), len(facts)),
                       "wrong_facts_admitted": sum(not (a and b) for a, b in zip(original, source, strict=True))}
    return output


def engineering(receipts, elapsed, pages, repeats):
    def percentile(values, p):
        if not values:
            return None
        return sorted(values)[round((len(values) - 1) * p)]

    return {"elapsed_seconds": elapsed, "per_page_wall_seconds": elapsed / pages,
            "modes": {
                mode: {"calls": len(items), "successful_http_responses": sum(r["raw_response"] is not None for r in items),
                       "json_response_success": ratio(sum(r["valid_decisions"] > 0 for r in items), len(items)),
                       "input_tokens": sum((r.get("usage") or {}).get("prompt_tokens", 0) for r in items),
                       "output_tokens": sum((r.get("usage") or {}).get("completion_tokens", 0) for r in items),
                       "token_usage_reported": ratio(sum(r.get("usage") is not None for r in items), len(items)),
                       "valid_decisions": sum(r["valid_decisions"] for r in items),
                       "p50_seconds": percentile([r["elapsed_seconds"] for r in items], .5),
                       "p95_seconds": percentile([r["elapsed_seconds"] for r in items], .95),
                       "billing_per_decision": None}
                for mode in ("independent", "joint")
                for items in [[r for r in receipts if r["mode"] == mode and not r.get("repeat")]]},
            "repeat_checks": repeats}


def _gold_oracle(labels, label_status, targets):
    stage = "oracle" if label_status == "human_verified" else "oracle_provisional"
    edges = []
    for row in labels:
        if row["decision"] != "positive" or not row["source_id"] or not row["target_id"]:
            continue
        candidate = rules.make_candidate(row["relation_type"], targets[row["source_id"]], targets[row["target_id"]])
        edges.append(rules.prediction(candidate, "positive", [row["source_id"], row["target_id"]],
                                      [stage], status="accepted", prompt=stage))
    return stage, edges


def _injections(labels, candidates, elements, baseline, *, variants=None, prefer=None):
    jobs = [("wrong_continuation", "continues_to"), ("wrong_header", "column_header_of"),
            ("wrong_unit", "unit_applies_to"), ("wrong_section", "belongs_to"),
            ("wrong_metric_equivalence", "same_metric_as"),
            ("missing_evidence", None), ("adjacent_distractor", None)]
    accepted = {r["relation_id"] for r in baseline if r["validation_status"] == "accepted"}
    output = []
    for name, kind in jobs:
        negatives = [r for r in labels if r["decision"] == "negative" and r["relation_type"] == kind
                     and r["entered_candidates"]]
        control_basis = "frozen_negative_label" if negatives else "accepted_baseline_edge"
        if kind is None:
            choices = [r for r in baseline if r["relation_id"] in accepted]
            candidate = next((r for r in choices if r["relation_id"] == prefer),
                             choices[0] if choices else None)
        else:
            candidate = candidates[negatives[0]["relation_id"]] if negatives else None
            if candidate is None and kind == "belongs_to":
                # A heading that starts later cannot contain preceding content.
                candidate = next((row for row in candidates.values() if row["relation_type"] == kind
                                  and rules.source_proof(row, elements)[1] == "section_starts_after_element"
                                  and elements[row["source_id"]]["element_type"] == "TableFragment"), None)
                control_basis = "source_table_precedes_injected_section"
        if candidate is None:
            output.append({"scenario": name, "status": "no_eligible_fixture"})
            continue
        refs = [candidate["source_id"], candidate["target_id"]]
        if name == "missing_evidence":
            refs = refs[:1]
        if name == "adjacent_distractor":
            anchor = elements[refs[0]]
            distractor = next((e["element_id"] for e in elements.values() if e["element_id"] not in refs and
                               e["document_id"] == anchor["document_id"] and e["physical_page"] == anchor["physical_page"]
                               and e["element_type"] in {"Paragraph", "TableCell"}), None)
            if distractor is None:
                output.append({"scenario": name, "status": "no_eligible_fixture"})
                continue
            refs = [refs[0], distractor]
        trial = rules.prediction(candidate, "positive", refs, ["controlled_injection"])
        altered = [r for r in baseline if r["relation_id"] != candidate["relation_id"]] + [trial]
        altered = [dict(r, validation_status="proposed") for r in altered]
        checked = rules.validate_predictions(altered, elements)
        if variants is not None:
            variants[name] = checked
        final = next(r for r in checked if r["relation_id"] == candidate["relation_id"])
        after = {r["relation_id"] for r in checked if r["validation_status"] == "accepted"}
        def needed(bindings):
            return {binding["cell_id"]: binding["relation_ids"] for table in bindings["logical_tables"]
                    for binding in table["bindings"]}
        prior_cells = needed(rules.build_structures(elements, baseline))
        after_cells = needed(rules.build_structures(elements, checked))
        output.append({"scenario": name, "status": final["validation_status"], "control_basis": control_basis,
                       "admitted": candidate["relation_id"] in after,
                       "relation_id": candidate["relation_id"], "reason_codes": final["reason_codes"],
                       "injected_edge_previously_accepted": candidate["relation_id"] in accepted,
                       "other_accepted_lost": sorted((accepted - after) - {candidate["relation_id"]}),
                       "changed_bindings": sum(prior_cells.get(cell) != after_cells.get(cell)
                                               for cell in prior_cells.keys() | after_cells.keys()),
                       "financial_fact_effect": "not_measured_by_injection"})
    return output


def _baseline_scores(baselines, labels):
    from document_relation_baselines import same_chunk_evidence

    output = {}
    for arm, cases in baselines.items():
        by_id = {case["case_id"]: case for case in cases}
        checks = []
        for row in labels:
            if row["decision"] != "positive" or row["source"]["case_id"] != row["target"]["case_id"]:
                continue
            baseline = by_id.get(row["source"]["case_id"])
            if not baseline or not baseline.get("texts"):
                continue
            found = same_chunk_evidence(baseline["texts"], [row["source"], row["target"]])
            checks.append({"label_id": row["id"], "same_chunk_evidence": found["same_chunk"], "hits": found})
        positives = sum(r["decision"] == "positive" and r["source"]["case_id"] == r["target"]["case_id"] for r in labels)
        output[arm] = {"relation_predictions": "not_observable",
                       "same_chunk_literal_coverage": ratio(sum(x["same_chunk_evidence"] for x in checks), positives),
                       "observable_checks": len(checks), "checks": checks}
    return output


def _write_reports(out, manifest, metrics, gold, details):
    def count(rate):
        return f'{rate["n"]}/{rate["N"]}' if rate and rate["N"] else "无分母"

    report = ["# F01 原生文档关系实验", "",
              f'本次使用 {manifest["pages"]} 个物理页和 {manifest["tables"]} 个原生表片段。'
              f'关系标注状态为 `{manifest["label_status"]}`，模型运行方式为 `{manifest["model_mode"]}`。', "",
              "| 方案 | 关系精确率 | 关系召回率 | 完整关系组合 | 技术失败 | 未执行 |",
              "| --- | --- | --- | --- | --- | --- |"]
    for arm, info in metrics["relations"].items():
        summary = info["overall"]
        report.append(f'| {arm} | {count(summary["precision"])} | {count(summary["recall"])} | '
                      f'{count(info["complete_bundle_rate"])} | {summary["technical_errors"]} | {summary["unexecuted"]} |')
    report += ["", "B0 和 B1 记录已有切片能否在同块提供两个原文锚点。它们的关系判断不可观察。",
               "R1 采用通过基本输出校验的提议。R2 和 R3 采用通过来源及全局约束的已接受关系。",
               f'候选正例召回 {count(metrics["candidate_recall"])}。R1 和 R3 每组共享证据，'
               "输出上限相同，实际输入和输出用量见工程指标。",
               "结构评分按标注关系推导，未人审的关系组合和 Oracle 仅用于诊断。",
               "事实转换只受理现有事实入口支持且来源可回读的行。事实详情和未支持原因见运行产物。", "",
               "## 对照与检查", ""]
    for arm, data in metrics["baselines"].items():
        if data["observable_checks"]:
            report.append(f'- {arm} 同块原文锚点覆盖 {count(data["same_chunk_literal_coverage"])}。')
        else:
            report.append(f'- {arm} 本批没有可用的切片对照记录。')
    for mode, data in metrics["engineering"]["modes"].items():
        report.append(f'- {mode} 调用 {data["calls"]} 次，输入 {data["input_tokens"]} tokens，'
                      f'输出 {data["output_tokens"]} tokens，通过输出校验的关系 {data["valid_decisions"]} 条。')
    report.append(f'- 事实转换状态 `{metrics["fact_bridge"].get("status")}`。')
    report.append("- 受控错误注入记录见 `error_injections.jsonl`。")
    report.append("- 正式合入条件需要独立人工复核、固定样本回归以及已核对的来源准入。")
    with (out / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(report) + "\n")
    detail_map = {(d["label_id"], d["arm"]): d for d in details}
    lines = ["# 原件关系逐例核对", ""]
    for row in gold:
        strings = [f'{arm} {detail_map[row["id"], arm]["effective"]}' for arm in ARMS]
        lines.extend([f'## {row["id"]} {row["relation_type"]}', "",
                      f'- {row["company"]} p{row["source"]["physical_page"]}「{row["source"]["quote"]}」'
                      f' → p{row["target"]["physical_page"]}「{row["target"]["quote"]}」',
                      f'- 暂定标签 `{row["decision"]}`。{row["reason"]}',
                      f'- 元素映射 {row["source_mapping"]} / {row["target_mapping"]}。候选进入 {row["entered_candidates"]}。',
                      "- " + "，".join(strings), ""])
    with (out / "cases.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def verify_protocol_sources(locked, config_dir):
    """Resolve the archived five-file protocol against this checkout and dataset directory."""
    sources = [Path(module.__file__) for module in (model, rules, document_elements)]
    sources.extend(config_dir / f"document_relation_f01_{name}.json" for name in ("development", "mineru"))
    expected_files = {path.name: path for path in sources}
    recorded = {Path(name).name: digest for name, digest in locked.items()}
    if len(recorded) != len(locked) or recorded.keys() != expected_files.keys():
        raise ValueError("Unrecognized set of frozen F01 source files")
    for name, source in expected_files.items():
        if file_hash(source) != recorded[name]:
            raise ValueError(f"Frozen source hash mismatch: {name}")


def run(args):
    started = time.monotonic()
    if args.protocol_freeze:
        freeze = json.loads(args.protocol_freeze.read_text(encoding="utf-8"))
        verify_protocol_sources(freeze["source_sha256"], args.dataset.resolve().parent)
        if freeze["model_id"] != args.model or freeze["endpoint"] != args.endpoint:
            raise ValueError("Provider route differs from the frozen experimental protocol")
    file = args.dataset.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    locations = json.loads(args.asset_locations.read_text()) if args.asset_locations else None
    dataset = load_dataset(file, args.project_root, locations)
    shutil.copyfile(file, out / "frozen_dataset.json")
    elements, by_case = elements_from_cases(dataset["cases"])
    all_candidates = rules.generate_candidates(elements)
    candidates = {c["relation_id"]: c for c in all_candidates}
    gold = map_labels(dataset["labels"], dataset["cases"], by_case, candidates)
    ids = {r["relation_id"] for r in gold if r["entered_candidates"]}
    scoped = [c for c in all_candidates if c["relation_id"] in ids]
    pages = sum(len(c["pages"]) for c in dataset["cases"])
    code_files = [Path(__file__), Path(rules.__file__), Path(model.__file__)]
    code_files.append(Path(document_elements.__file__))
    manifest = {
        "schema": "financial.document_relation_f01.run.v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(file), "dataset_sha256": file_hash(file), "cases": dataset["cases"],
        "label_status": dataset.get("label_status", "provisional"),
        "model_mode": "live" if args.live else "replay" if args.replay else "unexecuted",
        "model": args.model, "endpoint": args.endpoint, "prompt_version": model.PROMPT_VERSION,
        "validator_version": rules.VALIDATOR_VERSION, "thresholds": THRESHOLDS,
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "code_sha256": {str(p.resolve()): file_hash(p) for p in code_files},
        "pages": pages, "tables": sum(e["element_type"] == "TableFragment" for e in elements.values()),
        "candidate_count": len(all_candidates), "model_candidate_count": len(scoped),
        "model_selection": "generated candidate IDs whose endpoint pair appears in the frozen benchmark; labels never sent",
        "tokenizer": {"path": str(args.tokenizer), "sha256": file_hash(args.tokenizer)} if args.tokenizer else None,
        "protocol_freeze_sha256": file_hash(args.protocol_freeze) if args.protocol_freeze else None,
        "input_hashes": {c["case_id"]: {"pdf": c["pdf_sha256"], "parse": c["native_sha256"]} for c in dataset["cases"]},
    }
    write_json(out / "manifest.json", manifest)
    frozen_code = out / "code"
    frozen_code.mkdir()
    for source in code_files:
        shutil.copyfile(source, frozen_code / source.name)
    write_json(out / "relation_schema.json", rules.schema())
    write_rows(out / "normalized_elements.jsonl", elements.values())
    write_rows(out / "candidate_relations.jsonl", all_candidates)
    write_rows(out / "gold_relations.jsonl", gold)
    write_rows(out / "model_candidate_scope.jsonl", scoped)
    print(f'Frozen {pages} pages / {manifest["tables"]} tables, {len(gold)} labels, '
          f'{len(scoped)} model pairs / {len(candidates)} candidates', flush=True)
    r0 = rules.rule_predictions(scoped, elements)
    write_rows(out / "r0_predictions.jsonl", r0)

    if args.tokenizer:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        counter = lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)
    else:
        counter = None
    requests = model.plan_requests(scoped, elements, model=args.model, token_counter=counter)
    write_rows(out / "model_requests.jsonl", requests)
    receipts = []
    repeats = []
    lookup = {r["request_id"]: r for r in requests}
    if args.live:
        started_calls = time.monotonic()
        with (out / "model_receipts.jsonl").open("x", encoding="utf-8") as stream:
            lock = threading.Lock()
            def persist(receipt):
                with lock:
                    receipts.append(receipt)
                    stream.write(json.dumps(receipt, ensure_ascii=False) + "\n")
                    stream.flush()
            output = model.recognize(requests, candidates, endpoint=args.endpoint, workers=args.workers,
                                     receipt_callback=persist)
            if args.repeat and requests:
                selected = [requests[0], next(r for r in requests if r["mode"] == "joint")]
                before = {(p["request_id"], p["relation_id"]): p for p in output}
                repeated = model.recognize(selected, candidates, endpoint=args.endpoint, workers=args.workers,
                                           receipt_callback=lambda receipt: persist({**receipt, "repeat": True}))
                repeats = [{"request_id": p["request_id"], "relation_id": p["relation_id"],
                            "decision_stable": p["decision"] is not None and
                                p["decision"] == before[p["request_id"], p["relation_id"]]["decision"],
                            "evidence_stable": p["evidence_refs"] ==
                                before[p["request_id"], p["relation_id"]]["evidence_refs"]} for p in repeated]
        model_elapsed = time.monotonic() - started_calls
    elif args.replay:
        originals = read_rows(args.replay / "model_receipts.jsonl")
        historical = {r["request_id"]: r for r in originals if not r.get("repeat")}
        if set(historical) != set(lookup):
            raise ValueError("Replay request IDs differ from the frozen prompts/candidates")
        output = []
        for request_id, request in lookup.items():
            record = historical[request_id]
            raw = record.get("raw_response")
            if raw:
                output.extend(model._parse_output(raw["choices"][0]["message"]["content"], request, candidates))
            else:
                output.extend(model._errors(request, candidates, "provider_or_response_error"))
        write_rows(out / "model_receipts.jsonl", [{**r, "replay": True} for r in originals])
        model_elapsed = 0.0
    else:
        output, model_elapsed = [], 0.0
        write_rows(out / "model_receipts.jsonl", ())
    r1 = [p for p in output if lookup[p["request_id"]]["mode"] == "independent"]
    r3_raw = [p for p in output if lookup[p["request_id"]]["mode"] == "joint"]
    r2 = rules.validate_predictions(r1, elements)
    r3 = rules.validate_predictions(r3_raw, elements)
    for name, payload in (("r1_predictions", r1), ("r2_validated_relations", r2), ("r3_predictions", r3_raw),
                          ("r3_validated_relations", r3)):
        write_rows(out / (name + ".jsonl"), payload)
    sets = dict(zip(ARMS, [r0, r1, r2, r3], strict=True))
    oracle_name, oracle = _gold_oracle(gold, manifest["label_status"], elements)
    write_rows(out / (oracle_name + "_relations.jsonl"), oracle)
    structures = {arm: rules.build_structures(elements, edges) for arm, edges in
                  {**sets, oracle_name: oracle}.items() if arm != "R1"}
    write_rows(out / "reconstructed_tables.jsonl", [
        {"arm": arm, **table} for arm, struct in structures.items() for table in struct["logical_tables"]])
    for arm, structure in structures.items():
        arms_with_oracle = {**sets, oracle_name: oracle}
        structure["metric_relations"] = [r for r in arms_with_oracle[arm] if r["relation_type"] in {
            "same_metric_as", "related_metric_to", "comparable_with"} and
            r["decision"] == "positive" and r["validation_status"] == "accepted"]
    write_json(out / "reconstructed_structures.json", structures)

    if not args.skip_baselines:
        from document_relation_baselines import baseline_structures
        baselines = baseline_structures(dataset["cases"], project_root=args.project_root)
    else:
        baselines = {"B0": [], "B1": []}
    for arm, rows in baselines.items():
        write_rows(out / (arm.lower() + "_structure.jsonl"), rows)
    if args.native_python and args.native_manifest:
        from document_relation_fact_bridge import bridge_financial_facts
        facts = bridge_financial_facts(dataset["cases"], elements,
                                       {"R0": r0, "R2": r2, "R3": r3, oracle_name: oracle},
                                       native_manifest_path=args.native_manifest, native_python=args.native_python,
                                       native_manifest_sha256=file_hash(args.native_manifest))
    else:
        facts = {"status": "not_executed_without_registered_manifest_and_native_environment", "facts": []}
    write_rows(out / "financial_facts.jsonl", facts.get("facts", []))
    write_json(out / "financial_fact_gate.json", {k: v for k, v in facts.items() if k != "facts"})
    metrics, details = scores(gold, sets)
    write_rows(out / "failure_cases.jsonl", [d for d in details if not d["passed"]])
    write_rows(out / "case_results.jsonl", details)
    write_rows(out / "error_injections.jsonl", _injections(gold, candidates, elements, r0))
    positive_total = sum(r["decision"] == "positive" for r in gold)
    result = {"candidate_recall": ratio(sum(r["decision"] == "positive" and r["entered_candidates"] for r in gold), positive_total),
              "element_mapping_coverage": ratio(sum(bool(r["source_id"] and r["target_id"]) for r in gold), len(gold)),
              "pdf_literal_coverage": ratio(sum(bool(r["source_pdf_text_anchor_found"] and r["target_pdf_text_anchor_found"]) for r in gold), len(gold)),
              "relations": metrics, "baselines": _baseline_scores(baselines, gold),
              "structure_metrics": structure_scores(gold, structures, elements),
              "financial_fact_metrics": fact_scores(facts, elements, [*sets, oracle_name]),
              "engineering": engineering(receipts, model_elapsed, pages, repeats),
              "fact_bridge": {k: v for k, v in facts.items() if k != "facts"},
              "oracle_status": oracle_name, "total_wall_seconds": time.monotonic() - started}
    write_json(out / "metrics.json", result)
    _write_reports(out, manifest, result, gold, details)
    print(f"Completed {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--asset-locations", type=Path, help="JSON mapping case IDs to relocated input paths. PDF and native hashes are always checked.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="Qwen3.8-27B-4bit")
    parser.add_argument("--endpoint", default="http://127.0.0.1:18118/v1")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--protocol-freeze", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--replay", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--native-python", type=Path)
    parser.add_argument("--native-manifest", type=Path)
    args = parser.parse_args()
    args.project_root = args.project_root.resolve()
    run(args)


if __name__ == "__main__":
    main()
