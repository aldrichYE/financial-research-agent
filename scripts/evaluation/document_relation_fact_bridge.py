"""Evaluate accepted F01 edges against the existing reviewed FinancialFact path."""
from __future__ import annotations

from collections import defaultdict
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
FACT_WORKER_VERSION = "reviewed_native_same_grid_v1"


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _case_id(case: dict) -> str:
    return case.get("case_id") or case["id"]


def _case_doc_id(case: dict) -> str:
    return case.get("document_id") or case.get("doc_id") or case["report_id"]


def bridge_financial_facts(cases, elements, relation_sets, *, native_manifest_path, native_python,
                           native_manifest_sha256=None, timeout=180, contract_probe=False) -> dict:
    """Use a dedicated Docling interpreter with the caller-selected native registry.

    Return canonical facts only when the accepted graph binds the same registered
    cell, row label, header and unit. Arm names beginning with Oracle are labeled
    as provisional sensitivity analysis in the result.
    """
    if not native_manifest_path or not native_python:
        return {"status": "not_run", "reason": "native_registry_and_python_required", "facts": [], "cases": []}
    request = {"cases": list(cases), "elements": elements, "relation_sets": relation_sets,
               "native_manifest_path": str(Path(native_manifest_path).resolve()),
               "native_manifest_sha256": native_manifest_sha256, "contract_probe": contract_probe}
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1",
           "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
    try:
        process = subprocess.run([str(native_python), "-B", str(Path(__file__).resolve())],
                                 input=json.dumps(request, ensure_ascii=False, default=str),
                                 capture_output=True, text=True, check=False, timeout=timeout, env=env)
        if process.returncode:
            raise RuntimeError(f"native worker exit {process.returncode}: {process.stderr[-1500:]}")
        return json.loads(process.stdout)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        return {"status": "technical_error", "reason": f"{type(exc).__name__}: {exc}", "facts": [], "cases": []}


def _table_pages(table: dict) -> tuple:
    return tuple(sorted({part["page_no"] for part in table["prov"]}))


def _matches(case, historical_records, registry, historical_raw, native_hash, pdf_hash):
    raw = _read(Path(case["native_path"]))
    if raw.get("schema_name") != "DoclingDocument":
        return []
    record = historical_records.get(_case_doc_id(case))
    if not record or record["pdf_sha256"] != pdf_hash:
        return []
    reviewed = registry.get(record["doc_id"], {})
    available = historical_raw[record["doc_id"]]
    allowed = set(case["pages"])
    matches = []
    for frozen_table in raw["tables"]:
        pages = _table_pages(frozen_table)
        if not pages or not set(pages) <= allowed:
            continue
        hits = [candidate for candidate in available["tables"]
                if candidate["self_ref"] in reviewed and _table_pages(candidate) == pages
                and candidate["data"] == frozen_table["data"]]
        if len(hits) == 1:
            matches.append({"registered_doc_id": record["doc_id"], "registered_table_ref": hits[0]["self_ref"],
                            "frozen_table_ref": frozen_table["self_ref"], "frozen_table": frozen_table,
                            "registered_parse_sha256": record["parse_json_sha256"],
                            "frozen_native_sha256": native_hash, "pdf_sha256": pdf_hash,
                            "physical_pages": list(pages), "basis": "exact_native_cell_grid_and_geometry_on_same_pdf_page"})
    return matches


def _accepted_edges(relation_sets):
    arms = {}
    for arm, edges in relation_sets.items():
        by_target = defaultdict(dict)
        for edge in edges:
            if (edge.get("decision") == "positive" and edge.get("validation_status") == "accepted"
                    and not edge.get("technical_error")):
                by_target[edge["target_id"]][edge["relation_type"], edge["source_id"]] = edge["relation_id"]
        arms[arm] = by_target
    return arms


def _validated_cells(match, cells_by_table, native):
    key = (match["frozen_native_sha256"], match["registered_doc_id"], match["frozen_table_ref"])
    grid = match["frozen_table"]["data"]["table_cells"]
    cells = defaultdict(list)
    for element in cells_by_table.get(key, ()):
        ref = element["source_ref"]
        index = ref["cell_index"]
        if type(index) is not int or not 0 <= index < len(grid):
            continue
        original = grid[index]
        if (ref.get("pdf_sha256") == match["pdf_sha256"] and
                element.get("physical_page") in match["physical_pages"] and
                ref.get("cell_sha256") == native.object_hash(original) and
                element["raw_text"] == original["text"]):
            cells[index].append(element["element_id"])
    return {index: ids[0] for index, ids in cells.items() if len(ids) == 1}


def _required_edges(fact, cells):
    proof = fact["source"]
    required = ("label_cell", "value_cell", "header_cell")
    if not all(key in proof for key in required):
        return None, "canonical_fact_has_no_explicit_column_source"
    indexes = {key: proof[key]["cell_index"] for key in required}
    if any(index not in cells for index in indexes.values()):
        return None, "normalized_source_cell_missing_or_changed"
    unit_cells = {unit.get("cell_index") for unit in fact["unit_evidence"] if unit.get("basis") == "exact_row_label"}
    if len(unit_cells) != 1 or next(iter(unit_cells)) != indexes["label_cell"]:
        # Exact suffixes are present in the canonical fact, but a self-edge would
        # invent an independent graph attachment. Keep this limitation observable.
        return None, "no_independent_unit_edge_for_canonical_unit_source"
    label = cells[indexes["label_cell"]]
    header = cells[indexes["header_cell"]]
    return (cells[indexes["value_cell"]], [("row_label_of", label), ("column_header_of", header),
                                           ("unit_applies_to", label)]), None


def _worker(request):
    from financial_report_rag.parsing import native_tables as native
    from financial_report_rag.processing.table_pipeline import build_native_tables, load_manifest
    from financial_report_rag.retrieval.evidence import load_evidence_resolver, resolve_chunk_evidence

    manifest_path = Path(request["native_manifest_path"])
    manifest_sha = _hash(manifest_path)
    expected = request.get("native_manifest_sha256")
    if expected and expected != manifest_sha:
        raise ValueError("canonical reviewed manifest SHA-256 mismatch")
    manifest = load_manifest(manifest_path)
    records = {record["doc_id"]: record for record in manifest["documents"]}
    historical_raw = {}
    associations = manifest["associations"]
    cases_out = []
    matches_by_case = {}
    selected = defaultdict(dict)
    for case in request["cases"]:
        case_id = _case_id(case)
        row = {"case_id": case_id, "matches": [], "canonical_source_readback_facts": 0, "by_arm": {}}
        cases_out.append(row)
        if case.get("parser_id", "docling").lower() != "docling":
            row.update(status="not_supported", reason="case_has_no_Docling_native_registry_compatibility")
            continue
        try:
            pdf_hash = _hash(Path(case["pdf_path"]))
            native_hash = _hash(Path(case["native_path"]))
            if (case.get("pdf_sha256", pdf_hash), case.get("native_sha256", native_hash)) != (pdf_hash, native_hash):
                raise ValueError("case PDF or native SHA-256 mismatch")
            record = records.get(_case_doc_id(case))
            if record and record["doc_id"] not in historical_raw:
                native._check_registry(record)
                historical_raw[record["doc_id"]] = _read(Path(record["json_path"]))
            matches = _matches(case, records, associations, historical_raw, native_hash, pdf_hash)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            row.update(status="technical_error", reason=f"{type(exc).__name__}: {exc}")
            continue
        if not matches:
            row.update(status="not_supported", reason="no_same_grid_table_with_existing_reviewed_associations")
            continue
        matches_by_case[case_id] = matches
        row.update(status="canonical_readback_pending", matches=[
            {**{key: value for key, value in match.items() if key != "frozen_table"},
             "cell_grid_sha256": native.object_hash(match["frozen_table"]["data"])}
            for match in matches
        ])
        for match in matches:
            doc_id, ref = match["registered_doc_id"], match["registered_table_ref"]
            selected[doc_id][ref] = associations[doc_id][ref]

    if not selected:
        return {"status": "no_supported_case", "worker_version": FACT_WORKER_VERSION,
                "native_manifest_sha256": manifest_sha, "facts": [], "cases": cases_out}
    # Use original record and association receipts without rebasing on the new parse.
    result = build_native_tables({**manifest, "documents": [records[doc_id] for doc_id in selected],
                                  "associations": dict(selected)})
    resolver = load_evidence_resolver(manifest_path, in_process=True)
    readback = defaultdict(dict)
    readback_errors = defaultdict(list)
    for chunk in result["chunks"]:
        ref = chunk["source_chunk_ref"]
        key = (ref["doc_id"], ref["object_ref"])
        resolved = resolve_chunk_evidence(chunk, resolver, None, 4096)
        if resolved["ok"]:
            for fact in resolved["evidence"]["facts"]:
                readback[key][fact["fact_id"]] = fact
        else:
            readback_errors[key].append(resolved["failure"])
    for review in result["reviews"]:
        if review["table_ref"] in selected.get(review["doc_id"], {}):
            readback_errors[review["doc_id"], review["table_ref"]].extend(review["reasons"])

    cells_by_table = defaultdict(list)
    for element in request["elements"].values():
        if element["element_type"] == "TableCell":
            ref = element["source_ref"]
            cells_by_table[ref["native_sha256"], element["document_id"], ref["object_ref"]].append(element)
    arms = _accepted_edges(request["relation_sets"])
    probe_name = "canonical_contract_probe"
    if request.get("contract_probe"):
        arms[probe_name] = defaultdict(dict)
    admitted = []
    for row in cases_out:
        matches = matches_by_case.get(row["case_id"], ())
        if not matches:
            continue
        row.update(status="canonical_readback_verified", readback_errors=[])
        for arm in arms:
            row["by_arm"][arm] = {"admitted": 0, "rejections": [], "provisional_oracle": arm.lower().startswith("oracle")}
        for match in matches:
            key = (match["registered_doc_id"], match["registered_table_ref"])
            row["readback_errors"].extend(readback_errors[key])
            cells = _validated_cells(match, cells_by_table, native)
            canonical_facts = list(readback[key].values())
            row["canonical_source_readback_facts"] += len(canonical_facts)
            for fact in canonical_facts:
                binding, gap = _required_edges(fact, cells)
                if binding and probe_name in arms:
                    # This diagnostic deliberately supplies matching edges from the
                    # registered receipt. It is not independent or human gold.
                    target, required = binding
                    for kind, source in required:
                        from financial_report_rag.processing.document_relations import candidate_id
                        arms[probe_name][target][kind, source] = candidate_id(kind, source, target)
                for arm, edges in arms.items():
                    stats = row["by_arm"][arm]
                    if gap:
                        stats["rejections"].append({"fact_id": fact["fact_id"], "reason": gap})
                        continue
                    target, required = binding
                    relations = edges.get(target, {})
                    missing = [kind for kind, src in required if (kind, src) not in relations]
                    if missing:
                        stats["rejections"].append({"fact_id": fact["fact_id"], "reason": "missing_accepted_covered_binding",
                                                    "missing_relation_types": missing})
                        continue
                    conflicts = sorted({kind for kind, src in relations if (kind, src) not in required
                                        and kind in {edge_kind for edge_kind, _ in required}})
                    if conflicts:
                        stats["rejections"].append({"fact_id": fact["fact_id"], "reason": "accepted_binding_conflict",
                                                    "conflicting_relation_types": conflicts})
                        continue
                    stats["admitted"] += 1
                    admitted.append({"case_id": row["case_id"], "arm": arm, "fact": fact,
                                     "source_readback": "verified_by_formal_resolver", "frozen_value_id": target,
                                     "frozen_table_ref": match["frozen_table_ref"],
                                     "relation_ids": [relations[ref] for ref in required],
                                     "provisional_oracle": stats["provisional_oracle"]})
        if row["readback_errors"] or not row["canonical_source_readback_facts"]:
            row["status"] = "canonical_readback_gap"
    return {"status": "completed", "worker_version": FACT_WORKER_VERSION,
            "native_manifest_sha256": manifest_sha, "facts": admitted, "cases": cases_out}


if __name__ == "__main__":
    result = _worker(json.load(sys.stdin))
    json.dump(result, sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")
