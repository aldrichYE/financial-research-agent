#!/usr/bin/env python
"""Replay the frozen twenty-question suite against formal evidence indexes.

This is an evaluation adapter, not another retrieval implementation: candidate
search, fusion and context formatting are delegated to the production package.
Questions and labels are read only after their historical identities are checked.
No model or network request is permitted during this offline regression.
"""
from __future__ import annotations

import argparse
import ast
import copy
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import socket
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from financial_report_rag.retrieval.bm25_store import BM25Store, chunk_search_text, tokenize_for_search
from financial_report_rag.retrieval.hybrid_retriever import fuse_results
from financial_report_rag.retrieval.vector_store import (
    SearchResult, build_flat_index, load_faiss_index, search_index,
)

EXPECTED_PARAMS = {
    "model": "qwen3-embedding:0.6b",
    "model_digest": "ac6da0dfba84a81fdbfbaf330198c33cd77c4cdfc53e8bc50eb581914a15621d",
    "dimension": 1024, "candidate_k": 20, "top_k": 5,
    "vector_weight": 0.6, "bm25_weight": 0.4,
    "fusion": "weighted", "tokenizer": "jieba", "truncate": False,
    "normalization": "explicit_l2_float32", "metric": "flat_inner_product",
    "query_instruction": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
}
STAGES = ("index", "dense", "bm25", "union", "top5", "direct4096", "readback4096")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def object_hash(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def checked_vectors(value, count, dimension):
    value = np.asarray(value)
    if value.shape != (count, dimension) or value.dtype != np.float32 or not np.isfinite(value).all():
        raise ValueError("Cached vectors have invalid shape, dtype or finite values")
    if not np.allclose(np.linalg.norm(value.astype(np.float64), axis=1), 1, atol=2e-5, rtol=0):
        raise ValueError("Cached vectors are not normalized")
    return np.ascontiguousarray(value)


def load_query_vector(cache_root, query, params):
    encoded = params["query_instruction"] + query
    key = object_hash({"query_embedding_text": encoded, "model": params["model"], "digest": params["model_digest"]})
    base = Path(cache_root) / key
    metadata = read(base / "metadata.json")
    vector_path = base / "vector.npy"
    if (metadata.get("identity") != key or metadata.get("actual_query_embedding_text") != encoded
            or metadata.get("sha256") != file_hash(vector_path)):
        raise ValueError("Frozen query cache identity/text/hash mismatch")
    vector = checked_vectors(np.load(vector_path, allow_pickle=False), 1, params["dimension"])
    return vector, {"identity": key, "vector_sha256": metadata["sha256"], "model_calls": 0}


def pool_name(value):
    value = {"pilot_development": "development", "full_development": "development"}.get(value, value)
    if value not in {"development", "temporal_holdout", "company_holdout", "all"}:
        raise ValueError(f"Unknown fixed pool: {value}")
    return value


def chunk_split(chunk):
    metadata = chunk.get("metadata") or {}
    values = [v for v in (chunk.get("split"), metadata.get("split"), metadata.get("proposed_split")) if v is not None]
    if not values or len(set(values)) != 1:
        raise ValueError("Missing/conflicting corpus split")
    return values[0]


def stage(groups, ids):
    """A complete alternative evidence group is required; partial is not full."""
    if any(group and set(group) <= ids for group in groups):
        return "full"
    return "partial" if any(set(group) & ids for group in groups) else "absent"


def canonical_id(chunk):
    return chunk.get("source_chunk_id") or chunk["chunk_id"]


def lane_signature(hits):
    return [{"id": h["chunk"]["chunk_id"], "rank": h["rank"], "score": h["score"]} for h in hits]


def validate_build_state(manifest, historical=False):
    complete = manifest.get("status") == "complete"
    if historical:
        complete = complete or (manifest.get("status") == "partial" and manifest.get("build_state") == "complete")
    if not complete:
        raise ValueError("Regression requires a completed index build")


def validate_source_aliases(current_chunks, baseline_chunks):
    """An evaluation alias must identify the exact frozen native table rows."""
    originals = {chunk["chunk_id"]: chunk for chunk in baseline_chunks}
    fields = ("doc_id", "object_ref", "pdf_sha256", "parse_json_sha256", "table_sha256", "row_indices")
    for chunk in current_chunks:
        alias = chunk.get("source_chunk_id")
        if not alias:
            continue
        previous = originals.get(alias)
        source = chunk.get("source_chunk_ref")
        if previous is None and valid_native_source_mapping(chunk):
            continue
        target = previous.get("source_chunk_ref", previous.get("chunk_ref")) if previous else None
        if not isinstance(source, dict) or not isinstance(target, dict):
            raise ValueError("Source alias does not reference a frozen native table")
        if any(not source.get(field) or source[field] != target.get(field) for field in fields):
            raise ValueError("Source alias native table/row identity differs from frozen D2")


def valid_native_source_mapping(chunk):
    """A newly extracted native source ID is its own content identity, not gold."""
    source = chunk.get("source_chunk_ref")
    return (isinstance(source, dict)
            and source.get("schema") in {"financial.native_table_source.v1", "financial.native_table_source.annual.v1"}
            and all(source.get(key) for key in ("doc_id", "object_ref", "pdf_sha256", "parse_json_sha256", "table_sha256", "row_indices"))
            and chunk.get("source_chunk_id") == "native_table_" + object_hash(source))


def validate_sparse_artifact(store, chunks, params, *, allow_mineru_fallback=False):
    """Verify the persisted corpus before rebuilding the fixed split statistics.

    Historical B/D2 stores use minimal proxy metadata, whereas current stores
    preserve full chunks. Their ordered IDs, actual search texts and tokens must
    still be identical; matching a pickle hash alone does not establish that.
    """
    if store.tokenizer != params["tokenizer"] or store.include_source is not False:
        raise ValueError("Persisted BM25 tokenizer/include_source differs from frozen retrieval")
    if [c["chunk_id"] for c in store.chunks] != [c["chunk_id"] for c in chunks]:
        raise ValueError("Persisted BM25 row IDs/order differ from metadata")
    expected_texts = []
    for chunk in chunks:
        # Newly added MinerU tables use the production title/body composition.
        # The historical replay contract still requires recorded bm25_text.
        mineru_default = (allow_mineru_fallback and "bm25_text" not in chunk
                          and (chunk.get("metadata") or {}).get("parser") == "mineru")
        expected_texts.append(chunk_search_text(chunk) if mineru_default else chunk["bm25_text"])
    if [chunk_search_text(c, include_source=False) for c in store.chunks] != expected_texts:
        raise ValueError("Persisted BM25 search texts differ from metadata")
    expected_tokens = [tokenize_for_search(text, tokenizer=params["tokenizer"]) for text in expected_texts]
    if store.tokenized_corpus != expected_tokens:
        raise ValueError("Persisted BM25 tokenized corpus differs from exact search texts")


class ReplayIndex:
    """Prepare fixed split pools; call the existing production retrieval pieces."""

    def __init__(self, directory, params, historical=False, *, allow_mineru_fallback=False):
        self.directory, self.params = Path(directory), params
        manifest_path = self.directory / ("manifest.json" if historical else "index_manifest.json")
        self.manifest = read(manifest_path)
        validate_build_state(self.manifest, historical)
        base = self.directory / self.manifest["attempt"] if historical else self.directory
        hashes = self.manifest.get("artifact_sha256", {})
        required_files = {"chunks_meta.jsonl", "faiss_flat.index", "bm25.pkl", "vectors.npy" if historical else "embeddings.npy"}
        if not required_files <= set(hashes):
            raise ValueError("Index manifest lacks required artifact hashes")
        identity = self.manifest["identity"]["frozen_retrieval"] if historical else self.manifest["embedding"]
        for key in ("model", "model_digest", "dimension", "query_instruction", "normalization", "truncate"):
            if identity.get(key) != params[key]:
                raise ValueError(f"Index/query embedding identity mismatch: {key}")
        for filename, digest in hashes.items():
            if file_hash(base / filename) != digest:
                raise ValueError(f"Index artifact changed: {filename}")
        self.chunks = rows(base / "chunks_meta.jsonl")
        if len({c["chunk_id"] for c in self.chunks}) != len(self.chunks):
            raise ValueError("Duplicate index chunk IDs")
        if self.manifest.get("chunk_count") != len(self.chunks):
            raise ValueError("Manifest chunk count differs from metadata")
        if not historical and self.manifest.get("ordered_ids_sha256") != object_hash([c["chunk_id"] for c in self.chunks]):
            raise ValueError("Manifest chunk order differs from metadata")
        validate_sparse_artifact(BM25Store.load(base / "bm25.pkl"), self.chunks, params,
                                 allow_mineru_fallback=allow_mineru_fallback)
        self.vectors = checked_vectors(np.load(base / ("vectors.npy" if historical else "embeddings.npy"), allow_pickle=False),
                                       len(self.chunks), params["dimension"])
        index = load_faiss_index(base / "faiss_flat.index")
        if index.ntotal != len(self.chunks) or index.d != params["dimension"] or index.metric_type != 0:
            raise ValueError("FAISS count/dimension/metric mismatch")
        if not np.array_equal(index.reconstruct_n(0, index.ntotal), self.vectors):
            raise ValueError("FAISS vectors differ from recorded embedding rows")
        self.pools = {}
        self.identity = {"path": str(manifest_path.resolve()), "sha256": file_hash(manifest_path), "chunks": len(self.chunks)}

    def prepare(self, pool):
        pool = pool_name(pool)
        if pool not in self.pools:
            positions = [i for i, c in enumerate(self.chunks) if pool == "all" or chunk_split(c) == pool]
            if not positions:
                raise ValueError("Empty fixed pool")
            chunks = [self.chunks[i] for i in positions]
            proxies = [{"chunk_id": c["chunk_id"], "text": c["bm25_text"], "metadata": {"title": ""}} for c in chunks]
            self.pools[pool] = (chunks, build_flat_index(self.vectors[positions], metric="ip"),
                                BM25Store.from_chunks(proxies, tokenizer=self.params["tokenizer"]))
        return self.pools[pool]

    def search(self, query, vector, pool):
        chunks, index, bm25 = self.prepare(pool)
        lookup = {c["chunk_id"]: c for c in chunks}
        k = min(self.params["candidate_k"], len(chunks))
        dense = search_index(index, chunks, vector, k)
        sparse = [SearchResult(h.score, h.rank, lookup[h.chunk["chunk_id"]]) for h in bm25.search(query, k)]
        fused = fuse_results(dense, [h for h in sparse if h.score > 0], top_k=len(dense) + len(sparse),
                             vector_weight=self.params["vector_weight"], bm25_weight=self.params["bm25_weight"],
                             method=self.params["fusion"])
        return {"dense_candidates": [asdict(h) for h in dense], "bm25_candidates": [asdict(h) for h in sparse],
                "fused_candidates": [asdict(h) for h in fused], "top5": [asdict(h) for h in fused[:self.params["top_k"]]],
                "eligible_ids": [canonical_id(c) for c in chunks]}


def validate_replay(actual, expected):
    for lane in ("dense_candidates", "bm25_candidates", "fused_candidates", "top5"):
        if lane_signature(actual[lane]) != lane_signature(expected[lane]):
            raise ValueError(f"Frozen baseline rank/score replay mismatch: {lane}")


def read_suite(question_paths, labels_path, baseline_regression):
    questions = [q for path in question_paths for q in rows(path)]
    if len(questions) != 20 or len({q["id"] for q in questions}) != 20:
        raise ValueError("Expected exactly twenty unique frozen questions")
    entries = read(labels_path)["rows"]
    labels = {e["row"]["question_id"]: e["row"] for e in entries if e["row"]["scheme"] == "B+D2"}
    baseline_labels = {e["row"]["question_id"]: e["row"] for e in entries if e["row"]["scheme"] == "B"}
    if len(labels) != 18 or set(labels) != set(baseline_labels):
        raise ValueError("Expected eighteen unchanged answerable labels for both baselines")
    refs = read(Path(baseline_regression) / "summary.json")["results"]
    if len(refs) != 20 or {r["id"] for r in refs} != {q["id"] for q in questions}:
        raise ValueError("Baseline regression IDs differ from frozen questions")
    references = {}
    for ref in refs:
        path = Path(ref["path"])
        if file_hash(path) != ref["sha256"]:
            raise ValueError("Frozen D2 result changed")
        data = read(path)
        b_ref = data["baseline_B_reference"]
        if file_hash(b_ref["path"]) != b_ref["sha256"]:
            raise ValueError("Frozen B result changed")
        older = read(b_ref["path"])
        question = next(q for q in questions if q["id"] == ref["id"])
        if (older["original_question_record_sha256"] != object_hash(question)
                or data["question"]["query"] != question["query"]):
            raise ValueError("Question identity differs from historical run")
        references[ref["id"]] = {"B": older["new"], "D2": data["B_D2"]}
    return questions, labels, baseline_labels, references


@contextmanager
def offline_only():
    """Fail fast if a future imported component accidentally attempts network IO."""
    original = socket.socket.connect
    def blocked(*args, **kwargs):
        raise RuntimeError("Network is forbidden in cached-query regression")
    socket.socket.connect = blocked
    try:
        yield
    finally:
        socket.socket.connect = original


def summarize(records, variants=("B", "D2", "mainline"), baselines=("B", "D2"), stages=STAGES, *, current_variant="mainline"):
    summaries = []
    for group in ("all", "development", "new_questions"):
        for variant in variants:
            selected = [r for r in records if r["variant"] == variant and (group == "all" or r["set"] == group)]
            summaries.append({"set": group, "variant": variant, "denominator": len(selected),
                              **{k: sum(r[k] == "full" for r in selected) for k in stages}})
    changes = {}
    for baseline in baselines:
        older = {r["id"]: r for r in records if r["variant"] == baseline}
        current = [r for r in records if r["variant"] == current_variant]
        changes[baseline] = {}
        for metric in stages:
            grades = {"absent": 0, "partial": 1, "full": 2}
            changes[baseline][metric] = {kind: [r["id"] for r in current if
                (grades[r[metric]] - grades[older[r["id"]][metric]] > 0 if kind == "improved" else
                 grades[r[metric]] - grades[older[r["id"]][metric]] < 0 if kind == "regressed" else
                 r[metric] == older[r["id"]][metric])]
                for kind in ("improved", "unchanged", "regressed")}
    return summaries, changes


def evaluate(args, *, context_packer):
    started = time.perf_counter()
    if Path(args.output).exists():
        raise FileExistsError("Regression output is immutable; choose a fresh explicit file")
    params = read(args.frozen_config)["frozen_retrieval"]
    if any(params.get(k) != v for k, v in EXPECTED_PARAMS.items()):
        raise ValueError("Frozen retrieval parameters changed")
    questions, labels, baseline_labels, references = read_suite(args.questions, args.labels, args.baseline_regression)
    paths = [*args.questions, args.labels, args.frozen_config, args.native_manifest]
    input_hashes = {str(Path(p).resolve()): file_hash(p) for p in paths}
    indexes = {"B": ReplayIndex(args.baseline_b_index, params, historical=True),
               "D2": ReplayIndex(args.baseline_d2_index, params, historical=True),
               "mainline": ReplayIndex(args.index_dir, params)}
    validate_source_aliases(indexes["mainline"].chunks, indexes["D2"].chunks)
    records, results, excluded = [], [], []
    with offline_only():
        for ordinal, question in enumerate(questions, 1):
            qid, query = question["id"], question["query"]
            pool = pool_name(question["pool"])
            vector, cache = load_query_vector(args.query_cache, query, params)
            lanes = {name: index.search(query, vector, pool) for name, index in indexes.items()}
            for name in ("B", "D2"):
                if references[qid][name]["params"] != params:
                    raise ValueError("Saved baseline parameters differ")
                validate_replay(lanes[name], references[qid][name])
            direct = context_packer(lanes["mainline"]["fused_candidates"], query, False)
            readback = context_packer(lanes["mainline"]["fused_candidates"], query, True)
            current = lanes["mainline"]
            result = {"question": question, "pool": pool, "query_cache": cache, "baseline_replays_match": True,
                      "mainline": current, "direct4096": direct, "readback4096": readback}
            results.append(result)
            if qid not in labels:
                excluded.append({"id": qid, "query": query, "reason": "Not answerable from frozen corpus; excluded from coverage denominator",
                                 "generation_or_refusal_tested": False})
            else:
                label = labels[qid]
                groups = json.loads(label["evidence_groups"])
                ids = lambda hits: {canonical_id(h["chunk"]) for h in hits}
                states = {"index": stage(groups, set(current["eligible_ids"])) if groups else label["index_state"],
                          "dense": stage(groups, ids(current["dense_candidates"])),
                          "bm25": stage(groups, ids(current["bm25_candidates"])),
                          "union": stage(groups, ids(current["dense_candidates"]) | ids(current["bm25_candidates"])),
                          "top5": stage(groups, ids(current["top5"])),
                          "direct4096": stage(groups, set(direct["canonical_selected_ids"])),
                          "readback4096": stage(groups, set(readback["canonical_selected_ids"]))}
                records.append({"id": qid, "set": label["set"], "variant": "mainline", **states})
                for name, source in (("B", baseline_labels[qid]), ("D2", label)):
                    original_groups = json.loads(source["evidence_groups"])
                    for stage_name, lane in (("dense", "dense_candidates"), ("bm25", "bm25_candidates"), ("top5", "top5")):
                        if stage(original_groups, ids(lanes[name][lane])) != source[stage_name + "_state"]:
                            raise ValueError(f"Frozen baseline completeness label mismatch: {qid}:{name}:{stage_name}")
                    records.append({"id": qid, "set": label["set"], "variant": name,
                                    **{k: source[k + "_state"] for k in STAGES}})
            print(f"regression {ordinal}/20 {qid}: frozen B/D2 ranks and scores match", flush=True)
    if any(file_hash(path) != digest for path, digest in input_hashes.items()):
        raise ValueError("Input changed during regression")
    summaries, changes = summarize(records)
    report = {"status": "completed", "query_count": len(results), "answerable_count": len(labels),
              "summary": summaries, "changes": changes, "rows": records, "results": results,
              "insufficient_data_cases": excluded, "baseline_exact_replays": {"B": 20, "D2": 20},
              "input_sha256": input_hashes, "indexes": {k: v.identity for k, v in indexes.items()},
              "frozen_retrieval": params, "new_query_embedding_requests": 0, "new_embedding_requests": 0,
              "new_model_tokens": 0, "generation_calls": 0, "reranker_calls": 0,
              "elapsed_seconds": time.perf_counter() - started,
              "mainline_build_usage": indexes["mainline"].manifest.get("usage", {}),
              "context_policy": "Production formatter; complete chunks only; final citation wrappers included in 4096 tokens. Baseline context metrics retain frozen plain-join policy.",
              "scope": "18 previously seen answerable evidence-completeness cases plus 2 insufficient-data queries; not unseen generalization or answer generation acceptance."}
    with Path(args.output).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return report


def pointer(value, path):
    for part in path.removeprefix("#").strip("/").split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def load_source_equivalence(path, digest, questions, labels_path, comparison_index):
    """Verify a predeclared representation mapping, without changing gold groups.

    Source requirements remain the exact frozen source-audit quotations. The
    overlay binds those requirements to native header/label/value cells; it is
    used only by coverage scoring, never by indexing, queries or candidate ranks.
    """
    if not digest or file_hash(path) != digest:
        raise ValueError("Source equivalence overlay hash mismatch")
    overlay = read(path)
    if overlay.get("schema") != "financial.source_equivalence.v1":
        raise ValueError("Unknown source equivalence schema")
    for name in ("source_audit", "frozen_labels", "comparison_report"):
        binding = overlay[name]
        if file_hash(binding["path"]) != binding["sha256"]:
            raise ValueError(f"Frozen source equivalence binding changed: {name}")
    if file_hash(labels_path) != overlay["frozen_labels"]["sha256"]:
        raise ValueError("Source equivalence labels differ from frozen suite")
    if file_hash(Path(comparison_index) / "index_manifest.json") != overlay["comparison_index"]["manifest_sha256"]:
        raise ValueError("Source equivalence comparison index changed")
    targets = overlay["targets"]
    # This run authorizes one source recovery; additional labels need a separate
    # explicit review rather than silently extending the scoring surface.
    if [target["question_id"] for target in targets] != ["dev_07"]:
        raise ValueError("Source equivalence must cover only the reviewed dev_07 case")
    audit, question_map = read(overlay["source_audit"]["path"]), {q["id"]: q for q in questions}
    for target in targets:
        qid = target["question_id"]
        if object_hash(question_map[qid]) != target["question_sha256"]:
            raise ValueError("Source equivalence question changed")
        case = pointer(audit, target["source_audit_case_pointer"])
        if (case["question_id"] != qid or case["original_source_state"] != "full"
                or target["source_requirements"] != case["source_reference_verification"]):
            raise ValueError("Source equivalence requirements differ from original audit")
        for ref in target["source_requirements"]:
            if file_hash(ref["path"]) != ref["sha256"]:
                raise ValueError("Frozen original source file changed")
            value = pointer(read(ref["path"]), ref["pointer"])
            if isinstance(value, dict):
                value = value["text"]
            if value != ref["quote"] or ref.get("matches_source") is not True:
                raise ValueError("Frozen original source quotation changed")
        native, conditions = target["native_source"], target["fact_conditions"]
        if (file_hash(native["json_path"]) != native["parse_json_sha256"]
                or file_hash(native["pdf_path"]) != native["pdf_sha256"]):
            raise ValueError("Source equivalence native PDF/JSON changed")
        document = read(native["json_path"])
        table = pointer(document, native["table_ref"])
        if (object_hash(table) != native["raw_table_sha256"] or native["doc_id"] != case["doc_id"]
                or sorted({p["page_no"] for p in table["prov"]}) != native["physical_pages"]):
            raise ValueError("Source equivalence native table changed")
        for role, expected in native["cells"].items():
            cell = table["data"]["table_cells"][expected["cell_index"]]
            if (object_hash(cell) != expected["raw_cell_sha256"] or cell["text"] != expected["text"]
                    or cell["start_row_offset_idx"] != expected["row"]
                    or cell["start_col_offset_idx"] != expected["column"]):
                raise ValueError(f"Source equivalence native cell changed: {role}")
        company_header = pointer(document, native["company_header_ref"])["text"]
        cells = native["cells"]
        # Exactly the original four requirements, allowing only whitespace and
        # thousands separators already present in the two source representations.
        normalize = lambda value: "".join(value.split())
        old_quotes = [normalize(ref["quote"]) for ref in target["source_requirements"]]
        if (old_quotes != [conditions["company"], cells["label_cell"]["text"],
                           cells["header_cell"]["text"], cells["value_cell"]["text"]]
                or company_header != native["company_header_text"]
                or not company_header.startswith(conditions["company"] + conditions["metric_period"])
                or conditions["metric_period"] != cells["header_cell"]["text"]
                or conditions["metric_label_raw"] != cells["label_cell"]["text"]
                or conditions["value_raw"] != cells["value_cell"]["text"]
                or conditions["unit_raw"] != "人" or conditions["unit_dimension"] != "person_count"
                or conditions["unit_scale"] != "1" or conditions["value_decimal"] != "121598"
                or conditions["row_index"] != cells["value_cell"]["row"]
                or conditions["column_index"] != cells["value_cell"]["column"]):
            raise ValueError("Native representation does not satisfy frozen source requirements")
    return overlay


def matching_source_facts(chunk, target):
    """Return only exact native facts; old IDs and number-only matches cannot pass."""
    if chunk.get("source_chunk_id") and not valid_native_source_mapping(chunk):
        return []
    native, expected = target["native_source"], target["fact_conditions"]
    matched = []
    for fact in chunk.get("facts", []):
        if (fact.get("fact_id") not in chunk.get("fact_ids", []) or fact.get("missing_fields") != []
                or any(fact.get(key) != value for key, value in expected.items()
                       if key not in {"row_index", "column_index"})):
            continue
        source = fact.get("source", {})
        if any(source.get(key) != native[key] for key in
               ("doc_id", "pdf_sha256", "parse_json_sha256", "table_ref", "table_sha256", "physical_pages")):
            continue
        if any(source.get(key) != expected[key] for key in ("row_index", "column_index")):
            continue
        if chunk.get("source_chunk_id"):
            parent = chunk["source_chunk_ref"]
            if (any(parent.get(key) != native[key] for key in
                    ("doc_id", "pdf_sha256", "parse_json_sha256", "table_sha256"))
                    or parent["object_ref"] != native["table_ref"]
                    or source["row_index"] not in parent["row_indices"]):
                continue
        def source_cell_matches(role):
            actual, cell = source.get(role, {}), native["cells"][role]
            return (all(actual.get(key) == native[key] for key in ("doc_id", "pdf_sha256", "parse_json_sha256"))
                    and actual.get("object_ref") == native["table_ref"]
                    and actual.get("object_sha256") == native["table_sha256"]
                    and all(actual.get(key) == cell[key] for key in ("cell_index", "cell_sha256", "text")))
        if not all(source_cell_matches(role) for role in ("header_cell", "label_cell", "value_cell")):
            continue
        company_source = (fact.get("company_proof") or {}).get("source", {})
        period_source = (fact.get("metric_period_proof") or {}).get("source", {})
        if (company_source.get("object_ref") != native["company_header_ref"]
                or company_source.get("text") != native["company_header_text"]
                or company_source.get("parse_json_sha256") != native["parse_json_sha256"]
                or period_source != source["header_cell"]):
            continue
        matched.append(fact["fact_id"])
    return matched


def equivalence_stage(chunks, target, context=None):
    for chunk in chunks:
        facts = matching_source_facts(chunk, target)
        if not facts:
            continue
        if context is None:
            return "full"
        if chunk["chunk_id"] not in context["selected_ids"]:
            continue
        references = [ref for ref in context["references"] if ref.get("chunk_id") == chunk["chunk_id"]]
        if not any(set(facts) & set(ref.get("fact_ids", [])) for ref in references):
            continue
        if all(target["fact_conditions"][key] in context["context_text"]
               for key in ("company", "metric_period", "metric_label_raw", "value_raw", "unit_raw")):
            return "full"
    return "absent"


def coverage_states(label, lanes, direct, readback):
    groups = json.loads(label["evidence_groups"])
    ids = lambda hits: {canonical_id(h["chunk"]) for h in hits}
    return {"index": stage(groups, set(lanes["eligible_ids"])) if groups else label["index_state"],
            "dense": stage(groups, ids(lanes["dense_candidates"])),
            "bm25": stage(groups, ids(lanes["bm25_candidates"])),
            "union": stage(groups, ids(lanes["dense_candidates"]) | ids(lanes["bm25_candidates"])),
            "top5": stage(groups, ids(lanes["top5"])),
            "direct4096": stage(groups, set(direct["canonical_selected_ids"])),
            "readback4096": stage(groups, set(readback["canonical_selected_ids"]))}


def evaluate_comparison(args, *, context_packers):
    """Recompute old/new contexts using one current formatter and token policy."""
    started = time.perf_counter()
    if Path(args.output).exists():
        raise FileExistsError("Regression output is immutable; choose a fresh explicit file")
    params = read(args.frozen_config)["frozen_retrieval"]
    if any(params.get(k) != value for k, value in EXPECTED_PARAMS.items()):
        raise ValueError("Frozen retrieval parameters changed")
    questions, labels, _, _ = read_suite(args.questions, args.labels, args.baseline_regression)
    overlay = load_source_equivalence(args.source_equivalence, args.source_equivalence_sha256,
                                      questions, args.labels, args.comparison_index)
    targets = {target["question_id"]: target for target in overlay["targets"]}
    previous = read(overlay["comparison_report"]["path"])
    if previous["frozen_retrieval"] != params:
        raise ValueError("Comparison retrieval parameters changed")
    previous_results = {result["question"]["id"]: result for result in previous["results"]}
    indexes = {"comparison": ReplayIndex(args.comparison_index, params),
               "mainline": ReplayIndex(args.index_dir, params)}
    d2 = ReplayIndex(args.baseline_d2_index, params, historical=True)
    for index in indexes.values():
        validate_source_aliases(index.chunks, d2.chunks)
    paths = [*args.questions, args.labels, args.frozen_config, args.native_manifest,
             args.comparison_native_manifest, args.source_equivalence, overlay["source_audit"]["path"],
             overlay["comparison_report"]["path"]]
    for target in targets.values():
        paths.extend([target["native_source"]["json_path"], target["native_source"]["pdf_path"]])
        paths.extend(ref["path"] for ref in target["source_requirements"])
    input_hashes = {str(Path(path).resolve()): file_hash(path) for path in paths}
    records, legacy_records, results, excluded = [], [], [], []
    with offline_only():
        for ordinal, question in enumerate(questions, 1):
            qid, query, pool = question["id"], question["query"], pool_name(question["pool"])
            vector, cache = load_query_vector(args.query_cache, query, params)
            lanes = {name: index.search(query, vector, pool) for name, index in indexes.items()}
            validate_replay(lanes["comparison"], previous_results[qid]["mainline"])
            result = {"question": question, "pool": pool, "query_cache": cache,
                      "comparison_candidate_replay_matches_v1": True}
            for name, index in indexes.items():
                current = lanes[name]
                direct = context_packers[name](current["fused_candidates"], query, False)
                readback = context_packers[name](current["fused_candidates"], query, True)
                result[name] = {"retrieval": current, "direct4096": direct, "readback4096": readback}
                if qid not in labels:
                    continue
                label = labels[qid]
                row = {"id": qid, "set": label["set"], "variant": name,
                       **coverage_states(label, current, direct, readback)}
                legacy_records.append(row)
                if qid in targets:
                    target = targets[qid]
                    eligible, _, _ = index.prepare(pool)
                    chunks = lambda lane: [hit["chunk"] for hit in current[lane]]
                    row = {**row, "index": equivalence_stage(eligible, target),
                           "dense": equivalence_stage(chunks("dense_candidates"), target),
                           "bm25": equivalence_stage(chunks("bm25_candidates"), target),
                           "union": equivalence_stage(chunks("dense_candidates") + chunks("bm25_candidates"), target),
                           "top5": equivalence_stage(chunks("top5"), target),
                           "direct4096": equivalence_stage(chunks("fused_candidates"), target, direct),
                           "readback4096": equivalence_stage(chunks("fused_candidates"), target, readback)}
                records.append(row)
            results.append(result)
            if qid not in labels:
                excluded.append({"id": qid, "reason": "Frozen insufficient-data query; no generation/refusal acceptance claimed"})
            print(f"regression {ordinal}/20 {qid}: same-version contexts; V1 candidate ranks/scores match", flush=True)
    if any(file_hash(path) != digest for path, digest in input_hashes.items()):
        raise ValueError("Input changed during regression")
    summary, changes = summarize(records, ("comparison", "mainline"), ("comparison",))
    legacy_summary, legacy_changes = summarize(legacy_records, ("comparison", "mainline"), ("comparison",))
    report = {"status": "completed", "evaluation_mode": "same_version_context_source_equivalence",
              "query_count": len(questions), "answerable_count": len(labels), "summary": summary, "changes": changes,
              "rows": records, "legacy_group_summary": legacy_summary, "legacy_group_changes": legacy_changes,
              "legacy_group_rows": legacy_records, "results": results, "insufficient_data_cases": excluded,
              "comparison_exact_candidate_replays": 20, "source_equivalence": overlay,
              "source_equivalence_sha256": args.source_equivalence_sha256, "input_sha256": input_hashes,
              "indexes": {name: index.identity for name, index in indexes.items()}, "frozen_retrieval": params,
              "new_query_embedding_requests": 0, "new_embedding_requests": 0, "new_model_tokens": 0,
              "generation_calls": 0, "reranker_calls": 0, "elapsed_seconds": time.perf_counter() - started,
              "mainline_build_usage": indexes["mainline"].manifest.get("usage", {}),
              "context_policy": "Both V1 and current index use the same current production formatter, complete chunks and 4096 tokens including citation wrappers; historical B/D2 plain-join context counts are not this comparison.",
              "scope": "Same frozen 20 queries, 18 answerable. Original gold groups reported separately. Only dev_07 representation equivalence to four existing verified source requirements is enabled; no new relevance labels or unseen generalization claim."}
    with Path(args.output).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return report


DAILY_STAGES = ("index", "dense", "bm25", "union", "top5", "context4096")


class CachedQueryEmbedder:
    """Inject exact frozen vectors at the model boundary; never emulate search."""

    def __init__(self, cache_root, params):
        self.cache_root, self.params = Path(cache_root), params
        self.model_digest = params["model_digest"]
        self.requests, self.cache_reads = [], []

    def encode_queries(self, queries):
        if not queries:
            raise ValueError("Daily regression requires an explicit query")
        vectors = []
        for query in queries:
            vector, metadata = load_query_vector(self.cache_root, query, self.params)
            self.cache_reads.append({"query": query, **metadata})
            vectors.append(vector)
        return np.concatenate(vectors, axis=0)


def load_daily_baseline(source_root, manifest_path):
    """Import hash-pinned pre-change entry functions, retaining package imports.

    Shared parent/search code must be unchanged. The evidence module may gain
    new functions, but existing definitions must be semantically identical.
    This prevents a current dependency from silently changing the old baseline.
    """
    source_root, manifest = Path(source_root), read(manifest_path)
    relatives = ("src/financial_report_rag/retrieval/routed_retriever.py",
                 "src/financial_report_rag/generation/context_formatter.py")
    shared = ("retrieval/parent_document.py", "retrieval/evidence.py", "retrieval/vector_store.py",
              "retrieval/bm25_store.py", "retrieval/hybrid_retriever.py", "retrieval/embeddings.py",
              "parsing/native_tables.py", "processing/table_facts.py")
    checked = {}
    for relative in (*relatives, *("src/financial_report_rag/" + name for name in shared)):
        path = source_root / relative
        if not path.is_file() or file_hash(path) != manifest.get(relative):
            raise ValueError(f"Baseline source snapshot changed: {relative}")
        checked[str(path.resolve())] = manifest[relative]
    for suffix in shared:
        relative = "src/financial_report_rag/" + suffix
        before, current = source_root / relative, ROOT / relative
        if suffix == "retrieval/evidence.py":
            def definitions(path):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                return {node.name: ast.dump(node, include_attributes=False) for node in tree.body
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
            old_defs, new_defs = definitions(before), definitions(current)
            unchanged = all(new_defs.get(name) == code for name, code in old_defs.items())
        else:
            unchanged = file_hash(before) == file_hash(current)
        if not unchanged:
            raise ValueError(f"Shared baseline dependency changed: {relative}")
        checked[str(current.resolve())] = file_hash(current)
    modules = []
    for relative, name in zip(relatives, ("financial_report_rag.retrieval.baseline_routed",
                                         "financial_report_rag.generation.baseline_formatter")):
        spec = importlib.util.spec_from_file_location(name, source_root / relative)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        modules.append(module)
    return modules[0], modules[1], checked


def daily_trace_lanes(trace, chunks):
    """Score the first twenty of the fifty candidates the real route produced."""
    if trace.get("candidate_top_k") != 50:
        raise ValueError("Daily entry must actually retrieve 50 candidates per lane")
    expected = min(50, len(chunks))
    if any(len(trace.get(key, [])) != expected for key in ("dense_candidates", "bm25_candidates")):
        raise ValueError("Daily entry trace does not contain its actual 50-candidate lanes")
    return {"dense_candidates": trace["dense_candidates"][:20],
            "bm25_candidates": trace["bm25_candidates"][:20],
            "top5": trace["selected_child_results"],
            "eligible_ids": [canonical_id(chunk) for chunk in chunks]}


def daily_context_score_view(formatted, chunks):
    """Use only final cited blocks; candidate or parent IDs are not evidence."""
    lookup = {chunk["chunk_id"]: chunk for chunk in chunks}
    selected = [context.chunk_id for context in formatted.contexts]
    return {"context_text": formatted.text, "used_tokens": formatted.token_count,
            "selected_ids": selected,
            "canonical_selected_ids": [canonical_id(lookup[cid]) for cid in selected if cid in lookup],
            "unmapped_runtime_ids": [cid for cid in selected if cid not in lookup],
            "references": formatted.references, "skipped": formatted.skipped}


def daily_coverage_states(label, lanes, context):
    groups = json.loads(label["evidence_groups"])
    ids = lambda key: {canonical_id(hit["chunk"]) for hit in lanes[key]}
    return {"index": stage(groups, set(lanes["eligible_ids"])) if groups else label["index_state"],
            "dense": stage(groups, ids("dense_candidates")), "bm25": stage(groups, ids("bm25_candidates")),
            "union": stage(groups, ids("dense_candidates") | ids("bm25_candidates")),
            "top5": stage(groups, ids("top5")),
            "context4096": stage(groups, set(context["canonical_selected_ids"]))}


def run_daily_current(retriever, query, identity, *, runner=None):
    if runner is None:
        from financial_report_rag.retrieval.query_service import run_evidence_query
        runner = run_evidence_query
    return runner(retriever, query, question_type="fact", index_identity=identity)


def run_daily_baseline(retriever, formatter, context_config, query):
    """Observe the snapshot's original calls without replacing retrieval logic."""
    trace = {"candidate_top_k": 50, "config": asdict(retriever.config),
             "route_config": asdict(retriever.route_config), "query": query,
             "question_type": "fact", "constraints": {"applied": [], "corpus_scope": "entire_loaded_index"}}
    def capture(key, function):
        def call(*args, **kwargs):
            result = function(*args, **kwargs)
            trace[key] = [copy.deepcopy(asdict(hit)) for hit in result]
            return result
        return call
    with patch.object(retriever, "vector_search", wraps=capture("dense_candidates", retriever.vector_search)), \
         patch.object(retriever, "bm25_search", wraps=capture("bm25_candidates", retriever.bm25_search)):
        routed = retriever.retrieve(query, question_type="fact")
    trace.update(hybrid_results=[asdict(hit) for hit in routed.hybrid_results],
                 selected_child_results=[asdict(hit) for hit in routed.hybrid_results[:retriever.route_config.fact_top_k]],
                 parent_results=[asdict(hit) for hit in routed.results])
    formatted = formatter.format_contexts(routed.results, context_config, query=query, question_type="fact")
    return {"routed": routed, "formatted": formatted, "coverage": {"status": "not_assessed_by_old_entry"},
            "record": {"retrieval_trace": trace, "context_trace": {
                "origin": "snapshot_original_formatter_output", "text": formatted.text,
                "contexts": [asdict(context) for context in formatted.contexts],
                "references": formatted.references, "skipped": formatted.skipped,
                "token_count": formatted.token_count}}}


def evaluate_daily_entry(args):
    """Same V2 index and Demo route, comparing snapshot and shared current entry."""
    from financial_report_rag.retrieval import routed_retriever as current
    from financial_report_rag.retrieval.evidence import configure_context_for_index, load_index_evidence_resolver
    from financial_report_rag.retrieval.index_identity import read_index_identity

    started = time.perf_counter()
    if Path(args.output).exists():
        raise FileExistsError("Regression output is immutable; choose a fresh explicit file")
    if not all((args.baseline_source, args.baseline_source_manifest, args.comparison_index,
                args.source_equivalence, args.source_equivalence_sha256)):
        raise ValueError("Daily entry needs its baseline source snapshot and the existing hash-pinned source equivalence overlay")
    params = read(args.frozen_config)["frozen_retrieval"]
    if any(params.get(key) != value for key, value in EXPECTED_PARAMS.items()):
        raise ValueError("Frozen retrieval parameters changed")
    questions, labels, _, _ = read_suite(args.questions, args.labels, args.baseline_regression)
    overlay = load_source_equivalence(args.source_equivalence, args.source_equivalence_sha256,
                                      questions, args.labels, args.comparison_index)
    targets = {target["question_id"]: target for target in overlay["targets"]}
    # Reuse artifact/order/vector validation only. No split pool or search method
    # on ReplayIndex is used by this mode.
    index = ReplayIndex(args.index_dir, params)
    d2 = ReplayIndex(args.baseline_d2_index, params, historical=True)
    validate_source_aliases(index.chunks, d2.chunks)
    identity = read_index_identity(args.index_dir)
    load_index_evidence_resolver(args.index_dir, args.native_manifest)
    tokenizer_path = Path(args.tokenizer)
    tokenizer_path = tokenizer_path / "tokenizer.json" if tokenizer_path.is_dir() else tokenizer_path
    if file_hash(tokenizer_path) != "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a":
        raise ValueError("Frozen regression tokenizer changed")
    old, old_formatter, dependency_hashes = load_daily_baseline(args.baseline_source, args.baseline_source_manifest)
    paths = [*args.questions, args.labels, args.frozen_config, args.native_manifest, args.source_equivalence,
             args.baseline_source_manifest, tokenizer_path, overlay["source_audit"]["path"],
             overlay["comparison_report"]["path"], Path(__file__)]
    for target in targets.values():
        paths.extend([target["native_source"]["json_path"], target["native_source"]["pdf_path"]])
        paths.extend(ref["path"] for ref in target["source_requirements"])
    paths.extend((ROOT / "src/financial_report_rag").rglob("*.py"))
    input_hashes = {str(Path(path).resolve()): file_hash(path) for path in paths}
    input_hashes.update(dependency_hashes)
    embedders = {name: CachedQueryEmbedder(args.query_cache, params) for name in ("baseline", "mainline")}
    retrievers = {}
    records, legacy_records, results, excluded = [], [], [], []
    with offline_only():
        for name, module in (("baseline", old), ("mainline", current)):
            with patch.object(module.RoutedRetriever, "_load_embedder", return_value=embedders[name]):
                retrievers[name] = module.RoutedRetriever(module.RoutedRetrieverConfig(
                    index_dir=identity["index_dir"], index_type=identity["index_type"], bm25_path=identity["bm25_path"]),
                    route_config=module.RoutedRetrievalConfig(), base_dir=ROOT)
        if (asdict(retrievers["baseline"].config) != asdict(retrievers["mainline"].config)
                or asdict(retrievers["baseline"].route_config) != asdict(retrievers["mainline"].route_config)):
            raise ValueError("Baseline/current daily route configurations differ")
        old_config = configure_context_for_index(args.index_dir, old_formatter.ContextFormatConfig(
            max_contexts=8, max_chars_per_context=0, max_total_chars=0, token_budget=4096))
        for ordinal, question in enumerate(questions, 1):
            qid, query = question["id"], question["query"]
            outputs = {"baseline": run_daily_baseline(retrievers["baseline"], old_formatter, old_config, query),
                       "mainline": run_daily_current(retrievers["mainline"], query, identity)}
            result = {"question": question, "original_pool_not_applied": question["pool"],
                      "actual_pool": "entire_loaded_index", "question_type": "fact"}
            for name, output in outputs.items():
                lanes = daily_trace_lanes(output["record"]["retrieval_trace"], index.chunks)
                context = daily_context_score_view(output["formatted"], index.chunks)
                if context["used_tokens"] is None or context["used_tokens"] > 4096 or len(context["selected_ids"]) > 8:
                    raise ValueError("Daily formatter violated its exact 4096-token/eight-block policy")
                result[name] = {"record": output["record"], "coverage": output["coverage"],
                                "scored_lanes": lanes, "context4096": context,
                                "query_cache": embedders[name].cache_reads[-1]}
                if qid not in labels:
                    continue
                row = {"id": qid, "set": labels[qid]["set"], "variant": name,
                       **daily_coverage_states(labels[qid], lanes, context)}
                legacy_records.append(row)
                if qid in targets:
                    target = targets[qid]
                    chunks = lambda key: [hit["chunk"] for hit in lanes[key]]
                    row = {**row, "index": equivalence_stage(index.chunks, target),
                           "dense": equivalence_stage(chunks("dense_candidates"), target),
                           "bm25": equivalence_stage(chunks("bm25_candidates"), target),
                           "union": equivalence_stage(chunks("dense_candidates") + chunks("bm25_candidates"), target),
                           "top5": equivalence_stage(chunks("top5"), target),
                           "context4096": equivalence_stage(index.chunks, target, context)}
                records.append(row)
            results.append(result)
            if qid not in labels:
                excluded.append({"id": qid, "query": query, "reason": "Frozen insufficient-data case; outside unchanged 18-case coverage denominator",
                                 "baseline_coverage": outputs["baseline"]["coverage"],
                                 "current_coverage": outputs["mainline"]["coverage"], "generation_or_refusal_tested": False})
            print(f"daily-entry {ordinal}/20 {qid}: original route and shared current runner; all-index candidates", flush=True)
    if any(file_hash(path) != digest for path, digest in input_hashes.items()):
        raise ValueError("Input/source changed during daily regression")
    if read_index_identity(args.index_dir) != identity:
        raise ValueError("Index identity changed during daily regression")
    if any(len(embedder.cache_reads) != 20 or embedder.requests for embedder in embedders.values()):
        raise ValueError("Expected exactly one cached query embedding per question and no model requests")
    summary, changes = summarize(records, ("baseline", "mainline"), ("baseline",), DAILY_STAGES)
    legacy_summary, legacy_changes = summarize(legacy_records, ("baseline", "mainline"), ("baseline",), DAILY_STAGES)
    report = {"status": "completed", "evaluation_mode": "daily_entry_same_index_snapshot_comparison",
              "query_count": len(questions), "answerable_count": len(labels), "summary": summary, "changes": changes,
              "rows": records, "legacy_group_rows": legacy_records, "legacy_group_summary": legacy_summary,
              "legacy_group_changes": legacy_changes, "results": results, "insufficient_data_cases": excluded,
              "index_identity": identity, "baseline_and_current_same_index": True,
              "input_sha256": input_hashes, "baseline_source_sha256": dependency_hashes,
              "source_equivalence": overlay, "source_equivalence_sha256": args.source_equivalence_sha256,
              "frozen_query_embedding": params, "daily_retriever_config": asdict(retrievers["mainline"].config),
              "daily_route_config": asdict(retrievers["mainline"].route_config),
              "daily_context_policy": {"max_contexts": 8, "max_chars_per_context": 0, "max_total_chars": 0,
                                       "token_budget": 4096, "native_readback": True},
              "scoring_policy": "Dense20/BM2520 are first20 of actual50 per lane. Top5 is actual selected children before parent expansion. Context4096 is the sole final formatter output; original pools are not applied.",
              "new_query_embedding_requests": 0, "new_embedding_requests": 0, "new_model_tokens": 0,
              "cached_query_reads": {name: len(e.cache_reads) for name, e in embedders.items()},
              "generation_calls": 0, "reranker_calls": 0, "elapsed_seconds": time.perf_counter() - started,
              "scope": "Frozen20 through daily fact route on one unchanged full V2 index; 18 answerable plus2 separately reported insufficient cases. Not a replay of historical split-pool ranks, unseen generalization or generation acceptance."}
    with Path(args.output).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return report


def validate_daily_addition(baseline, candidate):
    """Keep every baseline row and vector intact; evaluate unlabeled additions separately."""
    count = len(baseline.chunks)
    if candidate.chunks[:count] != baseline.chunks:
        raise ValueError("Candidate changed, removed, or reordered baseline chunks")
    if not np.array_equal(candidate.vectors[:count], baseline.vectors):
        raise ValueError("Candidate changed baseline embedding vectors")
    additions = candidate.chunks[count:]
    if not additions:
        raise ValueError("Candidate has no added MinerU table chunks")
    existing_sources = {(chunk["doc_id"], chunk["source"]) for chunk in baseline.chunks if chunk.get("source")}
    frozen_ids = {canonical_id(chunk) for chunk in baseline.chunks}
    for chunk in additions:
        if chunk["chunk_id"] in frozen_ids or chunk.get("source_chunk_id") or chunk.get("source_chunk_ref"):
            raise ValueError("Added MinerU tables cannot claim a frozen evidence ID")
        if (chunk.get("metadata", {}).get("parser") != "mineru"
                or chunk.get("chunk_type") != "table"
                or (chunk.get("table") or {}).get("review_reasons")
                or (chunk.get("doc_id"), chunk.get("source")) not in existing_sources):
            raise ValueError("Candidate additions must be clean MinerU tables from a baseline PDF")
    return {chunk["chunk_id"] for chunk in additions}


def compact_table_source(chunk):
    table = chunk.get("table") or {}
    return {key: table[key] for key in ("table_id", "parent_table_id", "row_start", "row_end",
            "row_split", "caption", "unit", "header_rows", "header_confidence",
            "review_reasons", "provenance", "bbox") if key in table}


def daily_context_audit(context, ref, indexed_chunk, added_ids):
    """Retain exactly the accepted evidence; matching metadata is not PDF verification."""
    chunk = indexed_chunk or {}
    indexed_pages, citation_pages = chunk.get("pages", []), ref["pages"]
    page_status = ("matches_index" if indexed_pages == citation_pages else "mismatch") if indexed_pages else "no_indexed_chunk"
    lines = [line for line in context.text.splitlines()
             if re.search(r"[0-9].*(?:[%％元]|[0-9][,.][0-9])|单位\s*[：:]|[0-9][,，][0-9]", line)]
    return {"chunk_id": context.chunk_id, "doc_id": chunk.get("doc_id"),
            "added_mineru": context.chunk_id in added_ids, "indexed_pages": indexed_pages,
            "citation_pages": citation_pages, "citation_page_status": page_status,
            "pdf_verification": "unchecked", "table": compact_table_source(chunk),
            "reference": ref, "text": context.text, "numeric_lines": [line[:1000] for line in lines[:12]],
            "numeric_lines_total": len(lines)}


def compact_daily_run(output, lanes, lookup, added_ids):
    formatted = output["formatted"]
    refs = {ref["ref_id"]: ref for ref in formatted.references}
    def compact_hit(hit):
        chunk = hit["chunk"]
        key = chunk["chunk_id"]
        row = {"chunk_id": key, "doc_id": chunk.get("doc_id"), "source": chunk.get("source"),
               "pages": chunk.get("pages", []), "rank": hit["rank"], "score": hit["score"],
               "added_mineru": key in added_ids}
        if key in added_ids:
            row.update(table=compact_table_source(chunk), text=chunk["text"], pdf_verification="unchecked")
        return row
    return {"coverage": output["coverage"], "used_tokens": formatted.token_count,
            "top5": [compact_hit(hit) for hit in lanes["top5"]],
            "accepted_contexts": [daily_context_audit(context, refs[f"资料{context.index}"],
                                  lookup.get(context.chunk_id), added_ids) for context in formatted.contexts],
            "added_mineru_dense20_ids": [hit["chunk"]["chunk_id"] for hit in lanes["dense_candidates"]
                                        if hit["chunk"]["chunk_id"] in added_ids],
            "added_mineru_bm25_20_ids": [hit["chunk"]["chunk_id"] for hit in lanes["bm25_candidates"]
                                        if hit["chunk"]["chunk_id"] in added_ids],
            "skipped": formatted.skipped}


def evaluate_daily_index_comparison(args):
    """Compare two full-index corpora with one current production retrieval and context path."""
    from financial_report_rag.retrieval import routed_retriever as current
    from financial_report_rag.retrieval.index_identity import read_index_identity

    started = time.perf_counter()
    if Path(args.output).exists():
        raise FileExistsError("Regression output is immutable; choose a fresh explicit file")
    params = read(args.frozen_config)["frozen_retrieval"]
    if any(params.get(key) != value for key, value in EXPECTED_PARAMS.items()):
        raise ValueError("Frozen retrieval parameters changed")
    questions, labels, _, _ = read_suite(args.questions, args.labels, args.baseline_regression)
    overlay = load_source_equivalence(args.source_equivalence, args.source_equivalence_sha256,
                                      questions, args.labels, args.source_equivalence_index)
    targets = {target["question_id"]: target for target in overlay["targets"]}
    directories = {"baseline": args.comparison_index, "candidate": args.index_dir}
    indexes = {"baseline": ReplayIndex(args.comparison_index, params),
               "candidate": ReplayIndex(args.index_dir, params, allow_mineru_fallback=True)}
    identities = {name: read_index_identity(path) for name, path in directories.items()}
    if not identities["baseline"]["evidence_manifest_sha256"] or any(
        identities["baseline"][key] != identities["candidate"][key]
        for key in ("evidence_manifest_sha256", "fact_chunk_count", "backend")
    ):
        raise ValueError("Comparison must retain the same native evidence registry, fact count and backend")
    if not identities["baseline"]["fact_chunk_count"]:
        raise ValueError("Comparison requires the native baseline's exact-token context route")
    tokenizer = args.tokenizer / "tokenizer.json" if args.tokenizer.is_dir() else args.tokenizer
    if file_hash(tokenizer) != "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a":
        raise ValueError("Frozen regression tokenizer changed")
    manifest = read(identities["baseline"]["evidence_manifest_path"])
    registered_tokenizer = Path(manifest["tokenizer_path"])
    if registered_tokenizer.is_dir():
        registered_tokenizer = registered_tokenizer / "tokenizer.json"
    if file_hash(registered_tokenizer) != file_hash(tokenizer):
        raise ValueError("The stored evidence registry does not use the frozen regression tokenizer")
    paths = [*args.questions, args.labels, args.frozen_config, tokenizer, registered_tokenizer, args.source_equivalence,
             overlay["source_audit"]["path"], overlay["comparison_report"]["path"], Path(__file__)]
    for target in targets.values():
        paths.extend([target["native_source"]["json_path"], target["native_source"]["pdf_path"]])
        paths.extend(ref["path"] for ref in target["source_requirements"])
    paths.extend((ROOT / "src/financial_report_rag").rglob("*.py"))
    input_hashes = {str(Path(path).resolve()): file_hash(path) for path in paths}
    d2 = ReplayIndex(args.baseline_d2_index, params, historical=True)
    validate_source_aliases(indexes["baseline"].chunks, d2.chunks)
    added_ids = validate_daily_addition(indexes["baseline"], indexes["candidate"])
    lookups = {name: {chunk["chunk_id"]: chunk for chunk in index.chunks} for name, index in indexes.items()}
    embedders = {name: CachedQueryEmbedder(args.query_cache, params) for name in indexes}
    retrievers = {}
    records, legacy_records, results, excluded = [], [], [], []
    with offline_only():
        for name, identity in identities.items():
            with patch.object(current.RoutedRetriever, "_load_embedder", return_value=embedders[name]):
                retrievers[name] = current.RoutedRetriever(current.RoutedRetrieverConfig(
                    index_dir=identity["index_dir"], index_type=identity["index_type"], bm25_path=identity["bm25_path"]),
                    route_config=current.RoutedRetrievalConfig(), base_dir=ROOT)
        config = lambda r: {k: v for k, v in asdict(r.config).items() if k not in ("index_dir", "bm25_path")}
        left, right = retrievers["baseline"], retrievers["candidate"]
        if config(left) != config(right) or asdict(left.route_config) != asdict(right.route_config):
            raise ValueError("Baseline/candidate retrieval configuration differs")
        for ordinal, question in enumerate(questions, 1):
            qid, query = question["id"], question["query"]
            result = {"question": question, "actual_pool": "entire_loaded_index", "question_type": "fact"}
            for name, index in indexes.items():
                output = run_daily_current(retrievers[name], query, identities[name])
                lanes = daily_trace_lanes(output["record"]["retrieval_trace"], index.chunks)
                context = daily_context_score_view(output["formatted"], index.chunks)
                if context["used_tokens"] is None or context["used_tokens"] > 4096 or len(context["selected_ids"]) > 8:
                    raise ValueError("Daily formatter violated its exact 4096-token/eight-block policy")
                result[name] = {**compact_daily_run(output, lanes, lookups[name], added_ids),
                                "query_cache": embedders[name].cache_reads[-1]}
                if qid not in labels:
                    continue
                row = {"id": qid, "set": labels[qid]["set"], "variant": name,
                       **daily_coverage_states(labels[qid], lanes, context)}
                legacy_records.append(row)
                if qid in targets:
                    target = targets[qid]
                    chunks = lambda key: [hit["chunk"] for hit in lanes[key]]
                    row = {**row, "index": equivalence_stage(index.chunks, target),
                           "dense": equivalence_stage(chunks("dense_candidates"), target),
                           "bm25": equivalence_stage(chunks("bm25_candidates"), target),
                           "union": equivalence_stage(chunks("dense_candidates") + chunks("bm25_candidates"), target),
                           "top5": equivalence_stage(chunks("top5"), target),
                           "context4096": equivalence_stage(index.chunks, target, context)}
                records.append(row)
            results.append(result)
            if qid not in labels:
                excluded.append({"id": qid, "query": query, "reason": "Frozen insufficient-data case",
                                 "generation_or_refusal_tested": False})
            print(f"daily-index-comparison {ordinal}/20 {qid}", flush=True)
    if any(file_hash(path) != digest for path, digest in input_hashes.items()):
        raise ValueError("Input/source changed during regression")
    if any(read_index_identity(path) != identities[name] for name, path in directories.items()):
        raise ValueError("Index identity changed during regression")
    if any(len(embedder.cache_reads) != len(questions) or embedder.requests for embedder in embedders.values()):
        raise ValueError("Expected one cached query embedding per question per index and no model requests")
    summarize_comparison = lambda rows_: summarize(rows_, ("baseline", "candidate"), ("baseline",), DAILY_STAGES,
                                                   current_variant="candidate")
    summary, changes = summarize_comparison(records)
    legacy_summary, legacy_changes = summarize_comparison(legacy_records)
    report = {"status": "completed", "evaluation_mode": "daily_entry_additive_mineru_index_comparison",
              "query_count": len(questions), "answerable_count": len(labels), "summary": summary, "changes": changes,
              "rows": records, "legacy_group_rows": legacy_records, "legacy_group_summary": legacy_summary,
              "legacy_group_changes": legacy_changes, "results": results, "insufficient_data_cases": excluded,
              "index_identities": identities, "added_mineru_count": len(added_ids),
              "baseline_metadata_and_vectors_unchanged": True, "input_sha256": input_hashes,
              "source_equivalence_sha256": args.source_equivalence_sha256,
              "frozen_query_embedding": params, "daily_retriever_config": config(left),
              "daily_route_config": asdict(left.route_config), "context_policy": {"limit": 8, "token_budget": 4096},
              "scoring_policy": "Original frozen evidence IDs plus the existing audited dev_07 equivalence. Dense20/BM2520 use the first20 of actual50; Top5 uses selected children; context uses only final formatted citations. MinerU alternatives are shown for separate PDF, row, period, unit and denominator review; their presence alone earns no gold credit.",
              "new_query_embedding_requests": 0, "cached_query_reads": {name: len(e.cache_reads) for name, e in embedders.items()},
              "generation_calls": 0, "reranker_calls": 0, "elapsed_seconds": time.perf_counter() - started}
    with Path(args.output).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return report


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("index-dir", "labels", "query-cache", "frozen-config",
                 "baseline-d2-index", "baseline-regression", "tokenizer", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--baseline-b-index", type=Path)
    p.add_argument("--native-manifest", type=Path)
    p.add_argument("--questions", type=Path, nargs="+", required=True)
    p.add_argument("--comparison-index", type=Path)
    p.add_argument("--comparison-native-manifest", type=Path)
    p.add_argument("--source-equivalence", type=Path)
    p.add_argument("--source-equivalence-sha256")
    p.add_argument("--source-equivalence-index", type=Path, help="Original V1 index bound to the existing dev_07 overlay")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--daily-entry", action="store_true", help="Use the actual full-index Demo route and shared query runner; preserve frozen labels/cache")
    mode.add_argument("--daily-index-comparison", action="store_true", help="Use the current full-index Demo route on V2 and its additive MinerU candidate")
    p.add_argument("--baseline-source", type=Path, help="Pre-change source snapshot directory, required for --daily-entry")
    p.add_argument("--baseline-source-manifest", type=Path, help="SHA256 manifest binding the source snapshot")
    args = p.parse_args()
    if args.daily_index_comparison:
        if not all((args.comparison_index, args.source_equivalence, args.source_equivalence_sha256, args.source_equivalence_index)):
            p.error("--daily-index-comparison requires --comparison-index, --source-equivalence, --source-equivalence-sha256 and --source-equivalence-index")
    elif not all((args.baseline_b_index, args.native_manifest)):
        p.error("--baseline-b-index and --native-manifest are required for the historical evaluation modes")
    return args


def make_context_packer(index_dir, manifest_path, tokenizer_path):
    """Evaluation glue around the same formatter used by normal generation."""
    from tokenizers import Tokenizer
    from financial_report_rag.generation.context_formatter import ContextFormatConfig, format_contexts
    from financial_report_rag.retrieval.evidence import load_index_evidence_resolver
    resolver = load_index_evidence_resolver(index_dir, manifest_path)
    tokenizer_path = Path(tokenizer_path)
    if tokenizer_path.is_dir():
        tokenizer_path = tokenizer_path / "tokenizer.json"
    if file_hash(tokenizer_path) != "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a":
        raise ValueError("Frozen regression tokenizer changed")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()

    def pack(hits, query, readback):
        lookup = {hit["chunk"]["chunk_id"]: hit["chunk"] for hit in hits}
        results = [SearchResult(hit["score"], hit["rank"], hit["chunk"]) for hit in hits]
        formatted = format_contexts(results, ContextFormatConfig(
            max_contexts=len(hits), max_chars_per_context=0, max_total_chars=0,
            evidence_resolver=resolver, tokenizer=tokenizer, token_budget=4096,
            native_readback=readback,
        ), query=query)
        selected = [context.chunk_id for context in formatted.contexts]
        return {"context_text": formatted.text, "used_tokens": formatted.token_count,
                "selected_ids": selected, "canonical_selected_ids": [canonical_id(lookup[cid]) for cid in selected],
                "references": formatted.references, "skipped": formatted.skipped,
                "native_readback": readback}
    return pack


def main():
    args = parse_args()
    if args.daily_index_comparison:
        report = evaluate_daily_index_comparison(args)
    elif args.daily_entry:
        report = evaluate_daily_entry(args)
    elif args.comparison_index:
        if not all((args.comparison_native_manifest, args.source_equivalence, args.source_equivalence_sha256)):
            raise ValueError("Comparison requires its bound evidence manifest and a hash-pinned source equivalence overlay")
        report = evaluate_comparison(args, context_packers={"mainline": make_context_packer(args.index_dir, args.native_manifest, args.tokenizer), "comparison": make_context_packer(
            args.comparison_index, args.comparison_native_manifest, args.tokenizer)})
    else:
        report = evaluate(args, context_packer=make_context_packer(args.index_dir, args.native_manifest, args.tokenizer))
    print(json.dumps({"status": report["status"], "summary": report["summary"],
                      "elapsed_seconds": report["elapsed_seconds"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
