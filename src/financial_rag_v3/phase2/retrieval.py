"""Versioned full-document FAISS, BM25 and reciprocal-rank fusion for untrusted evidence candidates."""
import argparse
from collections import Counter
import fcntl
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np

from financial_rag_v3.ingestion import canonical, digest, write_json
from financial_rag_v3.inspection import check_snapshot, read_rows
from financial_report_rag.retrieval.bm25_store import BM25Store, tokenize_for_search
from financial_report_rag.retrieval.vector_store import build_flat_index, load_faiss
from .embedding import DIM, LocalQwen, corpus_vectors

SCHEMA = "v3.fulltext.index.1"
RRF_K = 60
MIN_FUSION_POOL = 50
MEMBERS = ("dense.faiss", "bm25.jsonl", "runtime-probe.json")


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _versions():
    return {p: version(p) for p in ("rank-bm25", "jieba", "faiss-cpu")}


def _source(snapshot, receipt_sha):
    if digest(snapshot / "receipt.json") != receipt_sha:
        raise ValueError("source receipt mismatch")
    doc = check_snapshot(snapshot)
    rows = list(read_rows(snapshot, "chunks"))
    if (not rows or len(rows) != doc["counts"]["chunks"] or len({r["id"] for r in rows}) != len(rows)
            or any(not r["indexed_text"].strip() for r in rows)):
        raise ValueError("incomplete indexed content or duplicate chunk identifiers")
    return doc, rows


def _versions_and_rules():
    return {"packages": _versions(), "bm25": "jieba search / rank_bm25.BM25Okapi",
            "faiss": "IndexFlatIP", "scored_text": "indexed_text", "rrf_k": RRF_K,
            "rrf_min_pool": MIN_FUSION_POOL, "ties": "score desc, chunk_id asc",
            "ranks": "independent Dense and BM25, equally weighted RRF",
            "visible_status": "document_candidate", "amount_delivery": False}


def build_index(snapshot, source_receipt_sha256, output, cache):
    snapshot, output = Path(snapshot).resolve(), Path(output)
    if output.exists():
        raise FileExistsError(output)
    doc, rows = _source(snapshot, source_receipt_sha256)
    model = LocalQwen()
    texts = [r["indexed_text"] for r in rows]
    start = perf_counter()
    vectors, cache_stats = corpus_vectors(texts, model, cache)
    probe_rows = sorted(range(len(rows)), key=lambda i: _sha(rows[i]["id"]))[:3]
    # Re-encode each probe independently. A different model, batch ordering or pooling breaks this check.
    probe_vectors = [model.encode([texts[i]])[0] for i in probe_rows]
    scores = [float(vectors[i] @ probe) for i, probe in zip(probe_rows, probe_vectors)]
    if min(scores) < 0.999:
        raise ValueError(f"live service or batch encoding disagrees with corpus vectors: {scores}")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=output.name + "-building-", dir=output.parent))
    index = build_flat_index(vectors)
    load_faiss().write_index(index, str(stage / MEMBERS[0]))
    with (stage / MEMBERS[1]).open("x", encoding="utf-8") as f:
        for row in rows:
            record = {"id": row["id"], "text_sha256": _sha(row["indexed_text"]),
                      "tokens": tokenize_for_search(row["indexed_text"], tokenizer="jieba")}
            f.write(canonical(record) + "\n")
    write_json(stage / MEMBERS[2], {"ordinals": probe_rows, "chunk_ids": [rows[i]["id"] for i in probe_rows],
               "fresh_single_vs_batched_cosine": scores, "minimum_cosine": 0.999})
    identity = {"schema": SCHEMA, "source_snapshot_id": doc["snapshot_id"], "source_receipt_sha256": source_receipt_sha256,
                "chunks_sha256": doc["outputs"]["chunks.jsonl"], "indexed_count": len(rows),
                "model": model.identity, "retrieval": _versions_and_rules(),
                "quality_counts": dict(Counter(r["quality"] for r in rows)),
                "outputs": {name: digest(stage / name) for name in MEMBERS}}
    rec = {**identity, "snapshot_id": _sha(canonical(identity)), "status": "complete", "source_directory": str(snapshot),
           "cache_stats_this_build": cache_stats, "elapsed_seconds_this_build": perf_counter()-start}
    write_json(stage / "receipt.json", rec)
    # Serialize concurrent publishers; incomplete stages never become a queryable index.
    with (output.parent / (output.name + ".publish.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    return rec


def _rank(rows, scores, limit):
    selected = sorted(scores, key=lambda pair: (-pair[1], rows[pair[0]]["id"]))[:limit]
    return [{"rank": i + 1, "score": float(score), "chunk_id": rows[idx]["id"],
             "quality": rows[idx]["quality"], "knowledge_track": "document_candidate", "amount_delivery": False}
            for i, (idx, score) in enumerate(selected)]


class SearchIndex:
    def __init__(self, index_dir, trusted_receipt_sha256, *, source_directory=None):
        self.directory = Path(index_dir)
        path = self.directory / "receipt.json"
        if not trusted_receipt_sha256 or digest(path) != trusted_receipt_sha256:
            raise ValueError("untrusted search index receipt")
        self.receipt = r = json.loads(path.read_bytes())
        identity = {k:v for k,v in r.items() if k not in ("snapshot_id", "status", "source_directory",
                                                            "cache_stats_this_build", "elapsed_seconds_this_build")}
        if (r["schema"] != SCHEMA or r["status"] != "complete" or _sha(canonical(identity)) != r["snapshot_id"]
                or r["retrieval"] != _versions_and_rules() or set(r["outputs"]) != set(MEMBERS)):
            raise ValueError("invalid retrieval identity or incomplete search snapshot")
        for name, sha in r["outputs"].items():
            if digest(self.directory / name) != sha:
                raise ValueError(f"changed search artifact: {name}")
        doc, rows = _source(Path(source_directory or r["source_directory"]), r["source_receipt_sha256"])
        if (doc["snapshot_id"] != r["source_snapshot_id"] or doc["outputs"]["chunks.jsonl"] != r["chunks_sha256"]
                or len(rows) != r["indexed_count"] or Counter(x["quality"] for x in rows) != r["quality_counts"]):
            raise ValueError("search index and document versions differ")
        self.rows = rows
        self._by_id = {r["id"]:i for i,r in enumerate(rows)}
        with (self.directory / MEMBERS[1]).open() as f:
            tokens = [json.loads(line) for line in f]
        if len(tokens) != len(rows) or any(t["id"] != r["id"] or t["text_sha256"] != _sha(r["indexed_text"])
                                            for t,r in zip(tokens,rows)):
            raise ValueError("BM25/FAISS ordinal-to-source mapping mismatch")
        self._bm = BM25Store(rows, [t["tokens"] for t in tokens], tokenizer="jieba")
        self._flat = load_faiss().read_index(str(self.directory / MEMBERS[0]))
        if (self._flat.ntotal != len(rows) or self._flat.d != DIM or
                self._flat.metric_type != load_faiss().METRIC_INNER_PRODUCT or
                not isinstance(self._flat, load_faiss().IndexFlatIP)):
            raise ValueError("wrong dense index type, dimension or population")
        self._probe = json.loads((self.directory / MEMBERS[2]).read_bytes())
        self._model = None

    def verify_model(self):
        """Bind document and query encoders to the same asset, server contract and observed vector space."""
        model = LocalQwen()
        if model.identity != self.receipt["model"]:
            raise ValueError("query model differs from search snapshot")
        for i, cid in zip(self._probe["ordinals"], self._probe["chunk_ids"]):
            if self.rows[i]["id"] != cid:
                raise ValueError("probe source mismatch")
            fresh = model.encode([self.rows[i]["indexed_text"]])[0]
            if float(fresh @ self._flat.reconstruct(i)) < self._probe["minimum_cosine"]:
                raise ValueError("served model is incompatible with indexed vectors")
        self._model = model

    def search(self, question, top_k=50, *, mode="all"):
        if not isinstance(question, str) or not question.strip() or top_k < 1:
            raise ValueError("nonempty question and positive top_k required")
        if mode not in ("dense", "bm25", "hybrid", "all"):
            raise ValueError("unsupported retrieval mode")
        wanted = min(top_k, len(self.rows))
        pool = max(wanted, MIN_FUSION_POOL) if mode in ("all", "hybrid") else wanted
        times = {"verify_query_model": 0., "query_embedding": 0., "dense": 0., "bm25": 0., "hybrid": 0.}
        wall = perf_counter()
        result = {}
        if mode != "bm25":
            if self._model is None:
                self.verify_model()
                times["verify_query_model"] = (perf_counter() - wall) * 1000
            start = perf_counter()
            query = self._model.encode([question], query=True)
            times["query_embedding"] = (perf_counter() - start) * 1000
            start = perf_counter()
            scores, indices = self._flat.search(query, self._flat.ntotal)
            result["dense"] = _rank(self.rows, zip(indices[0], scores[0]), pool)
            times["dense"] = (perf_counter() - start) * 1000
        if mode != "dense":
            start = perf_counter()
            terms = tokenize_for_search(question, tokenizer="jieba")
            bm_scores = self._bm.bm25.get_scores(terms)
            result["bm25"] = _rank(self.rows, ((i,s) for i,s in enumerate(bm_scores) if s > 0), pool)
            times["bm25"] = (perf_counter() - start) * 1000
        if mode in ("hybrid", "all"):
            start = perf_counter()
            fusion = Counter()
            for route in (result["dense"], result["bm25"]):
                for hit in route:
                    fusion[self._by_id[hit["chunk_id"]]] += 1. / (RRF_K + hit["rank"])
            result["hybrid"] = _rank(self.rows, fusion.items(), wanted)
            times["hybrid"] = (perf_counter() - start) * 1000
        times["total"] = (perf_counter() - wall) * 1000
        return {**{k: v[:wanted] for k,v in result.items() if mode == "all" or mode == k},
                "timings_ms": times}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    b = commands.add_parser("build")
    b.add_argument("source", type=Path)
    b.add_argument("source_sha")
    b.add_argument("out", type=Path)
    b.add_argument("--cache", type=Path, required=True)
    q = commands.add_parser("search")
    q.add_argument("directory", type=Path)
    q.add_argument("receipt_sha")
    q.add_argument("question")
    q.add_argument("--source", type=Path, help="Relocated source snapshot pinned by the index receipt")
    q.add_argument("--top-k", type=int, default=5)
    q.add_argument("--mode", choices=("all", "dense", "bm25", "hybrid"), default="all")
    opts = p.parse_args()
    if opts.action == "build":
        output = build_index(opts.source, opts.source_sha, opts.out, opts.cache)
    else:
        output = SearchIndex(opts.directory, opts.receipt_sha, source_directory=opts.source).search(opts.question, opts.top_k, mode=opts.mode)
    print(json.dumps(output, ensure_ascii=False, indent=2))
