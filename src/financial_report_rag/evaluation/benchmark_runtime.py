"""One benchmark adapter for the formal answer pipeline and offline quality gates."""
import json
from pathlib import Path
from threading import Lock
import time

import pymupdf

from .benchmark import VerifiedSourcePages
from ..generation.answer_service import answer_question
from ..parsing.mineru_source import file_sha256
from ..pipeline_trace import current_trace_stages, evidence_for_scoring
from ..retrieval.routed_retriever import RoutedRetriever


class MeasuredRetriever(RoutedRetriever):
    retrieval_calls = 0
    _counter_lock = Lock()

    def retrieve(self, *args, **kwargs):
        # Parallel follow-ups share this counter, but must not serialize retrieval.
        with self._counter_lock:
            self.retrieval_calls += 1
        return super().retrieve(*args, **kwargs)


def load_cases(path):
    with path.open(encoding="utf-8") as handle:
        cases = [json.loads(line) for line in handle if line.strip()]
    ids = [case["question_id"] for case in cases]
    if not cases or len(ids) != len(set(ids)):
        raise ValueError("题集须非空且 question_id 唯一")
    required = {"question_id", "category", "query", "expected_status", "expected_retrieval_tokens",
                "expected_values", "forbidden_values", "expected_sources", "expect_zero_retrieval", "verification_note"}
    for case in cases:
        missing = required.difference(case)
        if missing:
            raise ValueError(f'{case["question_id"]} 缺少评测字段 {sorted(missing)}')
        if not case["query"].strip() or case.get("question_type", "auto") != "auto":
            raise ValueError(f'{case["question_id"]} 需要有效问句和 auto 路由')
    return cases


def source_page_counts(identity):
    documents = json.loads(Path(identity["manifest_path"]).read_text(encoding="utf-8"))["documents"]
    counts = VerifiedSourcePages()
    for doc in documents:
        source = Path(doc["source"]).resolve(strict=True)
        if file_sha256(source) != doc["source_sha256"]:
            raise ValueError(f"原件哈希与索引不符 {source}")
        with pymupdf.open(source) as pdf:
            counts[str(source)] = len(pdf)
        if identity.get("is_managed_kb") and doc.get("source_filename"):
            counts.filenames[str(source)] = doc["source_filename"]
    return counts


def predict(question_id, query, retriever, identity, client_factory, dry_run, *, as_of_date=None,
            version_registry=None, agent_mode="off", max_agent_steps=2, planner_mode="rules"):
    before = retriever.retrieval_calls
    started = time.perf_counter()
    result, execution = answer_question(
        lambda: retriever, query, "auto", question_id=question_id, index_identity=identity,
        client_factory=client_factory, dry_run=dry_run, as_of_date=as_of_date, version_registry=version_registry,
        agent_mode=agent_mode, max_agent_steps=max_agent_steps, planner_mode=planner_mode,
    )
    record = execution["record"] if execution else {}
    stages = current_trace_stages(result["pipeline_trace"])
    observed = stages["retrieval"]["output"]
    return {**result, "question_id": question_id, "dry_run": dry_run,
            "retrieval_calls": retriever.retrieval_calls - before, "retrieval_mode_actual": record.get("retrieval_mode_actual"),
            "retrieval_mode_requested": retriever.config.retrieval_mode, "coverage": record.get("coverage", {}),
            "fallback_reason": record.get("fallback_reason"),
            "embedding_usage": record.get("embedding_usage", observed["embedding_usage"]), "elapsed_seconds": time.perf_counter() - started,
            "rerank_usage": stages["rerank"]["output"],
            **evidence_for_scoring(result, execution)}
