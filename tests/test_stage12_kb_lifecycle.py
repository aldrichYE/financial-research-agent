"""Exercise the same immutable KB contracts through both real vector backends."""
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pymupdf
from streamlit.testing.v1 import AppTest

from financial_report_rag.evaluation.feedback_loop import FeedbackStore
from financial_report_rag.generation.answer_service import answer_question
from financial_report_rag.ingestion import kb_lifecycle as lifecycle
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase, verify_snapshot_consistency
from financial_report_rag.pipeline_trace import PIPELINE_STAGES, current_trace_stages
from financial_report_rag.retrieval.bm25_store import BM25Store
from financial_report_rag.retrieval.deterministic_vectors import DeterministicVectors
from financial_report_rag.retrieval.index_identity import read_index_identity
from financial_report_rag.retrieval.parent_document import ParentDocumentStore
from financial_report_rag.retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig
from financial_report_rag.retrieval.vector_backends import build_vector_store, open_vector_store, qdrant_settings
from financial_report_rag.retrieval.vector_store import load_chunk_metadata
from scripts.evaluation.replay_trace import replay

ROOT = Path(__file__).resolve().parents[1]
BYD = "比亚迪股份有限公司"
CHANGAN = "重庆长安汽车股份有限公司"
QUESTION = "比亚迪2024年营业收入是多少？"


def pdf(path, *, company=BYD, amount=120, extra=0):
    with pymupdf.open() as document:
        for i in range(extra + 1):
            page = document.new_page()
            page.insert_text((50, 80), f"{company} 2024年年度报告", fontname="china-s", fontsize=12)
            text = f"营业收入为{amount}元。" if not i else f"附注第{i}项：经营活动现金流量净额为{amount + i}元。"
            page.insert_text((50, 130), text, fontname="china-s", fontsize=12)
        document.save(path)
    return path


def payload(amount, *, partial=False):
    return {"status": "partial" if partial else "answered", "missing": ["销售分部细节"] if partial else [],
            "facts": [{"label": "营业收入", "company": BYD, "period": "2024年", "scope": "",
                       "unit": "元", "value": str(amount), "ref": 1, "quote": f"营业收入为{amount}元。"}],
            "analysis": [], "calculations": []}


def response(amount, *, partial=False):
    return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=10, completion_tokens=8, total_tokens=18),
                           choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(
                               content=json.dumps(payload(amount, partial=partial), ensure_ascii=False)))])


def ask(kb, *, version=None, date=None, client=None, mode="dense", query=QUESTION):
    config = lambda pinned: RoutedRetriever(RoutedRetrieverConfig(index_dir=pinned.index_dir, retrieval_mode=mode))
    return answer_question(config, query, index_dir=kb.root, kb_version=version, as_of_date=date,
                           client_factory=lambda: client, dry_run=client is None)


class ManagedTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.original = pdf(self.path / "byd-original.pdf")
        self.restated = pdf(self.path / "byd-restated.pdf", amount=180)
        self.extra = pdf(self.path / "changan.pdf", company=CHANGAN, amount=350, extra=11)

    def start(self, backend, name=None):
        kb = KnowledgeBase(self.path / (name or backend))
        self.assertPublished(kb.init(vector_backend=backend, embedding="deterministic" if backend != "bm25" else None))
        return kb

    def assertPublished(self, job):
        self.assertEqual(job["status"], "published", job)
        return job

    def add_original(self, kb):
        return self.assertPublished(kb.add(self.original, filing_date="2025-04-01"))

    def test_add_returns_grounded_fact_and_managed_pdf(self):
        for backend in ("faiss", "qdrant"):
            with self.subTest(backend=backend):
                kb = self.start(backend)
                added = self.add_original(kb)
                client = Mock(config=SimpleNamespace(model="offline"))
                client.generate_response.return_value = response(120)
                result, execution = ask(kb, client=client)
                self.assertEqual(result["status"], "answered", result)
                self.assertEqual(result["facts"][0]["value"], "120")
                self.assertEqual(result["kb_version_id"], added["kb_version_id"])
                self.assertEqual(result["vector_backend"], backend)
                self.assertEqual(execution["record"]["retrieval_mode_actual"], "dense")
                ref = result["references"][0]
                self.assertEqual(Path(ref["source"]).parent, kb.root / "documents")
                self.assertEqual(ref["pages"], [1])
                self.assertEqual(Path(ref["source"]).read_bytes(), self.original.read_bytes())

    def test_duplicate_bypasses_parser_vectors_and_pointer(self):
        for backend in ("faiss", "qdrant"):
            with self.subTest(backend=backend):
                kb = self.start(backend)
                added = self.add_original(kb)
                pointer = (kb.root / "current.json").read_bytes()
                with patch.object(lifecycle.bm25_corpus, "_report_chunks") as parser, \
                     patch.object(DeterministicVectors, "encode_passages") as encoder:
                    duplicate = kb.add(self.original)
                parser.assert_not_called()
                encoder.assert_not_called()
                self.assertEqual(duplicate["status"], "noop_duplicate")
                self.assertEqual(duplicate["doc_id"], added["doc_id"])
                self.assertEqual(duplicate["kb_version_id"], added["kb_version_id"])
                self.assertEqual((kb.root / "current.json").read_bytes(), pointer)
                self.assertEqual(len(kb.versions()), 2)

    def test_resume_retains_committed_embedding_batches_after_failure(self):
        for backend in ("faiss", "qdrant"):
            with self.subTest(backend=backend):
                kb = self.start(backend)
                added = self.add_original(kb)
                pointer = (kb.root / "current.json").read_bytes()
                encoder = DeterministicVectors.encode_passages
                successful = []

                def fail_second(model, texts):
                    batch = list(texts)
                    if successful:
                        raise RuntimeError("simulated interruption")
                    successful.extend(batch)
                    return encoder(model, batch)

                with patch.object(DeterministicVectors, "encode_passages", fail_second):
                    failed = kb.add(self.extra, filing_date="2025-04-10")
                self.assertEqual((failed["status"], failed["failed_phase"]), ("failed", "embedding"), failed)
                self.assertEqual(len(successful), 10)
                self.assertEqual(failed["stats"]["embedded_chunks"], 10)
                self.assertEqual((kb.root / "current.json").read_bytes(), pointer)
                result, _ = ask(kb)
                self.assertEqual(result["kb_version_id"], added["kb_version_id"])
                observed = []

                def resume_batch(model, texts):
                    batch = list(texts)
                    observed.extend(batch)
                    return encoder(model, batch)

                with patch.object(lifecycle.bm25_corpus, "_report_chunks") as parser, \
                     patch.object(DeterministicVectors, "encode_passages", resume_batch):
                    resumed = self.assertPublished(kb.resume(failed["job_id"]))
                parser.assert_not_called()
                self.assertFalse(set(successful) & set(observed))
                self.assertEqual(resumed["stats"]["parse_cache_hits"], 1)
                self.assertEqual((resumed["stats"]["cached_chunks"], resumed["stats"]["embedded_chunks"]), (10, 2))
                result, execution = ask(kb, query="长安汽车2024年营业收入是多少？")
                self.assertEqual(result["kb_version_id"], resumed["kb_version_id"])
                self.assertIn("营业收入为350元", execution["record"]["context"])

    def test_publish_while_answer_in_flight_pins_agent_rounds(self):
        for backend in ("faiss", "qdrant"):
            with self.subTest(backend=backend):
                kb = self.start(backend)
                added = self.add_original(kb)
                staged = Event()
                proceed = Event()
                real_verify = lifecycle.verify_snapshot_consistency

                def hold_publish(path):
                    staged.set()
                    if not proceed.wait(timeout=10):
                        raise TimeoutError("test did not release writer")
                    return real_verify(path)

                client = Mock(config=SimpleNamespace(model="offline"))
                with ThreadPoolExecutor(max_workers=1) as pool:
                    def publish_during_generation(*args, **kwargs):
                        with patch.object(lifecycle, "verify_snapshot_consistency", hold_publish):
                            future = pool.submit(kb.correct, self.restated, supersedes_doc_id=added["doc_id"],
                                                 filing_date="2025-08-15")
                            try:
                                self.assertTrue(staged.wait(timeout=10))
                                during, context = ask(kb, mode="dense")
                                self.assertEqual(during["kb_version_id"], added["kb_version_id"])
                                self.assertIn("120元", context["record"]["context"])
                            finally:
                                proceed.set()
                            self.assertPublished(future.result(timeout=10))
                        after, context = ask(kb, mode="dense")
                        self.assertNotEqual(after["kb_version_id"], added["kb_version_id"])
                        self.assertIn("180元", context["record"]["context"])
                        return response(120, partial=True)

                    client.generate_response.side_effect = publish_during_generation

                    def router(pinned):
                        settings = RoutedRetrieverConfig(index_dir=pinned.index_dir, retrieval_mode="dense")
                        return RoutedRetriever(settings)

                    result, _ = answer_question(router, QUESTION, index_dir=kb.root, client_factory=lambda: client,
                                                agent_mode="auto", max_agent_steps=2)
                trace = result["pipeline_trace"]
                self.assertEqual(result["status"], "partial", result.get("error"))
                self.assertEqual(result["facts"][0]["value"], "120")
                self.assertEqual(result["kb_version_id"], added["kb_version_id"])
                loop = trace["agent_loop"]
                self.assertEqual(loop["steps_executed"], 1)
                self.assertEqual(loop["stop_reason"], "no_new_evidence")
                for stage_trace in [round_["round_trace"] for round_ in loop["rounds"]] + [
                    search for round_ in loop["rounds"] for search in round_.get("retrieval_traces", [])
                ]:
                    self.assertEqual(stage_trace["kb_version_id"], added["kb_version_id"])
                    self.assertEqual(stage_trace["vector_backend"], backend)
                    self.assertNotIn("byd-restated", json.dumps(stage_trace, ensure_ascii=False))

    def test_correct_and_as_of_date_trace(self):
        for backend in ("faiss", "qdrant"):
            with self.subTest(backend=backend):
                kb = self.start(backend)
                origin = self.add_original(kb)
                revised = self.assertPublished(kb.correct(self.restated, supersedes_doc_id=origin["doc_id"],
                                                          filing_date="2025-08-15"))
                for as_of, amount, key in [(None, 180, revised["doc_id"]), ("2025-05-01", 120, origin["doc_id"])]:
                    client = Mock(config=SimpleNamespace(model="offline"))
                    client.generate_response.return_value = response(amount)
                    result, _ = ask(kb, date=as_of, client=client, mode="hybrid")
                    self.assertEqual(result["status"], "answered", result)
                    self.assertEqual(result["facts"][0]["value"], str(amount))
                    self.assertEqual(result["references"][0]["doc_id"], key)
                    trace = result["pipeline_trace"]
                    stages = current_trace_stages(trace)
                    self.assertEqual(tuple(stages), PIPELINE_STAGES)
                    self.assertEqual(trace["metadata"]["kb_version_id"], revised["kb_version_id"])
                    self.assertEqual(stages["prepare"]["output"]["kb_version_id"], revised["kb_version_id"])
                    self.assertEqual(stages["boundary"]["output"]["governance"]["as_of_date"], as_of)

    def test_deprecate_removes_all_online_paths_and_rollback_restores(self):
        for backend in ("faiss", "qdrant"):
            with self.subTest(backend=backend):
                kb = self.start(backend)
                original = self.add_original(kb)
                old_id = original["kb_version_id"]
                doc_id = original["doc_id"]
                other = self.assertPublished(kb.add(self.extra, filing_date="2025-04-10"))
                deprecated = self.assertPublished(kb.deprecate(doc_id, reason="登记错误"))
                identity = read_index_identity(kb.root)
                directory = Path(identity["snapshot_dir"])
                manifest = json.loads((directory / "index_manifest.json").read_text())
                chunks = load_chunk_metadata(directory / "chunks_meta.jsonl")
                self.assertEqual(manifest["deprecated_doc_ids"], [doc_id])
                self.assertEqual(manifest["version_metadata"]["documents"][doc_id]["deprecation_reason"], "登记错误")
                self.assertEqual({row["doc_id"] for row in chunks}, {other["doc_id"]})
                self.assertEqual({row["doc_id"] for row in BM25Store.load(directory / "bm25.pkl").chunks}, {other["doc_id"]})
                self.assertNotIn(doc_id, " ".join(ParentDocumentStore(chunks).page_chunks))
                self.assertNotIn(doc_id, {row["doc_id"] for row in manifest["documents"]})
                with closing(open_vector_store(directory, manifest)) as store:
                    store.verify_integrity([row["chunk_id"] for row in chunks])
                    query = DeterministicVectors().encode_queries([QUESTION])[0]
                    self.assertEqual(store.search(query, 10, {"doc_id": {doc_id}}), [])
                self.assertEqual(verify_snapshot_consistency(directory)["chunk_count"], len(chunks))
                result, _ = ask(kb, version=old_id)
                self.assertTrue(result["pipeline_trace"]["stages"])
                self.assertEqual(result["kb_version_id"], old_id)
                self.assertEqual(kb.rollback(old_id)["kb_version_id"], old_id)
                self.assertEqual(kb.versions()[0]["kb_version_id"], deprecated["kb_version_id"])
                self.assertEqual(read_index_identity(kb.root)["kb_version_id"], old_id)

    def test_bm25_bootstrap_empty_and_last_report_deprecation(self):
        kb = self.start("bm25")
        added = self.add_original(kb)
        origin, _ = ask(kb, mode="bm25")
        self.assertEqual(origin["kb_version_id"], added["kb_version_id"])
        self.assertPublished(kb.deprecate(added["doc_id"], reason="撤回"))
        self.assertEqual(verify_snapshot_consistency(read_index_identity(kb.root)["snapshot_dir"])["doc_count"], 0)

    def test_existing_vectors_seed_cache_without_embedding(self):
        kb = self.start("faiss")
        added = self.add_original(kb)
        imported = KnowledgeBase(self.path / "imported")
        with patch.object(DeterministicVectors, "encode_passages") as encoder:
            job = self.assertPublished(imported.init(from_index=read_index_identity(kb.root)["snapshot_dir"],
                                                     vector_backend="qdrant"))
        encoder.assert_not_called()
        self.assertEqual(job["stats"]["reused_snapshot_vectors"], 1)
        self.assertEqual(job["stats"]["request_count"], 0)
        self.assertEqual(imported.status()["documents"][0]["doc_id"], added["doc_id"])
        result, execution = ask(imported)
        self.assertEqual(result["vector_backend"], "qdrant")
        self.assertIn("120元", execution["record"]["context"])

    def test_qdrant_uses_native_filters_and_validates_remote_options(self):
        directory = self.path / "store"
        directory.mkdir()
        spec = {"backend": "qdrant", "storage_path": "qdrant", "storage_mode": "local",
                "collection_name": "kb_sample", "kb_version_id": "sample"}
        chunks = [{"doc_id": doc_id, "company": company, "statement_scope": scope, "chunk_id": doc_id}
                  for doc_id, company, scope in [("a", BYD, "consolidated"), ("b", BYD, "parent"),
                                                 ("c", CHANGAN, "consolidated")]]
        vectors = np.eye(3, dtype=np.float32)
        build_vector_store(directory, spec, chunks, vectors, dimension=3)
        with closing(open_vector_store(directory, {"vector_store": spec}, chunks=chunks)) as store:
            with patch.object(store.client, "query_points", wraps=store.client.query_points) as query:
                filters = {"doc_id": {"b", "c"}, "company": BYD, "statement_scope": "parent"}
                hits = store.search(vectors[0], 1, filters)
                conditions = query.call_args.kwargs["query_filter"].must
            self.assertEqual([row.chunk["doc_id"] for row in hits], ["b"])
            self.assertEqual([condition.key for condition in conditions], list(filters))
            self.assertEqual(set(conditions[0].match.any), {"b", "c"})
        with patch.dict(os.environ, {"QDRANT_API_KEY": "sample-secret"}):
            settings = qdrant_settings({"storage_mode": "remote", "url": "https://vector.example"})
        self.assertEqual(settings["api_key"], "sample-secret")
        for url in ("file:///tmp/x", "https://user:secret@vector.example", "https://vector.example?token=secret"):
            with self.assertRaises(ValueError):
                qdrant_settings({"storage_mode": "remote", "url": url})

    def test_corrupt_bm25_rejected_before_pointer_change(self):
        for backend in ("faiss", "qdrant"):
            with self.subTest(backend=backend):
                kb = self.start(backend)
                pointer = (kb.root / "current.json").read_bytes()
                verify = lifecycle.verify_snapshot_consistency

                def corrupt(path):
                    manifest_path = path / "index_manifest.json"
                    manifest = json.loads(manifest_path.read_text())
                    BM25Store.from_chunks([]).save(path / "bm25.pkl")
                    manifest["artifact_sha256"]["bm25.pkl"] = lifecycle._file_hash(path / "bm25.pkl")
                    manifest_path.write_text(json.dumps(manifest))
                    return verify(path)

                with patch.object(lifecycle, "verify_snapshot_consistency", corrupt):
                    job = kb.add(self.original, filing_date="2025-04-01")
                self.assertEqual((job["status"], job["failed_phase"]), ("failed", "verifying"), job)
                self.assertEqual((kb.root / "current.json").read_bytes(), pointer)

    def test_missing_vector_rows_rejected_before_pointer_change(self):
        for backend in ("faiss", "qdrant"):
            with self.subTest(backend=backend):
                kb = self.start(backend)
                original = kb.status()["current"]
                build = lifecycle.build_vector_store

                def missing(path, spec, chunks, vectors, **kwargs):
                    return build(path, spec, chunks[:-1], vectors[:-1], **kwargs)

                with patch.object(lifecycle, "build_vector_store", missing):
                    job = kb.add(self.original)
                self.assertEqual((job["status"], job["failed_phase"]), ("failed", "verifying"), job)
                self.assertEqual(kb.status()["current"], original)

    def test_interruption_after_pointer_switch_recovers_audit_without_rebuild(self):
        kb = self.start("qdrant")
        original = kb.status()["current"]
        original_finalize = kb._finalize

        def fail_after_switch(pointer, snapshot):
            if pointer["kb_version_id"] != original["kb_version_id"]:
                raise OSError("audit journal interrupted")
            return original_finalize(pointer, snapshot)

        with patch.object(kb, "_finalize", fail_after_switch):
            with self.assertRaises(OSError):
                kb.add(self.original)
        current = kb.status()["current"]
        self.assertNotEqual(current["kb_version_id"], original["kb_version_id"])
        with patch.object(kb, "_build") as build:
            job = self.assertPublished(kb.resume(current["job_id"]))
        build.assert_not_called()
        self.assertEqual(job["kb_version_id"], current["kb_version_id"])
        history = lifecycle.read_kb_history(kb.root)
        self.assertEqual(sum(row["kb_version_id"] == current["kb_version_id"] for row in history), 1)

    def test_replay_and_feedback_with_snapshot_trace(self):
        kb = self.start("qdrant")
        self.add_original(kb)
        result, _ = ask(kb)
        trace = result["pipeline_trace"]
        replayed = replay(trace, "truncation")
        self.assertTrue(replayed["selected_ids_match"])
        trace_path = self.path / "trace.json"
        trace_path.write_text(json.dumps(trace))
        feedback = FeedbackStore(self.path / "feedback").submit(trace_path=trace_path, run_id=trace["run_id"],
                                                               rating="positive", category="wrong_answer")
        self.assertEqual(feedback["run_id"], trace["run_id"])

    def test_streamlit_explicit_version_and_management_rollback(self):
        kb = self.start("qdrant")
        added = self.add_original(kb)
        original_version = added["kb_version_id"]
        self.assertPublished(kb.correct(self.restated, supersedes_doc_id=added["doc_id"], filing_date="2025-08-15"))
        with patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": str(kb.root),
                                     "FINANCIAL_RAG_QUERY_LOG_DIR": str(self.path / "receipts")}):
            app = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertEqual([tab.label for tab in app.tabs], ["财报问答", "深度分析", "知识库管理", "运行治理"])
            app = app.selectbox(key="kb_version").select(original_version).run()
            self.assertTrue(any(f"钉死版本：{original_version} · 向量后端：qdrant" in row.value for row in app.caption))
            app.selectbox(key="kb_rollback_version").select(original_version)
            app = app.button(key="kb_rollback").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(kb.status()["current"]["kb_version_id"], original_version)
            self.assertTrue(any(original_version in row.value for row in app.success))


if __name__ == "__main__":
    unittest.main()
