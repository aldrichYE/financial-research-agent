"""Index tests: mock encoding contracts and separately labelled real artifacts."""
import copy
from contextlib import redirect_stdout
import importlib.util
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from financial_report_rag.retrieval.bm25_store import BM25Store
from financial_report_rag.retrieval.embeddings import EmbeddingConfig, FlagEmbeddingModel
from financial_report_rag.retrieval.index_builder import build_index, validate_chunks, file_hash, read_reuse_index
from financial_report_rag.retrieval.vector_store import load_faiss_index, search_index
from financial_report_rag.utils import read_jsonl, write_jsonl


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/retrieval/rebuild_full_indexes.py"
spec = importlib.util.spec_from_file_location("rebuild_full_indexes", SCRIPT)
rebuild = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rebuild)


class RecordingEmbedder:
    """Deliberately mocked vectors; never reported as model acceptance."""
    config = EmbeddingConfig(model_name="mock-only", backend="mock")
    model_digest = "mock-only"
    requests = []

    def __init__(self):
        self.inputs = []

    def encode_passages(self, texts):
        self.inputs.extend(texts)
        return np.eye(len(texts), dtype="float32")


def corpus():
    return [{"chunk_id": "body-1", "doc_id": "doc", "source": "report.pdf", "pages": [1],
             "text": "普通正文营业收入", "metadata": {}},
            {"chunk_id": "legacy-B", "doc_id": "doc", "source": "report.pdf", "pages": [2],
             "text": "旧原文", "embedding_text": "来源公司：示例公司\n指标期间：2025年\n完整证据18.12%",
             "bm25_text": "采购额供应商 1.15%", "status": "accepted", "metadata": {}}]


class MockIndexContractTests(unittest.TestCase):
    def test_actual_embedding_input_and_ordered_index_metadata(self):
        chunks = corpus()
        output = Path(tempfile.mkdtemp(prefix="financial_mock_index_"))
        model = RecordingEmbedder()
        manifest = build_index(chunks, output, model, tokenizer="fallback")
        self.assertEqual(model.inputs, [chunks[0]["text"], chunks[1]["embedding_text"]])
        stored = [json.loads(line) for line in (output / "chunks_meta.jsonl").read_text().splitlines()]
        self.assertEqual(stored, chunks)
        hits = search_index(load_faiss_index(output / "faiss_flat.index"), stored, np.array([0, 1]), 1)
        self.assertEqual(hits[0].chunk, chunks[1])
        sparse = BM25Store.load(output / "bm25.pkl")
        self.assertEqual(sparse.chunks, chunks)
        self.assertTrue(any("供应商" in token for token in sparse.tokenized_corpus[1]))
        self.assertTrue(manifest["verified_order_and_vectors"])
        with self.assertRaises(FileExistsError):
            build_index(chunks, output, model)

    def test_pending_known_error_and_duplicate_never_embed(self):
        for field, value in (("status", "needs_review"), ("known_error", True), ("validation", {"known_error": True})):
            chunks = corpus()
            chunks[0][field] = value
            with self.assertRaises(ValueError):
                validate_chunks(chunks)
        with self.assertRaises(ValueError):
            validate_chunks([corpus()[0], corpus()[0]])

    def test_fact_mapping_without_registry_is_rejected_before_embedding(self):
        chunk = corpus()[0]
        chunk.update(chunk_type="table_fact", facts=[{"fact_id": "f", "semantic_status": "complete", "missing_fields": []}],
                     fact_ids=["f"], source_chunk_ref={"doc_id": "doc"})
        model = RecordingEmbedder()
        with self.assertRaisesRegex(ValueError, "trusted evidence manifest"):
            build_index([chunk], Path(tempfile.mkdtemp(prefix="financial_reject_index_")), model)
        self.assertEqual(model.inputs, [])

    def test_removing_fact_type_cannot_bypass_source_gate(self):
        chunk = corpus()[0]
        chunk.update(facts=[{"fact_id": "f", "semantic_status": "complete", "missing_fields": []}],
                     fact_ids=["f"], source_chunk_ref={"doc_id": "doc"})
        with self.assertRaisesRegex(ValueError, "trusted evidence manifest"):
            build_index([chunk], Path(tempfile.mkdtemp(prefix="financial_untyped_fact_")), RecordingEmbedder())
        with self.assertRaisesRegex(ValueError, "non-truncating"):
            build_index([chunk], Path(tempfile.mkdtemp(prefix="financial_truncating_model_")),
                        RecordingEmbedder(), evidence_manifest="unused-before-backend-rejection")

    def test_reuse_requires_complete_state_and_all_artifact_hashes(self):
        output = Path(tempfile.mkdtemp(prefix="financial_bad_reuse_"))
        for manifest, error in (({"status": "failed"}, "completed build"),
                                ({"status": "complete", "artifact_sha256": {}}, "required artifact hashes")):
            (output / "index_manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, error):
                read_reuse_index(output, EmbeddingConfig(), "digest")

    def test_failed_embedding_attempt_remains_in_usage(self):
        model = FlagEmbeddingModel.__new__(FlagEmbeddingModel)
        model.config = EmbeddingConfig(backend="ollama", model_name="qwen3-embedding:0.6b")
        model.backend, model.requests = "ollama", []
        with patch.object(model, "_http_json", side_effect=RuntimeError("fixture transport failure")):
            with self.assertRaises(RuntimeError):
                model.encode_passages(["完整事实"])
        self.assertEqual(len(model.requests), 1)
        self.assertEqual(model.requests[0]["status"], "failed")
        self.assertIsNone(model.requests[0]["prompt_eval_count"])

    def test_legacy_sparse_and_dense_paths_preserve_original_contract(self):
        from financial_report_rag.processing.chunker import chunk_page
        from financial_report_rag.retrieval.hybrid_retriever import fuse_results
        from financial_report_rag.retrieval.vector_store import SearchResult
        chunks = chunk_page({"doc_id": "x", "source": "x.pdf", "page": 1,
                             "text": "营业收入为100万元。经营现金流为200万元。", "tables": []}, 512, 100)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["text"], "营业收入为100万元。经营现金流为200万元。")
        result = fuse_results([SearchResult(1, 1, chunks[0])], [], top_k=5)
        self.assertEqual(result[0].chunk, chunks[0])


class MineruCandidateTests(unittest.TestCase):
    def test_candidate_appends_only_tables_and_reuses_original_rows(self):
        directory = Path(tempfile.mkdtemp(prefix="financial_mock_mineru_candidate_")).resolve()
        baseline = directory / "baseline"
        baseline.mkdir()
        output = directory / "candidate"
        pdf = directory / "report.pdf"
        import pymupdf
        from financial_report_rag.parsing.mineru_source import build_manifest, write_manifest
        with pymupdf.open() as document:
            document.new_page()
            document.save(pdf)
        middle = directory / "middle_json.json"
        middle.write_text(json.dumps({
            "schema": "docvortex.middle", "metadata": {"producer": {"version": "4.2.3"}},
            "pages": [{"page_idx": 0, "blocks": []}],
        }))
        provenance = build_manifest(sub_pdf=pdf, parent_pdf=pdf, pages=[1], middle_json=middle)
        provenance["local_parse"] = {"command": ["mineru-kit", "parse", str(pdf)],
                                     "model_source": "local", "returncode": 0, "input_origin": "parent_pdf"}
        receipt = write_manifest(directory / "source_manifest.json", provenance)
        pdf_hash = file_hash(pdf)
        registry = baseline / "evidence_manifest.json"
        registry.write_text(json.dumps({
            "tokenizer_path": str(directory / "tokenizer.json"),
            "documents": [{"doc_id": "doc", "pdf_path": str(pdf), "pdf_sha256": pdf_hash,
                           "json_path": str(directory / "native.json"), "page_coordinates": {"1": {}, "2": {}}}],
            "associations": [],
        }), encoding="utf-8")
        config = EmbeddingConfig(model_name="qwen3-embedding:0.6b", backend="ollama", query_instruction="Fixture prefix: ")
        original = [dict(chunk, source=str(pdf)) for chunk in corpus()]
        base_model = RecordingEmbedder()
        base_model.config = config
        base_receipt = build_index(original, baseline, base_model, evidence_manifest=registry)

        source_metadata = {"parser": "mineru", "mineru_schema": "mineru4", "mineru_pdf_sha256": pdf_hash,
                           "mineru_source_manifest": receipt["path"],
                           "mineru_source_manifest_sha256": receipt["manifest_sha256"],
                           "mineru_sha256": receipt["middle_json_sha256"]}
        prose = dict(original[0], chunk_id="mineru-text", chunk_type="text", metadata=source_metadata)
        addition = {"chunk_id": "doc:p001:t01", "doc_id": "doc", "source": str(pdf), "pages": [1],
                    "text": "归属类别 | 样本", "metadata": source_metadata, "chunk_type": "table", "has_table": True,
                    "table": {"source": "mineru_html", "review_reasons": [], "pages": [1]}}
        mineru_path = directory / "mineru.jsonl"
        write_jsonl(mineru_path, [prose, addition])
        argv = [str(SCRIPT), "--mineru-chunks", str(mineru_path), "--reuse-index", str(baseline),
                "--output-dir", str(output)]
        candidate_model = RecordingEmbedder()
        candidate_model.config = config
        with patch("financial_report_rag.retrieval.embeddings.FlagEmbeddingModel", return_value=candidate_model) as model:
            write_jsonl(mineru_path, [dict(addition, metadata={**source_metadata, "mineru_schema": "mineru3"})])
            with patch.object(sys, "argv", argv), self.assertRaisesRegex(ValueError, r"MinerU 4\.x"):
                rebuild.main()
            self.assertFalse(output.exists())
            model.assert_not_called()

            unattested = dict(addition, metadata={"parser": "mineru", "mineru_schema": "mineru4",
                                                   "mineru_pdf_sha256": pdf_hash})
            write_jsonl(mineru_path, [unattested])
            with patch.object(sys, "argv", argv), self.assertRaisesRegex(ValueError, "source manifest"):
                rebuild.main()
            self.assertFalse(output.exists())
            model.assert_not_called()

            write_jsonl(mineru_path, [prose, addition])
            with patch.object(sys, "argv", [*argv, "--dry-run"]), redirect_stdout(StringIO()) as preview:
                rebuild.main()
            self.assertEqual(json.loads(preview.getvalue())["ignored_prose_chunks"], 1)
            self.assertFalse(output.exists())
            model.assert_not_called()

            conflicting = dict(addition, bm25_text="其他证据")
            write_jsonl(mineru_path, [conflicting])
            with patch.object(sys, "argv", argv), self.assertRaisesRegex(ValueError, "conflicting explicit evidence text"):
                rebuild.main()
            self.assertFalse(output.exists())
            model.assert_not_called()

            write_jsonl(mineru_path, [prose, addition])
            with patch.object(sys, "argv", argv), redirect_stdout(StringIO()), patch.object(
                    candidate_model, "encode_passages", return_value=np.array([[0.6, 0.8]], dtype="float32")) as encode:
                rebuild.main()
            encode.assert_called_once_with([addition["text"]])
            self.assertEqual(model.call_args.args[0].query_instruction, config.query_instruction)
            self.assertEqual(model.call_args.args[0].expected_digest, base_model.model_digest)

        self.assertEqual(list(read_jsonl(output / "chunks_meta.jsonl")), original + [addition])
        self.assertEqual((output / "evidence_manifest.json").read_bytes(), registry.read_bytes())
        original_vectors = np.load(baseline / "embeddings.npy", allow_pickle=False)
        candidate_vectors = np.load(output / "embeddings.npy", allow_pickle=False)
        self.assertTrue(np.array_equal(candidate_vectors[:len(original)], original_vectors))
        for name, expected in base_receipt["artifact_sha256"].items():
            self.assertEqual(file_hash(baseline / name), expected)
        candidate_receipt = json.loads((output / "index_manifest.json").read_text())
        self.assertEqual(candidate_receipt["reuse"]["vectors"], len(original))
        self.assertEqual(candidate_receipt["usage"]["new_embedding_texts"], 1)


class RealServiceArtifactTests(unittest.TestCase):
    """These inspect an already completed live-model build; no mock vectors."""
    @classmethod
    def setUpClass(cls):
        value = os.environ.get("FINANCIAL_RAG_BUILT_INDEX")
        if not value:
            raise unittest.SkipTest("Set FINANCIAL_RAG_BUILT_INDEX after the official live-service build")
        cls.output = Path(value)
        cls.manifest = json.loads((cls.output / "index_manifest.json").read_text())
        cls.chunks = [json.loads(line) for line in (cls.output / "chunks_meta.jsonl").read_text().splitlines()]

    def test_live_receipt_six_fact_references_and_original_vectors(self):
        manifest = self.manifest
        self.assertEqual(manifest["backend"], "ollama")
        self.assertEqual(manifest["embedding"]["model"], "qwen3-embedding:0.6b")
        self.assertEqual(manifest["usage"]["new_embedding_texts"], 2)
        self.assertGreater(manifest["usage"]["embedding_requests"], 0)
        self.assertGreater(manifest["usage"]["embedding_prompt_tokens"], 0)
        facts = [f for c in self.chunks if c.get("chunk_type") == "table_fact" for f in c["facts"]]
        self.assertEqual(len(facts), 6)
        self.assertEqual([f["value_raw"] for f in facts],
                         ["145,648,095,000.00", "18.12%", "0.00%", "98,700,166,000.00", "15.31%", "1.15%"])
        for name, expected in manifest["artifact_sha256"].items():
            self.assertEqual(file_hash(self.output / name), expected)
        matrix = np.load(self.output / "embeddings.npy", allow_pickle=False)
        self.assertTrue(np.array_equal(load_faiss_index(self.output / "faiss_flat.index").reconstruct_n(0, len(matrix)), matrix))
        self.assertEqual(BM25Store.load(self.output / "bm25.pkl").chunks, self.chunks)

    def test_real_hit_native_readback_rejects_fact_tampering(self):
        from financial_report_rag.retrieval.evidence import load_evidence_resolver, resolve_chunk_evidence
        resolver = load_evidence_resolver(self.output / "evidence_manifest.json")
        for chunk in (c for c in self.chunks if c.get("chunk_type") == "table_fact"):
            result = resolve_chunk_evidence(chunk, resolver, None, 4096)
            self.assertTrue(result["ok"], result)
            for fact in chunk["facts"]:
                self.assertIn(fact["value_raw"], result["evidence"]["text"])
            changed = copy.deepcopy(chunk)
            changed["facts"][0]["value_raw"] = "999"
            self.assertFalse(resolve_chunk_evidence(changed, resolver, None, 4096)["ok"])


if __name__ == "__main__":
    unittest.main()
