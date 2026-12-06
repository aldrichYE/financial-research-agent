"""Offline cloud transport, build, retrieval and Streamlit acceptance tests."""

import builtins
import hashlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import numpy as np

from financial_report_rag.evaluation.benchmark import score_case
from financial_report_rag.ingestion.bm25_corpus import build_corpus
from financial_report_rag.ingestion.hybrid_index import build_cloud_vector_index
from financial_report_rag.retrieval.bm25_store import BM25Store
from financial_report_rag.retrieval.embeddings import (
    CLOUD_ENDPOINT, CLOUD_MODEL, CloudEmbeddingError, EmbeddingConfig, FlagEmbeddingModel,
    MissingEmbeddingAPIKeyError, embedding_config_from_manifest,
)
from financial_report_rag.retrieval.index_identity import BM25_INDEX_SCHEMA, default_index_dir, read_index_identity
from financial_report_rag.retrieval.routed_retriever import (
    EmbeddingUnavailableError, RoutedRetriever, RoutedRetrieverConfig,
)
from financial_report_rag.retrieval.vector_store import load_faiss_index
from scripts.generation import generate_answers
from test_stage3b_bm25_corpus import fixture as write_report

ROOT = Path(__file__).resolve().parents[1]
URL = "https://workspace.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
KEY = "fixture-secret-never-log"
ENV = {"DASHSCOPE_API_KEY": KEY, "DASHSCOPE_EMBEDDING_BASE_URL": "", "DASHSCOPE_BASE_URL": ""}


def fake_response(payload, *, fixed_axis=None):
    dim = payload["dimensions"]
    rows = []
    for i, text in enumerate(payload["input"]):
        embedding = [0.0] * dim
        axis = i if fixed_axis is None else fixed_axis(text)
        embedding[axis % dim] = 3.0
        rows.append({"index": i, "embedding": embedding})
    return {"model": payload["model"], "data": rows[::-1],
            "usage": {"prompt_tokens": 7, "total_tokens": 9}}


def http_error(code, retry_after=None):
    return HTTPError(URL + "/embeddings?secret=" + KEY, code, KEY,
                     {"Retry-After": retry_after} if retry_after else {}, io.BytesIO(KEY.encode()))


def config(**kw):
    return EmbeddingConfig(backend="dashscope", **kw)


class CloudClientTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        patch.dict(os.environ, ENV).start()

    def test_protocol_batch_order_float32_unit_norm_and_tokens(self):
        with patch("financial_report_rag.retrieval.embeddings.build_opener") as opener:
            sent = []
            def open_request(request, timeout):
                data = json.loads(request.data)
                sent.append((request.full_url, data, request.get_header("Authorization"), timeout))
                return io.BytesIO(json.dumps(fake_response(data)).encode())
            opener.return_value.open.side_effect = open_request
            model = FlagEmbeddingModel(config(base_url=URL + "/embeddings", batch_size=50))
            result = model.encode_queries([f"现金流{i}" for i in range(11)])
        self.assertEqual([(url, len(body["input"])) for url, body, *_ in sent],
                         [(URL + "/embeddings", 10), (URL + "/embeddings", 1)])
        self.assertEqual(sent[0][1], {"model": CLOUD_MODEL, "input": [f"现金流{i}" for i in range(10)],
                                      "dimensions": 1024, "encoding_format": "float"})
        self.assertEqual(sent[0][2:], ("Bearer " + KEY, 60.0))
        self.assertEqual(result.shape, (11, 1024))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result.argmax(axis=1), [*range(10), 0])
        np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1)
        self.assertEqual([r["prompt_eval_count"] for r in model.requests], [7, 7])
        self.assertEqual([r["total_tokens"] for r in model.requests], [9, 9])
        self.assertTrue(all(r["attempts"] == 1 and r["kind"] == "query" for r in model.requests))
        self.assertNotIn(KEY, json.dumps(model.requests))

    def test_endpoint_priority_and_manifest_restore(self):
        with patch.dict(os.environ, {"DASHSCOPE_EMBEDDING_BASE_URL": URL, "DASHSCOPE_BASE_URL": CLOUD_ENDPOINT}):
            manifest = {"embedding": {"backend": "openai_compatible", "model": CLOUD_MODEL, "dimension": 1024,
                                       "endpoint": URL + "/route", "api_key_env": "DASHSCOPE_API_KEY",
                                       "encoding_format": "float", "query_instruction": "qry: ",
                                       "max_input_tokens": 1000, "max_input_chars": 900,
                                       "text_version": "v3_clean_search_text.v1",
                                       "truncation_policy": "prefix_max_chars_and_utf8_bytes.v1",
                                       "batch_size": 4, "normalization": "explicit_l2_float32"}}
            restored = FlagEmbeddingModel(embedding_config_from_manifest(manifest)).config
            self.assertEqual((restored.backend, restored.endpoint, restored.query_instruction),
                             ("openai-compatible", URL + "/route", "qry: "))
            self.assertEqual((restored.dimension, restored.max_input_tokens, restored.max_input_chars, restored.batch_size),
                             (1024, 1000, 900, 4))
            self.assertEqual(FlagEmbeddingModel(config()).config.endpoint, URL)

    def test_429_503_and_timeout_retry_with_safe_receipt(self):
        model = FlagEmbeddingModel(config(max_retries=3))
        response = fake_response({"input": ["test"], "dimensions": 1024, "model": CLOUD_MODEL})
        with patch.object(model, "_cloud_request", side_effect=[http_error(429, "3"), http_error(503),
                                                                URLError(TimeoutError()), response]) as request, \
             patch("financial_report_rag.retrieval.embeddings.time.sleep") as sleep:
            model.encode_queries(["test"])
        self.assertEqual(request.call_count, 4)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [3, 2, 4])
        self.assertEqual(model.requests[0]["attempts"], 4)
        self.assertEqual(model.requests[0]["status"], "completed")

    def test_retry_limit_is_enforced_on_persistent_503(self):
        model = FlagEmbeddingModel(config(max_retries=2))
        with patch.object(model, "_cloud_request", side_effect=[http_error(503) for _ in range(3)]) as request, \
             patch("financial_report_rag.retrieval.embeddings.time.sleep") as sleep:
            with self.assertRaisesRegex(CloudEmbeddingError, "HTTP 503"):
                model.encode_queries(["test"])
        self.assertEqual(request.call_count, 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2])
        self.assertEqual(model.requests[0]["attempts"], 3)

    def test_400_401_are_not_retried_and_secret_is_omitted(self):
        for code in (400, 401, 403, 404):
            with self.subTest(code=code):
                model = FlagEmbeddingModel(config())
                with patch.object(model, "_cloud_request", side_effect=http_error(code)) as request:
                    with self.assertRaisesRegex(CloudEmbeddingError, f"HTTP {code}") as failure:
                        model.encode_queries(["test"])
                request.assert_called_once()
                self.assertEqual(model.requests[0]["attempts"], 1)
                self.assertNotIn(KEY, str(failure.exception) + repr(model.requests))
        with patch.dict(os.environ, {"DASHSCOPE_API_KEY": ""}):
            with self.assertRaisesRegex(MissingEmbeddingAPIKeyError, "DASHSCOPE_API_KEY"):
                FlagEmbeddingModel(config())
        with self.assertRaisesRegex(CloudEmbeddingError, "HTTPS") as failure:
            FlagEmbeddingModel(config(endpoint=f"https://example.org?secret={KEY}"))
        self.assertNotIn(KEY, str(failure.exception))

    def test_reject_wrong_model_duplicate_index_and_bad_vectors(self):
        for failure in ("model", "count", "index", "dimension", "nonfinite", "zero"):
            with self.subTest(failure=failure):
                payload = {"input": ["a", "b"], "dimensions": 1024, "model": CLOUD_MODEL}
                response = fake_response(payload)
                if failure == "model":
                    response["model"] = "other"
                elif failure == "count":
                    response["data"].pop()
                elif failure == "index":
                    response["data"][0]["index"] = 0
                elif failure == "dimension":
                    response["data"][0]["embedding"].pop()
                elif failure == "nonfinite":
                    response["data"][0]["embedding"][0] = float("nan")
                else:
                    response["data"][0]["embedding"] = [0] * 1024
                model = FlagEmbeddingModel(config())
                with patch.object(model, "_cloud_request", return_value=response) as request:
                    with self.assertRaises(CloudEmbeddingError):
                        model.encode_passages(payload["input"])
                request.assert_called_once()
                self.assertEqual(model.requests[0]["status"], "failed")


def small_bm25_index(directory):
    texts = ["| 项目 | 数值 |\n| --- | --- |\n| 净利润 | 20 |", "甲" * 95,
             "另一张报表：净利润 10", "甲" * 95]
    chunks = [{"doc_id": "d", "chunk_id": str(i), "text": text, "pages": [1], "source": "sample.pdf"}
              for i, text in enumerate(texts)]
    directory.mkdir()
    BM25Store.from_chunks(chunks).save(directory / "bm25.pkl")
    (directory / "chunks_meta.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks))
    receipt = dict(schema=BM25_INDEX_SCHEMA, index_mode="bm25", status="complete", chunk_count=4,
                   table_chunk_count=0, prose_chunk_count=4, documents=[],
                   artifact_sha256={n: hashlib.sha256((directory / n).read_bytes()).hexdigest()
                                    for n in ("bm25.pkl", "chunks_meta.jsonl")})
    (directory / "index_manifest.json").write_text(json.dumps(receipt))
    return directory


class CloudBuildTests(unittest.TestCase):
    def test_resume_skips_committed_batch_deduplicates_truncates_and_seals(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, ENV):
            root = Path(tmp)
            src, output = small_bm25_index(root / "v3"), root / "hybrid"
            settings = config(batch_size=2, max_input_chars=40, max_retries=0)
            sent = []
            def interrupted(payload):
                sent.extend(payload["input"])
                if len(sent) > 2:
                    raise KeyboardInterrupt
                return fake_response(payload)
            with patch.object(FlagEmbeddingModel, "_cloud_request", side_effect=interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    build_cloud_vector_index(src, output, config=settings)
            self.assertFalse((output / "index_manifest.json").exists())
            first = json.loads((output / "build_report.json").read_text())
            self.assertEqual((first["status"], first["failed_chunks"], first["request_count"]), ("incomplete", 1, 2))
            with patch.object(FlagEmbeddingModel, "_cloud_request", side_effect=fake_response) as cloud:
                report = build_cloud_vector_index(src, output, config=settings, resume=True)
                cloud.assert_called_once()
                self.assertEqual(cloud.call_args.args[0]["input"], [sent[-1]])
            self.assertEqual((report["embedded_chunks"], report["cached_chunks"], report["failed_chunks"]), (1, 3, 0))
            self.assertEqual(report["request_count"], 1)
            self.assertEqual(report["total_input_tokens"], 7)
            self.assertEqual([r["chunk_id"] for r in report["truncations"]], ["1", "3"])
            self.assertTrue(all(r["original_length"] == 95 and r["truncated_length"] == 40
                                for r in report["truncations"]))
            for name in ("bm25.pkl", "chunks_meta.jsonl"):
                self.assertEqual((src / name).read_bytes(), (output / name).read_bytes())
            identity = read_index_identity(output)
            self.assertEqual((identity["index_mode"], identity["dimension"]), ("hybrid", 1024))
            index = load_faiss_index(output / "faiss_flat.index")
            self.assertEqual((index.ntotal, index.d), (4, 1024))
            self.assertEqual([np.argmax(index.reconstruct(i)) for i in range(4)], [0, 1, 0, 1])
            with self.assertRaisesRegex(ValueError, "输出目录已存在"):
                build_cloud_vector_index(src, output, config=settings, resume=True)

    def test_permanent_failure_records_incomplete_without_artifacts_or_secret(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, ENV):
            root = Path(tmp)
            src, output = small_bm25_index(root / "v3"), root / "hybrid"
            with patch.object(FlagEmbeddingModel, "_cloud_request", side_effect=http_error(401)) as cloud:
                with self.assertRaisesRegex(CloudEmbeddingError, "HTTP 401"):
                    build_cloud_vector_index(src, output)
            cloud.assert_called_once()
            self.assertFalse((output / "faiss_flat.index").exists())
            self.assertFalse((output / "index_manifest.json").exists())
            receipt = (output / "build_report.json").read_text()
            self.assertNotIn(KEY, receipt)
            self.assertEqual(json.loads(receipt)["failed_chunks"], 4)
            with self.assertRaisesRegex(ValueError, "输出目录"):
                build_cloud_vector_index(src, src, resume=True)


class CloudRoutingAndAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        report = cls.root / "test.pdf"
        write_report(report)
        cls.bm25 = cls.root / "bm25"
        build_corpus([report], cls.bm25)
        cls.hybrid = cls.root / "data/processed/hybrid_mock/index"
        with patch.dict(os.environ, ENV), patch.object(FlagEmbeddingModel, "_cloud_request", side_effect=fake_response):
            build_cloud_vector_index(cls.bm25, cls.hybrid)

    def router(self, mode, index=None):
        return RoutedRetriever(RoutedRetrieverConfig(index_dir=str(index or self.hybrid), retrieval_mode=mode,
                                                     embedding_backend="ollama", embedding_model="incorrect-fallback",
                                                     rerank_mode="off"))

    def test_modes_no_local_import_or_rerank_and_no_bm25_in_dense(self):
        imports = builtins.__import__
        def reject_local(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "sentence_transformers", "FlagEmbedding"}:
                raise AssertionError(f"unexpected local model import {name}")
            return imports(name, *args, **kwargs)
        with patch.dict(os.environ, ENV), patch("builtins.__import__", side_effect=reject_local), \
             patch.object(FlagEmbeddingModel, "_load_model", side_effect=AssertionError("local model")), \
             patch.object(FlagEmbeddingModel, "_ollama_digest", side_effect=AssertionError("Ollama")), \
             patch("financial_report_rag.retrieval.routed_retriever.CrossEncoderReranker",
                   side_effect=AssertionError("local reranker")), \
             patch.object(FlagEmbeddingModel, "_cloud_request", side_effect=fake_response) as remote:
            for mode, expected in (("bm25", "bm25"), ("dense", "dense"), ("hybrid", "hybrid"), ("auto", "hybrid")):
                routed = self.router(mode).retrieve("经营活动现金净额", question_type="compare")
                self.assertEqual(routed.trace["retrieval_mode_actual"], expected)
                self.assertTrue(routed.results)
                if mode == "dense":
                    self.assertFalse(routed.trace["bm25_candidates"])
                if mode != "bm25":
                    self.assertTrue(routed.trace["dense_candidates"])
            self.assertEqual(remote.call_count, 3)

    def test_api_failure_is_strict_except_auto_and_bm25_has_zero_cloud(self):
        with patch.dict(os.environ, ENV), patch.object(FlagEmbeddingModel, "_cloud_request",
                                                     side_effect=lambda _: _raise(http_error(401))) as remote:
            for mode in ("dense", "hybrid"):
                with self.assertRaisesRegex(EmbeddingUnavailableError, "dashscope.aliyuncs.com.*HTTP 401") as failure:
                    self.router(mode).retrieve("经营活动现金净额")
                self.assertNotIn(KEY, str(failure.exception))
            fallback = self.router("auto").retrieve("经营活动现金净额").trace
            self.assertEqual(fallback["retrieval_mode_requested"], "auto")
            self.assertEqual(fallback["retrieval_mode_actual"], "bm25_fallback")
            self.assertIn("HTTP 401", fallback["fallback_reason"])
            self.assertEqual(remote.call_count, 3)
            self.assertEqual(self.router("auto", self.bm25).retrieve("经营活动现金净额")
                             .trace["retrieval_mode_actual"], "bm25_fallback")
            for mode in ("dense", "hybrid"):
                with self.assertRaisesRegex(EmbeddingUnavailableError, "BM25-only"):
                    self.router(mode, self.bm25).retrieve("经营活动现金净额")
            self.assertEqual(self.router("bm25", self.bm25).retrieve("经营活动现金净额")
                             .trace["retrieval_mode_actual"], "bm25")
            self.assertEqual(remote.call_count, 3)

    def test_dimension_mismatch_refused_before_cloud_request(self):
        router = self.router("dense")
        router.vector_store = SimpleNamespace(dimension=512)
        with patch.object(FlagEmbeddingModel, "_cloud_request") as remote:
            with self.assertRaisesRegex(EmbeddingUnavailableError, "FAISS 维度"):
                router.retrieve("经营活动现金净额")
            remote.assert_not_called()

    def test_dense_scopes_and_report_weights_apply_before_issuer_cutoffs(self):
        from financial_report_rag.retrieval.evidence import registered_documents
        from financial_report_rag.retrieval.parent_document import ParentDocumentStore
        from financial_report_rag.retrieval.vector_store import SearchResult

        router = self.router("dense")
        metadata = []
        for doc_id, company, year in (
            ("x-old", "比亚迪股份有限公司", 2023), ("x", "比亚迪股份有限公司", 2024),
            ("x-new", "比亚迪股份有限公司", 2025), ("y", "上海汽车集团股份有限公司", 2024),
            ("other", "重庆长安汽车股份有限公司", 2024),
        ):
            metadata.append({"doc_id": doc_id, "chunk_id": doc_id, "company": company,
                             "report_period": {"start": f"{year}-01-01", "end": f"{year}-12-31"},
                             "source": doc_id + ".pdf", "pages": [1], "text": "营业收入"})
        router.metadata = metadata
        router.documents = registered_documents(metadata)
        router.parent_store = ParentDocumentStore(metadata)
        # Higher raw scores for an excluded issuer, older year and comparative-year report.
        raw = [SearchResult(score, i, metadata[idx]) for i, (idx, score) in enumerate(
            [(4, .99), (0, .98), (2, .90), (1, .85), (3, .80)], 1)]
        with patch.object(router, "vector_search", return_value=raw) as search:
            trace = router.retrieve("比亚迪和上汽2024年营业收入对比", "compare").trace
        search.assert_called_once()
        selected = [hit["chunk_id"] for hit in trace["selected_child_results"]]
        self.assertEqual(set(selected[:2]), {"x", "y"})
        self.assertEqual(selected[2:], ["x-new"])
        self.assertEqual(trace["excluded_older_doc_ids"], ["x-old"])

    def test_hybrid_manifest_rejects_mismatched_backend_and_hash(self):
        import shutil

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "index"
            shutil.copytree(self.hybrid, path)
            receipt = path / "index_manifest.json"
            original = json.loads(receipt.read_text())
            wrong = {**original, "embedding": {**original["embedding"], "backend": "ollama"}}
            receipt.write_text(json.dumps(wrong))
            with self.assertRaisesRegex(ValueError, "model/backend/dimension"):
                read_index_identity(path)
            receipt.write_text(json.dumps(original))
            (path / "chunks_meta.jsonl").write_text("tampered")
            with self.assertRaisesRegex(ValueError, "哈希不一致"):
                read_index_identity(path)

    def test_default_discovery_prefers_complete_hybrid_and_cli_accepts_dense(self):
        with patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": ""}):
            self.assertEqual(default_index_dir(self.root).resolve(), self.hybrid.resolve())
        with patch.object(sys, "argv", ["generate_answers.py", "--query", "x", "--retrieval-mode", "dense",
                                        "--index-dir", str(self.hybrid), "--embedding-backend", "openai-compatible"]):
            args = generate_answers.parse_args()
        self.assertEqual((args.retrieval_mode, args.embedding_backend), ("dense", "openai-compatible"))

    def test_streamlit_cloud_modes_and_visible_fallback(self):
        from streamlit.testing.v1 import AppTest
        with patch.dict(os.environ, {**ENV, "FINANCIAL_RAG_INDEX_DIR": str(self.hybrid),
                                     "FINANCIAL_RAG_QUERY_LOG_DIR": str(self.root / "runs")}), \
             patch.object(FlagEmbeddingModel, "_cloud_request", side_effect=fake_response):
            app = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=25).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox(key="retrieval_mode").value, "auto")
            app.selectbox(key="rerank_hybrid").set_value("off").run()
            self.assertTrue(any("1024 维" in c.value and CLOUD_MODEL in c.value for c in app.caption))
            self.assertTrue(any("dashscope.aliyuncs.com" in c.value and "v3_clean_search_text.v1" in c.value
                                for c in app.caption))
            app.text_area[0].set_value("经营活动现金净额")
            for mode in ("dense", "hybrid"):
                app.selectbox(key="retrieval_mode").set_value(mode).run()
                next(b for b in app.button if b.label == "开始问答").click().run()
                self.assertFalse(app.exception)
                self.assertTrue(any("实际检索模式：" + mode in c.value for c in app.caption))
                self.assertTrue(any("输入 Token：7" in c.value for c in app.caption))
            with patch.object(FlagEmbeddingModel, "_cloud_request", side_effect=lambda _: _raise(http_error(401))):
                app.selectbox(key="retrieval_mode").set_value("auto").run()
                next(b for b in app.button if b.label == "开始问答").click().run()
                self.assertTrue(any("bm25_fallback" in item.value and "HTTP 401" in item.value for item in app.warning))
                app.selectbox(key="retrieval_mode").set_value("hybrid").run()
                next(b for b in app.button if b.label == "开始问答").click().run()
                self.assertTrue(any("HTTP 401" in item.value for item in app.error))
                self.assertFalse(app.exception)


def _raise(exc):
    raise exc


class BenchmarkCloudContractTests(unittest.TestCase):
    def test_cloud_requests_do_not_invalidate_evidence_score_but_zero_period_stays_strict(self):
        case = {"question_id": "demo", "category": "single_fact", "expected_status": ["answered"]}
        prediction = {"retrieval_calls": 1, "generation_requests": 0, "status": None,
                      "embedding_usage": {"request_count": 1, "requests": [{"kind": "query"}]}}
        self.assertFalse(score_case(case, prediction, dry_run=True, pdf_pages={})["passed"])
        self.assertTrue(score_case(case, prediction, dry_run=True, pdf_pages={},
                                   require_zero_embedding=False)["passed"])
        case["expect_zero_retrieval"] = True
        prediction.update(retrieval_calls=0, status="not_found")
        self.assertFalse(score_case(case, prediction, dry_run=True, pdf_pages={},
                                    require_zero_embedding=False)["passed"])
