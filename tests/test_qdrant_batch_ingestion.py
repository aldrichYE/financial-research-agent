import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

from fastapi.testclient import TestClient

from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase, verify_snapshot_consistency
from financial_report_rag.retrieval.bm25_store import expand_bm25_query
from financial_report_rag.retrieval.query_rewrite import pure_narrative
from financial_report_rag.retrieval.index_identity import read_index_identity
from financial_report_rag.retrieval.query_service import run_evidence_query
from financial_report_rag.retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig
from financial_report_rag.service.api import create_app
from test_v40_m1_fact_layer import report_pdf, CHANGAN, ROOT
from test_multimarket_ingestion import report


class BatchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.kb = KnowledgeBase(self.root / "kb")
        self.kb.init(vector_backend="qdrant", embedding="deterministic")
        self.folder = self.root / "reports"
        self.folder.mkdir()
        self.text = "报告期内公司从事的主要业务：本集团主要从事新能源汽车业务。"
        self.a = report_pdf(self.folder / "a.pdf", explanation=self.text)
        self.b = report_pdf(self.folder / "b.pdf", company=CHANGAN)
        self.bad = report(self.folder / "x.pdf", "缺少元数据")

    def test_atomic_publish_cache_duplicate_and_cli(self):
        before = (self.kb.root / "current.json").read_bytes()
        failed = self.kb.add_batch([self.a, self.bad])
        self.assertEqual(failed["status"], "failed", failed)
        self.assertEqual((self.kb.root / "current.json").read_bytes(), before)
        self.assertEqual(len(list((self.kb.root / "snapshots").iterdir())), 1)
        result = subprocess.run([sys.executable, "scripts/retrieval/manage_kb.py", "--kb-root", str(self.kb.root),
                                 "add-batch", str(self.folder), str(self.a), "--skip-invalid", "--json"],
                                cwd=ROOT, capture_output=True, text=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        job = json.loads(result.stdout)
        self.assertEqual(job["status"], "published")
        self.assertEqual([r["status"] for r in job["results"]],
                         ["parsed", "parsed", "skipped_invalid", "skipped_duplicate"])
        self.assertEqual(job["stats"]["parse_cache_hits"], 1)
        self.assertEqual(len(list((self.kb.root / "snapshots").iterdir())), 2)
        counts = verify_snapshot_consistency(self.kb.root / "snapshots" / job["kb_version_id"])
        self.assertEqual(counts["doc_count"], 2)
        self.assertEqual(counts["vector_backend"], "qdrant")
        self.assertGreater(counts["financial_facts"]["verified"], 0)
        self.assertEqual(self.kb.add_batch([self.b])["status"], "noop_duplicate")
        another = self.kb.add_batch([report_pdf(self.root / "new.pdf", year=2025)])
        self.assertEqual(another["stats"]["reused_snapshot_vectors"], counts["chunk_count"])
        self.assertEqual(another["stats"]["embedded_chunks"] + another["stats"]["cached_chunks"],
                         verify_snapshot_consistency(self.kb.root / "snapshots" / another["kb_version_id"])["chunk_count"]
                         - counts["chunk_count"])

    def test_narrative_hybrid_prose(self):
        job = self.kb.add_batch([self.a, self.b])
        path = self.kb.root / "snapshots" / job["kb_version_id"]
        engine = RoutedRetriever(RoutedRetrieverConfig(index_dir=str(path), retrieval_mode="hybrid"))
        try:
            for query, quota in [("比亚迪的业务范围是什么？", 1), ("比亚迪主营业务营业收入是多少？", 2)]:
                result = run_evidence_query(engine, query, index_identity=read_index_identity(self.kb.root))
                trace = result["record"]["retrieval_trace"]
                self.assertEqual(trace["table_quotas"], [quota])
                self.assertTrue(trace["dual_channel_enabled"])
                self.assertEqual(trace["route_config"]["table_channel_top_k"], quota)
                self.assertEqual(engine.route_config.table_channel_top_k, 2)
                if quota == 1:
                    self.assertIn(self.text, result["formatted"].text)
                    self.assertIn("principal activities", trace["expanded_bm25_query"])
            for word in ["業務範圍", "Principal Activities", "商业模式", "核心競爭力", "risk factors"]:
                self.assertTrue(pure_narrative(word))
                self.assertNotEqual(expand_bm25_query(word), word)
        finally:
            engine.close()

    def test_batch_api_replay_and_upload_focus(self):
        app = create_app(index_dir=self.kb.root, session_db=self.root / "sessions.sqlite",
                         ops_db=self.root / "ops.sqlite", feedback_dir=self.root / "feedback",
                         api_token="test-secret", execution_mode="thread")
        with TestClient(app) as client:
            url = "/v1/kb/documents/batch"
            self.assertEqual(client.post(url).status_code, 401)
            client.headers["Authorization"] = "Bearer test-secret"
            sid = client.post("/v1/sessions").json()["session_id"]
            body = {"files": [("files", (p.name, p.read_bytes())) for p in (self.a, self.bad)],
                    "data": {"session_id": sid, "skip_invalid": "true",
                             "manifest": json.dumps({"a.pdf": {"aliases_override": ["汽车甲"]}})},
                    "headers": {"Idempotency-Key": "batch-one"}}
            response = client.post(url, **body)
            self.assertEqual(response.status_code, 202, response.text)
            self.assertEqual(client.post(url, **body).json(), response.json())
            for _ in range(150):
                job = client.get("/v1/kb/jobs/"+response.json()["job_id"]).json()
                if job["status"] in {"published", "failed"}:
                    break
                time.sleep(.05)
            self.assertEqual(job["status"], "published", job)
            self.assertEqual(self.kb.status()["documents"][0]["aliases"], ["汽车甲"])
            self.assertIsNone(self.kb.upload_focus("other", job["kb_version_id"]))
            result = client.post("/v1/qa", json={"session_id": sid, "question": "这份财报的业务范围是什么？",
                                                 "dry_run": True, "retrieval_mode": "bm25"}).json()
            self.assertIn("比亚迪", result["session_rewrite"]["standalone_query"])
            self.assertIn("upload_doc_id", result["memory_applied"]["constraints_applied"])
