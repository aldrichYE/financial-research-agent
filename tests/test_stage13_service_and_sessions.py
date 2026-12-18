"""Stage-13 contract tests against the official offline answer and KB paths."""
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import pymupdf
from streamlit.testing.v1 import AppTest

from financial_report_rag.ingestion import kb_lifecycle
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from financial_report_rag.pipeline_trace import current_trace_stages
from financial_report_rag.service.api import create_app
from financial_report_rag.service.query_contextualizer import contextualize_query
from financial_report_rag.service.retriever_pool import RetrieverPool
from financial_report_rag.service.session_store import SessionConflict, SessionStore

ROOT = Path(__file__).resolve().parents[1]
COMPANY = "比亚迪股份有限公司"
QUERY = "比亚迪2024年营业收入是多少？"


def make_pdf(path, year=2024, amount=120, company=COMPANY):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((50, 80), f"{company} {year}年年度报告", fontname="china-s", fontsize=12)
        page.insert_text((50, 130), f"营业收入为{amount}元。", fontname="china-s", fontsize=12)
        doc.save(path)
    return path


class FixtureModel:
    """Only quote content observed in the official prompt."""
    config = SimpleNamespace(model="offline-fixture")

    def __init__(self, invalid=False):
        self.prompts = []
        self.invalid = invalid

    def generate_response(self, messages, **kwargs):
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        amount = re.search(r"营业收入为(\d+)元。", prompt)[1]
        year = re.search(r"来源报告期：(20\d{2})", prompt)[1]
        verified = {"label": "营业收入", "company": COMPANY, "period": f"{year}年", "scope": "",
                    "unit": "元", "ref": 1, "value": amount, "quote": f"营业收入为{amount}元。"}
        facts = [verified]
        if self.invalid:
            facts += [{**verified, "label": "NEVER_STREAM_UNVERIFIED_DRAFT", "value": "99999", "quote": "伪造引文"}]
        body = {"status": "answered", "facts": facts, "analysis": [], "calculations": [], "missing": []}
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=12, completion_tokens=6, total_tokens=18),
                               choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(
                                   content=json.dumps(body, ensure_ascii=False)))])


def read_events(encoded):
    events = []
    for block in encoded.strip().split("\n\n"):
        if block.startswith("event: "):
            event, data = block.split("\n", 1)
            events.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


class ServiceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.pdf = make_pdf(self.path / "byd_2024.pdf")
        self.prev = make_pdf(self.path / "byd_2023.pdf", 2023, 95)
        self.model = FixtureModel()

    def start_kb(self, backend="qdrant", *, prior=False):
        kb = KnowledgeBase(self.path / backend)
        first = kb.init(vector_backend=backend, embedding="deterministic")
        self.assertEqual(first["status"], "published", first)
        initial = kb.add(self.pdf, filing_date="2025-04-01")
        self.assertEqual(initial["status"], "published", initial)
        if prior:
            before = kb.add(self.prev, filing_date="2024-04-01")
            self.assertEqual(before["status"], "published", before)
            initial = before
        return kb, initial["kb_version_id"]

    def app(self, kb, **settings):
        return create_app(index_dir=kb.root, session_db=self.path / "sessions.sqlite",
                          feedback_dir=self.path / "feedback", trace_dir=self.path / "traces",
                          client_factory=lambda: self.model, **settings)

    def test_ready_and_pool_reuses_actual_local_disk_reader(self):
        kb, version = self.start_kb()
        pool = RetrieverPool()
        app = self.app(kb, pool=pool)
        from financial_report_rag.retrieval import routed_retriever
        with patch.object(routed_retriever, "open_vector_store", wraps=routed_retriever.open_vector_store) as load, \
             TestClient(app) as client:
            self.assertEqual(client.get("/healthz").status_code, 200)
            ready = client.get("/readyz").json()
            self.assertEqual((ready["kb_version_id"], ready["vector_backend"]), (version, "qdrant"))
            for mode in ("dense", "bm25", "hybrid"):
                answer = client.post("/v1/qa", json={"question": QUERY, "retrieval_mode": mode, "dry_run": True})
                self.assertEqual(answer.status_code, 200, answer.text)
                self.assertEqual(answer.json()["retrieval_mode_actual"], mode, answer.text)
            self.assertEqual(load.call_count, 1)
            self.assertEqual(pool.stats()["hits"], 3)
        self.assertEqual(pool.stats()["cached_handles"], 0)

    def test_evicted_qdrant_reader_remains_open_until_lease_exits(self):
        kb, version = self.start_kb()
        pool = RetrieverPool(max_size=1)
        with pool.acquire(kb.root) as (old, identity):
            with old.routing_options(retrieval_mode="dense"):
                old.retrieve(QUERY)
            scratch = Path(old.vector_store._scratch.name)
            newer = kb.add(self.prev)
            self.assertEqual(newer["status"], "published")
            with pool.acquire(kb.root) as (new, next_identity):
                self.assertEqual(identity["kb_version_id"], version)
                self.assertEqual(next_identity["kb_version_id"], newer["kb_version_id"])
                self.assertIsNot(old, new)
                self.assertTrue(scratch.is_dir())
                self.assertEqual(pool.stats()["active_leases"], 2)
                pool.close_all()
                self.assertTrue(scratch.is_dir())
                self.assertIsNotNone(old.vector_store)
        self.assertFalse(scratch.exists())
        self.assertEqual(pool.stats()["active_leases"], 0)

    def test_sync_sse_signatures_and_unverified_draft_exclusion_both_backends(self):
        self.model.invalid = True
        for backend in ("faiss", "qdrant"):
            with self.subTest(backend=backend):
                kb, version = self.start_kb(backend)
                with TestClient(self.app(kb)) as client:
                    payload = {"question": QUERY, "retrieval_mode": "dense"}
                    sync = client.post("/v1/qa", json=payload).json()
                    stream = client.post("/v1/qa/stream", json=payload)
                self.assertEqual(sync["status"], "partial", sync)
                self.assertIn("text/event-stream", stream.headers["content-type"])
                events = read_events(stream.text)
                self.assertEqual([value["stage"] for name, value in events if name == "stage"],
                                 ["prepare", "rewrite", "retrieval", "rerank", "answer", "agent"])
                self.assertEqual([name for name, _ in events[-2:]], ["final", "done"])
                final = events[-2][1]
                for response in (sync, final):
                    self.assertEqual(response["execution_trace"]["answer_status"], "partial")
                    self.assertEqual(response["execution_trace"]["verification_status"], "failed")
                for field in ("status", "answer", "references", "kb_version_id"):
                    self.assertEqual(sync[field], final[field])
                self.assertEqual(final["kb_version_id"], version)
                self.assertEqual("".join(data["text"] for name, data in events if name == "delta"), final["verified_answer"])
                for marker in ("NEVER_STREAM_UNVERIFIED_DRAFT", "99999", "伪造引文", "raw_response"):
                    self.assertNotIn(marker, stream.text)
                    self.assertNotIn(marker, json.dumps(sync, ensure_ascii=False))

    def test_persistent_followup_changes_year_and_does_not_reuse_answer(self):
        kb, version = self.start_kb(prior=True)
        with TestClient(self.app(kb)) as client:
            session = client.post("/v1/sessions", json={"title": "跨年"}).json()
            session_id = session["session_id"]
            first = client.post("/v1/qa", json={"question": QUERY, "session_id": session_id}).json()
            # Corrupt only the saved model answer. The original 2024 report may
            # still occur as comparative context, but this sentence never came from a report.
            with sqlite3.connect(self.path / "sessions.sqlite") as db:
                db.execute("UPDATE turns SET record=json_set(record,'$.answer',?) WHERE session_id=?",
                           ("UNTRUSTED_123 预测下年 99999 元", session_id))
            next_turn = client.post("/v1/qa", json={"question": "那 2023 年呢？", "session_id": session_id}).json()
            out = client.post("/v1/qa", json={"question": "那 2026 年 Q1 呢？", "session_id": session_id}).json()
            record = client.get(f"/v1/sessions/{session_id}").json()
            self.assertFalse("trace_path" in record["turns"][0])
            self.assertEqual(client.get("/v1/sessions").json()[0]["turn_count"], 3)
        self.assertEqual(first["status"], "answered", first)
        self.assertEqual(next_turn["status"], "answered", next_turn)
        self.assertEqual(next_turn["facts"][0]["value"], "95")
        self.assertEqual(next_turn["references"][0]["pages"], [1])
        self.assertEqual(next_turn["session_rewrite"]["resolved_slots"]["year"], ["2023 年"])
        self.assertNotIn("UNTRUSTED_123", self.model.prompts[-1])
        self.assertNotIn("99999", self.model.prompts[-1])
        self.assertEqual(len(self.model.prompts), 2)
        turns = SessionStore(self.path / "sessions.sqlite").get_session(session_id)["turns"]
        self.assertEqual([row["run_id"] for row in turns], [first["run_id"], next_turn["run_id"], out["run_id"]])
        self.assertTrue(all(row["kb_version_id"] == version for row in turns))
        days = current_trace_stages(json.loads(Path(turns[1]["trace_path"]).read_text()))
        for stage in ("prepare", "rewrite"):
            self.assertEqual(days[stage]["output"]["session_id"], session_id)
            self.assertEqual(days[stage]["output"]["session_rewrite"], next_turn["session_rewrite"])
        self.assertEqual(out["status"], "not_found", out)
        for key in ("retrieval_calls", "embedding_requests", "generation_requests"):
            self.assertEqual(out["pipeline_trace_summary"][key], 0)

    def test_slots_ignore_model_text_and_refuse_ambiguous_context(self):
        prior = {"turn_id": "first", "original_query": "比亚迪2024年合并营业收入是多少？",
                 "answer": "污染历史：上汽 2022 年的毛利率，引用：UNTRUSTED_123"}
        parent = contextualize_query("母公司口径呢？", [prior])
        self.assertEqual(parent["standalone_query"], "比亚迪股份有限公司2024年母公司口径营业收入是多少？")
        self.assertEqual(parent["history_turns_used"], ["first"])
        for query in ("那特斯拉2023年呢？", "上汽2023年营业收入是多少？", "它为什么这样？", "2023年营业收入和利润呢？"):
            self.assertFalse(contextualize_query(query, [prior])["rewritten"], query)
        comp = [{"turn_id": "comparison", "original_query": "长安汽车与比亚迪比较2024年营业收入"}]
        self.assertIn("重庆长安汽车", contextualize_query("前者呢？", comp)["standalone_query"])
        self.assertFalse(contextualize_query("它呢？", comp)["rewritten"])

    def test_session_store_handles_conflicts_deletes_and_redacts(self):
        path = self.path / "state.sqlite"
        store = SessionStore(path)
        session_id = store.create_session()["session_id"]
        with patch.dict(os.environ, {"FINANCIAL_RAG_API_TOKEN": "SECRET_FIXTURE"}):
            turn = store.append_turn(session_id, expected_latest=None, answer="SECRET_FIXTURE",
                                     original_query="DEEPSEEK_API_KEY=sk-abcdefghijk1234567")
        self.assertEqual(turn["answer"], "[REDACTED]")
        self.assertNotIn("sk-", turn["original_query"])
        with self.assertRaises(SessionConflict):
            store.append_turn(session_id, expected_latest=None, original_query="late")
        self.assertTrue(store.delete_session(session_id))
        self.assertIsNone(SessionStore(path).get_session(session_id))

    def wait_job(self, client, job_id, desired):
        deadline = time.monotonic() + 8
        seen = []
        while time.monotonic() < deadline:
            status = client.get(f"/v1/kb/jobs/{job_id}").json()
            seen.append(status["status"])
            if status["status"] == desired:
                return status
            time.sleep(0.02)
        self.fail(f"{desired} not observed; {seen}")

    def test_async_kb_pending_old_read_publish_duplicate_and_resume(self):
        kb, original = self.start_kb()
        staged, go = Event(), Event()
        verify = kb_lifecycle.verify_snapshot_consistency

        def delay(path):
            staged.set()
            if not go.wait(8):
                raise TimeoutError("test missed release")
            return verify(path)

        with TestClient(self.app(kb, execution_mode="thread")) as client:
            with patch.object(kb_lifecycle, "verify_snapshot_consistency", delay):
                upload = client.post("/v1/kb/documents", files={"file": ("byd_2023.pdf", self.prev.read_bytes())})
                self.assertEqual(upload.status_code, 202, upload.text)
                job = upload.json()["job_id"]
                try:
                    self.assertTrue(staged.wait(8))
                    self.wait_job(client, job, "verifying")
                    old = client.post("/v1/qa", json={"question": QUERY, "dry_run": True}).json()
                    self.assertEqual(old["kb_version_id"], original)
                finally:
                    go.set()
                published = self.wait_job(client, job, "published")
            new = client.post("/v1/qa", json={"question": QUERY, "dry_run": True}).json()
            self.assertEqual(new["kb_version_id"], published["kb_version_id"])
            self.assertNotEqual(new["kb_version_id"], original)
            duplicate = client.post("/v1/kb/documents", files={"file": ("copy.pdf", self.prev.read_bytes())})
            self.wait_job(client, duplicate.json()["job_id"], "noop_duplicate")
            extra = make_pdf(self.path / "changan.pdf", company="重庆长安汽车股份有限公司")
            with patch.object(kb_lifecycle, "verify_snapshot_consistency", side_effect=RuntimeError("fault")):
                failed = client.post("/v1/kb/documents", files={"file": ("another.pdf", extra.read_bytes())})
                failed_id = failed.json()["job_id"]
                self.wait_job(client, failed_id, "failed")
            resumed = client.post(f"/v1/kb/jobs/{failed_id}/resume")
            self.assertEqual(resumed.status_code, 202, resumed.text)
            receipt = self.wait_job(client, failed_id, "published")
            self.assertEqual(receipt["stats"]["parse_cache_hits"], 1)
            removed = client.post("/v1/kb/deprecate", json={"doc_id": receipt["doc_id"], "reason": "testing"})
            self.wait_job(client, removed.json()["job_id"], "published")
            rolled = client.post("/v1/kb/rollback", json={"kb_version_id": original})
            self.assertEqual(self.wait_job(client, rolled.json()["job_id"], "published")["kb_version_id"], original)
            self.assertEqual(client.get("/v1/kb/status").json()["current"]["kb_version_id"], original)

    def test_auth_limit_feedback_request_id_and_sanitized_validation(self):
        kb, _ = self.start_kb("faiss")
        with TestClient(self.app(kb, api_token="service_test_token", rate_limit_per_minute=4)) as client:
            self.assertEqual(client.get("/healthz").status_code, 200)
            self.assertEqual(client.get("/v1/sessions").status_code, 401)
            self.assertEqual(client.get("/v1/sessions", headers={"Authorization": "Bearer wrong"}).status_code, 401)
            headers = {"Authorization": "Bearer service_test_token", "X-Request-ID": "test-req-1"}
            qa = client.post("/v1/qa", headers=headers, json={"question": QUERY, "dry_run": True})
            self.assertEqual(qa.status_code, 200, qa.text)
            self.assertEqual(qa.headers["X-Request-ID"], "test-req-1")
            invalid = client.post("/v1/qa", headers=headers, json={"question": "/private/secret", "dry_run": "secret"})
            self.assertEqual(invalid.status_code, 422)
            self.assertEqual(set(invalid.json()), {"error_code", "message", "request_id"})
            self.assertNotIn("/private", invalid.text)
            feedback = client.post("/v1/feedback", headers=headers, json={"run_id": qa.json()["run_id"],
                                  "rating": "positive", "category": "wrong_answer"})
            self.assertEqual(feedback.status_code, 201, feedback.text)
            self.assertEqual(feedback.json()["run_id"], qa.json()["run_id"])
            self.assertEqual(client.get("/v1/kb/versions", headers=headers).status_code, 200)
            blocked = client.get("/v1/kb/versions", headers=headers)
            self.assertEqual(blocked.status_code, 429)
            self.assertGreater(int(blocked.headers["Retry-After"]), 0)
        env = {key: value for key, value in os.environ.items() if key != "FINANCIAL_RAG_API_TOKEN"}
        process = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/service/run_api.py"), "--host", "0.0.0.0"],
                                 capture_output=True, text=True, env=env, timeout=10)
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("FINANCIAL_RAG_API_TOKEN", process.stderr)

    def test_upload_is_bounded_and_invalid_name_is_rejected(self):
        kb, _ = self.start_kb()
        with TestClient(self.app(kb, max_upload_bytes=1000)) as client:
            url = "/v1/kb/documents"
            for name, payload, code in [("../bad.pdf", b"%PDF- harmless", 422),
                                        ("bad.pdf", b"not a PDF", 422),
                                        ("large.pdf", b"%PDF-" + b"x" * 1100, 413),
                                        ("big-body.pdf", b"%PDF-" + b"x" * 70000, 413)]:
                with self.subTest(name=name):
                    response = client.post(url, files={"file": (name, io.BytesIO(payload), "application/pdf")})
                    self.assertEqual(response.status_code, code, response.text)
                    self.assertIn("request_id", response.json())

    def test_streamlit_local_conversation_shows_two_turns_and_rewrite(self):
        kb, _ = self.start_kb("faiss", prior=True)
        with patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": str(kb.root),
                                     "FINANCIAL_RAG_SESSION_DB": str(self.path / "ui.sqlite"),
                                     "FINANCIAL_RAG_QUERY_LOG_DIR": str(self.path / "ui-traces")}):
            app = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=30).run()
            app.button(key="new_session").click().run()
            self.assertFalse(app.exception)
            query = next(item for item in app.text_area if item.label == "问题")
            query.set_value(QUERY)
            app.button(key="run_answer").click().run()
            next(item for item in app.text_area if item.label == "问题").set_value("那 2023 年呢？")
            app.button(key="run_answer").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("原始追问 → 独立查询" in row.value and "2023" in row.value for row in app.caption))
            session = SessionStore(self.path / "ui.sqlite").list_sessions()[0]
            self.assertEqual(session["turn_count"], 2)
            app.button(key="clear_session").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(SessionStore(self.path / "ui.sqlite").list_sessions())

    def test_streamlit_api_transport_reuses_the_http_contract(self):
        kb, version = self.start_kb("faiss", prior=True)
        with TestClient(self.app(kb)) as server:
            class HTTPBridge:
                def __init__(self, **options):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *_):
                    pass

                def request(self, method, url, **options):
                    self.assert_origin(url)
                    return server.request(method, url.removeprefix("http://127.0.0.1:8999"), **options)

                @staticmethod
                def assert_origin(url):
                    if not url.startswith("http://127.0.0.1:8999/"):
                        raise AssertionError("unexpected API destination")

            with patch.dict(os.environ, {"FINANCIAL_RAG_API_URL": "http://127.0.0.1:8999",
                                         "FINANCIAL_RAG_SESSION_DB": str(self.path / "local.sqlite")}), \
                 patch("httpx.Client", HTTPBridge):
                ui = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=30).run()
                ui.selectbox(key="qa_transport").select("FastAPI 服务").run()
                ui.button(key="new_session").click().run()
                next(item for item in ui.text_area if item.label == "问题").set_value(QUERY)
                ui.button(key="run_answer").click().run()
                next(item for item in ui.text_area if item.label == "问题").set_value("2023 年呢？")
                ui.button(key="run_answer").click().run()
                self.assertFalse(ui.exception)
                self.assertTrue(any("独立查询" in cap.value and "2023" in cap.value for cap in ui.caption))
                self.assertTrue(any(version in cap.value for cap in ui.caption))
            self.assertEqual(server.get("/v1/sessions").json()[0]["turn_count"], 2)
            self.assertFalse((self.path / "local.sqlite").exists())


if __name__ == "__main__":
    unittest.main()
