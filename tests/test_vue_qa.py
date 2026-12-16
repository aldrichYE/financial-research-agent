"""Vue chat contracts on the real API and a small offline knowledge base."""
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from fastapi.testclient import TestClient
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from financial_report_rag.service.api import create_app
from financial_report_rag.service.session_store import SessionConflict, SessionStore
from financial_report_rag.service.query_contextualizer import contextualize_query
from test_stage13_service_and_sessions import FixtureModel, QUERY, make_pdf, read_events


class VueChatTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.db = self.path / "sessions.sqlite"

    def test_migration_and_rename_before_first_turn(self):
        with sqlite3.connect(self.db) as db:
            db.execute("CREATE TABLE sessions(session_id TEXT PRIMARY KEY, title TEXT, created_at TEXT)")
            db.execute("INSERT INTO sessions VALUES ('old','原有名称','2025')")
        store = SessionStore(self.db)
        with sqlite3.connect(self.db) as db:
            # The previous release inserts three positional columns on rollback.
            db.execute("INSERT INTO sessions VALUES ('legacy','旧入口','2025')")
        store.append_turn("old", original_query="问题")
        self.assertEqual(store.update_title("old")["title"], "原有名称")
        sid = store.create_session()["session_id"]
        store.update_title(sid, "新会话")
        store.append_turn(sid, expected_latest=None, original_query="首次提问")
        with self.assertRaises(SessionConflict):
            store.append_turn(sid, expected_latest=None, original_query="并发提问")
        self.assertEqual(SessionStore(self.db).update_title(sid)["title"], "新会话")

    def test_stream_history_title_and_bound_evidence(self):
        kb = KnowledgeBase(self.path / "kb")
        kb.init(vector_backend="faiss", embedding="deterministic")
        version = kb.add(make_pdf(self.path / "byd_2024.pdf"), filing_date="2025-04-01")["kb_version_id"]
        app = create_app(index_dir=kb.root, session_db=self.db, client_factory=FixtureModel,
                         feedback_dir=self.path / "feedback", trace_dir=self.path / "traces",
                         api_token="test-credential")
        with TestClient(app) as client:
            headers = {"Authorization": "Bearer test-credential"}
            sid = client.post("/v1/sessions", headers=headers).json()["session_id"]
            root = f"/v1/sessions/{sid}"
            events = read_events(client.post("/v1/qa/stream", headers=headers,
                                              json={"session_id": sid, "question": QUERY,
                                                    "expected_latest_turn_id": None}).text)
            final = dict(events)["final"]
            self.assertEqual(final["status"], "answered")
            stale = {"session_id": sid, "question": "那上一年呢？", "expected_latest_turn_id": None}
            conflict = read_events(client.post("/v1/qa/stream", headers=headers, json=stale).text)
            self.assertEqual(dict(conflict)["error"]["error_code"], "session_conflict")
            self.assertNotIn("final", dict(conflict))
            self.assertEqual(client.post("/v1/qa", headers=headers, json=stale).status_code, 409)
            session = client.get(root, headers=headers).json()
            self.assertEqual(len(session["turns"]), 1)
            self.assertEqual(session["title"], QUERY.rstrip("？"))
            for field in ("turn_id", "facts", "analysis", "missing", "calculations", "pipeline_trace_summary",
                          "references", "follow_up_suggestions"):
                self.assertEqual(session["turns"][0][field], final[field], field)
            self.assertNotIn("trace_path", session["turns"][0])
            url = root + "/title"
            self.assertEqual(client.put(url, json={"auto": True}).status_code, 401)
            for bad in ({}, {"title": "  "}, {"auto": True, "title": "标题"}, {"title": "test-credential"}):
                self.assertEqual(client.put(url, headers=headers, json=bad).status_code, 422)
            for payload in ({"title": "手动命名"}, {"auto": True}):
                self.assertEqual(client.put(url, headers=headers, json=payload).json()["title"], "手动命名")
            self.assertEqual(client.get("/v1/sessions", headers=headers).json()[0]["title"], "手动命名")
            self.assertEqual(client.get(root, headers=headers).json()["title"], "手动命名")
            ref = final["references"][0]
            params = {k: ref[k] for k in ("ref_id", "chunk_id")}
            url = root + f"/turns/{final['turn_id']}/evidence"
            self.assertEqual(client.get(url, params=params).status_code, 401)
            for path, args in ((url.replace(sid, str(uuid4())), params), (url, {**params, "ref_id": "资料99"}),
                               (url, {**params, "chunk_id": "unselected"})):
                self.assertEqual(client.get(path, headers=headers, params=args).status_code, 404)
            kb.add(make_pdf(self.path / "byd_2023.pdf", 2023, 80), filing_date="2024-04-01")
            evidence = client.get(url, headers=headers, params=params).json()
            self.assertEqual(evidence["kb_version_id"], version, evidence)
            self.assertIn("营业收入", evidence["text"])
            self.assertNotIn(str(self.path), str(evidence))
            pinned = create_app(index_dir=kb.root / "snapshots" / version, session_db=self.db,
                                api_token="test-credential", feedback_dir=self.path / "pinned-feedback")
            with TestClient(pinned) as direct:
                self.assertEqual(direct.get(url, headers=headers, params=params).json(), evidence)
            store = SessionStore(self.db)
            for changes in ({"kb_version_id": "kb_v9999_deadbeef0000"},
                            {"references": [{**ref, "doc_id": "other"}]}, {"references": [ref, ref]},
                            {"status": "not_found"}, {"references": [{**ref, "pages": [100]}]}):
                record = {**final, **changes}
                record.pop("session_id", None)
                row = store.append_turn(sid, **record)
                path = url.replace(final["turn_id"], row["turn_id"])
                self.assertEqual(client.get(path, headers=headers, params=params).status_code, 404)

    def test_year_and_reason_are_scoped_to_one_previous_question(self):
        previous = [{"turn_id": "first", "status": "answered", "original_query": QUERY}]
        result = contextualize_query("那上一年呢？", previous)
        self.assertEqual(result["resolved_slots"]["year"], ["2023年"])
        self.assertIn("营业收入", result["standalone_query"])
        self.assertEqual(result["history_turns_used"], ["first"])
        reason = "为什么经营现金流下降了？"
        self.assertIn("比亚迪", contextualize_query(reason, previous)["standalone_query"])
        previous[0]["original_query"] = "比亚迪2024年和2025年合并营业收入分别是多少元？"
        for query in ("那上一年呢？", reason, "为什么它的经营现金流下降了？",
                      "它为什么经营现金流同比下降了？", "经营现金流下降的原因是什么？"):
            self.assertTrue(contextualize_query(query, previous)["needs_scope"])
        self.assertFalse(contextualize_query("那上一年呢？", [])["rewritten"])
        self.assertTrue(contextualize_query("那上一年呢？", [])["needs_scope"])
        self.assertFalse(contextualize_query("为什么其他公司经营现金流下降了？", previous)["rewritten"])

    def test_previous_year_does_not_turn_a_qualified_question_into_a_total(self):
        for query in ("比亚迪2024年合并营业收入同比增长多少？", "比亚迪2024年净利润率是多少？",
                      "比亚迪2024年中报营业收入是多少？", "比亚迪2024年汽车业务营业收入是多少？",
                      "比亚迪2024年经营现金流为什么下降？"):
            with self.subTest(query=query):
                previous = [{"turn_id": "t", "status": "answered", "original_query": query}]
                result = contextualize_query("那上一年呢？", previous)
                self.assertTrue(result["needs_scope"])
                self.assertFalse(result["rewritten"])
        prior = [{"status": "answered", "original_query": "比亚迪2024年合并营业收入是多少元？"}]
        self.assertIn("2023年", contextualize_query("那上一年呢 合并口径？", prior)["standalone_query"])
