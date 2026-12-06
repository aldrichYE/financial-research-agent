"""Financial memory behavior through the real answer, persistence and transport paths."""
from contextlib import closing
from pathlib import Path
import json
import os
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
import pymupdf
from streamlit.testing.v1 import AppTest

from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from financial_report_rag.ingestion.kb_maintenance import backup_kb, restore_kb
from financial_report_rag.pipeline_trace import PIPELINE_STAGES, current_trace_stages
from financial_report_rag.service.api import create_app
from financial_report_rag.service.memory_store import ProfileMemoryStore, SessionWorkingMemory
from financial_report_rag.service.session_store import SessionStore
from scripts.evaluation.replay_trace import replay
from test_v40_m1_fact_layer import BYD, CHANGAN, SAIC, report_pdf


ROOT = Path(__file__).resolve().parents[1]
TOKEN = "v41-fixture-token"
BYD_QUERY = "比亚迪2024年营收是多少？"
PRIOR_QUERY = "比亚迪2024年营业收入是多少？"
SECRET = "untrusted_previous_draft_829100987"
WATCH = "比较我关注的公司2024年营收"


def issuer_pdf(root, name, company, consolidated, parent):
    source = report_pdf(root / (name + "-base.pdf"), company=company, revenue=consolidated, previous="800000000")
    result = root / (name + ".pdf")
    with pymupdf.open(source) as pdf:
        page = pdf.new_page()
        for x, y, text in [(58, 94, f"{company} 2024年年度报告"), (58, 120, "母公司利润表"),
                           (58, 145, "单位：人民币元")]:
            page.insert_text((x, y), text, fontname="china-s", fontsize=11)
        xs, y, h = (58, 286, 428, 570), 167, 26
        rows = [("项目", "2024年度", "2023年度"), ("营业收入", parent, "300000000"),
                ("营业成本", "100000000", "110000000")]
        for x in xs:
            page.draw_line((x, y), (x, y + len(rows) * h))
        for i in range(len(rows) + 1):
            page.draw_line((xs[0], y + i * h), (xs[-1], y + i * h))
        for i, cols in enumerate(rows):
            for x, value in zip(xs, cols):
                page.insert_text((x + 8, y + i * h + 17), value, fontname="china-s", fontsize=10)
        pdf.save(result)
    return result


def final_event(response):
    for event in response.text.split("\n\n"):
        if event.startswith("event: final\n"):
            return json.loads(event.split("\ndata: ", 1)[1])
    raise AssertionError(response.text[:400])


class MemoryContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory(prefix="v41-fixtures-")
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name).resolve()
        cls.kb = KnowledgeBase(cls.root / "baseline")
        first = cls.kb.init(vector_backend="bm25")
        if first["status"] != "published":
            raise AssertionError(first)
        cls.docs = {}
        for key, company, normal, parent in (("byd", BYD, "900000000", "400000000"),
                                             ("changan", CHANGAN, "1200000000", "600000000"),
                                             ("saic", SAIC, "1900000000", "800000000")):
            pdf = issuer_pdf(cls.root, key, company, normal, parent)
            receipt = cls.kb.add(pdf, filing_date="2025-04-01")
            if receipt["status"] != "published":
                raise AssertionError(receipt)
            cls.docs[company] = receipt["doc_id"]

    def setUp(self):
        temp = TemporaryDirectory(prefix="v41-memory-")
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name).resolve()
        self.session_path = self.work / "sessions.sqlite"
        self.memory_path = self.work / "memory.sqlite"
        self.auth = {"Authorization": f"Bearer {TOKEN}"}
        self.no_model = Mock(side_effect=AssertionError("offline tests cannot open a model client"))

    def client(self, kb=None, *, token=TOKEN, limit=0):
        service = create_app(index_dir=(kb or self.kb).root, session_db=self.session_path, memory_db=self.memory_path,
                             ops_db=self.work / "ops.sqlite", feedback_dir=self.work / "feedback",
                             api_token=token, client_factory=self.no_model, rate_limit_per_minute=limit)
        return TestClient(service, headers=self.auth if token else {})

    def session(self, client):
        response = client.post("/v1/sessions", json={"title": "研究"})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["session_id"]

    def qa(self, client, question, **options):
        response = client.post("/v1/qa", json={"question": question, "retrieval_mode": "bm25", **options})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def set_profile(self, client, profile_id, **data):
        response = client.put(f"/v1/memory/profiles/{profile_id}", json=data)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def board(self, client, sid, **params):
        response = client.get(f"/v1/sessions/{sid}/working-memory", params=params)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def recap(self, client, sid, **params):
        response = client.post(f"/v1/sessions/{sid}/recap", json=params)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def constraints(self, client, sid, **data):
        response = client.put(f"/v1/sessions/{sid}/constraints", json=data)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_stateless_reads_no_memory_even_with_session_and_profile_ids(self):
        with self.client() as client:
            sid = self.session(client)
            self.set_profile(client, "research-A", watchlist_companies=[SAIC], default_statement_scope="parent")
            self.constraints(client, sid, statement_scope="parent")
            with patch.object(SessionStore, "get_session", side_effect=AssertionError("history read")), \
                    patch.object(SessionWorkingMemory, "get", side_effect=AssertionError("board read")), \
                    patch.object(ProfileMemoryStore, "get_profile", side_effect=AssertionError("profile read")):
                answer = self.qa(client, BYD_QUERY, context_mode="stateless", session_id=sid, profile_id="research-A")
            self.assertEqual(answer["context_mode"], "stateless")
            self.assertEqual(answer["facts"][0]["value"], "900000000")
            self.assertIsNone(answer.get("profile_id"))
            self.assertFalse(answer["memory_applied"]["constraints_applied"])
            self.assertFalse(answer["memory_applied"]["profile_fields_applied"])
            self.assertFalse(client.get(f"/v1/sessions/{sid}").json()["turns"])
            self.assertFalse(self.board(client, sid)["pinned_findings"])
        self.no_model.assert_not_called()

    def test_five_turns_keep_durable_scope_and_explicit_scope_wins(self):
        with self.client() as client:
            sid = self.session(client)
            command = self.qa(client, "后面都按母公司口径看", session_id=sid)
            self.assertEqual(command["pipeline_trace_summary"]["retrieval_calls"], 0)
            self.assertEqual(self.board(client, sid)["session_constraints"]["statement_scope"], "parent")
            for i in range(5):
                with self.subTest(turn=i):
                    row = self.qa(client, BYD_QUERY, session_id=sid)
                    self.assertEqual(row["context_mode"], "session_working")
                    self.assertEqual(row["facts"][0]["scope"], "母公司")
                    self.assertEqual(row["facts"][0]["value"], "400000000")
            now = self.qa(client, "比亚迪2024年合并口径营业收入是多少？", session_id=sid)
            self.assertEqual(now["facts"][0]["value"], "900000000")
            self.assertEqual(self.board(client, sid)["session_constraints"]["statement_scope"], "parent")
            restored = self.qa(client, BYD_QUERY, session_id=sid)
            self.assertEqual(restored["facts"][0]["value"], "400000000")
            self.qa(client, "取消口径限制", session_id=sid)
            self.assertFalse(self.board(client, sid)["session_constraints"].get("statement_scope"))
        self.no_model.assert_not_called()

    def test_profile_watchlist_and_full_priority_chain(self):
        with self.client() as client:
            self.set_profile(client, "research-A", watchlist_companies=[BYD, CHANGAN],
                             default_statement_scope="parent", default_display_unit="yi_yuan",
                             default_metrics=["revenue"], explicit_notes=["提示文字仅用于展示"])
            self.set_profile(client, "research-B", watchlist_companies=[SAIC], default_statement_scope="consolidated")
            options = {"context_mode": "profile_memory", "profile_id": "research-A"}
            pair = self.qa(client, WATCH, **options)
            self.assertEqual({fact["company"] for fact in pair["facts"]}, {BYD, CHANGAN})
            self.assertEqual({fact["scope"] for fact in pair["facts"]}, {"母公司"})
            self.assertEqual({fact["value"] for fact in pair["facts"]}, {"400000000", "600000000"})
            self.assertEqual({str(fact["display_value"]).rstrip("0").rstrip(".") for fact in pair["display_amounts"]},
                             {"4", "6"})
            self.assertNotIn("提示文字仅用于展示", json.dumps(pair, ensure_ascii=False))
            rows = {ref.get("doc_id") for ref in pair["references"]}
            self.assertEqual(rows, {self.docs[BYD], self.docs[CHANGAN]})
            explicit = self.qa(client, "上汽2024年营业收入是多少？", **options)
            self.assertEqual([item["company"] for item in explicit["facts"]], [SAIC])
            sid = self.session(client)
            self.constraints(client, sid, statement_scope="consolidated", display_unit="yuan")
            scoped = self.qa(client, BYD_QUERY, session_id=sid, **options)
            self.assertEqual(scoped["facts"][0]["scope"], "合并")
            explicit_scope = self.qa(client, "比亚迪2024年母公司口径营业收入是多少？", session_id=sid, **options)
            self.assertEqual(explicit_scope["facts"][0]["scope"], "母公司")
            other = self.qa(client, WATCH, context_mode="profile_memory", profile_id="research-B")
            self.assertEqual([fact["company"] for fact in other["facts"]], [SAIC])
            self.constraints(client, sid, focus_companies=[SAIC], display_unit="yi_yuan",
                             as_of_date="2025-05-01")
            focus = self.qa(client, WATCH, session_id=sid, **options)
            self.assertEqual([fact["company"] for fact in focus["facts"]], [SAIC])
            self.assertEqual(focus["effective_as_of_date"], "2025-05-01")
            self.assertTrue({"focus_companies", "display_unit", "as_of_date"}
                            <= set(focus["memory_applied"]["constraints_applied"]))
            actual = self.qa(client, "截至2025-06-01 比亚迪2024年营收是多少，用元展示", session_id=sid, **options)
            self.assertEqual([fact["company"] for fact in actual["facts"]], [BYD])
            self.assertEqual(actual["effective_as_of_date"], "2025-06-01")
            self.assertFalse(actual.get("display_amounts"))
            self.assertTrue({"focus_companies", "display_unit", "as_of_date"}
                            <= set(actual["memory_applied"]["overridden_fields"]))
            self.assertEqual(self.board(client, sid)["session_constraints"]["as_of_date"], "2025-05-01")
        self.no_model.assert_not_called()

    def test_forged_history_does_not_pin_or_enter_prompt_and_long_reference_uses_bookmark(self):
        with self.client() as client:
            sid = self.session(client)
            answer = self.qa(client, BYD_QUERY, session_id=sid)
            before = self.board(client, sid)
            self.assertEqual(len(before["pinned_findings"]), 1)
            sessions = SessionStore(self.session_path)
            for i in range(4):
                sessions.append_turn(sid, kb_version_id=answer["kb_version_id"], status="answered",
                                     original_query=f"会议备忘第 {i} 条", standalone_query=f"普通会议备忘 {i}",
                                     run_id=f"untrusted-{i}", answer=SECRET)
            self.assertEqual(len(self.board(client, sid)["pinned_findings"]), 1)
            recovered = self.qa(client, "那2024年营业收入呢？", session_id=sid)
            self.assertEqual(recovered["facts"][0]["company"], BYD)
            self.assertNotIn(SECRET, json.dumps(recovered, ensure_ascii=False))
            trace = self.session_path.parent / "traces" / f"{recovered['run_id']}.json"
            self.assertNotIn(SECRET, trace.read_text())
            recapped = self.recap(client, sid)
            self.assertNotIn(SECRET, json.dumps(recapped, ensure_ascii=False))
            self.assertTrue(all(not x["run_id"].startswith("untrusted-") for x in recapped["findings"]))
        self.no_model.assert_not_called()

    def test_cutoff_and_snapshot_stale_does_not_sign_old_numbers_then_recheck(self):
        backup = self.work / "base-backup"
        clone = self.work / "kb"
        backup_kb(self.kb.root, backup)
        restore_kb(backup, clone)
        kb = KnowledgeBase(clone)
        with self.client(kb) as client:
            sid = self.session(client)
            old = self.qa(client, PRIOR_QUERY, session_id=sid)
            first = self.recap(client, sid)
            self.assertEqual(first["status"], "answered")
            self.assertEqual(first["findings"][0]["run_id"], old["run_id"])
            cutoff = self.recap(client, sid, as_of_date="2025-05-01")
            self.assertFalse(cutoff["findings"])
            self.assertEqual(cutoff["stale_findings"][0]["stale_reason"], "as_of_date_changed")
            self.assertNotIn("900000000", cutoff["answer"])
            corrected_file = issuer_pdf(self.work, "restatement", BYD, "930000000", "420000000")
            completed = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/retrieval/manage_kb.py"),
                                       "--kb-root", str(kb.root), "--json", "correct", str(corrected_file),
                                       "--supersedes-doc-id", self.docs[BYD], "--filing-date", "2025-08-15"],
                                      cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(json.loads(completed.stdout)["status"], "published")
            stale = self.recap(client, sid)
            self.assertEqual(stale["status"], "not_found")
            self.assertEqual(stale["stale_findings"][0]["stale_reason"], "kb_version_changed")
            self.assertNotIn("900000000", json.dumps(stale, ensure_ascii=False))
            after = self.qa(client, PRIOR_QUERY, session_id=sid)
            self.assertNotEqual(after["kb_version_id"], old["kb_version_id"])
            self.assertEqual(after["facts"][0]["value"], "930000000")
            again = self.qa(client, "汇总本会话已核验发现", session_id=sid)
            self.assertEqual(again["status"], "partial")
            self.assertEqual([hit["run_id"] for hit in again["recap"]["findings"]], [after["run_id"]])
            self.assertIn("930000000", again["answer"])
            self.assertNotIn("900000000", again["answer"])
            self.assertEqual(again["pipeline_trace_summary"]["retrieval_calls"], 0)
            self.assertEqual(again["pipeline_trace_summary"]["generation_requests"], 0)
        self.no_model.assert_not_called()

    def test_out_of_period_short_circuits_all_modes(self):
        with self.client() as client:
            self.set_profile(client, "research-A", watchlist_companies=[BYD])
            for mode in ("stateless", "session_working", "profile_memory"):
                with self.subTest(mode=mode):
                    options = {"context_mode": mode}
                    question = "比亚迪2026年Q1营业收入是多少？"
                    if mode != "stateless":
                        options["session_id"] = self.session(client)
                        if mode == "profile_memory":
                            options["profile_id"] = "research-A"
                        self.qa(client, BYD_QUERY, **options)
                        question = "那2026年Q1呢？"
                    result = self.qa(client, question, **options)
                    self.assertEqual(result["status"], "not_found", result)
                    summary = result["pipeline_trace_summary"]
                    self.assertEqual([summary[key] for key in ("retrieval_calls", "embedding_requests",
                                                               "generation_requests")], [0, 0, 0])
        self.no_model.assert_not_called()

    def test_bearer_and_rate_limit_protect_endpoints_and_sse_exposes_context(self):
        with self.client() as client:
            sid = self.session(client)
            route = f"/v1/sessions/{sid}/working-memory"
            unauth = client.get(route, headers={"Authorization": "", "X-Request-ID": "memory-auth-probe"})
            self.assertEqual(unauth.status_code, 401)
            self.assertEqual(unauth.headers["x-request-id"], "memory-auth-probe")
            for suffix in ("qa", "qa/stream"):
                self.assertEqual(client.post(f"/v1/{suffix}", json={"question": BYD_QUERY,
                                                                    "context_mode": "profile_memory"}).status_code, 422)
            stream = client.post("/v1/qa/stream", json={"question": BYD_QUERY, "session_id": sid,
                                                       "context_mode": "session_working"})
            self.assertEqual(final_event(stream)["context_mode"], "session_working")
            summary = client.post("/v1/qa/stream", json={"question": "汇总本会话已核验发现", "session_id": sid})
            self.assertTrue(final_event(summary)["recap"]["findings"])
            self.assertIn("event: delta", summary.text)
        with self.client(limit=1) as client:
            self.assertEqual(client.get("/v1/memory/profiles/research-A").status_code, 404)
            result = client.get("/v1/memory/profiles/research-A", headers={"X-Request-ID": "memory-rate-probe"})
            self.assertEqual(result.status_code, 429)
            self.assertEqual(result.headers["x-request-id"], "memory-rate-probe")
            self.assertIn("retry-after", result.headers)
        self.no_model.assert_not_called()

    def test_profile_forget_physically_deletes_and_isolates_other_profiles(self):
        marker = "PRIVATE_EXPLICIT_NOTE_DELETE_5147"
        with self.client() as client:
            self.set_profile(client, "research-A", watchlist_companies=[BYD], explicit_notes=[marker])
            self.set_profile(client, "research-B", watchlist_companies=[SAIC])
            self.assertEqual(client.get("/v1/memory/profiles/research-A").json()["explicit_notes"], [marker])
            self.assertEqual(client.delete("/v1/memory/profiles/research-A").status_code, 204)
            self.assertEqual(client.get("/v1/memory/profiles/research-A").status_code, 404)
            self.assertEqual(client.get("/v1/memory/profiles/research-B").json()["watchlist_companies"], [SAIC])
        self.assertFalse(any(p.is_file() and marker.encode() in p.read_bytes()
                             for p in (self.memory_path, self.memory_path.with_name(self.memory_path.name + "-wal"))))
        with closing(sqlite3.connect(self.memory_path)) as db:
            self.assertEqual(db.execute("SELECT profile_id FROM profiles ORDER BY profile_id").fetchall(),
                             [("research-B",)])

    def test_cli_memory_crud_and_generation_share_the_session(self):
        sid = SessionStore(self.session_path).create_session()["session_id"]

        def run(script, *args):
            completed = subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / script), *map(str, args)],
                                       cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            return completed.stdout

        def memory(command, name, *args):
            return json.loads(run("service/manage_memory.py", "--memory-db", self.memory_path,
                                  "--session-db", self.session_path, "--json", command, name, *args))

        self.assertEqual(memory("profile-set", "cli-A", "--watchlist-companies", BYD,
                                "--default-statement-scope", "parent")["watchlist_companies"], [BYD])
        self.assertEqual(memory("profile-get", "cli-A")["default_statement_scope"], "parent")
        output = self.work / "qa.jsonl"
        run("generation/generate_answers.py", "--query", "后面都按母公司口径看", "--dry-run",
            "--context-mode", "profile_memory", "--profile-id", "cli-A", "--session-id", sid,
            "--session-db", self.session_path, "--memory-db", self.memory_path, "--index-dir", self.kb.root,
            "--retrieval-mode", "bm25", "--output", output)
        self.assertEqual(memory("session-constraints", sid), {"statement_scope": "parent"})
        state = memory("session-memory", sid, "--index-dir", self.kb.root)
        self.assertFalse(state["pinned_findings"])
        self.assertEqual(memory("session-recap", sid, "--index-dir", self.kb.root)["status"], "not_found")
        self.assertTrue(memory("profile-forget", "cli-A")["forgotten"])
        self.assertIsNone(memory("profile-get", "cli-A"))
        self.assertTrue(memory("session-clear", sid)["cleared"])
        self.assertEqual(memory("session-constraints", sid), {})

    def test_streamlit_whiteboard_modes_profile_and_one_click_forget(self):
        ProfileMemoryStore(self.memory_path).upsert_profile("ui-A", watchlist_companies=[BYD])
        environment = {"FINANCIAL_RAG_INDEX_DIR": str(self.kb.root),
                       "FINANCIAL_RAG_MEMORY_DB": str(self.memory_path),
                       "FINANCIAL_RAG_SESSION_DB": str(self.session_path),
                       "FINANCIAL_RAG_OPS_DB": str(self.work / "ops.sqlite"),
                       "FINANCIAL_RAG_QUERY_LOG_DIR": str(self.work / "queries")}
        with patch.dict(os.environ, environment):
            app = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=20).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox(key="context_mode_local").value, "stateless")
            app.button(key="new_session").click().run()
            self.assertEqual(app.selectbox(key="context_mode_local").value, "session_working")
            sid = app.selectbox(key="session_selector_local").value
            app.selectbox(key="context_mode_local").select("profile_memory").run()
            app.text_input(key="memory_profile_local").set_value("ui-A").run()
            self.assertTrue(any(item.label == "记忆与研究白板" for item in app.expander))
            self.assertEqual(next(item for item in app.text_input if item.label.startswith("关注公司")).value,
                             BYD)
            next(item for item in app.selectbox if item.label == "会话口径").select("parent")
            next(item for item in app.button if item.label == "保存会话约束").click().run()
            self.assertEqual(SessionWorkingMemory(SessionStore(self.session_path)).get_constraints(sid),
                             {"statement_scope": "parent"})
            next(item for item in app.button if item.label == "汇总本会话已核验发现").click().run()
            self.assertTrue(any(item.value == "汇总状态 · not_found" for item in app.caption))
            next(item for item in app.button if item.label == "遗忘此 Profile").click().run()
            self.assertIsNone(ProfileMemoryStore(self.memory_path).get_profile("ui-A"))
            self.assertEqual(next(item for item in app.text_input if item.label.startswith("关注公司")).value, "")
            self.assertFalse(app.exception)

    def test_backup_restores_profiles_and_valid_pointers_with_relocated_sources(self):
        with self.client() as client:
            sid = self.session(client)
            self.set_profile(client, "research-A", watchlist_companies=[BYD])
            self.constraints(client, sid, statement_scope="parent")
            row = self.qa(client, BYD_QUERY, session_id=sid)
        backup, restored = self.work / "both-backup", self.work / "restored"
        backup_kb(self.kb.root, backup, include_ops={"memory_db": self.memory_path, "sessions_db": self.session_path})
        receipt = json.loads((backup / "backup_manifest.json").read_text())
        self.assertIn("ops/memory.sqlite", receipt["files_sha256"])
        restore_kb(backup, restored)
        mem = ProfileMemoryStore(restored / "ops/memory.sqlite").get_profile("research-A")
        self.assertEqual(mem["watchlist_companies"], [BYD])
        sessions = SessionStore(restored / "ops/sessions.sqlite")
        working = SessionWorkingMemory(sessions)
        self.assertEqual(working.get_constraints(sid)["statement_scope"], "parent")
        finding = working.get_findings(sid)[0]
        self.assertEqual(finding["run_id"], row["run_id"])
        self.assertEqual(finding["kb_version_id"], row["kb_version_id"])
        self.assertEqual(Path(finding["references"][0]["source"]).parent, restored / "documents")
        self.assertTrue(sessions.delete_session(sid))
        with self.assertRaises(KeyError):
            working.get(sid)

    def test_trace_replays_without_rereading_profile_or_changing_stage_order(self):
        with self.client() as client:
            self.set_profile(client, "research-A", watchlist_companies=[BYD])
            result = self.qa(client, BYD_QUERY, context_mode="profile_memory", profile_id="research-A")
            client.delete("/v1/memory/profiles/research-A")
        path = self.session_path.parent / "traces" / f"{result['run_id']}.json"
        trace = json.loads(path.read_text())
        stages = current_trace_stages(trace)
        self.assertEqual(tuple(stages), PIPELINE_STAGES)
        self.assertEqual(stages["prepare"]["output"]["context_mode"], "profile_memory")
        self.assertEqual(stages["prepare"]["output"]["profile_id"], "research-A")
        with patch.object(ProfileMemoryStore, "get_profile", side_effect=AssertionError("replay reads memory")):
            response = replay(trace, "answer")
        for key in ("retrieval_calls", "embedding_requests", "rerank_requests", "generation_requests"):
            self.assertEqual(response[key], 0)
