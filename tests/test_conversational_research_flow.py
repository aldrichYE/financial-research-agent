"""Real fact execution, retrieval and SQLite turns, with offline N1a response fixtures."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from financial_report_rag.generation.answer_service import answer_question
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from financial_report_rag.pipeline_trace import current_trace_stages
from financial_report_rag.retrieval.evidence import FORWARD_LOOKING
from financial_report_rag.retrieval.index_identity import read_index_identity
from financial_report_rag.retrieval.query_rewrite import calendar_years
from financial_report_rag.retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig
from financial_report_rag.service.api import create_app
from financial_report_rag.service.query_contextualizer import contextualize_query
from financial_report_rag.service.session_store import SessionStore, persist_session_turn
from test_stage13_service_and_sessions import read_events
from test_v40_m1_fact_layer import report_pdf, offline_model, BYD, CHANGAN, SAIC, ROOT

BUSINESS = "比亚迪的业务范围是什么？"
TEXT = "报告期内公司从事的主要业务为新能源汽车。工商注册经营范围为汽车制造。未来发展计划是研发。"
CUTOFF = "2026-12-15"


class Conversations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.kb = KnowledgeBase(cls.root / "kb")
        cls.kb.init(vector_backend="qdrant", embedding="deterministic")
        reports = [report_pdf(cls.root / f"{company}{year}.pdf", company=company, year=year, explanation=TEXT)
                   for year in (2023, 2024, 2025) for company in (BYD, CHANGAN, SAIC)]
        job = cls.kb.add_batch(reports, manifest={
            path.name: {"filing_date": "2026-03-28" if path.stem == f"{BYD}2025"
                        else f"{int(path.stem[-4:])+1}-04-01"} for path in reports})
        if job["status"] != "published":
            raise ValueError(job)
        cls.identity = read_index_identity(cls.kb.root)
        cls.engine = RoutedRetriever(RoutedRetrieverConfig(index_dir=cls.identity["index_dir"], retrieval_mode="bm25"))
        cls.addClassCleanup(cls.engine.close)
        cls.store = SessionStore(cls.root / "sessions.sqlite")

    def setUp(self):
        self.sid = self.store.create_session()["session_id"]
        self.model = offline_model(TEXT)

    def ask(self, query, cutoff=CUTOFF, **kwargs):
        session = self.store.get_session(self.sid)
        result, execution = answer_question(lambda: self.engine, query, index_identity=self.identity,
            client_factory=lambda: self.model, session_id=self.sid, context_mode="session_working",
            memory_context={"history": session["turns"]}, as_of_date=cutoff, **kwargs)
        self.assertNotEqual(result["status"], "error", result.get("error"))
        persist_session_turn(self.store, session, result["session_rewrite"], result, as_of_date=cutoff,
                             trace_path="offline", verified_result=result, record_memory=True)
        if result["status"] in {"answered", "partial"} and execution:
            self.assertTrue(result["references"])
        return result

    def test_disclosure_boundary_for_document_and_shortcut(self):
        for cutoff, year in (("2026-03-27", 2024), ("2026-03-28", 2025)):
            for session in (False, True):
                with self.subTest(cutoff=cutoff, session=session):
                    query = "比亚迪今年业务范围是什么？"
                    if session:
                        result = self.ask(query, cutoff)
                    else:
                        result, execution = answer_question(lambda: self.engine, query, index_identity=self.identity,
                                                            as_of_date=cutoff, client_factory=lambda: self.model)
                        self.assertEqual(execution["coverage"]["latest_registered_report_end"], f"{year}-12-31")
                    self.assertEqual(result["status"], "not_found")
                    stages = current_trace_stages(result["pipeline_trace"])
                    self.assertEqual(stages["retrieval"]["output"]["retrieval_calls"], 0)
                    coverage = stages["prepare"]["output"]["coverage"]
                    self.assertIn(f"{year}-12-31", result["answer"])
                    self.assertIn(f"{year}-12-31", coverage["message"])
                    self.assertEqual(coverage["uncovered_years"], [2026])
                    self.assertEqual(result["follow_up"]["context_snapshot"]["periods"], [f"{year}年"])
                    self.assertEqual(len(result["follow_up_suggestions"]), 2)
                    for option in result["follow_up_suggestions"]:
                        self.assertIn(f"{year}年", option)
                    if year == 2024:
                        self.assertNotIn("2025-12-31", str([result["answer"], result["missing"], coverage,
                                                           result["follow_up"]]))
        self.model.generate_response.assert_not_called()

    def test_1_direct_fact_and_cli(self):
        query = "比亚迪2025年合并营业收入是多少？"
        row = self.ask(query)
        self.assertEqual(row["status"], "answered")
        self.assertIsNone(row["follow_up"])
        self.assertEqual(row["follow_up_suggestions"] + row["assumed_defaults"] + row["missing"], [])
        self.assertEqual(row["facts"][0]["value"], "90")
        self.assertEqual(row["references"][0]["pages"], [1])
        self.model.generate_response.assert_not_called()
        output = self.root / "cli.jsonl"
        subprocess.run([sys.executable, "scripts/generation/generate_answers.py", "--index-dir", str(self.kb.root),
                        "--query", query, "--dry-run", "--retrieval-mode", "bm25", "--output", str(output),
                        "--ops-db", str(self.root / "cli.sqlite")], cwd=ROOT, check=True, capture_output=True)
        self.assertIsNone(json.loads(output.read_text())["follow_up"])

    def test_2_progressive_selection(self):
        row = self.ask(BUSINESS)
        self.assertIn("实际主营业务", row["answer_scope_note"])
        self.assertIn("2025年", row["answer_scope_note"])
        self.assertEqual(row["references"][0]["pages"], [4])
        card = row["follow_up"]
        self.assertNotIn(card["prompt"], row["answer"])
        self.assertIsNone(card["research_intent"])
        self.assertEqual(len(card["options"]), 3)
        second = self.ask("第一个")
        self.assertIn("工商注册", second["query"])
        self.assertEqual(second["follow_up"]["answered_topics"], ["principal_business", "registered_business_scope"])
        third = self.ask("都看看")
        self.assertIn("收入结构", third["query"])
        self.assertIn("毛利率", third["query"])
        self.assertIsNone(third["follow_up"])

    def test_prose_fact_with_paraphrased_label_keeps_business_followup(self):
        # A real model can use facts and analysis together, unlike offline_model's default.
        respond = self.model.generate_response.side_effect

        def business_response(messages, **kwargs):
            response = respond(messages, **kwargs)
            message = response.choices[0].message
            data = json.loads(message.content)
            ref = data["analysis"][0]["citations"][0]["ref"]
            data["facts"].append({"company": BYD, "period": "2025年", "scope": "未注明",
                                  "label": "报告期内主要业务", "value": "新能源汽车", "unit": "",
                                  "quote": "报告期内公司从事的主要业务为新能源汽车。", "ref": ref})
            message.content = json.dumps(data, ensure_ascii=False)
            return response

        self.model.generate_response.side_effect = business_response
        row = self.ask(BUSINESS)
        self.assertEqual(row["status"], "answered", row["missing"])
        self.assertEqual(row["missing"], [])
        self.assertIn("新能源汽车", row["facts"][0]["value"])
        self.assertEqual([o["topic"] for o in row["follow_up"]["options"]],
                         ["registered_business_scope", "revenue_breakdown", "profitability"])
        self.model.generate_response.side_effect = respond
        second = self.ask("第一个")
        self.assertIn("工商注册经营范围", second["query"])
        self.assertEqual(second["status"], "answered")

    def test_3_partial_fact_and_outlook(self):
        row = self.ask("比亚迪2025年和2026年的营业收入分别是多少？")
        self.assertEqual(row["status"], "partial")
        self.assertEqual(len(row["facts"]), 1)
        self.assertIn("2026", str(row["follow_up"]["pending_gaps"]))
        self.assertIn("2024年与2025年", row["follow_up_suggestions"][0])
        self.assertTrue(row["fact_layer"]["coverage_gaps"])
        next_row = self.ask("未来的吧")
        self.assertRegex(next_row["query"], FORWARD_LOOKING)
        self.assertIn("2025年", next_row["query"])
        self.assertNotIn("2026", next_row["query"])

    def test_4_cold_clarify_then_strict_calendar(self):
        first = self.ask("我想看其今年的业务范围是什么")
        self.assertEqual(first["clarification"]["missing_slots"], ["company"])
        self.assertEqual(current_trace_stages(first["pipeline_trace"])["retrieval"]["output"]["retrieval_calls"], 0)
        second = self.ask("比亚迪")
        self.assertEqual(second["status"], "not_found")
        self.assertIn("2026年", second["query"])
        self.assertEqual(second["session_rewrite"]["calendar_years"], [{"from": "今年", "to": "2026年"}])
        self.assertEqual(current_trace_stages(second["pipeline_trace"])["boundary"]["output"]["code"],
                         "outside_registered_report_periods")
        self.assertEqual(len(second["follow_up_suggestions"]), 2)
        self.model.generate_response.assert_not_called()
        third = self.ask("好，先看第一个")
        self.assertIn("实际主营业务", third["query"])
        self.assertEqual(third["status"], "answered")
        self.assertEqual(calendar_years("去年和上年、今年和当年", CUTOFF)[0], "2025年和2025年、2026年和2026年")

    def test_5_latest_supersedes_prior_year(self):
        self.ask("长安汽车2024年营业收入是多少？")
        row = self.ask("那它最新一年的业务范围是什么？")
        self.assertIn(CHANGAN, row["query"])
        self.assertIn("2025年", row["query"])
        self.assertNotIn("2024年", row["query"])

    def test_6_optional_close_and_new_question(self):
        for close in ("不用了", "先这样", "谢谢，不需要了"):
            self.assertTrue(self.ask(BUSINESS)["follow_up"])
            before = self.model.generate_response.call_count
            row = self.ask(close)
            self.assertEqual(self.model.generate_response.call_count, before)
            self.assertEqual(current_trace_stages(row["pipeline_trace"])["retrieval"]["output"]["retrieval_calls"], 0)
            self.assertIsNone(self.store.get_session(self.sid)["turns"][-1]["follow_up"])
            self.assertEqual(self.ask("它2024年合并营业收入是多少？")["facts"][0]["company"], BYD)

    def test_7_ignore_or_decline_and_switch(self):
        for prefix in ("", "不用了，"):
            self.ask(BUSINESS)
            row = self.ask(prefix+"上汽集团2025年归母净利润是多少？")
            self.assertNotIn(BYD, row["query"])
            self.assertEqual(row["facts"][0]["company"], SAIC)
            self.assertIsNone(row["follow_up"])

    def test_8_as_of_sqlite_api_sse(self):
        app = create_app(index_dir=self.kb.root, session_db=self.store.path, ops_db=self.root / "ops.sqlite",
                         feedback_dir=self.root / "feedback", client_factory=lambda: self.model)
        with TestClient(app) as client:
            base = {"session_id": self.sid, "as_of_date": "2025-05-01", "retrieval_mode": "bm25"}
            row = client.post("/v1/qa", json={**base, "question": BUSINESS}).json()
            card = row["follow_up"]
            self.assertEqual(card["context_snapshot"]["periods"], ["2024年"])
            self.assertEqual(card["context_snapshot"]["as_of_date"], base["as_of_date"])
            self.assertTrue(all("2024年" in option["query"] and "2025年" not in option["query"]
                                for option in card["options"]))
            response = client.post("/v1/qa/stream", json={**base, "question": "第二个"})
            final = dict(read_events(response.text))["final"]
            self.assertIn("收入结构", final["session_rewrite"]["standalone_query"])
            self.assertTrue(all("2024" in r["doc_id"] for r in final["references"]))
            turns = self.store.get_session(self.sid)["turns"]
            self.assertEqual([t["follow_up"] for t in turns], [card, final["follow_up"]])

    def test_points_and_multiple_options(self):
        card = self.ask(BUSINESS)["follow_up"]
        turn = {"original_query": "比亚迪2025年风险因素", "follow_up": card, "turn_id": "first",
                "finding": {"payload": {"points": [{"ordinal": 1, "text": "供应链风险", "company": [BYD],
                                                    "periods": [2025]}]}}}
        point = contextualize_query("第一条风险", [turn])
        self.assertEqual(point["referenced_point"], 1)
        self.assertIn("供应链风险", point["standalone_query"])
        self.assertIn("工商注册", contextualize_query("第一个", [turn])["standalone_query"])
        result = self.ask("1和2")
        self.assertEqual(result["session_rewrite"]["selected_topics"], ["registered_business_scope", "revenue_breakdown"])

    def test_single_issuer_and_defaults_are_optional(self):
        kb = KnowledgeBase(self.root / "single")
        kb.init(vector_backend="bm25")
        kb.add(self.root / f"{BYD}2025.pdf")
        result, _ = answer_question(None, "合并营业收入是多少？", index_dir=kb.root, client_factory=lambda: self.model)
        self.assertEqual(result["status"], "answered")
        self.assertNotIn("clarification", result)
        self.assertIn("2025年", result["answer_scope_note"])
        self.assertEqual(result["facts"][0]["company"], BYD)
        self.assertIsNone(self.ask("比亚迪营业收入和归母净利润分别是多少？")["follow_up"])

    def test_no_stale_followup_after_cutoff_change(self):
        self.ask(BUSINESS)
        row = self.ask("第一个", cutoff="2025-05-01")
        self.assertNotIn("selected_topics", row["session_rewrite"])
        self.assertEqual(current_trace_stages(row["pipeline_trace"])["retrieval"]["output"]["retrieval_calls"], 0)

    def test_document_partial_and_rejected_quote(self):
        row = self.ask("比亚迪2025年和2026年的主营业务分别是什么？", use_fact_layer=False)
        self.assertEqual(row["status"], "partial")
        self.assertIn("2026", str(row["missing"]))
        self.model = offline_model("未曾披露的内容")
        self.assertEqual(self.ask(BUSINESS)["status"], "not_found")


class PageOrder(unittest.TestCase):
    def render(self, mode, path):
        script = """
from types import SimpleNamespace
from demo.app import render_result, render_api_result
result = dict(run_id="test", answer="正文 [资料1]", status="answered", question_type="fact",
              references=[dict(ref_id="资料1", pages=[13])], pipeline_trace_summary={},
              follow_up=dict(prompt="继续了解？", options=[dict(label="收入结构")]),
              follow_up_suggestions=["按产品列示收入结构"])
if path == "clarify":
    result.pop("follow_up")
    result["clarification"] = dict(needed=True, prompt="请指定公司", suggested_queries=["比亚迪"])
elif path == "facts":
    result["fact_layer"] = dict(observations_used=[])
else:
    result.update(formatted=SimpleNamespace(contexts=[], skipped=[], token_count=0),
                  strategy="bm25", candidate_count=1, messages=[])
if mode == "local":
    render_result(result)
else:
    render_api_result(result, api=None)
"""
        app = AppTest.from_string(f"mode={mode!r}\npath={path!r}\n" + script, default_timeout=20).run()
        self.assertFalse(app.exception)
        return [node.label if node.type == "button" else node.value if node.type in ("markdown", "caption", "info")
                else "引用表" if node.type in ("arrow_data_frame", "dataframe") else node.type
                for node in app.main if node.type in ("markdown", "caption", "info", "button", "arrow_data_frame", "dataframe")]

    def test_optional_followup_after_answer_and_references(self):
        for mode in ("local", "api"):
            for path in ("document", "facts"):
                with self.subTest(mode=mode, path=path):
                    items = self.render(mode, path)
                    expected = ["正文 [资料1]", "引用表", "继续了解？", "1. 收入结构"]
                    self.assertEqual([item for item in items if item in expected], expected)

    def test_clarification_first(self):
        for mode in ("local", "api"):
            with self.subTest(mode=mode):
                items = self.render(mode, "clarify")
                self.assertEqual(items[:2], ["问题缺少关键细节，请补充后再查", "请指定公司"])
                self.assertIn("比亚迪", items)
                self.assertNotIn("正文 [资料1]", items)
                self.assertNotIn("引用表", items)
