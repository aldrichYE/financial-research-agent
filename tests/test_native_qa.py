"""Offline native QA contracts, using the same managed PDF fixture as the fact layer."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from fastapi.testclient import TestClient

from financial_report_rag.agent.native_loop import ASK, LIMIT, conversation, dispatch
from financial_report_rag.agent.native_qa import _compose, turn_context
from financial_report_rag.agent.native_render import check_narrative, metric_label, verified_table
from financial_report_rag.agent.native_tools import FORMULAS, FinancialTools, Search
from financial_report_rag.generation.answer_service import answer_question
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from financial_report_rag.service.api import create_app
from financial_report_rag.service.context_mode import ContextModeError
from test_stage13_service_and_sessions import read_events
from test_v40_m1_fact_layer import report_pdf, LOOKUP


def call(name, **args):
    return dict(id=name, function=dict(name=name, arguments=json.dumps(args, ensure_ascii=False)))


def reply(*calls, text=""):
    msg = Mock()
    msg.model_dump.return_value = dict(role="assistant", content=text, tool_calls=list(calls))
    choice = SimpleNamespace(message=msg, finish_reason="tool_calls" if calls else "stop")
    usage = Mock()
    usage.model_dump.return_value = dict(prompt_tokens=11, completion_tokens=4, total_tokens=15)
    return SimpleNamespace(choices=[choice], usage=usage, model="offline")


def table_fixture():
    ref = dict(doc_id="d", chunk_id="c", physical_page=7, data_year=2023, source_report_year=2024)
    raw = dict(metric="revenue", data_year=2023, value="123456789.01", unit="人民币元", sources=[ref])
    ratio = dict(raw, metric="gross_margin", unit="%", value="-1.50")
    item = dict(name="compute_financial_metrics", result=dict(scope="parent", company="甲"), verified_rows=[raw])
    template = dict(name="run_analysis_template", result=dict(scope="parent", company="甲"), verified_rows=[ratio])
    return verified_table([dict(results=[item, template, item])])


class NativeQA(TestCase):
    def test_whitelist_uses_unit_and_sign(self):
        rows = table_fixture()[0]["rows"]
        good = "2023–2024年，2023年为123,456,789.01元。折合1.23亿元。变动−1.5％。"
        bad = "错误1.23%。多写123456789.01亿元。另有1.5%。伪造999元。错引第7页。"
        text, removed = check_narrative(good + bad + "继续核实。", rows)
        self.assertTrue(text.startswith(good) and text.endswith("继续核实。"))
        self.assertEqual((removed, text.count("〔数值未核实〕")), (5, 5))
        self.assertNotIn("999", text)
        self.assertNotIn("2026", check_narrative("2023–2026年", rows)[0])
        self.assertNotIn("1.23", check_narrative(good, [])[0])
        self.assertEqual(check_narrative("本期1.23亿元，另有999亿元。", rows),
                         ("本期1.23亿元，另有〔数值未核实〕。", 1))

    def test_receipts_and_structural_numbers_do_not_authorize_new_amounts(self):
        rows = table_fixture()[0]["rows"]
        rows.append(dict(rows[0], unit="个百分点", value="-0.25", amount_yi=None))
        good = "1. 2023 年至 2024 年，营业收入1.23亿元。\n（2）变化-0.25pp。\n3、2023～2024年变化-0.25个百分点。"
        self.assertEqual(check_narrative(good, rows), (good, 0))
        for bad in ("1.23%", "0.25pp", "-0.25%", "1.23亿美元", "1.23万股", "2023至2024亿元",
                    "2023年至2026年", "第8页", "1. 现金流999元"):
            with self.subTest(bad=bad):
                self.assertGreater(check_narrative(bad, rows)[1], 0)

    def test_only_returned_filing_claims_with_bound_source_pass(self):
        rows = table_fixture()[0]["rows"]
        quote = "2023年销售费用同比变动-12.38%，研发投入为98万元。"
        hit = dict(doc_id="d", chunk_id="x", pages=[11], channel="prose", text=quote,
                   source_report_year=2023)
        item = dict(name="search_filings", result=dict(company="甲", allowed_doc_ids=["d"], hits=[hit]))
        refs = []

        def verify(text):
            return check_narrative(text, rows, steps=[dict(results=[item])], references=refs)
        text, n = verify("1. 销售费用同比-12.38%，研发投入98万元。")
        self.assertEqual((n, text.count("[资料1]")), (0, 2))
        self.assertEqual(refs, [dict(ref_id="资料1", company="甲", doc_id="d", chunk_id="x",
                                     pages=[11], quote=quote)])
        for bad in ("销售费用12.38%", "销售费用-12.38pp", "2024年销售费用-12.38%",
                    "管理费用-12.38%", "销售费用率-12.38%", "研发投入98元", "研发投入99万元", "研发投入98",
                    "研发投入98万元/股", "2024年，研发投入98万元"):
            with self.subTest(bad=bad):
                self.assertEqual(verify(bad)[1], 1)
        self.assertEqual(check_narrative("研发投入98万元", rows)[1], 1)
        item["result"]["allowed_doc_ids"] = ["other"]
        self.assertEqual(verify("研发投入98万元")[1], 1)
        self.assertEqual(len(refs), 1)

    def test_table_needs_a_local_unit_and_unambiguous_column(self):
        rows = table_fixture()[0]["rows"]
        table = "| 项目 | 2023年 | 2024年 | 同比 |\n| --- | --- | --- | --- |\n| 研发投入 | 40 | 42 | 5% |"
        hit = dict(doc_id="d", chunk_id="x", pages=[9], channel="table", text=table, unit_context_missing=True)
        item = dict(name="search_filings", result=dict(company="甲", allowed_doc_ids=["d"], hits=[hit]))
        refs = []

        def verify(text):
            return check_narrative(text, rows, steps=[dict(results=[item])], references=refs)
        self.assertEqual(verify("研发投入42元")[1], 1)
        self.assertEqual(verify("研发投入同比5%")[1], 0)
        hit.update(text="单位：万元\n" + table, unit_context_missing=False)
        self.assertEqual(verify("2024年研发投入42万元")[1], 0)
        self.assertEqual(verify("2023年研发投入42万元")[1], 1)
        self.assertEqual(verify("2024年研发投入42元")[1], 1)
        hit.update(text="单位：万元\n其他段落\n" + table)
        self.assertEqual(verify("研发投入42万元")[1], 1)

    def test_rendering_equivalences_require_exact_metric_year_sign_and_scale(self):
        rows = table_fixture()[0]["rows"]
        rows.extend([dict(rows[0], label="营业收入变动额", amount_yi="-0.37", value="-37000000"),
                     dict(rows[0], label="净现比", amount_yi=None, unit="", value="2.345"),
                     dict(rows[0], label="应收账款周转天数", amount_yi=None, unit="天", value="32.05")])
        good = "2023年营业收入1亿元，营业收入减少0.37亿元。净现比2.35倍。DSO 32.05→32.05天。"
        text, n = check_narrative(good, rows)
        self.assertEqual(n, 0)
        self.assertIn("1.23亿元", text)
        self.assertIn("32.05天→32.05天", text)
        for bad in ("2024年营业收入1亿元", "2023年营业收入2亿元", "2023年营业收入率1亿元",
                    "营业收入增加0.37亿元", "营业收入减少+0.37亿元", "营业收入减少0.38亿元",
                    "净现比2.35%", "净现比2.34倍", "净现比- 2.35倍", "2.35倍", "DSO 32.05→32.05元"):
            with self.subTest(bad=bad):
                self.assertGreater(check_narrative(bad, rows)[1], 0)

    def test_cited_filing_can_resolve_numeric_gap_but_not_other_gaps(self):
        src = dict(doc_id="d", chunk_id="c", physical_page=1, data_year=2024, source_report_year=2024)
        value = dict(metric="revenue", data_year=2024, unit="元", value="480", sources=[src])
        receipt = dict(name="compute_financial_metrics", verified_rows=[value],
                       result=dict(company="甲", scope="consolidated", status="answered"))
        hit = dict(doc_id="d", chunk_id="x", pages=[6], text="研发开支为15万元。", source_report_year=2024)
        search = dict(name="search_filings", result=dict(company="甲", allowed_doc_ids=["d"], hits=[hit]))
        record = dict(outcome="answer", text="研发开支15万元。", steps=[dict(results=[receipt, search])])
        result = dict(missing=[])
        self.assertEqual(_compose(result, record), 0)
        self.assertEqual((result["status"], result["narrative"]), ("answered", "研发开支15万元[资料2]。"))
        self.assertEqual(result["references"][-1]["chunk_id"], "x")
        receipt["result"]["status"] = "partial"
        self.assertEqual(_compose(result, record), 0)
        self.assertEqual(result["status"], "partial")
        receipt["result"]["status"] = "answered"
        record["text"] = "研发开支16万元。"
        result = dict(missing=[])
        self.assertEqual(_compose(result, record), 1)
        self.assertEqual((result["status"], len(result["references"])), ("partial", 1))

    def test_signed_rows_and_sources(self):
        table, refs = table_fixture()
        self.assertEqual(table["summary"], table["rows"])
        self.assertEqual(len(table["rows"]), 2)
        amount, percent = table["rows"]
        self.assertEqual((amount["amount_yi"], amount["label"], percent["amount_yi"]), ("1.23", "营业收入", None))
        self.assertEqual(amount["sources"][0], dict(data_year=2023, source_report_year=2024,
                                                    physical_page=7, ref_id=refs[0]["ref_id"]))
        self.assertTrue(all(not metric_label(code).isascii() for code in FORMULAS))

    def test_core_rows_precede_long_template_detail(self):
        source = dict(doc_id="d", chunk_id="x", physical_page=2, data_year=2023, source_report_year=2024)
        detail = [dict(metric="inventory", data_year=2023, value=str(i), unit="元", sources=[source])
                  for i in range(15)]
        detail.append(dict(detail[0], metric="revenue"))
        result = dict(name="run_analysis_template", result=dict(company="甲", scope="parent"), verified_rows=detail)
        table, _ = verified_table([dict(results=[result])])
        self.assertEqual((len(table["rows"]), len(table["summary"])), (16, 12))
        self.assertEqual(table["summary"][0]["label"], "营业收入")

    def test_last_request_never_dispatches(self):
        tools = Mock(coverage={})
        tools.call.return_value = {"hits": []}
        model = Mock()
        model.generate_response.side_effect = [reply(call("search_filings")) for _ in range(LIMIT-1)] + [
            reply(text="原因尚未核实。")]
        r = conversation("问题", [], tools, model)
        self.assertEqual(r["text"], "原因尚未核实。")
        self.assertEqual(tools.call.call_count, LIMIT-1)
        last = model.generate_response.call_args_list[-1]
        self.assertNotIn("tools", last.kwargs["extra_body"])
        self.assertEqual(json.loads(last.args[0][-2]["content"])["remaining_steps"], 1)

    def test_mixed_ask_last_blocks_both_siblings(self):
        tools = Mock()
        tools.call.return_value = dict(question="确认？")
        batch = dispatch([call("compute_financial_metrics"), call("search_filings"), call(ASK)], tools)
        tools.call.assert_called_once_with(ASK, "{}")
        self.assertTrue(batch["mixed"] and batch["hard_stop"])
        self.assertEqual(len(batch["suppressed"]), 2)

    def test_chunks_are_local_to_one_conversation(self):
        t = FinancialTools.__new__(FinancialTools)
        t.seen_chunks, t.allowed, t.by_company = set(), {"d"}, {"甲": {2020: "d"}}
        t.report_years = {"d": 2020}
        t.store = Mock()
        hit = Mock(chunk=dict(chunk_id="x", company="甲", doc_id="d", pages=[3], text="资料"))
        t.store.search_tables.return_value = t.store.search_prose.return_value = [hit]
        args = Search(company="甲", years=[2020], query="现金")
        self.assertEqual(len(t.search(args, "甲", [2020])["hits"]), 1)
        self.assertEqual(t.search(args, "甲", [2020])["hits"], [])

    def test_context_is_snapshot_and_cutoff_bound(self):
        turn = dict(original_query="收益", kb_version_id="v", as_of_date="2024-01-01",
                    qa_mode="llm_native", clarification={"options": ["甲"]})
        self.assertFalse(turn_context("甲", {"history": [turn]}, "other", None)[0])
        self.assertFalse(turn_context("乙", {"history": [turn]}, "v", "2025-01-01")[0])
        with self.assertRaises(ContextModeError):
            turn_context("甲", {"history": [turn]}, "v", "2025-01-01")
        result, _ = answer_question(None, "问题", client_factory=None, qa_mode="llm_native", dry_run=True)
        self.assertEqual((result["status"], result["generation_requests"]), ("dry_run", 0))

    def test_qa_api_switch_stream_and_card_round_trip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            kb = KnowledgeBase(root/"kb")
            kb.init(vector_backend="faiss", embedding="deterministic")
            kb.add(report_pdf(root/"2024.pdf"), filing_date="2025-04-01")
            model = Mock()
            model.generate_response.side_effect = [
                reply(call(ASK, question="执行吗？", clarification_type="approach_choice",
                           plan_preview=["收入"], options=["继续执行"])),
                reply(call("compute_financial_metrics", companies=["比亚迪"], periods=[2024], metrics=["revenue"])),
                reply(text="营业收入为90元。另有9999元。")]
            app = create_app(index_dir=kb.root, session_db=root/"sessions.db", feedback_dir=root/"feedback",
                             ops_db=root/"ops.db", trace_dir=root/"traces", client_factory=lambda: model)
            with TestClient(app) as client:
                for route in ("/v1/qa", "/v1/qa/stream"):
                    self.assertEqual(client.post(route, json=dict(question=LOOKUP, qa_mode="typo")).status_code, 422)
                plain = client.post("/v1/qa", json=dict(question=LOOKUP)).json()
                legacy = client.post("/v1/qa", json=dict(question=LOOKUP, qa_mode="legacy")).json()
                self.assertEqual(plain["answer"], legacy["answer"])
                self.assertNotIn("verified_table", plain)
                model.generate_response.assert_not_called()
                sid = client.post("/v1/sessions").json()["session_id"]
                payload = dict(question=LOOKUP, qa_mode="llm_native", session_id=sid, as_of_date="2025-05-01")
                card = client.post("/v1/qa", json=payload).json()
                self.assertEqual(card["clarification"]["plan_preview"], ["收入"])
                self.assertEqual(card["clarification"]["prompt"], "执行吗？")
                payload.update(question="继续执行", expected_latest_turn_id=card["turn_id"])
                payload.pop("as_of_date")
                events = read_events(client.post("/v1/qa/stream", json=payload).text)
                final = dict(events)["final"]
                self.assertEqual(final["qa_mode"], "llm_native")
                self.assertTrue(final["session_rewrite"]["clarification_completed"])
                self.assertIn(LOOKUP, final["session_rewrite"]["standalone_query"])
                self.assertEqual(final["effective_as_of_date"], "2025-05-01")
                self.assertEqual(final["usage"]["total_tokens"], 30)
                self.assertEqual(len(final["pipeline_trace_summary"]["stages"]), 10)
                self.assertNotIn("9999元", final["answer"])
                self.assertIn("90元", final["narrative"])
                self.assertEqual("".join(e["text"] for k, e in events if k=="delta"), final["verified_answer"])
                saved = client.get("/v1/sessions/"+sid).json()["turns"]
                self.assertEqual(saved[0]["clarification"], card["clarification"])
                self.assertEqual(saved[1]["verified_table"], final["verified_table"])
                self.assertEqual(client.post("/v1/qa", json=payload).status_code, 409)
