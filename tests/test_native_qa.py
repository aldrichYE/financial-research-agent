"""Offline native QA contracts, using the same managed PDF fixture as the fact layer."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from fastapi.testclient import TestClient

from financial_report_rag.agent.native_loop import ASK, LIMIT, conversation, dispatch
from financial_report_rag.agent.native_grounding import EvidenceLedger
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
        t.catalog, t.ledger = {"d": {"source": "file.pdf"}}, EvidenceLedger()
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
                self.assertEqual(card["execution_trace"]["verification_status"], "unavailable")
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
                self.assertEqual(final["execution_trace"]["verification_status"], "failed")
                self.assertIn("90元", final["narrative"])
                self.assertEqual("".join(e["text"] for k, e in events if k=="delta"), final["verified_answer"])
                saved = client.get("/v1/sessions/"+sid).json()["turns"]
                self.assertEqual(saved[0]["clarification"], card["clarification"])
                self.assertEqual(saved[1]["verified_table"], final["verified_table"])
                self.assertEqual(client.post("/v1/qa", json=payload).status_code, 409)


class NativeGrounding(TestCase):
    def setUp(self):
        t = self.tools = FinancialTools.__new__(FinancialTools)
        t.ledger = EvidenceLedger()
        self.line = "| 交付量（台） | 1,250 | 1,000 | 25% |"
        self.text = ("| 项目 | 2024年 | 2023年 | 增减 |\n| --- | --- | --- | --- |\n" + self.line +
                     "\n| 合格率 | 90.35% | 88.10% | 2.25% |\n| 其他 | 72 | 20 | 260% |\n"
                     "2024年维护费用为12.34万元。")
        hit = dict(chunk_id="c", doc_id="d", pages=[19], company="甲", scope="unspecified",
                   source="a.pdf", source_report_year=2024, text=self.text)
        t.ledger.hits.update(c=hit, other=dict(hit, chunk_id="other", pages=[20], text="因客户提前付款而增加。"))
        self.fact = dict(id="now", label="交付量", year=2024, value="1250", unit="台", quote=self.line, chunk_id="c")
        self.prior = dict(self.fact, id="prior", year=2023, value="1000")
        self.point = dict(kind="source_fact", point="客户提前付款。", refs=["other"], quotes=["因客户提前付款而增加"])

    def submit(self, **args):
        return self.tools.call("ground_evidence_and_calculate", json.dumps(args))

    def test_binds_exact_source_value_unit_and_period_atomically(self):
        for patch in (dict(chunk_id="old"), dict(year=2023), dict(value="25"), dict(unit="件"),
                      dict(label="其他"), dict(quote="交付量为1250台"), dict(quote="1,250"), dict(id="m1"),
                      dict(quote="| 其他 | 72 | 20 | 260% |", label="其他", value="72", unit="元")):
            with self.subTest(patch=patch):
                response = self.submit(facts=[self.prior, dict(self.fact, **patch)])
                self.assertEqual(response["error"], "grounding_rejected")
                self.assertFalse(self.tools.ledger.operands)
        item = dispatch([call("ground_evidence_and_calculate", facts=[self.prior])], self.tools)
        result = dict(missing=[])
        _compose(result, dict(steps=[item], outcome="answer", text=""))
        self.assertEqual(result["facts"][0]["quote"], self.line)
        self.assertEqual(result["references"][0]["pages"], [19])
        self.assertEqual(result["facts"][0]["ref"], 1)
        self.assertIn("2024年报第19页", result["answer"])
        self.assertEqual(result["verified_table"]["rows"][0]["data_year"], 2023)

    def test_label_comes_from_row_and_year_must_agree(self):
        self.assertIn("error", self.submit(facts=[dict(self.fact, label="交付量（2023年）")]))
        receipt = self.submit(facts=[dict(self.fact, label="交付量（2024年）")])
        self.assertEqual(receipt["outputs"][0]["metric"], "交付量（台）")

    def test_decimal_calculations_bind_only_receipt_ids(self):
        ops = [dict(op=op, left="now", right="prior") for op in ("subtract", "divide", "ratio_percent", "yoy_growth")]
        data = self.submit(facts=[self.fact, self.prior], calculations=ops)
        self.assertEqual([r["value"] for r in data["outputs"][2:]], ["250", "1.25", "125.00", "25.00"])
        line = "| 合格率 | 90.35% | 88.10% | 2.25% |"
        a = dict(self.fact, id="a", quote=line, label="合格率", value="90.35", unit="%")
        b = dict(a, id="b", year=2023, value="88.10")
        data = self.submit(facts=[a, b], calculations=[dict(op="pp_diff", left="a", right="b")])
        self.assertEqual(data["outputs"][-1]["value"], "2.25")
        for bad in (dict(ops[0], left="other"), dict(ops[0], right="a"), dict(ops[1], value="10"),
                    dict(ops[-1], left="prior", right="now")):
            self.assertIn("error", self.submit(calculations=[bad]))

    def test_decimal_between_dag_and_prose_with_unit_conversion(self):
        ref = dict(doc_id="b", chunk_id="m", data_year=2024, source_report_year=2024, physical_page=6)
        row = dict(metric="revenue", data_year=2024, value="246800", unit="元", sources=[ref])
        self.tools.ledger.register([row], "consolidated", "乙")
        fact = dict(self.fact, quote="2024年维护费用为12.34万元", label="维护费用", value="12.34", unit="万元")
        op = dict(op="divide", left="m1", right="now")
        item = dispatch([call("ground_evidence_and_calculate", facts=[fact], calculations=[op])], self.tools)
        result = dict(missing=[])
        _compose(result, dict(steps=[item], outcome="answer", text=""))
        calc = result["calculations"][0]
        self.assertEqual(calc["computed_value"], "2")
        self.assertEqual([result["references"][x["ref"]-1]["company"] for x in calc["operands"]], ["乙", "甲"])
        self.assertIn("2倍", result["answer"])
        self.assertIn("error", self.submit(facts=[dict(fact, id="bad", unit="元")]))

    def claim(self, text, *quotes, body=None, kind="source_fact"):
        self.tools.ledger.hits["other"]["text"] = body or "\n".join(quotes)
        return self.submit(analysis=[dict(kind=kind, point=text, refs=["other"] * len(quotes), quotes=list(quotes))])

    def test_claim_component_scope_and_cropped_quote(self):
        for claim, quote in (("费用合计增加", "其中：运输费用增加"), ("销量整体上升", "子项销量上升"),
                             ("支出总额减少", "分项支出减少"), ("费用总计减少", "费用小计减少")):
            with self.subTest(claim=claim):
                self.assertEqual(self.claim(claim, quote, kind="inference")["error"], "grounding_rejected")
        self.assertIn("error", self.claim("费用整体下降", "运费下降", body="其中：运费下降"))
        self.assertIn("error", self.claim("费用合计下降", "其中：运费下降", "收入合计下降"))
        self.assertNotIn("error", self.claim("不能据此推断费用整体增加", "其中：运费增加"))
        self.assertNotIn("error", self.claim("运费增加，费用合计下降", "其中：运费增加", "费用合计下降"))

    def test_claim_direction_requires_same_subject_and_comparison(self):
        for claim, quote in (("收入增加", "收入同比下降"), ("销量明显上升", "本期销量减少"),
                             ("毛利下降", "毛利增加"), ("净额减少", "净额同比大幅上升")):
            with self.subTest(claim=claim):
                self.assertIn("方向", self.claim(claim, quote)["reason"])
        for claim, quote in (("收入增加", "成本下降"), ("收入上升", "其他收入下降"),
                             ("销量未上升", "销量下降"), ("销量增长", "销量下降幅度收窄"),
                             ("销量同比增长", "销量环比下降"), ("利润下降", "利润下降，费用增加")):
            with self.subTest(claim=claim):
                self.assertNotIn("error", self.claim(claim, quote))

    def test_claim_total_sign_and_reversed_periods(self):
        part = "| 分项 | -2 | 7 |"
        total = "| 合计 | 8,900 | 1,200 |"
        body = "\n".join(["| 项目 | 上期金额 | 本期金额 |", "| --- | --- | --- |", part, total])
        self.assertIn("正负", self.claim("分项由负转正，收益合计亦由负转正", part, total, body=body)["reason"])
        self.assertIn("方向", self.claim("收益合计增长", total, body=body)["reason"])
        self.assertNotIn("error", self.claim("分项由负转正，收益合计下降", part, total, body=body))
        self.assertNotIn("error", self.claim("收益合计由负转正", "| 合计 | 2 | (5) |",
                                             body="| 名称 | 本期 | 上期 |\n| 合计 | 2 | (5) |"))

    def test_claim_unlabelled_row_cannot_establish_column_scope(self):
        self.assertIn("无行名", self.claim("本期变动中处置一栏为空", "| 121 |  | 37 |")["reason"])
        self.assertNotIn("error", self.claim("材料子项处置栏为空", "| 材料 | 121 |  | 37 |"))

    def test_analysis_only_with_ordered_anchors(self):
        for patch in (dict(refs=["c"]), dict(quotes=[]), dict(quotes=["客户延迟付款"]),
                      dict(refs=["other", "c"]), dict(point="增加，999万元")):
            self.assertIn("error", self.submit(analysis=[dict(self.point, **patch)]))
        inference = dict(kind="inference", point="不宜外推为持续改善。",
                         evidence=[dict(chunk_id="c", quote=self.line),
                                   dict(chunk_id="other", quote=self.point["quotes"][0])])
        item = dispatch([call("ground_evidence_and_calculate", analysis=[self.point, inference])], self.tools)
        result = dict(missing=[])
        _compose(result, dict(steps=[item], outcome="answer", text=""))
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["analysis"][1]["refs"], [2, 1])
        self.assertEqual(result["analysis"][1]["quotes"], [self.line, self.point["quotes"][0]])
        self.assertEqual([r["pages"] for r in result["references"]], [[20], [19]])
        self.assertIn("分析推断", result["answer"])

    def test_folds_old_search_only_and_signs_using_original_text(self):
        t = self.tools
        t.ledger = EvidenceLedger()
        t.coverage, t.seen_chunks, t.allowed, t.by_company = {}, set(), {"d"}, {"甲": {2024: "d"}}
        t.report_years, t.catalog = {"d": 2024}, {"d": {"source": "a.pdf"}}
        t.directory, t.store = Mock(), Mock()
        t.directory.resolve.return_value = SimpleNamespace(status="unique", companies=["甲"])
        text = "背景" * 100 + "\n" + self.text
        t.store.search_tables.return_value = [Mock(chunk=dict(chunk_id="c", doc_id="d", pages=[19], company="甲",
                                                              has_table=True, text=text))]
        client = Mock()
        client.generate_response.side_effect = [
            reply(call("search_filings", company="甲", years=[2024], query="交付", channel="tables")),
            reply(call("get_kb_coverage")), reply(call("get_kb_coverage")),
            reply(call("ground_evidence_and_calculate", facts=[self.fact], complete=True))]
        record = conversation("交付量", [], t, client)
        self.assertEqual(record["outcome"], "answer")
        self.assertEqual(record["steps"][0]["results"][0]["result"]["hits"][0]["text"], text)
        self.assertEqual(record["steps"][-1]["results"][0]["verified_rows"][0]["value"], "1250")
        def sent(i):
            messages = client.generate_response.call_args_list[i].args[0]
            return json.loads(next(m["content"] for m in messages if m["role"] == "tool"))["hits"][0]
        self.assertEqual(sent(2)["text"], text)
        self.assertEqual(set(sent(3)), {"chunk_id", "doc_id", "pages", "summary"})
        self.assertNotIn(self.line, sent(3)["summary"])
