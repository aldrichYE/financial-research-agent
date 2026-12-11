"""Exercise grounded multi-turn memory through the same pipeline as the UI and API."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from fastapi.testclient import TestClient
import pymupdf

from financial_report_rag.generation.answer_service import answer_question
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from financial_report_rag.pipeline_trace import PIPELINE_STAGES, PIPELINE_TRACE_SCHEMA, current_trace_stages
from financial_report_rag.service.api import create_app
from financial_report_rag.service.context_mode import recap_session_findings, resolve_context
from financial_report_rag.service.memory_store import SessionWorkingMemory, evaluate_findings, make_verified_finding
from financial_report_rag.service.retriever_pool import RetrieverPool
from financial_report_rag.service.session_store import SessionStore, persist_session_turn


BYD = "比亚迪股份有限公司"
SAIC = "上海汽车集团股份有限公司"
PIN = "kb-current"
DOCS = [
    {"doc_id": "byd", "companies": [BYD], "periods": [["2025-01-01", "2025-12-31"]]},
    {"doc_id": "saic", "companies": [SAIC], "periods": [["2024-01-01", "2024-12-31"]]},
]
FACT = "比亚迪25年研发费用多少？"
ANALYSIS = "为什么比亚迪25年毛利率提升了？"
COMPARE = "对比比亚迪和上汽25年盈利能力"
QUALITATIVE = "比亚迪25年报里提了哪些供应链风险？"
SUMMARY = "总结比亚迪2025年报经营亮点"
RISKS = ("原材料价格波动带来采购成本风险。", "关键零部件断供可能影响生产。")
MEASURE = "公司通过多元化采购降低关键零部件断供风险。"


def traced_result(query, *, facts=(), points=(), calculations=(), anchor=True, dry_run=False):
    outputs = {
        "prepare": {"query": query, "coverage": {"documents": DOCS}},
        "classify": {"question_type_actual": "summary" if query == SUMMARY else "fact"},
        "answer": {
            "status": "answered", "dry_run": dry_run, "citation_anchored": anchor,
            "facts": list(facts), "calculations": list(calculations),
            "analysis": [{"kind": "source_fact", "point": point, "refs": [ref], "quotes": [point]}
                         for point, ref in points],
            "references": [{"ref_id": "资料1", "doc_id": "byd", "source": "byd.pdf", "pages": [7]},
                           {"ref_id": "资料2", "doc_id": "saic", "source": "saic.pdf", "pages": [8]}],
            "answer": "UNVERIFIED_FREE_TEXT [资料1]",
        },
    }
    trace = {"schema": PIPELINE_TRACE_SCHEMA, "kb_version_id": PIN, "run_id": "run",
             "stages": [{"stage": stage, "output": outputs.get(stage, {})} for stage in PIPELINE_STAGES]}
    return {"kb_version_id": PIN, "run_id": "run", "status": "answered", "pipeline_trace": trace}


def fact(company=BYD, ref=1, period="2025年"):
    return {"label": "研发费用", "company": company, "period": period, "scope": "合并",
            "unit": "元", "value": "900", "ref": ref}


def finding(query, **fields):
    value = make_verified_finding(traced_result(query, **fields), as_of_date=None)
    if value:
        return {**value, "finding_id": "finding", "turn_id": "prior"}


def memory_for(query, evidence=None, **turn_fields):
    return {"documents": DOCS, "findings": [evidence] if evidence else [],
            "history": [{"turn_id": "prior", "original_query": query, "kb_version_id": PIN,
                         "as_of_date": None, "status": "answered", **turn_fields}]}


def resolve(query, memory, version=PIN, cutoff=None, mode="session_working"):
    return resolve_context(query, mode, memory=memory, identity={"kb_version_id": version},
                           as_of_date=cutoff, session_id="session")


class FindingTests(unittest.TestCase):
    def test_five_types_and_bound_payload(self):
        cases = [
            (FACT, "fact", "研发费用", {"facts": [fact()]}),
            (ANALYSIS, "analysis", "毛利率变动原因", {"points": [("成本下降推动毛利率提升。", 1)]}),
            (COMPARE, "compare", "盈利能力对比", {"facts": [fact(), fact(SAIC, 2, "2024年")]}),
            (QUALITATIVE, "qualitative", "供应链风险", {"points": [(point, 1) for point in RISKS]}),
            (SUMMARY, "summary", None, {"points": [("出口规模提升。", 1)]}),
        ]
        findings = []
        for index, (query, kind, topic, fields) in enumerate(cases):
            with self.subTest(kind=kind):
                row = finding(query, **fields)
                self.assertIsNotNone(row)
                self.assertEqual(row["finding_type"], kind)
                self.assertIn(BYD, row["company"])
                self.assertIn(2025, row["periods"])
                self.assertTrue(row["topic"])
                if topic:
                    self.assertEqual(row["topic"], topic)
                section = "facts" if "facts" in fields else "points"
                self.assertEqual(row["payload"][section][0]["references"][0]["pages"], [7])
                self.assertNotIn("UNVERIFIED_FREE_TEXT", json.dumps(row, ensure_ascii=False))
                if kind == "qualitative":
                    self.assertEqual(row["company"], [BYD])
                    self.assertEqual(row["periods"], [2025])
                    self.assertEqual(row["metrics"], [])
                    self.assertEqual(row["payload"]["points"][1]["ordinal"], 2)
                findings.append({**row, "run_id": f"run-{index}", "finding_id": f"finding-{index}"})
        recap = recap_session_findings(findings, PIN, None)
        self.assertEqual([row["finding_type"] for row in recap["findings"]], [case[1] for case in cases])
        self.assertEqual(recap["answer"].count("run_id="), 5)
        self.assertIn("第7页", recap["answer"])

    def test_stale_payload_and_legacy_fields(self):
        calculation = {"status": "verified", "label": "研发费用差额", "computed_value": "12",
                       "result_unit": "元", "operands": [fact(), fact(period="2024年")]}
        row = finding(FACT, facts=[fact()], calculations=[calculation])
        self.assertEqual(row["statement_scope"], "consolidated")
        self.assertIn("12元", row["payload"]["calculations"][0]["summary"])
        for pin, cutoff in (("new-version", None), (PIN, "2026-06-01")):
            stale, = evaluate_findings([row], pin, cutoff)
            self.assertEqual(stale["status"], "stale")
            self.assertEqual(stale["payload"], {})
            self.assertEqual(stale["verified_summary"], [])
            self.assertEqual(stale["references"], [])
        valid, = evaluate_findings([row], PIN, None)
        self.assertEqual(valid["payload"], row["payload"])

    def test_requires_anchored_physical_pages_for_each_item(self):
        result = traced_result(QUALITATIVE, points=[(RISKS[0], 1), (RISKS[1], 2)])
        for change in ({"references": []}, {"dry_run": True}, {"citation_anchored": False},
                       {"references": [{"ref_id": "资料1", "source": "web.html", "pages": [1]}]},
                       {"references": [{"ref_id": "资料1", "source": "byd.pdf", "pages": [True]}]},
                       {"analysis": []}):
            with self.subTest(change=change):
                invalid = deepcopy(result)
                current_trace_stages(invalid["pipeline_trace"])["answer"]["output"].update(change)
                self.assertIsNone(make_verified_finding(invalid, as_of_date=None))
        answer = current_trace_stages(result["pipeline_trace"])["answer"]["output"]
        answer["references"][0]["source"] = "https://wrong.example/report.pdf"
        answer["analysis"].append({"kind": "source_fact", "point": "混入无效页", "refs": [1, 2],
                                   "quotes": ["假", RISKS[1]]})
        row = make_verified_finding(result, as_of_date=None)
        self.assertEqual(row["verified_summary"], [RISKS[1]])
        self.assertEqual(row["company"], [SAIC])
        self.assertEqual(row["periods"], [2024])

    def test_analysis_without_document_binding_never_borrows_query_company_or_year(self):
        result = traced_result(QUALITATIVE, points=[(RISKS[0], 1)])
        prepare = current_trace_stages(result["pipeline_trace"])["prepare"]["output"]
        prepare["coverage"]["documents"] = []
        row = make_verified_finding(result, as_of_date=None)
        self.assertEqual(row["company"], [])
        self.assertEqual(row["periods"], [])

    def test_saved_finding_must_belong_to_the_turn_being_persisted(self):
        trusted = traced_result(QUALITATIVE, points=[(RISKS[0], 1)])
        public = {**trusted, "run_id": "different-run", "answer": "别轮回答", "references": []}
        rewrite = resolve(QUALITATIVE, {"documents": DOCS}).rewrite
        with TemporaryDirectory() as directory:
            store = SessionStore(Path(directory) / "sessions.sqlite")
            session = store.create_session()
            persist_session_turn(store, session, rewrite, public, as_of_date=None, trace_path="trace.json",
                                 verified_result=trusted, record_memory=True)
            self.assertFalse(SessionWorkingMemory(store).get_findings(session["session_id"]))


class ResolutionTests(unittest.TestCase):
    def test_free_form_followups_preserve_intent_and_report_anchor(self):
        cases = [
            (FACT, "根据这个参数怎么分析？", ("研发费用", "怎么分析")),
            (FACT, "这个参数对明年有啥影响？", ("研发费用", "2026年", "影响")),
            (ANALYSIS, "其中成本下降主要靠什么？", ("毛利率变动原因", "成本下降", "主要靠什么")),
            (COMPARE, "那前者现金流呢？", ("现金流",)),
            (COMPARE, "这两家明年谁风险更大？", (SAIC, "2026年", "谁风险更大")),
        ]
        for prior, question, words in cases:
            with self.subTest(question=question):
                row = resolve(question, memory_for(prior)).rewrite
                self.assertTrue(row["rewritten"])
                self.assertEqual(row["history_turns_used"], ["prior"])
                for word in (BYD, "2025年", *words):
                    self.assertIn(word, row["standalone_query"])
                if "前者" in question:
                    self.assertNotIn(SAIC, row["standalone_query"])
        self.assertEqual(resolve("这个参数对明年有啥影响？", memory_for(FACT)).rewrite["resolved_slots"]["root_goal"], "研发费用")

    def test_numbered_points_require_a_matching_verified_turn(self):
        evidence = finding(QUALITATIVE, points=[(point, 1) for point in RISKS])
        for question in ("针对第2条公司有什么应对措施？", "针对第二个风险，公司有什么应对措施？"):
            row = resolve(question, memory_for(QUALITATIVE, evidence)).rewrite
            self.assertIn(RISKS[1].rstrip("。"), row["standalone_query"])
            self.assertNotIn(RISKS[0], row["standalone_query"])
        for question in ("针对第3条公司有什么应对措施？", "针对第2条公司有什么应对措施？"):
            other = memory_for(QUALITATIVE, evidence)
            if "2" in question:
                other["history"].append({**other["history"][0], "turn_id": "new", "original_query": ANALYSIS})
            self.assertFalse(resolve(question, other).rewrite["rewritten"])

    def test_ordinal_does_not_assign_another_issuers_point_to_the_previous_company(self):
        evidence = finding(QUALITATIVE, points=[(RISKS[0], 1), (RISKS[1], 2)])
        memory = memory_for(QUALITATIVE, evidence)
        state = resolve("针对第2条公司有什么应对措施？", memory)
        self.assertFalse(state.rewrite["rewritten"])
        self.assertFalse(state.session_background)

    def test_verified_document_supplies_an_omitted_report_period(self):
        prior = "比亚迪年报里提了哪些供应链风险？"
        evidence = finding(prior, points=[(point, 1) for point in RISKS])
        state = resolve("针对第2条公司有什么应对措施？", memory_for(prior, evidence))
        self.assertIn(f"{BYD}2025年", state.rewrite["standalone_query"])
        self.assertIn(RISKS[1], state.session_background)

    def test_concept_switch_and_snapshot_cutoff_isolation(self):
        old = memory_for(FACT, finding(FACT, facts=[fact()]))
        for question in ("什么是自由现金流？", "ROE怎么计算？", "毛利率和净利率有什么区别？"):
            profiled = {**old, "profile_id": "research", "profile": {"watchlist_companies": [BYD]},
                        "constraints": {"focus_companies": [BYD], "statement_scope": "parent"}}
            state = resolve(question, profiled, mode="profile_memory")
            self.assertEqual(state.rewrite["standalone_query"], question)
            self.assertEqual(state.rewrite["resolved_slots"]["company"], [])
            self.assertFalse(state.session_background)
        changed = resolve("上汽集团2024年总资产多少？", old)
        switch = changed.rewrite
        self.assertEqual(switch["resolved_slots"]["company"], [SAIC])
        self.assertEqual(switch["resolved_slots"]["year"], ["2024年"])
        self.assertNotIn(BYD, switch["standalone_query"])
        self.assertFalse(changed.session_background)
        for version, cutoff in (("new-version", None), (PIN, "2026-06-01"), (None, None)):
            state = resolve("这个参数对明年有啥影响？", old, version, cutoff)
            self.assertFalse(state.rewrite["rewritten"])
            self.assertFalse(state.session_background)
        self.assertIsNotNone(resolve("把刚才聊的整理成纪要", old).shortcut)
        self.assertIsNone(resolve("总结比亚迪2025年报经营亮点", old).shortcut)


BACKGROUND_HEADING = "已核验会话背景"
HISTORY_ONLY = "历史报告另有一条当前资料没有的证据。"
FOLLOW_UP = "针对第2条公司有什么应对措施？"


class Model:
    config = SimpleNamespace(model="offline-fixture")

    def __init__(self, responses):
        self.responses = iter(responses)
        self.messages = []

    def generate_response(self, messages, **options):
        self.messages.append(messages)
        points = [{"point": text, "kind": "source_fact", "citations": [{"ref": 1, "quote": quote}]}
                  for text, quote in next(self.responses)]
        body = json.dumps({"status": "answered", "analysis": points}, ensure_ascii=False)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
                                                       message=SimpleNamespace(content=body))])


class FormalPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory(prefix="universal-memory-")
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        source = cls.root / "2025-byd.pdf"
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            for i, line in enumerate([f"{BYD} 2025年年度报告", "供应链风险", *RISKS, MEASURE]):
                page.insert_text((45, 65 + i * 32), line, fontname="china-s", fontsize=11)
            pdf.save(source)
        cls.kb = KnowledgeBase(cls.root / "kb")
        first = cls.kb.init(vector_backend="bm25")
        if first["status"] != "published":
            raise AssertionError(first)
        added = cls.kb.add(source, filing_date="2026-04-01")
        if added["status"] != "published":
            raise AssertionError(added)
        cls.pin = added["kb_version_id"]

    def test_answer_question_enforces_prompt_budget_and_current_citations(self):
        old = finding(QUALITATIVE, points=[(RISKS[0], 1), (HISTORY_ONLY, 1)])
        history = [{"turn_id": "prior", "original_query": QUALITATIVE, "kb_version_id": self.pin,
                    "status": "answered", "as_of_date": None, "answer": "FREE_DRAFT_SHOULD_NEVER_APPEAR"}]
        older = [{**old, "finding_id": f"old-{i}", "turn_id": f"old-{i}", "run_id": f"old-run-{i}",
                  "verified_summary": [f"历史主线{i}" * 500]} for i in range(25)]
        old = {**old, "kb_version_id": self.pin}
        findings = [{**row, "kb_version_id": self.pin} for row in older] + [old]
        findings.append({**old, "turn_id": "stale", "kb_version_id": "stale",
                         "verified_summary": ["STALE_CONTENT"], "finding_id": "stale"})
        model = Model([[(MEASURE, MEASURE), ("混用历史引文", HISTORY_ONLY)], [(MEASURE, MEASURE)]])
        pool = RetrieverPool()
        self.addCleanup(pool.close_all)
        with pool.acquire(self.kb.root) as (retriever, identity), retriever.routing_options(retrieval_mode="bm25"):
            memory = {"history": history, "findings": findings, "documents": retriever.documents}
            result, _ = answer_question(lambda: retriever, FOLLOW_UP, context_mode="session_working",
                                        index_identity=identity, memory_context=memory,
                                        client_factory=lambda: model)
            self.assertEqual(result["status"], "partial", result["answer"])
            self.assertEqual([point["point"] for point in result["analysis"]], [MEASURE])
            answer = current_trace_stages(result["pipeline_trace"])["answer"]["output"]
            self.assertTrue(answer["citation_anchored"])
            self.assertEqual(result["references"][0]["pages"], [1])
            system, user = [message["content"] for message in model.messages[0]]
            self.assertIn("本轮", system)
            self.assertIn("N1a", system)
            background = user.split(BACKGROUND_HEADING, 1)[1].split("问题：", 1)[0]
            self.assertIn(HISTORY_ONLY, background)
            self.assertIn("历史主线0", background)
            self.assertNotIn("STALE_CONTENT", background)
            self.assertNotIn("FREE_DRAFT_SHOULD_NEVER_APPEAR", user)
            lines = [line for line in background.splitlines() if line.startswith("{")]
            self.assertLessEqual(len("\n".join(lines)), 1200)
            self.assertLessEqual(len(lines), 3)
            self.assertTrue(all(json.loads(line)["结论"] for line in lines))
            explicit = "比亚迪2025年报告披露的供应链风险应对措施有哪些？"
            standalone, _ = answer_question(lambda: retriever, explicit, context_mode="stateless",
                                            index_identity=identity, memory_context=memory,
                                            client_factory=lambda: model)
            self.assertEqual(standalone["status"], "answered")
            self.assertNotIn(BACKGROUND_HEADING, str(model.messages[1]))
            self.assertNotIn(HISTORY_ONLY, str(model.messages[1]))

    def test_api_persists_points_resolves_ordinal_and_recaps_without_model_call(self):
        model = Model([[(RISKS[0], RISKS[0]), ("伪造的草稿要点", "不在原文内的幻觉引文"), (RISKS[1], RISKS[1])],
                       [(MEASURE, MEASURE)]])
        with TemporaryDirectory(dir=self.root) as work:
            work = Path(work)
            db = work / "sessions.sqlite"
            app = create_app(index_dir=self.kb.root, session_db=db, trace_dir=work / "traces",
                             memory_db=work / "profile.sqlite", ops_db=work / "ops.sqlite",
                             feedback_dir=work / "feedback", api_token="universal-fixture",
                             client_factory=lambda: model)
            with TestClient(app, headers={"Authorization": "Bearer universal-fixture"}) as client:
                sid = client.post("/v1/sessions", json={"title": "风险跟踪"}).json()["session_id"]

                def qa(question, **settings):
                    response = client.post("/v1/qa", json={"session_id": sid, "question": question,
                                                          "retrieval_mode": "bm25", **settings})
                    self.assertEqual(response.status_code, 200, response.text)
                    return response.json()

                first = qa(QUALITATIVE)
                self.assertEqual(first["status"], "partial", first["answer"])
                pinned, = SessionWorkingMemory(SessionStore(db)).get_findings(sid)
                self.assertEqual(pinned["finding_type"], "qualitative")
                self.assertEqual(pinned["company"], [BYD])
                self.assertEqual(pinned["periods"], [2025])
                self.assertEqual([point["ordinal"] for point in pinned["payload"]["points"]], [1, 2])
                self.assertNotIn("伪造的草稿要点", str(pinned))
                bookmark = client.post("/v1/memory/profiles/research/bookmarks", json={
                    "title": "风险跟踪", "source_session_id": sid, "source_run_id": first["run_id"],
                })
                self.assertEqual(bookmark.status_code, 201, bookmark.text)
                bookmark = bookmark.json()
                self.assertEqual(bookmark["research_context"]["payload"], pinned["payload"])
                self.assertEqual(bookmark["research_context"]["finding_type"], "qualitative")
                next_turn = qa(FOLLOW_UP, context_mode="profile_memory", profile_id="research")
                self.assertEqual(next_turn["status"], "answered", next_turn["answer"])
                self.assertIn(RISKS[1].rstrip("。"), next_turn["session_rewrite"]["standalone_query"])
                self.assertIn(BACKGROUND_HEADING, str(model.messages[1]))
                saved = SessionStore(db).get_session(sid)["turns"][-1]["resolved_slots"]
                self.assertEqual(saved["root_goal"], "供应链风险")
                self.assertEqual(saved["active_focus"], "应对措施")
                recap = qa("把刚才聊的整理成纪要")
                self.assertEqual(recap["status"], "answered")
                self.assertEqual(len(model.messages), 2)
                self.assertEqual([f["run_id"] for f in recap["recap"]["findings"]],
                                 [first["run_id"], next_turn["run_id"]])
                self.assertIn("第1页", recap["answer"])
                self.assertEqual(len(SessionWorkingMemory(SessionStore(db)).get_findings(sid)), 2)


if __name__ == "__main__":
    unittest.main()
