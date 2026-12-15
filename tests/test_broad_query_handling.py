"""Offline contracts for broad queries through the daily answer and service paths."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from financial_report_rag.generation.answer_service import answer_from_evidence, answer_question
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from financial_report_rag.pipeline_trace import current_trace_stages
from financial_report_rag.retrieval.bm25_store import BM25Store
from financial_report_rag.retrieval.index_identity import HYBRID_INDEX_SCHEMA
from financial_report_rag.retrieval.query_rewrite import analyze_broad_query, plan_query
from financial_report_rag.retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig
from financial_report_rag.retrieval.vector_store import SearchResult
from financial_report_rag.service.api import create_app
from financial_report_rag.service.query_contextualizer import contextualize_query
from financial_report_rag.service.session_store import SessionStore

from tests.test_answer_service import execution, receipt
from tests.test_stage13_service_and_sessions import COMPANY, make_pdf, read_events


ISSUERS = (COMPANY, "上海汽车集团股份有限公司", "重庆长安汽车股份有限公司")
OVERVIEW = "分析一下比亚迪2024年的整体经营和财务表现"
COMPARISON = "对比三家车企2024年的整体财务表现"
ROOT = Path(__file__).resolve().parents[1]


def make_chunk(company, year, page, text, *, table=False, scope="unspecified"):
    doc_id = f"{ISSUERS.index(company)}-{year}"
    return {"chunk_id": f"{doc_id}-{page}", "doc_id": doc_id, "pages": [page],
            "source": f"{doc_id}.pdf", "company": company, "text": text,
            "embedding_text": text, "has_table": table, "table_kind": "data" if table else None,
            "statement_scope": scope, "report_period": {"start": f"{year}-01-01", "end": f"{year}-12-31"}}


def make_index(path):
    chunks = []
    for company, year in [(issuer, 2024) for issuer in ISSUERS] + [(COMPANY, 2023)]:
        chunks.extend([
            make_chunk(company, year, 2, f"合并利润表\n单位：元\n| 项目 | {year}年 |\n"
                       "| --- | --- |\n| 营业收入 | 120 |\n| 归母净利润 | 30 |",
                       table=True, scope="consolidated"),
            make_chunk(company, year, 5, f"合并资产负债表\n单位：元\n| 项目 | {year}年 |\n"
                       "| --- | --- |\n| 资产总计 | 300 |\n| 负债合计 | 160 |",
                       table=True, scope="consolidated"),
            make_chunk(company, year, 9, "管理层讨论与分析\n研发投入主要投向新能源汽车业务。"),
            make_chunk(company, year, 12, "可能面对的风险\n原材料价格波动可能增加采购成本。"),
            make_chunk(company, year, 15, "母公司利润表\n| 营业收入 | 999 |",
                       table=True, scope="parent"),
        ])
    (path / "chunks_meta.jsonl").write_text(
        "".join(json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks), encoding="utf-8")
    BM25Store.from_chunks(chunks, tokenizer="fallback").save(path / "bm25.pkl")
    return RoutedRetriever(RoutedRetrieverConfig(index_dir=str(path)))


class BroadQueryTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.retriever = make_index(self.path)

    def ask(self, query, **options):
        options.setdefault("dry_run", True)
        client_factory = options.pop("client_factory", lambda: self.fail("Unexpected generation"))
        return answer_question(lambda: self.retriever, query, client_factory=client_factory, **options)

    def test_clarification_short_circuits_official_service(self):
        cases = {"看看财报": ["company", "year", "metric_or_topic"],
                 "分析一下": ["company", "year", "metric_or_topic"],
                 "车企怎么样": ["company", "year", "metric_or_topic"],
                 "营收多少？": ["company", "year"],
                 "2024年净利润是多少？": ["company"]}
        for query, missing in cases.items():
            with self.subTest(query=query):
                result, _ = self.ask(query, agent_mode="auto", dry_run=False)
                self.assertEqual(result["status"], "not_found")
                card = result.get("clarification") or {}
                self.assertTrue(card.get("needed"))
                self.assertEqual(card["missing_slots"], missing)
                self.assertEqual(card["available_scope"]["companies"], sorted(ISSUERS))
                self.assertEqual(card["available_scope"]["years"], [2023, 2024])
                self.assertGreaterEqual(len(card["suggested_queries"]), 3)
                self.assertEqual(result["references"], [])
                self.assertEqual(result["generation_requests"], 0)
                trace = result["pipeline_trace"]
                self.assertEqual(trace["schema"], "financial.pipeline_trace.v1")
                stages = current_trace_stages(trace)
                self.assertEqual(len(stages), 10)
                self.assertEqual(stages["boundary"]["output"]["code"], "clarification_required")
                self.assertEqual(stages["retrieval"]["output"]["retrieval_calls"], 0)

    def test_guards_preserve_specific_and_unhandled_queries(self):
        for query in ("特斯拉2024年营业收入是多少？", "宁德时代研发费用", "高端医疗器械政策",
                      "2024年营收最高的是哪家车企？", "筛选2024年营收超过100亿元的公司",
                      "长安汽车2026年一季度营业收入是多少？",
                      "比亚迪2024年合并口径营业收入是多少？", "比亚迪2024年营收怎么样",
                      "比亚迪与上汽2024年归母净利润差额",
                      "上汽2024年经营现金流为何增长",
                      "比亚迪2024年合并口径资产负债率是多少？"):
            with self.subTest(query=query):
                coverage = self.retriever.assess_coverage(query)
                self.assertEqual(getattr(plan_query(query, coverage, "fact"), "broad_mode", None), "specific")
        result, _ = self.ask("长安汽车2026年一季度营业收入是多少？")
        self.assertEqual(current_trace_stages(result["pipeline_trace"])["boundary"]["output"]["code"],
                         "outside_registered_report_periods")
        self.assertNotIn("clarification", result)

    def test_legacy_policy_corpus_and_ambiguous_or_inactive_issuers(self):
        self.assertEqual(analyze_broad_query("看看财报", {"documents": []}).mode, "specific")
        coverage = self.retriever.assess_coverage("看看财报")
        coverage["governance"] = {"enabled": True, "active_doc_ids": ["0-2023", "2-2024"]}
        card = analyze_broad_query("营收", coverage).clarification
        self.assertEqual(card["available_scope"]["companies"], [ISSUERS[0], ISSUERS[2]])
        self.assertEqual(card["available_scope"]["years"], [2023, 2024])
        coverage["governance"]["active_doc_ids"] = ["0-2023"]
        self.assertEqual(analyze_broad_query("看看财报", coverage).clarification["available_scope"]["years"], [2023])
        coverage.update(allow_context=False, code="no_effective_report_version")
        self.assertIsNone(analyze_broad_query("看看财报", coverage).clarification)
        for doc in self.retriever.documents[:2]:
            doc["aliases"].append("共同简称")
        result, _ = self.ask("共同简称2024年营收")
        self.assertIn("多个发行人", result["clarification"]["reason"])

    def test_bm25_retains_table_and_prose_with_issuer_period_and_scope_boundaries(self):
        for query, kind, expected_docs in [
            (OVERVIEW, "summary", {"0-2024"}), (COMPARISON, "compare", {"0-2024", "1-2024", "2-2024"}),
        ]:
            with self.subTest(query=query):
                result, execution = self.ask(query)
                self.assertEqual(result["question_type"], kind)
                broad = result.get("broad_query") or {}
                self.assertEqual(broad.get("mode"), "broad_overview")
                expanded = broad["expanded_subqueries"]
                self.assertEqual({sub["company"] for sub in expanded},
                                 {ISSUERS[int(doc_id[0])] for doc_id in expected_docs})
                self.assertTrue(all("2024年" in sub["query"] and "2023年" not in sub["query"] for sub in expanded))
                trace = execution["record"]["retrieval_trace"]
                self.assertEqual(trace["broad_query"], broad)
                if kind == "compare":
                    self.assertEqual(set(trace["constraints"]["company_slots"]), set(ISSUERS))
                for doc_id in expected_docs:
                    contexts = [ctx.text for ctx in execution["formatted"].contexts if ctx.source == f"{doc_id}.pdf"]
                    self.assertTrue(any("营业收入" in text or "资产总计" in text for text in contexts), contexts)
                    self.assertTrue(any("研发投入主要" in text or "采购成本" in text for text in contexts), contexts)
                    self.assertTrue(all("999" not in text for text in contexts))

    def test_default_scope_metadata(self):
        result, execution = self.ask("比亚迪经营情况怎么样？")
        broad = result.get("broad_query") or {}
        self.assertIn("未指定年份，默认优先检索最新已披露年度年报", broad.get("assumed_defaults", []))
        self.assertIn("未指定报表口径，默认优先合并口径", broad["assumed_defaults"])
        self.assertTrue(result["follow_up_suggestions"])
        self.assertEqual({ref["doc_id"] for ref in execution["formatted"].references}, {"0-2024"})

    def test_cloud_hybrid_uses_aspects_with_one_vector_search(self):
        self.retriever.manifest["schema"] = HYBRID_INDEX_SCHEMA
        candidates = [SearchResult(1.0, 1, self.retriever.metadata[-1])]
        with patch.object(self.retriever, "vector_search", return_value=candidates) as vectors, \
             self.retriever.routing_options(retrieval_mode="hybrid", rerank_mode="off"):
            result, execution = self.ask(OVERVIEW)
        vectors.assert_called_once()
        self.assertEqual(result["question_type"], "summary")
        trace = execution["record"]["retrieval_trace"]
        self.assertEqual(trace["retrieval_mode_actual"], "hybrid")
        self.assertTrue(trace["broad_candidates"])
        self.assertTrue(any("研发投入主要" in ctx.text for ctx in execution["formatted"].contexts))
        self.assertEqual({ref["doc_id"] for ref in execution["formatted"].references}, {"0-2024"})

    def test_mixed_years_and_explicit_market_do_not_widen_coverage(self):
        result, execution = self.ask("对比所有车企2024年与2026年的整体财务表现")
        self.assertEqual(result["question_type"], "compare")
        broad = result["broad_query"]
        self.assertIn("当前知识库", broad["coverage_note"])
        self.assertTrue(any("2026年" in gap for gap in broad["missing_coverage"]))
        self.assertTrue(all("2026年" not in sub["query"] for sub in broad["expanded_subqueries"]))
        self.assertEqual({ref["doc_id"] for ref in execution["formatted"].references}, {"0-2024", "1-2024", "2-2024"})

    def test_detail_completion_and_new_questions(self):
        for prior, reply, expected in [
            ("营收多少？", "比亚迪 2024年", "比亚迪2024年营业收入是多少？"),
            ("营收多少？", "比亚迪、上汽 2024年", "比亚迪与上汽2024年营业收入有何差异？"),
            ("营收多少？", "2024年", "2024年营业收入是多少？"),
            ("营收多少？", "2024年 合并口径", "2024年合并口径营业收入是多少？"),
            ("看看财报", "比亚迪 2024年", "分析比亚迪2024年的整体财务与经营表现"),
            ("营收多少？", "看研发费用", "研发费用是多少？"),
            ("营收多少？", "长安汽车2024年净利润是多少？", None),
            ("营收多少？", "特斯拉 2024年", None),
        ]:
            with self.subTest(reply=reply):
                result, _ = self.ask(prior)
                rewrite = contextualize_query(reply, [{"turn_id": "1", "clarification": result.get("clarification")}],
                                              documents=self.retriever.documents)
                self.assertEqual(rewrite["standalone_query"], expected or reply)
                self.assertEqual(rewrite["rewritten"], expected is not None)
                if expected is not None:
                    self.assertTrue(rewrite["clarification_completed"])
                    self.assertEqual(rewrite["history_turns_used"], ["1"])

    def test_grounded_verifier_applies_to_broad_answers(self):
        class EvidenceModel:
            def __init__(self, invalid):
                self.invalid = invalid

            def generate_response(self, messages, **kwargs):
                self.messages = messages
                prompt = messages[-1]["content"]
                ref = next(int(block.split("]", 1)[0]) for block in prompt.split("[资料")[1:]
                           if "研发投入主要投向新能源汽车业务。" in block)
                data = {"status": "answered", "facts": [], "calculations": [], "missing": [],
                        "analysis": [{"point": "研发投入主要投向新能源汽车业务。", "kind": "source_fact",
                                      "refs": [ref], "quotes": ["伪造引文" if self.invalid else
                                                                 "研发投入主要投向新能源汽车业务。"]}]}
                return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
                    message=SimpleNamespace(content=json.dumps(data, ensure_ascii=False)))])

        for invalid in (False, True):
            model = EvidenceModel(invalid)
            result, _ = self.ask(OVERVIEW, dry_run=False, client_factory=lambda: model)
            self.assertIn("现金流与资产负债", model.messages[0]["content"])
            if invalid:
                self.assertEqual(result["status"], "not_found")
                self.assertFalse(result["references"])
            else:
                self.assertIn(result["status"], {"answered", "partial"})
                self.assertTrue(result["references"])

    def test_broad_answer_rejects_wrong_company_year_scope_and_amount(self):
        for overrides in ({"company": "特斯拉"}, {"period": "2023年"}, {"scope": "母公司"}, {"value": "99999"},
                          {"label": "营业成本"}, {"unit": "万元"}, {}):
            with self.subTest(overrides=overrides):
                def generate(messages, **kwargs):
                    ref = next(int(block.split("]", 1)[0]) for block in messages[-1]["content"].split("[资料")[1:]
                               if "| 营业收入 | 120 |" in block)
                    fact = {"company": COMPANY, "period": "2024年", "scope": "合并", "label": "营业收入",
                            "unit": "元", "ref": ref, "value": "120", "quote": "| 营业收入 | 120 |", **overrides}
                    body = {"status": "answered", "facts": [fact], "analysis": [], "calculations": [], "missing": []}
                    return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
                        message=SimpleNamespace(content=json.dumps(body, ensure_ascii=False)))])

                result, _ = self.ask(OVERVIEW, dry_run=False,
                                     client_factory=lambda: SimpleNamespace(generate_response=generate))
                self.assertEqual(bool(result["facts"]), not overrides)
                if overrides:
                    self.assertEqual(result["status"], "not_found")
                    self.assertFalse(result["references"])
                    self.assertTrue(any("未获核验" in gap for gap in result["missing"]))

    def test_broad_fact_metadata_uses_the_cited_row_and_comparative_column(self):
        source = ("合并利润表\n单位：人民币元\n| 项目 | 2024年 | 2023年 | 同比（%） |\n| --- | --- | --- | --- |\n"
                  "| 营业收入 | 120 | 100 | 20 |\n| 营业成本（万元） | 90 | 80 | 12.5 |")
        evidence = execution(source)
        evidence["coverage"].update(broad_query={"missing_coverage": [], "coverage_note": ""}, documents=[
            {"doc_id": "byd", "sources": ["report.pdf"], "companies": [COMPANY], "aliases": ["比亚迪"],
             "periods": [("2024-01-01", "2024-12-31")]},
        ])
        good = {"company": "比亚迪", "period": "2023年度", "scope": "合并", "label": "营收",
                "unit": "元", "ref": 3, "value": "100", "quote": "| 120 | 100 |"}
        for overrides in ({}, {"period": "2024年"}, {"period": "2023年一季度"}, {"scope": "母公司"},
                          {"label": "营业成本"}, {"unit": "万元"}, {"unit": "%"}):
            with self.subTest(overrides=overrides):
                response = receipt({"status": "answered", "facts": [{**good, **overrides}]})
                result = answer_from_evidence(OVERVIEW, "summary", evidence, client_factory=lambda: SimpleNamespace(
                    generate_response=lambda *args, **kwargs: response))
                self.assertEqual(result["status"], "not_found" if overrides else "answered", result["answer"])


class BroadQueryEntryPointTests(unittest.TestCase):
    def test_api_and_stream_persist_clarifications_in_sqlite(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            kb = KnowledgeBase(path / "kb")
            self.assertEqual(kb.init(vector_backend="bm25")["status"], "published")
            pdf = make_pdf(path / "byd.pdf")
            self.assertEqual(kb.add(pdf, filing_date="2025-04-01")["status"], "published")
            other = make_pdf(path / "other.pdf", company=ISSUERS[1])
            self.assertEqual(kb.add(other, filing_date="2025-04-02")["status"], "published")
            db = path / "sessions.sqlite"
            app = create_app(index_dir=kb.root, session_db=db, trace_dir=path / "traces",
                             feedback_dir=path / "feedback")
            with TestClient(app) as client:
                session = client.post("/v1/sessions").json()["session_id"]
                base = {"session_id": session, "retrieval_mode": "bm25", "dry_run": True}
                first = client.post("/v1/qa", json={**base, "question": "营收多少？"}).json()
                self.assertEqual((first.get("clarification") or {}).get("missing_slots"), ["company", "year"])
                self.assertEqual(first["missing"], [first["clarification"]["reason"]])
                self.assertEqual(first["pipeline_trace_summary"]["retrieval_calls"], 0)
                response = client.post("/v1/qa/stream", json={**base, "question": "2024年"})
                events = read_events(response.text)
                second = next(event for name, event in events if "clarification" in event)
                self.assertEqual(second["clarification"]["missing_slots"], ["company"])
                third = client.post("/v1/qa", json={**base, "question": "比亚迪"}).json()
                self.assertEqual(third["session_rewrite"]["standalone_query"], "比亚迪2024年营业收入是多少？")
                self.assertNotIn("clarification", third)
                overview = client.post("/v1/qa", json={**base, "question": OVERVIEW}).json()
                self.assertEqual(overview["broad_query"]["mode"], "broad_overview")
                self.assertTrue(overview["follow_up_suggestions"])
            turns = SessionStore(db).get_session(session)["turns"]
            self.assertEqual(turns[0]["clarification"], first["clarification"])
            self.assertEqual(turns[1]["clarification"], second["clarification"])
            self.assertIsNone(turns[2]["clarification"])

    def test_demo_includes_existing_samples_and_the_overview(self):
        spec = importlib.util.spec_from_file_location("broad_demo", ROOT / "demo/app.py")
        module = importlib.util.module_from_spec(spec)
        import sys
        sys.modules[spec.name] = module
        self.addCleanup(sys.modules.pop, spec.name)
        spec.loader.exec_module(module)
        samples = module.sample_questions()
        self.assertEqual(samples.get("宽泛总览"), ("auto", OVERVIEW))
        self.assertGreaterEqual(len(samples), 6)
