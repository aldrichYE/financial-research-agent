"""Offline Stage 2 and public entry contracts on a real managed BM25 fixture."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from financial_report_rag.analysis import AnalysisEngine, AnalysisRequest, render_markdown
from financial_report_rag.analysis.evidence_collector import NOTE, _cashflow_notes
from financial_report_rag.analysis.narrator import _dimension, _verify
from financial_report_rag.analysis.router import route_analysis_query
from financial_report_rag.analysis.templates.profitability_cashflow import TEMPLATE_ID
from financial_report_rag.generation.citation_verifier import CitationVerifier
from financial_report_rag.generation.llm_client import OpenAIChatConfig
from financial_report_rag.request_context import request_id_headers, request_scope
from financial_report_rag.service.api import create_app, validate_route_auth_policy
from financial_report_rag.service.mcp_server import FinancialRagMCPServer
from test_stage2_financial_dag import BYD, fixture

QUERY = "帮我看看比亚迪近三年赚钱和回款质量咋样"
REASONS = {"profitability": "净利润下降主要系材料成本上升所致。",
           "cashflow_wc": "经营现金流减少主要系存货增加所致。"}


def evidence(result, identity, documents, mode):
    refs = []
    for name, text in REASONS.items():
        number = len(result.references) + len(refs) + 1
        refs.append(dict(ref_id=f"资料{number}", ref=number, dimensions=[name], company=BYD,
                         source="annual.pdf", pages=[1], section="MD&A", text=text, period=2025,
                         doc_id=result.request_resolved["allowed_doc_ids"][-1]))
    return refs, dict(retrieval_calls=2)


def response(messages, **kwargs):
    payload = json.loads(messages[-1]["content"])
    ref, quote = next(iter(payload["evidence"].items()))
    valid = dict(cause_status="disclosed", explanation="  " + quote, citations=[dict(ref=int(ref), quote=quote)])
    claims = [valid, dict(valid, explanation="利润增长999万元"),
              dict(valid, citations=[dict(ref=int(ref), quote="伪造引文")]),
              dict(valid, citations=[dict(ref=1, quote=quote)])]
    message = SimpleNamespace(content=json.dumps(dict(claims=claims, computed_metrics=[999])))
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=SimpleNamespace(total_tokens=12))


class CashflowNoteTests(unittest.TestCase):
    def test_cross_page_rows_stop_at_net_cash(self):
        chunks = [dict(pages=[page], text=text) for page, text in (
            (1, NOTE), (1, "固定资产折旧"), (2, "经营性应收项目的减少"),
            (3, "经营性应付项目的增加\n经营活动产生的现金流量净额"), (3, "财务费用"))]
        self.assertEqual(list(_cashflow_notes(chunks, 0)), chunks[:4])
        # Stop at the endpoint even with room left in the window.
        self.assertEqual(list(_cashflow_notes(chunks[:1] + chunks[2:], 0)), [chunks[0], *chunks[2:4]])

    def test_closed_table_ignores_next_page(self):
        anchor = dict(pages=[1], text=NOTE + "经营性应收项目的减少\n经营活动产生的现金流量净额")
        self.assertEqual(list(_cashflow_notes([anchor, dict(pages=[2], text="财务费用")], 0)), [anchor])

    def test_interrupted_table(self):
        anchor = dict(pages=[1], text=NOTE)
        for boundary in ("不涉及现金的重大投资和筹资活动", "82、财务费用", "本期财务费用增加。"):
            with self.subTest(boundary=boundary):
                chunks = [anchor, dict(pages=[2], text=boundary), dict(pages=[2], text="投资损失")]
                self.assertEqual(list(_cashflow_notes(chunks, 0)), [anchor])

    def test_merged_table_excludes_interleaved_page_prose(self):
        anchor = dict(pages=[1], text=NOTE, table_context="现金流量表补充资料")
        prose = dict(pages=[2], text="（2）取得子公司的现金净额", chunk_type="text")
        detail = dict(anchor, pages=[1, 2], text="| 经营性应收项目的减少 | 1 |", chunk_type="table")
        self.assertEqual(list(_cashflow_notes([anchor, prose, detail], 0)), [anchor, detail])

    def test_three_year_prompt_retains_discussion_and_bounds_sources(self):
        refs = {i: dict(period=2025 - i // 6, text="附注" if i % 6 < 4 else "MD&A")
                for i in range(24)}
        client = Mock()
        client.generate_response.side_effect = response
        _dimension("cashflow_wc", refs, {}, lambda: client)
        prompt = json.loads(client.generate_response.call_args.args[0][-1]["content"])
        self.assertEqual(prompt["evidence"], {str(i): refs[i]["text"] for i in range(18)})


class StageTwoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        identity = fixture(cls.root)
        cls.kb = identity["kb_root"]
        cls.version = identity["kb_version_id"]
        cls.documents = json.loads((Path(identity["snapshot_dir"]) / "catalog.json").read_text())
        cls.request = AnalysisRequest(TEMPLATE_ID, (BYD,), (2024, 2025), execution_mode="full_generation")

    def test_router(self):
        for question, years in [(QUERY, (2023, 2024, 2025)),
                                ("请评估比亚迪2023至2025年度盈利能力与经营现金流质量", (2023, 2024, 2025)),
                                ("比亚迪24年盈利和回款质量如何", (2024,)),
                                ("分析比亚迪23-25年利润与现金流背离", (2023, 2024, 2025))]:
            routed = route_analysis_query(question, self.documents)
            self.assertEqual((routed.companies, routed.periods), ((BYD,), years))
        routed = route_analysis_query("截至2025年4月1日，分析比亚迪母公司2024年利润和现金流", self.documents)
        self.assertEqual((routed.statement_scope, routed.periods, routed.as_of_date), ("parent", (2024,), "2025-04-01"))
        for q in ("比亚迪2024年营业收入是多少", "比亚迪与上汽集团盈利与现金流质量分析",
                  "库外汽车盈利与现金流质量分析", "比亚迪和特斯拉盈利与现金流质量分析", "比亚迪母公司和合并口径盈利与现金流质量分析",
                  "截至2025-02-30比亚迪盈利和回款质量如何"):
            self.assertIsNone(route_analysis_query(q, self.documents), q)

    def test_offline_and_no_evidence(self):
        factory = Mock(side_effect=AssertionError)
        engine = AnalysisEngine(self.kb, client_factory=factory)
        r = engine.run(replace(self.request, execution_mode="calc_plus_evidence", as_of_date="2025-04-01"))
        self.assertEqual(r.request_resolved["periods"], (2024,))
        self.assertEqual(r.trace_summary["retrieval_calls"], 4)
        self.assertTrue(all(c["doc_id"] in r.request_resolved["allowed_doc_ids"] for c in r.references))
        self.assertEqual(r.trace_summary["llm_calls"], 0)
        empty = AnalysisEngine(self.kb, evidence_collector=lambda *args: ([], {}), client_factory=factory)
        r = empty.run(self.request)
        self.assertEqual(r.narrative_attribution["status"], "not_disclosed")
        self.assertEqual(sum(g["code"] == "not_disclosed" for g in r.unconfirmed_items), 2)
        factory.assert_not_called()

    def test_profitability_requires_local_explanations(self):
        request = replace(self.request, execution_mode="calc_plus_evidence", as_of_date="2025-04-01")
        key = next(k for k, d in self.documents.items()
                   if d["company"] == BYD and d["report_period"]["end"] == "2024-12-31")
        texts = [
            "主要会计数据和财务指标的说明√适用□不适用归母净利润下降主要系原料涨价。",
            "第三节 管理层讨论与分析",
            "研发人员构成发生重大变化的原因□适用√不适用研发投入占营业收入比例变动原因□适用√不适用",
            "营业收入、营业成本和毛利率同比增长。经营活动现金流量净额下降主要系应收增加。",
            "净利润变动原因说明：□适用 √不适用",
            "营业收入同比增长，主要由于订单增加。",
            "|毛利率|下降|主要原因是原材料价格上涨|",
            "凭借规模优势，主营业务盈利能力提升。",
            "第四节 公司治理",
            "净利润增长主要系销量增加。",
        ]
        with patch("financial_report_rag.analysis.evidence_collector.RoutedRetriever") as reader:
            handle = reader.return_value
            handle.metadata = [dict(doc_id=key, text=text, pages=[i], chunk_id=str(i))
                               for i, text in enumerate(texts, 1)]
            handle.retrieve.return_value.results = [SimpleNamespace(chunk=c) for c in handle.metadata]
            result = AnalysisEngine(self.kb).run(request)
        selected = [r["text"] for r in result.references if "profitability" in r.get("dimensions", ())]
        self.assertCountEqual(selected, [texts[0], texts[5], texts[6]])

    def test_scoped_title_fallback_and_shared_chunk(self):
        request = replace(self.request, execution_mode="calc_plus_evidence", as_of_date="2025-04-01")
        key = next(k for k, d in self.documents.items()
                   if d["company"] == BYD and d["report_period"]["end"] == "2024-12-31")
        with patch("financial_report_rag.analysis.evidence_collector.RoutedRetriever") as reader:
            handle = reader.return_value
            handle.metadata = [dict(doc_id=key, text=text, pages=[i], chunk_id=str(i)) for i, text in enumerate(
                ["第三节 管理层讨论与分析", "营业收入及存货增长主要系订单增加。", "第四节 公司治理", NOTE], 1)]
            foreign = dict(doc_id="outside", text=NOTE, pages=[4], chunk_id="foreign")
            handle.metadata.append(foreign)
            handle.retrieve.return_value.results = [SimpleNamespace(chunk=c) for c in (foreign, handle.metadata[1])]
            result = AnalysisEngine(self.kb).run(request)
        handle.close.assert_called_once()
        for call in handle.retrieve.call_args_list:
            self.assertEqual(call.kwargs, dict(allowed_doc_ids={key}, as_of_date=request.as_of_date))
        note, shared = [r for r in result.references if "dimensions" in r]
        self.assertEqual(note["ref"], len(result.disclosed_facts) + 1)
        self.assertEqual(result.trace_summary["exact_title_fallbacks"], (key,))
        self.assertEqual(note["text"], NOTE)
        self.assertEqual(shared["dimensions"], ("profitability", "cashflow_wc"))
        self.assertEqual({note["doc_id"], shared["doc_id"]}, {key})

    def test_numbered_causes_require_same_anchored_source(self):
        refs = {i: dict(ref_id=f"资料{i}", doc_id=f"doc{i}", source=f"{i}.pdf", pages=[1], period=2024)
                for i in (1, 2)}
        first = "（1）销量增加。"
        second = "2）产品结构改善。"
        direct = "订单增长拉动营业收入提升。"
        sources = {1: "净利润增长主要系：\n" + first + second + direct,
                   2: second + "原因说明：" + first + "甲" * 201 + "（3）成本下降。"}
        verifier = CitationVerifier(sources, list(refs.values()))

        def verify(number, quote):
            return _verify(dict(cause_status="disclosed", explanation=quote,
                                citations=[dict(ref=number, quote=quote)]), verifier, refs)

        for quote in (first, second, direct):
            self.assertEqual(verify(1, quote)["explanation"], quote)
        for number, quote in [(1, "销量增加。"), (2, second), (2, "（3）成本下降。")]:
            with self.subTest(quote=quote), self.assertRaisesRegex(ValueError, "no_explicit_cause"):
                verify(number, quote)
        with self.assertRaisesRegex(ValueError, "未逐字"):
            verify(1, "（1）销量翻倍。")

    def test_parallel_verification_and_immutable_ledger(self):
        barrier = Barrier(2, timeout=5)
        contexts = []

        def generate(*args, **kwargs):
            contexts.append(request_id_headers())
            barrier.wait()
            return response(*args, **kwargs)

        engine = AnalysisEngine(self.kb, evidence_collector=evidence)
        baseline = engine.run(replace(self.request, execution_mode="calc_only"))
        with request_scope("analysis-test"), patch("financial_report_rag.analysis.narrator.OpenAIChatClient") as client:
            client.return_value.generate_response.side_effect = generate
            result = engine.run(self.request)
        self.assertEqual([c.args[0].max_tokens for c in client.call_args_list], [4000, 4000])
        self.assertEqual(OpenAIChatConfig().max_tokens, 2400)
        self.assertEqual(contexts, [{"X-Request-ID": "analysis-test"}] * 2)
        for field in ("disclosed_facts", "computed_metrics", "diagnostic_signals"):
            self.assertEqual(getattr(result, field), getattr(baseline, field))
        self.assertEqual(result.trace_summary["llm_tokens"], 24)
        self.assertEqual(len(result.trace_summary["rejected_claims"]), 6)
        self.assertEqual(sum(g["code"] == "rejected_claim" for g in result.unconfirmed_items), 6)
        audited = [c for c in result.audited_claims if c.kind == "llm_inference"]
        self.assertEqual([c.statement for c in audited], list(REASONS.values()))
        self.assertTrue(all(c.statement == c.citations[0]["quote"] for c in audited))
        self.assertNotIn("999万元", render_markdown(result))

    def test_isolation(self):
        def generate(messages, **kwargs):
            if json.loads(messages[-1]["content"])["dimension"] == "profitability":
                raise RuntimeError("stub failed")
            return response(messages)

        result = AnalysisEngine(self.kb, evidence_collector=evidence,
                                client_factory=lambda: SimpleNamespace(generate_response=generate)).run(self.request)
        dimensions = result.narrative_attribution["dimensions"]
        self.assertEqual(dimensions["profitability"]["status"], "not_disclosed")
        self.assertEqual(dimensions["cashflow_wc"]["status"], "disclosed")

    def test_http_guard_and_opt_in(self):
        app = create_app(index_dir=self.kb, api_token="secret", ops_db=self.root / "ops.sqlite",
                         session_db=self.root / "sessions.sqlite", rate_limit_per_minute=4)
        validate_route_auth_policy(app)
        with TestClient(app) as client:
            for path in ("run", "query"):
                self.assertEqual(client.post("/v1/analysis/" + path, json={}).status_code, 401)
            client.headers.update({"Authorization": "Bearer secret", "X-Request-ID": "test-run"})
            run = client.post("/v1/analysis/run", json={"companies": [BYD], "periods": [2024]})
            self.assertEqual(run.status_code, 200, run.text[:200])
            self.assertEqual(run.json()["execution_mode"], "calc_plus_evidence")
            self.assertNotIn(str(self.root), run.text)
            self.assertEqual(run.headers["X-Request-ID"], "test-run")
            self.assertEqual(app.state.audit.list_events(request_id="test-run")[0]["action"], "analysis_access")
            query = client.post("/v1/analysis/query", json={"query": QUERY})
            self.assertEqual(query.json()["request_resolved"]["company"], BYD)
            body = {"question": QUERY, "dry_run": True}
            with patch.object(AnalysisEngine, "run_query", side_effect=AssertionError):
                qa = client.post("/v1/qa", json=body)
                self.assertEqual(qa.status_code, 200)
                self.assertIn("answer", qa.json())
            auto = client.post("/v1/qa", json=dict(body, analysis_mode="auto"))
            self.assertEqual(auto.json()["schema"], "financial.analysis_result.v1")
            self.assertEqual(client.post("/v1/analysis/query", json={"query": QUERY}).status_code, 429)

    def test_http_unmatched_and_invalid_version(self):
        app = create_app(index_dir=self.kb, api_token="secret", ops_db=self.root / "ops.sqlite",
                         session_db=self.root / "sessions.sqlite")
        with TestClient(app, headers={"Authorization": "Bearer secret"}) as client:
            for question in ("比亚迪2024年净利润是多少", "对比比亚迪和上汽2024年营业收入是多少"):
                self.assertEqual(client.post("/v1/analysis/query", json={"query": question}).status_code, 422)
                qa = client.post("/v1/qa", json=dict(question=question, analysis_mode="auto", dry_run=True))
                self.assertIn("answer", qa.json())
            self.assertEqual(client.post("/v1/analysis/run", json={"companies": [BYD],
                                                                   "kb_version": "../escape"}).status_code, 422)

    def test_registered_panel_subjects(self):
        docs = [dict(company=name) for name in ("中国甲股份有限公司", "乙方股份有限公司")]
        single = route_analysis_query("中国甲24年杜邦分析", docs)
        self.assertEqual(single.companies, ("中国甲股份有限公司",))
        panel = route_analysis_query("中国甲与乙方2023至2025年横向对比", docs)
        self.assertEqual(set(panel.companies), {d["company"] for d in docs})
        self.assertEqual(panel.periods, (2023, 2024, 2025))
        for group in ("三家车企", "所有覆盖公司", "库内车企"):
            self.assertEqual(route_analysis_query(group + "财务对比", docs).companies, ("ALL_COVERED",))
        for question in ("中国甲和乙方横向对比净利润", "中国甲和乙方与999999横向对比",
                         "截至2025-02-30中国甲杜邦分析", "中国甲2024年权益乘数是多少"):
            self.assertIsNone(route_analysis_query(question, docs))

    def test_deterministic_entries(self):
        app = create_app(index_dir=self.kb, api_token="secret", ops_db=self.root / "ops.sqlite",
                         session_db=self.root / "sessions.sqlite")
        validate_route_auth_policy(app)
        with TestClient(app) as client, FinancialRagMCPServer(self.kb, offline_only=True) as server:
            path = f"/v1/kb/status?catalog_version={self.version}"
            self.assertEqual(client.get(path).status_code, 401)
            client.headers.update({"Authorization": "Bearer secret"})
            self.assertEqual(client.get(path).json()["annual_catalog"][BYD], [2023, 2024, 2025])
            for template, companies, question in (
                ("dupont_roe_analysis", [BYD], "比亚迪24-25年杜邦分析"),
                ("peer_comparison", ["ALL_COVERED"], "所有覆盖公司24-25年横向对比"),
                ("peer_comparison", ["比亚迪", "上汽"], "比亚迪和上汽24-25年财务对比"),
            ):
                args = dict(template_id=template, companies=companies, periods=[2024, 2025])
                tool = server._call_tool("run_financial_analysis", args)
                self.assertFalse(tool["isError"])
                for result in (tool["structuredContent"], client.post("/v1/analysis/run", json=args).json(),
                               client.post("/v1/analysis/query", json={"query": question}).json()):
                    self.assertEqual(result["template_id"], template)
                    self.assertEqual(result["execution_mode"], "calc_only")
                    self.assertEqual(result["trace_summary"]["llm_calls"], 0)
                    self.assertTrue(result["comparison_matrix"] if template == "peer_comparison"
                                    else result["computed_metrics"])
                    self.assertNotIn(str(self.root), json.dumps(result))
                self.assertTrue(server._call_tool("run_financial_analysis",
                                                  dict(args, execution_mode="full_generation"))["isError"])

    def test_mcp_offline(self):
        with FinancialRagMCPServer(self.kb, offline_only=True) as server:
            args = {"companies": [BYD], "periods": [2025]}
            name = "run_financial_analysis"
            result = server._call_tool(name, args)
            self.assertFalse(result["isError"])
            self.assertEqual(result["structuredContent"]["trace_summary"]["llm_calls"], 0)
            self.assertTrue(server._call_tool(name, dict(args, execution_mode="full_generation"))["isError"])
