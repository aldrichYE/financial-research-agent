"""Offline integration coverage for the formal V45 graph retrieval paths."""

from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
import pymupdf
from streamlit.testing.v1 import AppTest

from financial_report_rag.evaluation.benchmark_runtime import MeasuredRetriever, predict
from financial_report_rag.generation.answer_service import answer_question
from financial_report_rag.graph.retriever import GraphRetriever
from financial_report_rag.graph.store import GRAPH_STORE_NAME, build_graph_store, read_graph_summary
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from financial_report_rag.pipeline_trace import PIPELINE_STAGES
from financial_report_rag.retrieval.bm25_store import BM25Store
from financial_report_rag.retrieval.index_identity import read_index_identity
from financial_report_rag.retrieval.query_service import run_evidence_query
from financial_report_rag.retrieval.routed_retriever import (
    GraphUnavailableError, RoutedRetrievalConfig, RoutedRetriever, RoutedRetrieverConfig,
)
from financial_report_rag.retrieval.vector_store import SearchResult
from financial_report_rag.service.api import ROUTE_AUTH_POLICY, create_app, validate_route_auth_policy
from scripts.ci.run_release_checks import FORMAL_MODULES
from scripts.generation.generate_answers import generate_one
from test_v40_m1_fact_layer import BYD, SAIC, offline_model, report_pdf
from test_v45_financial_graph_store import VERSION, chunk, inline_example, parent_example


ROOT = Path(__file__).resolve().parents[1]
TOKEN = "offline-v45-api-token"
NOTE = "比亚迪2024年营业收入附注明细是什么？"
PLAIN = "比亚迪2024年营业收入是多少？"
FOREIGN = "上汽集团2024年营业收入附注明细是什么？"
FUTURE = "比亚迪2029年营业收入附注明细是什么？"
UNREGISTERED = "宁德时代2024年的营业收入附注明细是什么？"


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def fixture_index(path):
    path.mkdir()
    chunks = inline_example() + parent_example() + inline_example("b") + [
        chunk("entity", 7, "| 子公司名称 | 持股比例 |\n| 星 辰 科 技 | 80% |", scope="consolidated"),
        chunk("cost", 44, "合并利润表\n| 项目 | 附注 | 本期 |\n| 营业成本 |  | 230 |"),
        chunk("entity", 43, "| 子公司名称 | 持股比例 |\n| 境外科技 | 90% |", doc="b"),
        *[chunk(f"entity-mention-{page}", page, "合并利润表\n"
                 "| 项目 | 本年金额 |\n| 星辰科技子公司经营情况 | 3 |", scope="consolidated")
          for page in (45, 46)],
        *[chunk(f"filler-{page}", page, "营业收入附注明细。星辰科技子公司管理说明。毛利率口径。")
          for page in range(50, 60)],
    ]
    for item in chunks:
        item.update(company=BYD if item["doc_id"] == "a" else SAIC, source=f"{item['doc_id']}.pdf")
    jsonl(path / "chunks_meta.jsonl", chunks)
    BM25Store.from_chunks(chunks).save(path / "bm25.pkl")
    hashes = {name: sha256((path / name).read_bytes()).hexdigest() for name in ("chunks_meta.jsonl", "bm25.pkl")}
    table_count = sum(item.get("table_kind") == "data" for item in chunks)
    manifest = {"schema": "financial.bm25_index.v1", "status": "complete", "index_mode": "bm25",
                "chunk_count": len(chunks), "table_chunk_count": table_count, "prose_chunk_count": len(chunks) - table_count,
                "artifact_sha256": hashes}
    (path / "index_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return chunks


def ids(hits):
    return [hit.chunk["chunk_id"] for hit in hits]


class OfflineFixture:
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.no_model = Mock(side_effect=AssertionError("offline test opened a model client"))

    def service(self, index, **kwargs):
        return create_app(index_dir=index, session_db=self.root / "sessions.sqlite",
                          memory_db=self.root / "memory.sqlite", ops_db=self.root / "ops.sqlite",
                          trace_dir=self.root / "traces", feedback_dir=self.root / "feedback",
                          api_token=TOKEN, rate_limit_per_minute=0, client_factory=self.no_model, **kwargs)

    def client(self, index):
        return TestClient(self.service(index), headers={"Authorization": f"Bearer {TOKEN}"})

    def cli(self, script, *args):
        env = {**os.environ, "PYTHONPATH": "src:tests:.", "PYTHONDONTWRITEBYTECODE": "1"}
        result = subprocess.run([sys.executable, "-B", str(ROOT / script), *map(str, args)],
                                cwd=ROOT, env=env, text=True, capture_output=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class GraphRetrievalTests(OfflineFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.index = self.root / "index"
        self.chunks = fixture_index(self.index)
        self.db = self.index / GRAPH_STORE_NAME
        self.config = RoutedRetrieverConfig(index_dir=str(self.index))
        self.retriever = RoutedRetriever(self.config)
        self.addCleanup(self.retriever.close)

    def graph(self, path=None):
        build_graph_store(path or self.db, kb_version_id=VERSION, chunks=self.chunks)

    def test_off_preserves_ranking_and_never_resolves_or_opens_graph(self):
        for mode in ("bm25", "hybrid"):
            with self.subTest(mode=mode):
                def run():
                    with self.retriever.routing_options(retrieval_mode=mode):
                        with patch.object(self.retriever, "vector_search",
                                          return_value=self.retriever.bm25_search(NOTE, 20)):
                            return self.retriever.retrieve(NOTE)
                with patch.object(self.retriever, "_resolve_graph_db_path") as resolve, patch(
                        "financial_report_rag.graph.retriever.connect_graph_store") as connect:
                    before = run()
                    if not self.db.exists():
                        self.graph()
                    after = run()
                resolve.assert_not_called()
                connect.assert_not_called()
                self.assertEqual(before.hybrid_results, after.hybrid_results)
                self.assertEqual(before.results, after.results)
                self.assertEqual(after.trace["graph_retrieval"], {
                    "requested_mode": "off", "status": "off", "triggers": [], "hops_traversed": 0,
                    "added_chunk_ids": [], "paths": [], "elapsed_ms": 0.0,
                })
                self.assertNotIn("graph", after.trace["stage_elapsed_ms"])

    def test_auto_injects_bounded_note_metric_entity_paths_and_protects_tables(self):
        self.graph()
        identity = read_index_identity(self.index)
        for question, trigger, edge, expected in (
            (NOTE, "note_detail", "NOTE_DETAIL_CHUNK", "a:detail"),
            ("比亚迪2024年毛利率怎么推导？", "metric_lineage", "METRIC_COMPONENT", "a:statement"),
            ("比亚迪2024年星辰科技子公司的情况？", "entity_relation", "HAS_ENTITY_RELATION", "a:entity"),
        ):
            with self.subTest(question=question):
                baseline = self.retriever.retrieve(question)
                with self.retriever.routing_options(retrieval_mode="bm25", graph_mode="auto"):
                    execution = run_evidence_query(self.retriever, question, index_identity=identity)
                routed = execution["routed"]
                record = execution["record"]
                graph = record["graph_retrieval"]
                self.assertEqual(record["graph_mode_requested"], "auto")
                self.assertEqual(graph["status"], "applied")
                self.assertIn(trigger, graph["triggers"])
                self.assertTrue(0 < graph["hops_traversed"] <= 2)
                self.assertEqual(graph["elapsed_ms"], routed.trace["stage_elapsed_ms"]["graph"])
                self.assertIn(expected, ids(routed.hybrid_results[:5]))
                self.assertIn(expected, {ctx.chunk_id for ctx in execution["formatted"].contexts})
                self.assertTrue(any(edge in path["edge_types"] and path["chunk_id"] == expected
                                    for path in graph["paths"]), graph)
                quota = routed.trace["table_quotas"][0]
                self.assertGreater(quota, 0)
                protected = [hit.chunk["chunk_id"] for hit in baseline.hybrid_results[:6]
                             if hit.chunk.get("table_kind") == "data"][:quota]
                self.assertTrue(set(protected) <= set(ids(routed.hybrid_results[:6])))
                self.assertEqual([hit.rank for hit in routed.hybrid_results],
                                 list(range(1, len(routed.hybrid_results) + 1)))
                self.assertEqual({path["doc_id"] for path in graph["paths"]}, {"a"})
        with self.retriever.routing_options(retrieval_mode="bm25", graph_mode="auto"), patch.object(
                GraphRetriever, "expand", side_effect=AssertionError("plain number triggered graph expansion")):
            self.assertEqual(self.retriever.retrieve(PLAIN).trace["graph_retrieval"]["status"], "skipped_no_trigger")

    def test_auto_keeps_rank_four_primary_note_table_with_comparative_report_in_scope(self):
        company = "远岫制造"
        primary_year, comparative_year = 2024, 2025
        primary, comparative = (f"report-{year}" for year in (primary_year, comparative_year))
        question = f"{company}{primary_year}年营业收入附注明细是什么？"

        def report(doc, year, current, previous):
            return [
                chunk("statement", 10, "合并利润表\n| 项目 | 附注 | 本期 | 上期 |\n"
                      f"| 营业收入 | 44 | {current} | {previous} |", doc=doc, year=year),
                chunk("heading", 20, "七、合并财务报表主要项目注释\n44、营业收入", doc=doc, year=year),
                chunk("detail", 21, "| 营业收入项目 | 本期 | 上期 |\n"
                      f"| 主营业务 | {current} | {previous} |", doc=doc, year=year),
            ]

        statement, heading, detail = report(primary, primary_year, 300, 280)
        prose = [chunk(f"overview-{page}", page, "经营情况说明", doc=primary, year=primary_year)
                 for page in range(30, 35)]
        supplementary = chunk("other-detail", 22, "| 业务分类 | 本年金额 |\n| 其他业务 | 10 |",
                              doc=primary, year=primary_year)
        vector_order = [statement, *prose[:2], detail, *prose[2:]]
        dense_scores = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.0)
        dense_hits = [SearchResult(score=score, rank=rank, chunk=row)
                      for rank, (row, score) in enumerate(zip(vector_order, dense_scores, strict=True), 1)]
        detail_id = detail["chunk_id"]
        scope = {primary, comparative}

        for has_more_detail in (False, True):
            with self.subTest(has_more_detail=has_more_detail):
                index = self.root / f"reports-{has_more_detail}"
                index.mkdir()
                chunks = [statement, heading, detail, *prose, *report(comparative, comparative_year, 335, 300)]
                if has_more_detail:
                    chunks.append(supplementary)
                for row in chunks:
                    row.update(company=company, source=f"{row['doc_id']}.pdf")
                jsonl(index / "chunks_meta.jsonl", chunks)
                BM25Store.from_chunks(chunks).save(index / "bm25.pkl")
                graph_path = index / GRAPH_STORE_NAME
                build_graph_store(graph_path, kb_version_id=VERSION, chunks=chunks)
                retriever = RoutedRetriever(
                    RoutedRetrieverConfig(index_dir=str(index), retrieval_mode="hybrid",
                                          vector_weight=0.8, bm25_weight=0.2),
                    RoutedRetrievalConfig(table_channel_top_k=1),
                )
                self.addCleanup(retriever.close)
                with patch.object(retriever, "vector_search", return_value=dense_hits):
                    baseline = run_evidence_query(retriever, question)["routed"]
                    self.assertEqual(baseline.trace["constraints"]["company"], sorted(scope))
                    weights = baseline.trace["report_year_weights"]
                    self.assertGreater(weights[primary], weights.get(comparative, 0.0))
                    self.assertEqual(ids(baseline.hybrid_results)[3], detail_id)
                    expanded = GraphRetriever(graph_path).expand(
                        question, seed_chunks=[hit.chunk for hit in baseline.hybrid_results[:6]],
                        allowed_doc_ids=scope, max_chunks=3,
                    )
                    self.assertIn(detail_id, expanded["seed_chunk_ids"])
                    candidates = expanded["candidate_chunks"]
                    self.assertIn(heading["chunk_id"], {candidate["chunk_id"] for candidate in candidates})
                    self.assertIn(comparative, {candidate["doc_id"] for candidate in candidates})
                    with retriever.routing_options(retrieval_mode="hybrid", graph_mode="auto"):
                        execution = run_evidence_query(retriever, question)
                routed = execution["routed"]
                top_five = ids(routed.hybrid_results[:5])
                graph = routed.trace["graph_retrieval"]
                self.assertIn(detail_id, top_five)
                self.assertIn("note_detail", graph["triggers"])
                self.assertEqual({path["doc_id"] for path in graph["paths"]}, {primary} if has_more_detail else set())
                if has_more_detail:
                    extra_id = supplementary["chunk_id"]
                    self.assertIn(extra_id, top_five)
                    self.assertLess(top_five.index(detail_id), top_five.index(extra_id))
                self.assertTrue(any(
                    ctx.doc_id == primary and ctx.pages == detail["pages"] and detail["text"] in ctx.text
                    for ctx in execution["formatted"].contexts
                ))

    def test_missing_graph_override_validation_and_answer_error(self):
        auto = replace(self.config, graph_mode="auto")
        self.assertEqual(RoutedRetriever(auto).retrieve(NOTE).trace["graph_retrieval"]["status"], "not_configured")
        with self.assertRaises(GraphUnavailableError):
            RoutedRetriever(replace(auto, graph_mode="on")).retrieve(NOTE)
        with self.retriever.routing_options(retrieval_mode="hybrid", graph_mode="on"), patch.object(
                self.retriever, "vector_search", side_effect=AssertionError("missing graph reached embedding")):
            with self.assertRaises(GraphUnavailableError):
                self.retriever.retrieve(NOTE)
        with self.assertRaisesRegex(ValueError, "graph_mode"):
            RoutedRetriever(replace(auto, graph_mode="other"))
        with self.assertRaisesRegex(ValueError, "graph_mode"):
            with self.retriever.routing_options(retrieval_mode="bm25", graph_mode="other"):
                self.fail("invalid graph mode reached the request")
        with self.retriever.routing_options(retrieval_mode="bm25", graph_mode="on"):
            result, execution = answer_question(lambda: self.retriever, NOTE, client_factory=self.no_model, dry_run=True)
        self.assertIsNone(execution)
        self.assertEqual(result["error"]["code"], "graph_unavailable")
        self.assertEqual(result["error"]["stage"], "retrieval")
        self.assertTrue(result["error"]["detail"])
        self.assertEqual(result["graph_retrieval"]["status"], "unavailable")
        self.assertEqual(result["pipeline_trace"]["graph_retrieval"], result["graph_retrieval"])
        self.assertEqual(tuple(stage["stage"] for stage in result["pipeline_trace"]["stages"]), PIPELINE_STAGES)
        candidate = self.root / "candidate.sqlite"
        self.graph(candidate)
        with self.retriever.routing_options(retrieval_mode="bm25", graph_mode="on", graph_db_path=str(candidate)):
            self.assertEqual(self.retriever.retrieve(NOTE).trace["graph_retrieval"]["status"], "applied")
            with self.retriever.routing_options(retrieval_mode="bm25", graph_db_path=None):
                with self.assertRaises(GraphUnavailableError):
                    self.retriever.retrieve(NOTE)
            self.assertEqual(self.retriever.config.graph_db_path, str(candidate))
        self.assertEqual(self.retriever.config, replace(self.config, rerank_mode="off"))
        self.no_model.assert_not_called()

    def test_shared_retriever_preserves_three_concurrent_modes_and_paths(self):
        self.graph()
        missing = str(self.root / "missing.sqlite")
        barrier = Barrier(3, timeout=10)

        def run(mode, path):
            with self.retriever.routing_options(retrieval_mode="bm25", graph_mode=mode, graph_db_path=path):
                barrier.wait()
                output = self.retriever.retrieve(NOTE)
                barrier.wait()
                return output.trace["graph_retrieval"], self.retriever.config.graph_db_path

        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = [executor.submit(run, mode, path)
                       for mode, path in (("off", missing), ("auto", missing), ("on", str(self.db)))]
            results = [future.result(timeout=15) for future in futures]
        self.assertEqual([(g["requested_mode"], g["status"], path) for g, path in results],
                         [("off", "off", missing), ("auto", "not_configured", missing), ("on", "applied", str(self.db))])
        self.assertEqual(self.retriever.config.graph_mode, "off")

    def test_graph_candidates_are_rechecked_against_index_metadata_scope_and_source(self):
        self.graph()
        candidates = [
            {"chunk_id": key, "doc_id": doc, "physical_page": page, "source_sha256": digest,
             "edge_types": ["CITES_NOTE"], "hop_count": 1, "path_summary": "untrusted", "score": 1.0}
            for key, doc, page, digest in (
                ("missing", "a", 20, self.chunks[0]["source_sha256"]),
                ("b:detail", "b", 20, sha256(b"b").hexdigest()),
                ("a:parent-statement", "a", 12, self.chunks[0]["source_sha256"]),
                ("a:detail", "a", 20, sha256(b"stale").hexdigest()),
                ("a:detail", "a", 999, self.chunks[0]["source_sha256"]),
            )
        ]
        with self.retriever.routing_options(retrieval_mode="bm25", graph_mode="on"), patch.object(
                GraphRetriever, "expand", return_value={"candidate_chunks": candidates, "hops_traversed": 1}):
            routed = self.retriever.retrieve(NOTE, allowed_doc_ids={"a"})
        self.assertEqual(routed.trace["graph_retrieval"]["status"], "no_new_candidates")
        self.assertEqual(routed.trace["graph_retrieval"]["paths"], [])

    def test_benchmark_prediction_graph_fields_follow_requested_mode(self):
        self.graph()
        identity = read_index_identity(self.index)
        retriever = MeasuredRetriever(self.config)
        self.addCleanup(retriever.close)
        graph_fields = {"graph_mode_requested", "graph_retrieval"}
        for mode in ("off", "auto", "on"):
            with self.subTest(mode=mode), retriever.routing_options(retrieval_mode="bm25", graph_mode=mode):
                prediction = predict("note", NOTE, retriever, identity, self.no_model, dry_run=True)
                self.assertEqual(prediction["retrieval_calls"], 1)
                if mode == "off":
                    self.assertEqual(prediction.keys() & graph_fields, set())
                else:
                    self.assertEqual(prediction["graph_mode_requested"], mode)
                    self.assertEqual(prediction["graph_retrieval"]["status"], "applied")

    def test_generate_one_graph_fields_follow_requested_mode(self):
        self.graph()
        identity = read_index_identity(self.index)
        question = {"query": NOTE, "question_type": "fact", "question_id": "note"}
        graph_fields = {"graph_mode_requested", "graph_retrieval"}
        for mode in (None, "off", "auto", "on"):
            with self.subTest(mode=mode):
                args = Namespace(dry_run=True, retrieval_mode="bm25", summary_evidence_pack=False,
                                 max_contexts=8, max_chars_per_context=None, max_total_context_chars=None)
                if mode is not None:
                    args.graph_mode = mode
                with self.retriever.routing_options(retrieval_mode="bm25", graph_mode=mode or "off"):
                    answer = generate_one(question, lambda: self.retriever, self.no_model, identity, args)
                if mode in ("auto", "on"):
                    self.assertEqual(answer["graph_mode_requested"], mode)
                    self.assertEqual(answer["graph_retrieval"]["status"], "applied")
                else:
                    self.assertEqual(answer.keys() & graph_fields, set())

    def test_cli_dry_run_and_official_ablation_reports_gains_and_zero_leaks(self):
        candidate = self.root / "candidate.sqlite"
        self.graph(candidate)
        output = self.root / "answers.jsonl"
        cli_args = ("--query", NOTE, "--question-type", "fact", "--index-dir", self.index,
                    "--dry-run", "--ops-db", self.root / "cli-ops.sqlite")
        self.cli("scripts/generation/generate_answers.py", *cli_args, "--graph-mode", "auto", "--graph-db", candidate,
                 "--output", output)
        answer = json.loads(output.read_text())
        self.assertEqual(answer["generation_requests"], 0)
        self.assertEqual(answer["graph_mode_requested"], "auto")
        self.assertEqual(answer["graph_retrieval"]["status"], "applied")
        self.assertTrue(answer["graph_retrieval"]["paths"])

        default_output = self.root / "answers-default.jsonl"
        self.cli("scripts/generation/generate_answers.py", *cli_args, "--output", default_output)
        default_answer = json.loads(default_output.read_text())
        self.assertEqual(default_answer.keys() & {"graph_mode_requested", "graph_retrieval"}, set())

        dataset, report = self.root / "graph-test.jsonl", self.root / "ablation.json"
        jsonl(dataset, [
            {"question_id": "note", "question": NOTE, "question_type": "fact", "category": "notes",
             "expected_doc_ids": ["a"], "expected_pages": [20], "expected_tokens": ["主营业务"],
             "should_refuse": False},
            {"question_id": "future", "question": FUTURE, "question_type": "fact", "category": "guard",
             "expected_doc_ids": [], "expected_pages": [], "expected_tokens": [], "should_refuse": True},
        ])
        self.cli("scripts/evaluation/evaluate_graph_ablation.py", "--index-dir", self.index, "--graph-db", candidate,
                 "--dataset", dataset, "--output", report)
        result = json.loads(report.read_text())
        self.assertEqual(set(result["modes"]), {"off", "auto", "on"})
        self.assertEqual(result["questions"][0]["diff_from_off"]["auto"], {"top5_hit": 1, "final_context_hit": 1})
        for mode in result["modes"].values():
            self.assertEqual(mode["negative_guard"], {"checked": 1, "leak_question_ids": [], "zero_leaks": True})
        self.assertEqual(result["modes"]["off"]["graph_activation_rate"], 0)
        self.assertEqual(result["modes"]["auto"]["graph_activation_rate"], 0.5)


def graph_report(path, *, company=BYD, revision="修订前", revenue="90"):
    path = report_pdf(path, company=company, revenue=revenue)
    with pymupdf.open(path) as document:
        for lines in (
            ("七、合并财务报表主要项目注释", "44、营业收入和营业成本"),
            (f"{revision}披露渠道明细，境内直销{revenue}元。",),
        ):
            page = document.new_page()
            for index, line in enumerate(lines):
                page.insert_text((58, 119 + index * 30), line, fontname="china-s", fontsize=12)
        for _ in range(5):
            page = document.new_page()
            page.insert_text((58, 119), "董事会审核营业收入、营业成本及附注明细披露流程。",
                             fontname="china-s", fontsize=12)
        document.saveIncr()
    return path


class GraphAPITests(OfflineFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.kb = KnowledgeBase(self.root / "kb")
        self.kb.init(vector_backend="bm25")
        self.first_pdf = graph_report(self.root / "first.pdf")
        self.first = self.kb.add(self.first_pdf, filing_date="2025-04-01")
        self.assertEqual(self.first["status"], "published", self.first)

    def post(self, client, question=NOTE, **options):
        result = client.post("/v1/qa", json={"question": question, "dry_run": True, "graph_mode": "auto", **options})
        self.assertEqual(result.status_code, 200, result.text)
        return result.json()

    def test_graph_summary_auth_api_sse_and_persisted_trace(self):
        self.assertIn("test_v45_graph_rag_integration", FORMAL_MODULES)
        path = "/v1/kb/graph/summary"
        with self.client(self.kb.root) as client:
            self.assertEqual(ROUTE_AUTH_POLICY[("GET", path)], "api_token")
            gate = validate_route_auth_policy(client.app)
            self.assertEqual(gate["checked_routes"], len(ROUTE_AUTH_POLICY))
            self.assertEqual(len(ROUTE_AUTH_POLICY), 59)
            self.assertEqual(ROUTE_AUTH_POLICY[("POST", "/v1/kb/documents/batch")], "api_token")
            self.assertEqual(client.get(path, headers={"Authorization": "Bearer wrong"}).status_code, 401)
            summary = client.get(path, params={"kb_version": self.first["kb_version_id"]})
            self.assertEqual(summary.status_code, 200, summary.text)
            graph = read_index_identity(self.kb.root)["financial_graph_path"]
            self.assertEqual(summary.json(), {"available": True, **read_graph_summary(graph)})
            self.assertGreater(summary.json()["edges"], 0)
            answer = self.post(client)
            self.assertEqual(answer["graph_retrieval"]["status"], "applied", answer)
            self.assertTrue(answer["graph_retrieval"]["paths"])
            saved = json.loads((self.root / "traces" / f"{answer['run_id']}.json").read_text())
            self.assertEqual(saved["graph_retrieval"], answer["graph_retrieval"])
            self.assertEqual(tuple(stage["stage"] for stage in saved["stages"]), PIPELINE_STAGES)
            stream = client.post("/v1/qa/stream", json={"question": NOTE, "dry_run": True, "graph_mode": "on"})
            self.assertEqual(stream.status_code, 200, stream.text)
            events = {item.splitlines()[0].split(": ")[1]: json.loads(item.splitlines()[1][6:])
                      for item in stream.text.strip().split("\n\n")}
            self.assertEqual(events["final"]["graph_mode_requested"], "on")
            self.assertEqual(events["final"]["graph_retrieval"]["paths"], answer["graph_retrieval"]["paths"])
            self.assertIn("done", events)
            self.assertEqual(client.post("/v1/qa", json={"question": NOTE, "graph_mode": "bad"}).status_code, 422)
        self.no_model.assert_not_called()

    def test_off_fact_only_qa_and_stream_have_graph_receipt_without_retrieval(self):
        payload = {"question": PLAIN, "dry_run": True, "graph_mode": "off"}
        with self.client(self.kb.root) as client:
            response = client.post("/v1/qa", json=payload)
            self.assertEqual(response.status_code, 200, response.text)
            answer = response.json()
            self.assertIn("fact_layer", answer)
            self.assertEqual(answer["pipeline_trace_summary"]["retrieval_calls"], 0)
            self.assertEqual(answer["graph_retrieval"], {
                "requested_mode": "off", "status": "off", "triggers": [], "hops_traversed": 0,
                "added_chunk_ids": [], "paths": [], "elapsed_ms": 0.0,
            })

            stream = client.post("/v1/qa/stream", json=payload)
            self.assertEqual(stream.status_code, 200, stream.text)
            final = next(item for item in stream.text.split("\n\n") if item.startswith("event: final\n"))
            self.assertEqual(json.loads(final.splitlines()[1][6:])["graph_retrieval"], answer["graph_retrieval"])
        self.no_model.assert_not_called()

    def test_governed_restatement_uses_new_detail_and_sha_without_foreign_or_deprecated_evidence(self):
        other = self.kb.add(graph_report(self.root / "other.pdf", company=SAIC, revision="异公司"),
                            filing_date="2025-03-01")
        second_pdf = graph_report(self.root / "second.pdf", revision="重述后", revenue="140")
        second = self.kb.correct(second_pdf, supersedes_doc_id=self.first["doc_id"], filing_date="2025-08-15")
        self.assertEqual(second["status"], "published", second)
        with self.client(self.kb.root) as client:
            for cutoff, expected, pdf in (("2025-06-10", self.first, self.first_pdf),
                                          ("2025-09-01", second, second_pdf)):
                with self.subTest(cutoff=cutoff):
                    answer = self.post(client, as_of_date=cutoff)
                    self.assertEqual(answer["kb_version_id"], second["kb_version_id"])
                    paths = answer["graph_retrieval"]["paths"]
                    self.assertTrue(any(path["hop_count"] == 2 and path["physical_page"] == 6 for path in paths), answer)
                    self.assertEqual({path["doc_id"] for path in paths}, {expected["doc_id"]})
                    refs = answer["context_references"]
                    self.assertEqual({ref["doc_id"] for ref in refs}, {expected["doc_id"]})
                    detail = next(ref for ref in refs if 6 in ref["pages"])
                    self.assertEqual(detail["source_sha256"], sha256(pdf.read_bytes()).hexdigest())
            foreign = self.post(client, FOREIGN)
            self.assertTrue(foreign["graph_retrieval"]["paths"])
            self.assertEqual({path["doc_id"] for path in foreign["graph_retrieval"]["paths"]}, {other["doc_id"]})
            self.assertEqual({ref["doc_id"] for ref in foreign["context_references"]}, {other["doc_id"]})
            with patch.object(GraphRetriever, "__init__", side_effect=AssertionError("guard opened graph")):
                for question, options in ((FUTURE, {}), (UNREGISTERED, {}), (NOTE, {"as_of_date": "2025-03-15"})):
                    with self.subTest(question=question, options=options):
                        refused = self.post(client, question, **options)
                        self.assertEqual(refused["status"], "not_found")
                        self.assertEqual(refused["graph_retrieval"]["status"], "skipped_coverage")
                        self.assertEqual(refused["context_references"], [])
            dropped = self.kb.deprecate(other["doc_id"], reason="撤回")
            self.assertEqual(dropped["status"], "published", dropped)
            with patch.object(GraphRetriever, "__init__", side_effect=AssertionError("deprecated issuer opened graph")):
                refused = self.post(client, FOREIGN)
            self.assertEqual(refused["status"], "not_found")
            self.assertEqual(refused["graph_retrieval"]["status"], "skipped_coverage")
            self.assertEqual(refused["context_references"], [])
        self.no_model.assert_not_called()

    def test_legacy_graph_summary_and_graph_unavailable_qa_and_stream(self):
        legacy = self.root / "legacy"
        fixture_index(legacy)
        with self.client(legacy) as client:
            self.assertEqual(client.get("/v1/kb/graph/summary").json(), {"available": False, "kb_version_id": None})
            self.assertEqual(self.post(client)["graph_retrieval"]["status"], "not_configured")
            payload = {"question": NOTE, "graph_mode": "on", "dry_run": True}
            error = client.post("/v1/qa", json=payload)
            self.assertEqual(error.status_code, 503, error.text)
            self.assertEqual(error.json()["code"], "graph_unavailable")
            self.assertTrue(error.json()["detail"])
            stream = client.post("/v1/qa/stream", json=payload)
            self.assertIn("event: error", stream.text)
            self.assertIn('"code": "graph_unavailable"', stream.text)
            self.assertIn("event: final", stream.text)

    def test_bookmark_reverify_passes_graph_mode_through_the_pinned_snapshot(self):
        with self.client(self.kb.root) as client:
            saved = client.post("/v1/memory/profiles/analyst/bookmarks", json={
                "title": "附注依据", "original_query": NOTE, "kb_version_id": self.first["kb_version_id"],
                "companies": [BYD], "periods": [2024],
            })
            self.assertEqual(saved.status_code, 201, saved.text)
            path = f"/v1/memory/profiles/analyst/bookmarks/{saved.json()['bookmark_id']}/reverify"
            self.assertEqual(client.post(path, json={"graph_mode": "invalid"}).status_code, 422)
            verified = client.post(path, json={"graph_mode": "on", "dry_run": True})
            self.assertEqual(verified.status_code, 200, verified.text)
            graph = verified.json()["verification_result"]["graph_retrieval"]
            self.assertEqual(graph["requested_mode"], "on")
            self.assertEqual(graph["status"], "applied")
            self.assertEqual({path["doc_id"] for path in graph["paths"]}, {self.first["doc_id"]})
        self.no_model.assert_not_called()

    def test_graph_detail_still_requires_a_verified_original_quote(self):
        quote = "修订前披露渠道明细，境内直销90元。"
        self.no_model.side_effect = None
        self.no_model.return_value = offline_model(quote, "境内直销999元。")
        with self.client(self.kb.root) as client:
            answer = self.post(client, dry_run=False)
        self.assertEqual(answer["status"], "partial", answer)
        self.assertEqual(len(answer["analysis"]), 1)
        self.assertEqual(answer["analysis"][0]["quotes"], [quote])
        self.assertNotIn("999", answer["verified_answer"])
        reference, = answer["references"]
        self.assertEqual(reference["pages"], [6])
        self.assertEqual(reference["source_sha256"], sha256(self.first_pdf.read_bytes()).hexdigest())


class GraphStreamlitTests(OfflineFixture, unittest.TestCase):
    def test_local_and_api_mode_show_graph_paths(self):
        index = self.root / "index"
        chunks = fixture_index(index)
        candidate = self.root / "candidate.sqlite"
        build_graph_store(candidate, kb_version_id=VERSION, chunks=chunks)
        origin = "http://127.0.0.1:8999"
        requests = []
        with self.client(index) as server:
            class HTTPBridge:
                def __init__(self, **_):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *_):
                    pass

                def request(self, method, url, **options):
                    if not url.startswith(origin + "/"):
                        raise AssertionError("unexpected API destination")
                    path = url.removeprefix(origin)
                    requests.append((method, path, options.get("json")))
                    return server.request(method, path, **options)

            env = {
                "FINANCIAL_RAG_INDEX_DIR": str(index), "FINANCIAL_RAG_GRAPH_DB": str(candidate),
                "FINANCIAL_RAG_QUERY_LOG_DIR": str(self.root / "queries"),
                "FINANCIAL_RAG_SESSION_DB": str(self.root / "sessions.sqlite"),
                "FINANCIAL_RAG_OPS_DB": str(self.root / "ops.sqlite"),
                "FINANCIAL_RAG_API_URL": origin, "FINANCIAL_RAG_API_TOKEN": TOKEN,
            }
            with patch.dict(os.environ, env), patch("httpx.Client", HTTPBridge):
                ui = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=30).run()
                self.assertEqual(ui.selectbox(key="graph_mode").label, "图谱多跳检索")
                self.assertEqual(ui.selectbox(key="graph_mode").value, "off")
                for transport in ("本机直调", "FastAPI 服务"):
                    with self.subTest(transport=transport):
                        if transport == "FastAPI 服务":
                            build_graph_store(index / GRAPH_STORE_NAME, kb_version_id=VERSION, chunks=chunks)
                        ui.selectbox(key="qa_transport").select(transport).run()
                        ui.selectbox(key="graph_mode").select("auto")
                        next(item for item in ui.text_area if item.label == "问题").set_value(NOTE)
                        ui.button(key="run_answer").click().run()
                        self.assertFalse(ui.exception, ui.exception)
                        self.assertTrue(any("图谱多跳路径" in item.value for item in ui.markdown))
                        self.assertTrue(any("NOTE_DETAIL_CHUNK" in item.value for item in ui.text))
        payload, = [body for method, path, body in requests if method == "POST" and path == "/v1/qa"]
        self.assertEqual(payload["graph_mode"], "auto")
        self.no_model.assert_not_called()
