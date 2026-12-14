"""Exercise both fan-out paths through the production answer service, offline."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, get_ident
import unittest
from unittest.mock import MagicMock, Mock, patch

from financial_report_rag.agent import bounded_agent
from financial_report_rag.evaluation.benchmark_runtime import MeasuredRetriever
from financial_report_rag.generation import answer_service
from financial_report_rag.pipeline_trace import current_trace_stages
from financial_report_rag.request_context import (
    RequestDisconnected, check_request_connected, request_id_headers, request_scope,
)
from financial_report_rag.retrieval.bm25_store import BM25Store
from financial_report_rag.retrieval.embeddings import FlagEmbeddingModel
from financial_report_rag.retrieval.query_service import run_evidence_query
from financial_report_rag.retrieval.reranker import CloudReranker
from financial_report_rag.retrieval.routed_retriever import RoutedRetrieverConfig
from financial_report_rag.retrieval.vector_store import SearchResult
from tests.test_stage11_bounded_agent import (
    BASE_FACT, CAUSE, QUESTION, REVENUE, SEGMENT, SEGMENT_FACT, ScheduledRetriever, chunk, draft, model, official,
)


def partial():
    return draft("partial", ["销售分部明细", "附注中的变动原因"], [BASE_FACT])


def rows(query):
    if query == QUESTION:
        return [REVENUE]
    return [SEGMENT] if query.endswith("业务分部 明细") else [CAUSE]


class ParallelFollowupTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, FINANCIAL_RAG_FOLLOWUP_WORKERS="2")
        env.start()
        self.addCleanup(env.stop)

    def test_reverse_completion_preserves_query_trace_and_evidence_order(self):
        retriever = ScheduledRetriever([REVENUE, SEGMENT, CAUSE], rows, mode="hybrid")
        client = model(partial(), draft("answered", facts=[BASE_FACT, SEGMENT_FACT]))
        crossed, second_done = Barrier(2, timeout=3), Event()
        completed = []

        def search(engine, query, *args, **kwargs):
            if query == QUESTION:
                return run_evidence_query(engine, query, *args, **kwargs)
            crossed.wait()
            if query.endswith("业务分部 明细"):
                self.assertTrue(second_done.wait(3))
            result = run_evidence_query(engine, query, *args, **kwargs)
            completed.append((query, request_id_headers()))
            second_done.set()
            return result

        with request_scope("parallel-11"), patch.object(answer_service, "run_evidence_query", search):
            result, execution = official(retriever, client)
        self.assertEqual(result["status"], "answered", result.get("error"))
        loop = result["pipeline_trace"]["agent_loop"]
        step = loop["rounds"][1]
        first, second = step["followup_queries"]
        self.assertTrue(first.endswith("业务分部 明细"))
        self.assertEqual(completed, [(q, {"X-Request-ID": "parallel-11"}) for q in (second, first)])
        stages = [current_trace_stages(t) for t in step["retrieval_traces"]]
        self.assertEqual([s["prepare"]["input"]["query"] for s in stages], [first, second])
        self.assertEqual([s["retrieval"]["output"]["embedding_usage"]["request_count"] for s in stages], [1, 1])
        self.assertEqual(step["added_chunk_ids"], ["segment", "note"])
        self.assertEqual([c.chunk_id for c in execution["formatted"].contexts], ["revenue", "segment", "note"])
        self.assertEqual(loop["totals"]["embedding_usage"]["prompt_eval_count"], 21)
        self.assertEqual(loop["totals"]["rerank_usage"]["total_tokens"], 33)

    def test_precheck_two_real_gaps_share_one_step_before_generation(self):
        cost = chunk("cost", "| 营业成本 | 100 |", page=5)
        query = "比亚迪2024年营业收入变动的原因是什么？"
        crossed = Barrier(2, timeout=3)

        def hits(text):
            if text == query:
                return [cost]
            crossed.wait()
            return [CAUSE] if text.endswith("变动原因 附注") else [REVENUE]

        retriever = ScheduledRetriever([cost, CAUSE, REVENUE], hits)
        retriever.embedder = None  # Native BM25, no mutable adapter request log.
        client = model(draft("answered", facts=[{**BASE_FACT, "ref": 3}]))
        result, execution = official(retriever, client, query=query, max_agent_steps=1)
        pre = result["pre_generation_eval"]
        self.assertEqual(len(pre["corrective_queries"]), 2)
        self.assertTrue(pre["corrective_improved"])
        self.assertEqual(pre["added_chunk_ids"], ["note", "revenue"])
        self.assertEqual([c.chunk_id for c in execution["formatted"].contexts], ["cost", "note", "revenue"])
        loop = result["pipeline_trace"]["agent_loop"]
        self.assertEqual((loop["pre_generation_steps"], loop["max_steps"], loop["totals"]["retrieval_calls"]), (1, 0, 3))
        queries = [current_trace_stages(t)["prepare"]["input"]["query"] for t in loop["pre_generation_traces"]]
        self.assertEqual(queries, pre["corrective_queries"])
        self.assertEqual((result["status"], client.generate_response.call_count), ("answered", 1))

    def test_failure_keeps_both_receipts_and_rolls_back(self):
        for first, second, expected in (("error", "ok", "Connection timed out"), ("bm25_fallback", "ok", "降级"),
                                        ("ok", "fallback", "降级"), ("fallback", "error", "降级"),
                                        ("error", "fallback", "Connection timed out")):
            with self.subTest(first=first, second=second):
                class Provider(ScheduledRetriever):
                    def _retrieve(self, query, *args, **kwargs):
                        output = super()._retrieve(query, *args, **kwargs)
                        if query != QUESTION:
                            outcome = first if query.endswith("业务分部 明细") else second
                            if outcome == "error":
                                raise TimeoutError("private")
                            if outcome == "fallback":
                                output.trace["cloud_rerank"]["status"] = "fallback"
                            if outcome == "bm25_fallback":
                                output.trace["retrieval_mode_actual"] = outcome
                                output.trace.pop("cloud_rerank")
                        return output

                retriever = Provider([REVENUE, SEGMENT, CAUSE], rows, mode="hybrid")
                result, execution = official(retriever, model(partial()))
                loop = result["pipeline_trace"]["agent_loop"]
                step = loop["rounds"][1]
                self.assertEqual(loop["stop_reason"], "followup_error")
                self.assertIn(expected, step["error"]["detail"])
                self.assertNotIn("private", json.dumps(loop))
                self.assertEqual(len(step["followup_queries"]), 2)
                self.assertEqual(len(step["retrieval_traces"]), 2)
                failed = step["retrieval_traces"][1 if first == "ok" else 0]
                self.assertEqual(step["round_trace"]["run_id"], failed["run_id"])
                self.assertEqual(loop["totals"]["embedding_usage"]["request_count"], 3)
                batches = 1 + sum(mode in ("ok", "fallback") for mode in (first, second))
                self.assertEqual(loop["totals"]["rerank_usage"]["total_tokens"], 11 * batches)
                self.assertEqual((result["status"], result["generation_requests"]), ("partial", 1))
                self.assertEqual(result["facts"][0]["value"], "120")
                self.assertEqual([c.chunk_id for c in execution["formatted"].contexts], ["revenue"])

    def test_disconnect_beats_earlier_error_and_inherits_request_event(self):
        disconnected, received = Event(), Event()

        def search(query, coverage, observed):
            if query == "first":
                raise TimeoutError()
            disconnected.set()
            try:
                check_request_connected()
            except RequestDisconnected:
                received.set()
                raise

        snapshot = Mock()
        with request_scope("gone", disconnected=disconnected), self.assertRaises(RequestDisconnected):
            bounded_agent._retrieve_followups(["first", "second"], {}, search=search, snapshot=snapshot)
        self.assertTrue(received.is_set())
        snapshot.assert_not_called()

    def test_worker_disconnect_propagates_without_an_http_event(self):
        def hits(query):
            if query == QUESTION:
                return [REVENUE]
            if query.endswith("业务分部 明细"):
                raise ConnectionError()
            raise RequestDisconnected()

        client = model(partial())
        with self.assertRaises(RequestDisconnected):
            official(ScheduledRetriever([REVENUE], hits), client)
        self.assertEqual(client.generate_response.call_count, 1)

    def test_disconnected_adapter_waiter_skips_provider(self):
        disconnected = Event()
        retriever = ScheduledRetriever([REVENUE], [[REVENUE]], mode="hybrid")
        # Disconnect between the entry check and acquisition of the receipt lock.
        lock = retriever._adapter_retrieval_lock = MagicMock()
        lock.__enter__.side_effect = disconnected.set
        with request_scope(disconnected=disconnected), self.assertRaises(RequestDisconnected):
            run_evidence_query(retriever, QUESTION)
        self.assertEqual(retriever.calls, [])

    def test_pre_cancelled_request_never_searches(self):
        disconnected, search = Event(), Mock()
        disconnected.set()
        with request_scope(disconnected=disconnected), self.assertRaises(RequestDisconnected):
            bounded_agent._retrieve_followups(["a", "b"], {}, search=search, snapshot=Mock())
        search.assert_not_called()

    def test_empty_single_and_configured_serial_do_not_start_threads(self):
        calls = []

        def search(query, coverage, observed):
            calls.append((query, get_ident()))

        trace = {"retrieval": {"status": "executed"}, "rerank": {"status": "skipped"}}
        with patch.object(bounded_agent, "ThreadPoolExecutor", side_effect=AssertionError), \
             patch.object(bounded_agent, "current_trace_stages", return_value=trace):
            for queries in ([], ["one"], ["two", "three"]):
                if len(queries) > 1:
                    os.environ["FINANCIAL_RAG_FOLLOWUP_WORKERS"] = "1"
                bounded_agent._retrieve_followups(queries, {}, search=search, snapshot=Mock())
        self.assertEqual(calls, [(q, get_ident()) for q in ("one", "two", "three")])

    def test_native_shared_hybrid_counts_each_embedding_and_rerank_once(self):
        # Synchronize after both FlagEmbeddingModel receipts have been appended.
        crossed = Barrier(2, timeout=3)

        def tokens(query):
            if "业务分部" in query:
                return 17
            if "变动说明" in query:
                return 23
            return 5

        def embed(payload):
            count = tokens(payload["input"][0])
            if count != 5:
                crossed.wait()
            return {"data": [{"index": 0, "embedding": [1, 0]}], "usage": {"prompt_tokens": count}}

        def rerank(endpoint, key, payload):
            return {"output": {"results": [{"index": 0, "relevance_score": .9}]},
                    "usage": {"total_tokens": tokens(payload["input"]["query"]) + 1}}

        with TemporaryDirectory() as directory, patch.dict(os.environ, DASHSCOPE_API_KEY="offline"), \
             patch.object(FlagEmbeddingModel, "_cloud_request", side_effect=embed), \
             patch.object(CloudReranker, "_request", side_effect=rerank):
            index = Path(directory)
            (index / "chunks_meta.jsonl").write_text(json.dumps(REVENUE) + "\n")
            (index / "index_manifest.json").write_text(json.dumps({
                "status": "complete", "index_mode": "hybrid",
                "embedding": {"model": "offline", "backend": "openai-compatible", "dimension": 2},
            }))
            BM25Store.from_chunks([REVENUE], tokenizer="fallback").save(index / "bm25.pkl")
            retriever = MeasuredRetriever(RoutedRetrieverConfig(index_dir=directory))
            retriever.vector_store = Mock(dimension=2)
            retriever.vector_store.count.return_value = 1
            retriever.vector_store.search.return_value = [SearchResult(1., 1, REVENUE)]
            with retriever.routing_options(retrieval_mode="hybrid", rerank_mode="cloud"):
                result, execution = official(retriever, model(partial()))
            self.assertEqual(retriever.embedder.requests, [])
            self.assertEqual(retriever.retrieval_calls, 3)
            retriever.close()
        loop = result["pipeline_trace"]["agent_loop"]
        self.assertEqual(loop["stop_reason"], "no_new_evidence", result.get("error"))
        stages = [current_trace_stages(t) for t in loop["rounds"][1]["retrieval_traces"]]
        self.assertEqual([s["retrieval"]["output"]["embedding_usage"]["prompt_eval_count"] for s in stages], [17, 23])
        self.assertEqual([s["rerank"]["output"]["total_tokens"] for s in stages], [18, 24])
        totals = loop["totals"]
        self.assertEqual(totals["embedding_usage"]["request_count"], 3)
        self.assertEqual(totals["embedding_usage"]["prompt_eval_count"], 5 + 17 + 23)
        self.assertEqual(totals["rerank_usage"], {"attempts": 3, "batches": 3, "total_tokens": 6 + 18 + 24})
        self.assertEqual(execution["record"]["embedding_usage"], totals["embedding_usage"])
