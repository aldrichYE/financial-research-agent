"""Exercise bounded supplementation through the official answer and Trace APIs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from financial_report_rag.evaluation.feedback_loop import FeedbackStore
from financial_report_rag.generation.answer_service import answer_question
from financial_report_rag.pipeline_trace import PIPELINE_STAGES, current_trace_stages
from financial_report_rag.retrieval.evidence import registered_documents
from financial_report_rag.retrieval.query_service import persist_query_record
from financial_report_rag.retrieval.routed_retriever import (
    RoutedRetrievalOutput, RoutedRetriever, RoutedRetrieverConfig, trace_results,
)
from financial_report_rag.retrieval.vector_store import SearchResult
from scripts.evaluation.replay_trace import replay

ROOT = Path(__file__).resolve().parents[1]
ISSUER = "比亚迪股份有限公司"
QUESTION = "比亚迪2024年营业收入是多少，销售分部的细节及附注中的变动原因是什么？"
IDENTITY = {"index_dir": "synthetic", "identity_id": "synthetic"}


def chunk(key, text, *, doc="original", company=ISSUER, year=2024, page=1):
    return {"doc_id": doc, "company": company, "report_period": {"start": f"{year}-01-01", "end": f"{year}-12-31"},
            "source": f"{doc}.pdf", "pages": [page], "chunk_id": key, "text": text, "embedding_text": text}


REVENUE = chunk("revenue", "营业收入：120元。")
SEGMENT = chunk("segment", "分部销售收入：80元。", page=7)
CAUSE = chunk("note", "附注中销售收入变动主要由海外订单增长所致。", page=12)


class ScheduledRetriever(RoutedRetriever):
    """Keep the real coverage, query service and formatters, substituting provider hits."""

    def __init__(self, chunks, results, *, mode="bm25", version_metadata=None):
        self.config = RoutedRetrieverConfig(index_dir="synthetic", retrieval_mode=mode, rerank_mode="auto")
        self.index_dir = Path("synthetic")
        self.metadata = chunks
        self.documents = registered_documents(chunks)
        self.version_metadata = version_metadata
        # Concurrent queries may acquire the adapter lock in either order.
        self.results = results if callable(results) else iter(results)
        self.calls = []
        self.embedder = SimpleNamespace(requests=[], config=SimpleNamespace(model_digest=""))
        self.manifest = {"embedding": {"backend": "openai-compatible"}} if mode == "hybrid" else {}

    def _retrieve(self, query, kind, allowed_doc_ids, groups, coverage, actual, fallback_reason=None):
        self.calls.append((query, allowed_doc_ids, actual))
        cloud = actual == "hybrid"
        if cloud:
            self.embedder.requests.append({"status": "completed", "prompt_eval_count": 7, "total_tokens": 7, "attempts": 1})
        rows = self.results(query) if callable(self.results) else next(self.results)
        if isinstance(rows, Exception):
            raise rows
        hits = [SearchResult(1.0 / rank, rank, c) for rank, c in enumerate(rows, 1)]
        trace = {"retrieval_mode_actual": actual, "retrieval_mode_requested": self.config.retrieval_mode,
                 "selected_child_results": trace_results(hits), "parent_results": trace_results(hits)}
        if cloud:
            trace["cloud_rerank"] = {"status": "completed", "attempts": 1, "total_tokens": 11, "input_ids": []}
        return RoutedRetrievalOutput(query, kind, actual, hits, [], [], trace)


def two_step_rows(query):
    if query == QUESTION or query.endswith("财务报表 变动说明"):
        return [REVENUE]
    if query.endswith("业务分部 明细"):
        return [SEGMENT]
    if query.endswith("管理层讨论 重大变动"):
        return [CAUSE]
    raise AssertionError(query)


def fact(label, value, ref, quote):
    return {"label": label, "company": ISSUER, "period": "2024年", "scope": "", "unit": "元",
            "value": value, "ref": ref, "quote": quote}


BASE_FACT = fact("营业收入", "120", 1, REVENUE["text"])
SEGMENT_FACT = fact("分部销售收入", "80", 2, SEGMENT["text"])


def model(*drafts):
    client = Mock()
    client.config = SimpleNamespace(model="synthetic")
    client.generate_response.side_effect = [
        SimpleNamespace(usage=SimpleNamespace(prompt_tokens=10, completion_tokens=3, total_tokens=13),
                        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(
                            content=json.dumps(draft, ensure_ascii=False)))]) for draft in drafts
    ]
    return client


def draft(status, gaps=(), facts=(), analysis=()):
    return {"status": status, "missing": list(gaps), "facts": list(facts), "analysis": list(analysis)}


def official(retriever, client, **options):
    return answer_question(lambda: retriever, options.pop("query", QUESTION), index_identity=IDENTITY,
                           client_factory=lambda: client, agent_mode=options.pop("agent_mode", "auto"), **options)


class BoundedAgentTests(unittest.TestCase):
    def test_two_steps_report_real_costs_and_preserve_first_verified_evidence(self):
        retriever = ScheduledRetriever([REVENUE, SEGMENT, CAUSE], two_step_rows, mode="hybrid")
        client = model(
            draft("partial", ["销售分部明细", "附注中的变动原因"], [BASE_FACT]),
            draft("partial", ["附注中的变动原因"], [BASE_FACT, SEGMENT_FACT]),
            draft("answered", [], [BASE_FACT, SEGMENT_FACT],
                  [{"kind": "source_fact", "point": "销售收入变动主要由海外订单增长所致",
                    "citations": [{"ref": 3, "quote": CAUSE["text"]}]}]),
        )
        result, execution = official(retriever, client)
        self.assertEqual(result["status"], "answered", result.get("error"))
        self.assertEqual(result["generation_requests"], 3)
        self.assertEqual(result["usage"]["total_tokens"], 39)
        loop = result["pipeline_trace"]["agent_loop"]
        self.assertEqual(loop["steps_executed"], 2)
        self.assertEqual(loop["stop_reason"], "answered")
        self.assertEqual(loop["totals"]["embedding_usage"]["prompt_eval_count"], 28)
        self.assertEqual(loop["totals"]["rerank_usage"]["total_tokens"], 44)
        self.assertEqual(loop["rounds"][1]["added_chunk_ids"], ["segment"])
        self.assertEqual(loop["rounds"][2]["added_chunk_ids"], ["note"])
        self.assertEqual({ref["chunk_id"] for ref in result["references"]}, {"revenue", "segment", "note"})
        self.assertEqual(set(current_trace_stages(result["pipeline_trace"])), set(PIPELINE_STAGES))
        self.assertTrue(all(tuple(current_trace_stages(r["round_trace"])) == PIPELINE_STAGES for r in loop["rounds"]))
        self.assertEqual(execution["record"]["run_id"], result["run_id"])
        self.assertEqual(len({q for q, _, _ in retriever.calls}), 4)
        self.assertTrue(all(allowed == {"original"} and mode == "hybrid" for _, allowed, mode in retriever.calls))
        self.assertEqual(client.generate_response.call_count, 3)

    def test_terminal_guards_do_not_retrieve_or_generate_again(self):
        for mode, dry, raw, chunks, query, reason, calls in (
            ("off", False, draft("partial", ["缺少附注"], [BASE_FACT]), [REVENUE], QUESTION, "agent_off", 1),
            ("auto", True, None, [REVENUE], QUESTION, "dry_run", 1),
            ("auto", False, None, [REVENUE], "比亚迪2026年营业收入", "coverage_blocked", 0),
            ("auto", False, draft("answered", [], [BASE_FACT]), [REVENUE], QUESTION, "already_answered", 1),
            ("auto", False, draft("insufficient", ["另一公司的营业收入无法确定"]),
             [chunk("supplier", "宁德时代是供应商，营业收入：120元。")],
             "宁德时代2024年营业收入", "outside_company", 1),
            ("auto", False, draft("partial", ["2026年营业收入未披露"], [BASE_FACT]), [REVENUE],
             "比亚迪2024年和2026年营业收入", "uncovered_year", 1),
            ("auto", False, draft("partial", ["同比基数必须大于 0"], [BASE_FACT]), [REVENUE],
             QUESTION, "mathematical_refusal", 1),
        ):
            with self.subTest(reason=reason):
                retriever = ScheduledRetriever(chunks, [chunks])
                client = model(*([raw] if raw else []))
                result, _ = official(retriever, client, query=query, agent_mode=mode, dry_run=dry)
                self.assertEqual(result["pipeline_trace"]["agent_loop"]["stop_reason"], reason)
                self.assertEqual(result["pipeline_trace"]["agent_loop"]["steps_executed"], 0)
                self.assertEqual(len(retriever.calls), calls)
                self.assertEqual(client.generate_response.call_count, int(raw is not None))

        blank = chunk("blank", "| 其中：数据资源 |  |")
        retriever = ScheduledRetriever([blank, REVENUE], [[blank, REVENUE]])
        client = model(draft("partial", ["所问子行金额为空白"], [],
                             [{"kind": "source_fact", "point": "所问子行金额为空白",
                               "citations": [{"ref": 1, "quote": "| 其中：数据资源 |  |"}]}]))
        result, _ = official(retriever, client)
        self.assertEqual(result["pipeline_trace"]["agent_loop"]["stop_reason"], "confirmed_blank_row")
        self.assertEqual(len(retriever.calls), 1)

    def test_no_new_evidence_and_provider_failure_fall_back(self):
        for followup, stop in (([REVENUE], "no_new_evidence"), (ConnectionError("secret-mock"), "followup_error")):
            with self.subTest(stop=stop):
                retriever = ScheduledRetriever([REVENUE, CAUSE], [[REVENUE], followup], mode="hybrid")
                client = model(draft("partial", ["附注中的变动原因"], [BASE_FACT]))
                result, _ = official(retriever, client)
                self.assertEqual(result["status"], "partial")
                loop = result["pipeline_trace"]["agent_loop"]
                self.assertEqual(loop["stop_reason"], stop)
                self.assertEqual(loop["steps_executed"], 1)
                self.assertEqual(loop["totals"]["embedding_usage"]["request_count"], 2)
                self.assertEqual(result["generation_requests"], 1)
                self.assertNotIn("secret-mock", json.dumps(loop))
                self.assertEqual(loop["rounds"][0]["round_trace"]["run_id"], result["run_id"])

    def test_more_complete_model_status_cannot_replace_an_existing_verified_value(self):
        conflict = chunk("alternate", "营业收入：121元。", page=3)
        retriever = ScheduledRetriever([REVENUE, conflict], [[REVENUE], [conflict]])
        client = model(draft("partial", ["营业收入附注明细"], [BASE_FACT]),
                       draft("answered", [], [fact("营业收入", "121", 2, conflict["text"])]))
        result, _ = official(retriever, client)
        self.assertEqual(result["facts"][0]["value"], "120")
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["pipeline_trace"]["agent_loop"]["stop_reason"], "gaps_not_converging")
        self.assertEqual(result["generation_requests"], 2)

    def test_step_ceiling_even_when_more_gaps_and_evidence_exist(self):
        retriever = ScheduledRetriever([REVENUE, SEGMENT, CAUSE], two_step_rows)
        client = model(draft("partial", ["销售分部明细", "附注中的变动原因", "合同负债明细"], [BASE_FACT]),
                       draft("partial", ["附注中的变动原因", "合同负债明细"], [BASE_FACT, SEGMENT_FACT]),
                       draft("partial", ["合同负债明细"], [BASE_FACT, SEGMENT_FACT]))
        result, _ = official(retriever, client)
        self.assertEqual(result["pipeline_trace"]["agent_loop"]["stop_reason"], "step_budget_exhausted")
        self.assertEqual(result["pipeline_trace"]["agent_loop"]["steps_executed"], 2)
        self.assertEqual(client.generate_response.call_count, 3)
        self.assertEqual(len(retriever.calls), 5)
        with self.assertRaises(ValueError):
            official(retriever, client, max_agent_steps=3)

    def test_governance_and_company_whitelist_survive_a_supplemental_query(self):
        future = chunk("future", "附注未来值", doc="future")
        deprecated = chunk("deprecated", "错误附注", doc="deprecated")
        unrelated = chunk("other", "无关公司金额", doc="other", company="上海汽车集团股份有限公司")
        dates = {"original": {"filing_date": "2025-03-20", "status": "superseded"},
                 "future": {"filing_date": "2025-05-12", "report_version": "restated", "version_rank": 2,
                            "supersedes_doc_id": ["original"]},
                 "deprecated": {"status": "deprecated", "filing_date": "2025-01-05"},
                 "other": {"filing_date": "2025-03-01"}}
        retriever = ScheduledRetriever([REVENUE, CAUSE, deprecated, future, unrelated],
                                       [[REVENUE], [future, CAUSE, deprecated, unrelated]], version_metadata=dates)
        client = model(draft("partial", ["附注中的变动原因"], [BASE_FACT]),
                       draft("answered", [], [BASE_FACT],
                             [{"kind": "source_fact", "point": "附注原因",
                               "citations": [{"ref": 2, "quote": CAUSE["text"]}]}]))
        result, _ = official(retriever, client, as_of_date="2025-04-01",
                             version_registry={"original": {"restatement_note": "independent fixture"}})
        self.assertEqual(result["status"], "answered")
        trace = result["pipeline_trace"]
        first, second = trace["agent_loop"]["rounds"]
        original = current_trace_stages(first["round_trace"])["prepare"]["output"]["governance"]
        rebound = current_trace_stages(second["retrieval_traces"][0])
        self.assertEqual(rebound["prepare"]["output"]["governance"], original)
        self.assertEqual(rebound["boundary"]["output"]["governance"], original)
        self.assertEqual(rebound["boundary"]["output"]["governance"]["future_excluded_doc_ids"], ["future"])
        self.assertEqual(rebound["boundary"]["output"]["governance"]["deprecated_doc_ids"], ["deprecated"])
        self.assertEqual({entry["doc_id"] for entry in rebound["boundary"]["output"]["rejections"]},
                         {"future", "deprecated", "other"})
        self.assertEqual({ref["doc_id"] for ref in result["references"]}, {"original"})
        self.assertTrue(all(allowed == {"original"} for _, allowed, _ in retriever.calls))

    def test_trace_replay_and_feedback_keep_original_query(self):
        retriever = ScheduledRetriever([REVENUE, CAUSE], [[REVENUE], [CAUSE]])
        client = model(draft("partial", ["附注中的变动原因"], [BASE_FACT]), draft("answered", [], [BASE_FACT]))
        result, _ = official(retriever, client)
        trace = result["pipeline_trace"]
        self.assertEqual(trace["agent_loop"]["stop_reason"], "answered")
        case = {"question_id": trace["question_id"], "category": "fact", "query": QUESTION, "expected_status": ["answered"]}
        with patch("scripts.evaluation.replay_trace.source_page_counts", return_value={"original.pdf": 20}):
            replays = [replay(trace, stage, case=case) for stage in ("truncation", "answer", "judge")]
        self.assertTrue(replays[0]["final_contexts_match"])
        self.assertTrue(replays[1]["messages_match"])
        self.assertTrue(replays[2]["case_score"]["passed"])
        self.assertTrue(all(not any(row[k] for k in ("retrieval_calls", "embedding_requests", "rerank_requests",
                                                     "generation_requests")) for row in replays))
        with TemporaryDirectory() as temporary:
            saved = persist_query_record({"pipeline_trace": trace}, Path(temporary) / "runs")
            row = FeedbackStore(Path(temporary) / "feedback").submit(
                trace_path=saved, run_id=result["run_id"], rating="positive", category="knowledge_gap")
            self.assertEqual(row["query"], QUESTION)


class AgentAppTests(unittest.TestCase):
    def test_app_trace_panel_shows_the_bounded_attempt(self):
        from streamlit.testing.v1 import AppTest
        from test_stage3b_bm25_corpus import fixture
        from financial_report_rag.ingestion.bm25_corpus import build_corpus

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture(root / "report.pdf")
            index = root / "index"
            build_corpus([root / "report.pdf"], index, tokenizer="fallback")
            fake = ScheduledRetriever([REVENUE, CAUSE], [[REVENUE], [CAUSE]])
            client = model(draft("partial", ["附注中的变动原因"], [BASE_FACT]), draft("answered", [], [BASE_FACT]))
            with patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": str(index),
                                         "FINANCIAL_RAG_QUERY_LOG_DIR": str(root / "runs"),
                                     "DEEPSEEK_API_KEY": "fixture-stage11-mock"}), \
                 patch("financial_report_rag.retrieval.routed_retriever.RoutedRetriever",
                       return_value=fake), \
                 patch("financial_report_rag.generation.llm_client.OpenAIChatClient.generate_response",
                       side_effect=client.generate_response.side_effect):
                app = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=30).run()
                app.text_area[0].set_value(QUESTION)
                app.selectbox(key="agent_bm25").set_value("auto")
                app.checkbox(key="retrieval_only").set_value(False)
                app.button(key="run_answer").click().run()
                self.assertFalse(app.exception)
                self.assertTrue(any("受控补检过程" in panel.label for panel in app.expander))


if __name__ == "__main__":
    unittest.main()
