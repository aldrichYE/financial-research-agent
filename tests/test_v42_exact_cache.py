"""Check exact plan reuse, snapshot isolation and fresh signed answers."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from financial_report_rag.facts.exact_cache import VerifiedFactCache
from financial_report_rag.facts.fact_executor import execute_plan
from financial_report_rag.generation.answer_service import answer_question
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from financial_report_rag.ingestion.kb_maintenance import backup_kb, restore_kb
from financial_report_rag.pipeline_trace import current_trace_stages
from financial_report_rag.retrieval.index_identity import read_index_identity
from financial_report_rag.retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig
from test_v40_m1_fact_layer import BYD, CHANGAN, COMPOUND, LOOKUP, offline_model, report_pdf


class ExactCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory(prefix="v42-exact-cache-")
        cls.addClassCleanup(temporary.cleanup)
        cls.path = Path(temporary.name).resolve()
        cls.kb = KnowledgeBase(cls.path / "kb")
        if cls.kb.init(vector_backend="bm25")["status"] != "published":
            raise AssertionError("fixture initial snapshot did not publish")
        byd = report_pdf(cls.path / "byd.pdf", research="10.123456789")
        byd_job = cls.kb.add(byd, filing_date="2025-04-01")
        if byd_job["status"] != "published":
            raise AssertionError(byd_job)
        cls.before = read_index_identity(cls.kb.root)
        cls.byd_id = byd_job["doc_id"]
        changan = report_pdf(cls.path / "changan.pdf", company=CHANGAN, revenue="150")
        if cls.kb.add(changan, filing_date="2025-04-02")["status"] != "published":
            raise AssertionError("fixture second report did not publish")
        cls.identity = read_index_identity(cls.kb.root)

    def setUp(self):
        self.cache = VerifiedFactCache()
        cache = patch("financial_report_rag.facts.answer_path.FACT_CACHE", self.cache)
        counter = patch("financial_report_rag.facts.answer_path.execute_plan", wraps=execute_plan)
        setting = patch.dict(os.environ, {"FINANCIAL_RAG_FACT_CACHE": "on"})
        self.addCleanup(setting.stop)
        self.addCleanup(cache.stop)
        self.addCleanup(counter.stop)
        setting.start()
        cache.start()
        self.executions = counter.start()

    def ask(self, query=LOOKUP, *, identity=None, model=None, **kwargs):
        identity = identity or self.identity
        if model is None:
            search = Mock(side_effect=AssertionError("structured-only request opened a retriever"))
            client = Mock(side_effect=AssertionError("structured-only request constructed a model"))
        else:
            def search():
                return RoutedRetriever(RoutedRetrieverConfig(index_dir=identity["index_dir"],
                                                              retrieval_mode="bm25", rerank_mode="off"))
            client = lambda: model
        result, _ = answer_question(search, query, index_identity=identity, client_factory=client, **kwargs)
        if model is None:
            search.assert_not_called()
            client.assert_not_called()
        return result

    def assert_cache(self, result, status, *, stored=True):
        receipt = {"status": status, "fact_executor_called": status == "miss"}
        if status == "miss":
            receipt["stored"] = stored
        self.assertEqual(result["fact_layer"]["exact_cache"], receipt)
        prepare = current_trace_stages(result["pipeline_trace"])["prepare"]["output"]
        self.assertEqual(prepare["exact_cache"], receipt)

    def test_same_plan_uses_no_sql_and_builds_fresh_trace_and_amounts(self):
        q = "比亚迪2024年合并研发费用是多少？"
        first = self.ask(q, question_id="cold")
        self.assert_cache(first, "miss")
        self.assertEqual(first["facts"][0]["value"], "10.123456789")
        first["facts"][0]["value"] = "tampered in caller"
        first["fact_layer"]["observations_used"][0]["normalized_value_yuan"] = "tampered caller data"
        second = self.ask("请查询比亚迪2024年合并研发费用", question_id="warm")
        self.assert_cache(second, "hit")
        self.assertEqual(second["facts"][0]["value"], "10.123456789")
        self.assertEqual(second["fact_layer"]["observations_used"][0]["normalized_value_yuan"], "10.123456789")
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertEqual(second["pipeline_trace"]["question_id"], "warm")
        self.assertEqual(second["generation_requests"], 0)
        self.executions.assert_called_once()

    def test_cutoff_snapshot_mode_profile_and_session_partition_the_same_plan(self):
        initial = self.ask()
        self.assert_cache(initial, "miss")
        self.assert_cache(self.ask(identity=self.before), "miss")
        self.assert_cache(self.ask(as_of_date="2025-04-01"), "miss")
        self.assert_cache(self.ask(as_of_date="2025-04-02"), "miss")
        denied = self.ask(as_of_date="2025-03-31")
        self.assertEqual(denied["status"], "not_found")
        self.assert_cache(denied, "miss", stored=False)
        self.assert_cache(self.ask(as_of_date="2025-03-31"), "miss", stored=False)
        self.assert_cache(self.ask(context_mode="session_working", session_id="session-A"), "miss")
        self.assert_cache(self.ask(context_mode="session_working", session_id="session-B"), "miss")
        for profile_id in ("profile-A", "profile-B"):
            kw = {"context_mode": "profile_memory", "session_id": "session-A",
                  "memory_context": {"profile_id": profile_id, "profile": {"default_display_unit": "yi_yuan"}}}
            self.assert_cache(self.ask(**kw), "miss")
            warm = self.ask(**kw)
            self.assertEqual(warm["profile_id"], profile_id)
            self.assert_cache(warm, "hit")
            self.assertEqual(warm["display_amounts"][0]["display_unit"], "亿元")
            kw["memory_context"]["profile"]["default_display_unit"] = "auto"
            original_unit = self.ask(**kw)
            self.assert_cache(original_unit, "hit")
            self.assertNotIn("display_amounts", original_unit)
        self.assert_cache(self.ask(), "hit")
        self.assertEqual(self.executions.call_count, 10)

    def test_governance_path_changes_content_at_same_cutoff(self):
        with TemporaryDirectory(prefix="v42-registry-") as scratch:
            registry = Path(scratch) / "versions.json"

            def update(filing_date):
                registry.write_text(json.dumps({"documents": {self.byd_id: {"filing_date": filing_date}}}),
                                    encoding="utf-8")

            update("2025-04-01")
            params = {"as_of_date": "2025-04-03", "version_registry": registry}
            self.assert_cache(self.ask(**params), "miss")
            self.assert_cache(self.ask(**params), "hit")
            mapping = {"documents": {self.byd_id: {"filing_date": "2025-04-01"}}}
            self.assert_cache(self.ask(as_of_date=params["as_of_date"], version_registry=mapping), "miss")
            update("2025-04-04")
            excluded = self.ask(**params)
            self.assertEqual(excluded["status"], "not_found")
            self.assert_cache(excluded, "miss", stored=False)
            self.assertEqual(self.executions.call_count, 3)
            registry.write_text("null", encoding="utf-8")
            invalid = self.ask(**params)
            self.assertEqual(invalid["status"], "error")
            self.assertNotIn("exact_cache", invalid)

    def test_dry_run_and_disabled_mode_never_read_or_write_the_cache(self):
        dry = self.ask(dry_run=True)
        self.assertNotIn("exact_cache", dry["fact_layer"])
        self.assert_cache(self.ask(), "miss")
        self.assertNotIn("exact_cache", self.ask(dry_run=True)["fact_layer"])
        with patch.dict(os.environ, {"FINANCIAL_RAG_FACT_CACHE": "off"}):
            self.assertNotIn("exact_cache", self.ask()["fact_layer"])
        self.assert_cache(self.ask(), "hit")
        self.assertEqual(self.executions.call_count, 4)

    def test_narrative_uses_fresh_retrieval_and_generation_after_sql_hit(self):
        model = offline_model()
        first = self.ask(COMPOUND, model=model)
        self.assert_cache(first, "miss")
        second = self.ask(COMPOUND, model=model)
        self.assert_cache(second, "hit")
        for row in (first, second):
            self.assertEqual(row["status"], "answered")
            self.assertEqual(row["generation_requests"], 1)
            self.assertEqual(row["fact_layer"]["dual_engine"]["explanation_periods"], [2024])
            self.assertTrue(current_trace_stages(row["pipeline_trace"])["answer"]["output"]["citation_anchored"])
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.executions.assert_called_once()
        self.assertEqual(model.generate_response.call_count, 2)

    def test_same_version_restored_elsewhere_and_source_replacement_miss(self):
        first = self.ask()
        self.assert_cache(first, "miss")
        with TemporaryDirectory(prefix="v42-recovery-") as scratch:
            scratch = Path(scratch).resolve()
            backup = scratch / "backup"
            restored = scratch / "restored"
            backup_kb(self.kb.root, backup)
            restore_kb(backup, restored)
            identity = read_index_identity(restored)
            self.assertEqual(identity["kb_version_id"], first["kb_version_id"])
            answer = self.ask(identity=identity)
            self.assert_cache(answer, "miss")
            self.assertEqual(answer["facts"][0]["value"], first["facts"][0]["value"])
            source = Path(answer["references"][0]["source"])
            self.assertTrue(source.is_relative_to(restored))
            self.assertNotEqual(str(source), first["references"][0]["source"])
            self.assert_cache(self.ask(identity=identity), "hit")
            info = source.stat()
            os.utime(source, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))
            self.assert_cache(self.ask(identity=identity), "miss")
            self.assert_cache(self.ask(identity=identity), "hit")
        self.assertEqual(self.executions.call_count, 3)

    def test_bounded_lru_and_concurrent_warm_hits(self):
        with patch("financial_report_rag.facts.answer_path.FACT_CACHE", VerifiedFactCache(max_entries=2)):
            q2 = "比亚迪2024年合并总负债是多少？"
            q3 = "比亚迪2024年合并净利润是多少？"
            self.assert_cache(self.ask(), "miss")
            self.assert_cache(self.ask(q2), "miss")
            self.assert_cache(self.ask(), "hit")
            self.assert_cache(self.ask(q3), "miss")
            self.assert_cache(self.ask(q2), "miss")
            with ThreadPoolExecutor(max_workers=8) as pool:
                answers = list(pool.map(lambda _: self.ask(q2), range(12)))
        self.assertEqual(len({row["run_id"] for row in answers}), 12)
        for result in answers:
            self.assert_cache(result, "hit")
        self.assertEqual(self.executions.call_count, 4)
        with patch("financial_report_rag.facts.answer_path.FACT_CACHE", VerifiedFactCache(max_entry_bytes=1)):
            self.assert_cache(self.ask(), "miss", stored=False)
            self.assert_cache(self.ask(), "miss", stored=False)
