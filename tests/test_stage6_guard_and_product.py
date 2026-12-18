"""Offline Stage-6 answer boundary, index discovery and UI contracts."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from financial_report_rag.generation.answer_service import _apply_grounded_answer, _base_result, _render_grounded
from financial_report_rag.generation.prompt_builder import build_grounded_answer_messages
from financial_report_rag.retrieval.index_identity import BM25_INDEX_SCHEMA, default_index_dir
from scripts.generation import generate_answers
from financial_report_rag.ingestion.bm25_corpus import build_corpus
from test_stage3b_bm25_corpus import fixture as write_report


ROOT = Path(__file__).resolve().parents[1]
V3 = "data/processed/bm25_auto_2023_2025_stage5a_v3/index"


class Stage6AnswerBoundaryTests(unittest.TestCase):
    def test_prompt_answers_only_the_requested_blank_item_with_supported_analysis(self):
        system, user = build_grounded_answer_messages("其中的试用费是多少？", "| 试用费 | |")
        self.assertIn("facts 不提交空 value", system["content"])
        self.assertIn("不输出未问的父行或相邻行金额", system["content"])
        self.assertIn("source_fact 逐字引用所问空白行", system["content"])
        self.assertIn("在 missing 单列该子行缺口", system["content"])
        self.assertIn("0 是数值", system["content"])
        self.assertIn("文字事实的 unit 填空字符串", system["content"])
        self.assertIn("facts 与 calculations 留空", system["content"])
        self.assertIn("其中的试用费是多少？", user["content"])

    def test_blank_evidence_keeps_citation_and_gap_without_amount(self):
        query = "其中的试用费是多少？"
        facts = {"label": "试用费", "value": "", "quote": "| 试用费 |  |", "ref": 1}
        result = _base_result(query, "fact", {})
        _apply_grounded_answer(result, {
            "status": "partial", "facts": [facts], "missing": ["试用费金额留空"],
            "analysis": [{"kind": "source_fact", "point": "试用费行金额留空。",
                          "citations": [{"ref": 1, "quote": facts["quote"]}]}],
        }, query, {1: "| 管理费用 | 1200 |\n| 试用费 |  |"}, [{"ref_id": "资料1", "source": "fixture.pdf", "pages": [1]}])
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["facts"], [])
        self.assertEqual(result["analysis"][0]["quotes"], [facts["quote"]])
        self.assertIn("试用费金额留空", result["missing"])
        self.assertNotIn("1200", result["answer"])

    def test_units_remain_numeric_and_text_metadata_stays_out_of_rendering(self):
        for unit in ("", "原文短语", "短语", "文本", "无", " 不适用 "):
            with self.subTest(unit=unit):
                fact = dict(label="原因", company="", period="", scope="", ref=1, unit=unit, value="交付增加")
                result = dict(facts=[fact], analysis=[], missing=[], calculations=[])
                self.assertIn("原因 交付增加 [资料1]", _render_grounded(result))
                fact.update(label="费用", value="0", unit="元")
                self.assertIn("费用 0元 [资料1]", _render_grounded(result))
                fact.update(value="5% ", unit="%")
                self.assertIn("费用 5% [资料1]", _render_grounded(result))


class Stage6IndexDiscoveryTests(unittest.TestCase):
    def make_index_marker(self, path, *, status="complete", modified=None):
        path.mkdir(parents=True, exist_ok=True)
        for name in ("bm25.pkl", "chunks_meta.jsonl"):
            (path / name).touch()
        manifest = path / "index_manifest.json"
        manifest.write_text(json.dumps({"schema": BM25_INDEX_SCHEMA, "index_mode": "bm25", "status": status}))
        if modified is not None:
            os.utime(manifest, (modified, modified))
        return path

    def test_explicit_env_and_cli_choices_are_never_replaced(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": "custom"}):
            root = Path(tmp).resolve()
            self.make_index_marker(root / V3)
            self.assertEqual(default_index_dir(root), root / "custom")
            with patch.object(generate_answers, "ROOT", root), patch.object(sys, "argv", ["gen", "--query", "q"]):
                self.assertEqual(generate_answers.parse_args().index_dir, str(root / "custom"))
            with patch.object(sys, "argv", ["gen", "--query", "q", "--index-dir", "override"]):
                self.assertEqual(generate_answers.parse_args().index_dir, "override")

    def test_preferred_latest_and_legacy_defaults(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": ""}):
            root = Path(tmp).resolve()
            self.assertEqual(default_index_dir(root), root / V3)
            legacy = root / "data/processed/indexes/bge_large_zh_v15"
            legacy.mkdir(parents=True)
            (legacy / "index_manifest.json").touch()
            self.assertEqual(default_index_dir(root), legacy)
            old = self.make_index_marker(root / "data/processed/bm25_older/index", modified=100)
            self.make_index_marker(root / "data/processed/bm25_partial/index", status="building", modified=300)
            self.assertEqual(default_index_dir(root), old)
            recent = self.make_index_marker(root / "data/processed/bm25_recent/index", modified=200)
            self.assertEqual(default_index_dir(root), recent)
            preferred = self.make_index_marker(root / V3, modified=50)
            self.assertEqual(default_index_dir(root), preferred)

    def test_linked_worktree_discovers_primary_checkout_index(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": ""}):
            root = Path(tmp).resolve()
            primary, linked = root / "primary", root / "linked"
            admin = primary / ".git/worktrees/linked"
            admin.mkdir(parents=True)
            (admin / "commondir").write_text("../..\n")
            linked.mkdir()
            (linked / ".git").write_text(f"gitdir: {admin}\n")
            preferred = self.make_index_marker(primary / V3)
            self.assertEqual(default_index_dir(linked), preferred)


class Stage6DemoTests(unittest.TestCase):
    def test_auto_examples_and_real_bm25_reader(self):
        from streamlit.testing.v1 import AppTest

        with TemporaryDirectory() as tmp:
            directory = Path(tmp).resolve()
            pdf = directory / "annual.pdf"
            write_report(pdf)
            identity = build_corpus([pdf], directory / V3)
            with patch("financial_report_rag.retrieval.index_identity._checkout_roots", return_value=(directory,)), \
                 patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": "", "FINANCIAL_RAG_QUERY_LOG_DIR": tmp}), \
                 patch("financial_report_rag.generation.llm_client.OpenAIChatClient.generate_response",
                       side_effect=AssertionError("API call in offline AppTest")) as generate:
                page = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=30).run()
                self.assertFalse(page.exception)
                self.assertEqual(page.text_input(key="index_directory").value, identity["index_dir"])
                self.assertTrue(any("纯 BM25" in item.value for item in page.caption))
                self.assertTrue(page.checkbox(key="retrieval_only").value)
                for label, query_part in (("单项事实", "比亚迪"), ("确定性计算", "长安汽车"),
                                          ("跨公司对比", "上汽集团"), ("原因分析", "现金流量"),
                                          ("越期拒答", "2026年")):
                    button = next(button for button in page.button if button.label == label)
                    button.click().run()
                    self.assertFalse(page.exception)
                    self.assertEqual(page.radio[0].value, "auto")
                    self.assertIn(query_part, page.text_area[0].value)
                next(b for b in page.button if b.label == "开始问答").click().run()
                self.assertFalse(page.exception)
                generate.assert_not_called()


class Stage6HoldoutTests(unittest.TestCase):
    def test_schema_counts_and_distinct_questions(self):
        def rows(stem):
            return [json.loads(line) for line in (ROOT / "data/eval" / f"auto_financial_{stem}_v1.jsonl")
                    .read_text(encoding="utf-8").splitlines()]
        holdout, benchmark = rows("holdout"), rows("benchmark")
        self.assertEqual([r["question_id"] for r in holdout], [f"H{i:02}" for i in range(1, 9)])
        self.assertTrue({r["question_id"] for r in holdout}.isdisjoint(r["question_id"] for r in benchmark))
        self.assertEqual(len({r["query"] for r in holdout}), 8)
        self.assertTrue({r["query"] for r in holdout}.isdisjoint(r["query"] for r in benchmark))
        required = {"category", "query", "expected_status", "expected_values", "forbidden_values",
                    "expected_sources", "expected_retrieval_tokens", "expect_zero_retrieval", "verification_note"}
        for row in holdout:
            self.assertLessEqual(required, row.keys())
            self.assertTrue(row["query"] and row["verification_note"] and row["expected_status"])
            self.assertEqual(row["question_type"], "auto")
        self.assertEqual(sum(r["expect_zero_retrieval"] for r in holdout), 1)
