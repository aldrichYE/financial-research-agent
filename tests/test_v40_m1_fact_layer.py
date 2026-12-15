"""Deterministic fact snapshots, period-bound citations and shared product entries."""
from contextlib import closing
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
import pymupdf
from streamlit.testing.v1 import AppTest

from financial_report_rag.facts.answer_path import _proven_explanations
from financial_report_rag.facts.fact_executor import execute_plan
from financial_report_rag.facts.fact_store import connect_fact_store
from financial_report_rag.facts.query_plan import build_query_plan
from financial_report_rag.generation.answer_service import _apply_grounded_answer, _base_result, answer_question
from financial_report_rag.generation.citation_verifier import CitationVerifier
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase, verify_snapshot_consistency
from financial_report_rag.ingestion.kb_maintenance import backup_kb, restore_kb
from financial_report_rag.pipeline_trace import PIPELINE_STAGES, current_trace_stages
from financial_report_rag.retrieval.index_identity import read_index_identity
from financial_report_rag.retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig
from financial_report_rag.service.api import create_app
from scripts.evaluation.replay_trace import replay
from test_stage12_kb_lifecycle import BYD, CHANGAN


ROOT = Path(__file__).resolve().parents[1]
FOURTH = "星河汽车股份有限公司"
SAIC = "上海汽车集团股份有限公司"
LOOKUP = "比亚迪2024年合并营业收入是多少？"
COMPOUND = "比较比亚迪和长安汽车2023至2024年营业收入增长，并解释表现最弱的一家营业收入变动原因。"
CAUSE = "本年度营业收入下降主要系产品销量减少所致。"
BASE_YEAR_CAUSE = "本年度营业收入增长主要系新产品销量增加所致。"


def report_pdf(path, *, company=BYD, year=2024, revenue="90", previous="100", research="10",
               net="30", attributable="22", explanation=CAUSE):
    with pymupdf.open() as document:
        def statement(title, header, rows):
            page = document.new_page()
            page.insert_text((58, 94), f"{company} {year}年年度报告", fontname="china-s", fontsize=12)
            page.insert_text((58, 120), title, fontname="china-s", fontsize=12)
            page.insert_text((58, 145), "单位：人民币元", fontname="china-s", fontsize=10)
            columns = (58, 286, 428, 570)
            top, height = 166, 25
            rows = [header, *rows]
            for x in columns:
                page.draw_line((x, top), (x, top + len(rows) * height))
            for i in range(len(rows) + 1):
                page.draw_line((columns[0], top + i * height), (columns[-1], top + i * height))
            for i, row in enumerate(rows):
                for x, value in zip(columns, row):
                    if value:
                        page.insert_text((x + 8, top + i * height + 17), str(value), fontname="china-s", fontsize=10)
        headers = ("项目", f"{year}年度", f"{year - 1}年度")
        statement("合并利润表", headers, (("营业收入", revenue, previous), ("营业成本", "70", "65"),
                                            ("净利润", net, "24"), ("归属于母公司所有者的净利润", attributable, "19"),
                                            ("研发费用", research, "11")))
        statement("合并资产负债表", ("项目", f"{year}年12月31日", f"{year-1}年12月31日"),
                  (("资产总计", "500", "480"), ("负债合计", "200", "190")))
        statement("合并现金流量表", headers,
                  (("经营活动产生的现金流量净额", "60", "54"), ("投资活动产生的现金流量净额", "(17)", "(19)")))
        page = document.new_page()
        page.insert_text((58, 119), "管理层讨论与分析", fontname="china-s", fontsize=12)
        page.insert_text((58, 149), explanation, fontname="china-s", fontsize=11)
        document.save(path)
    return path


def offline_model(quote=CAUSE, *other_quotes):
    model = Mock(config=SimpleNamespace(model="offline-disclosure"))
    def respond(messages, **options):
        context = "\n".join(message["content"] for message in messages)
        analysis = []
        for passage in (quote, *other_quotes):
            before, separator, _ = context.partition(passage)
            receipts = re.findall(r"\[资料(\d+)\] source=", before) if separator else []
            ref = int(receipts[-1]) if receipts else 1
            analysis.append({"kind": "source_fact", "point": "原文说明了销量变动。",
                             "citations": [{"ref": ref, "quote": passage}]})
        text = {"status": "answered", "facts": [], "calculations": [], "missing": [],
                "analysis": analysis}
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=13, completion_tokens=9, total_tokens=22),
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=json.dumps(text, ensure_ascii=False)))])
    model.generate_response.side_effect = respond
    return model


class CitationColumnTests(unittest.TestCase):
    def test_adjacent_causal_sentence_about_another_metric_is_not_signed(self):
        adjacent = "本年度营业收入下降。财务费用变化主要系汇兑损失增加所致。"
        target = {"allowed_doc_ids": ["saic_2024"], "metric_labels": ["营业收入"], "metrics": ["revenue"]}
        result = {"references": [{"ref_id": "资料1", "doc_id": "saic_2024"}],
                  "analysis": [{"kind": "source_fact", "refs": [1], "quotes": [adjacent]}]}
        self.assertEqual(_proven_explanations(target, result), [])

    def test_percent_outside_both_year_value_columns_does_not_bind(self):
        quote = "| 营业收入 | 100 | 80 | 25% |"
        body = "\n".join(("| 项目 | 2024年度 | 2023年度 | 同比 |", "| --- | --- | --- | --- |", quote))
        checker = CitationVerifier({1: body}, [{"ref_id": "资料1", "source": "report.pdf", "pages": [1]}])
        with self.assertRaisesRegex(ValueError, "年份"):
            checker.anchor(1, quote, "25", period="2024年度")
        self.assertEqual(checker.anchor(1, quote, "100", period="2024年度"), quote)

    def test_saic_page_75_same_quote_cross_year_rejected(self):
        quote = "| 经营活动产生的现金流量净额 |  | 69,267,789,561.24 | 42,334,422,535.36 |"
        sources = {1: "\n".join(("合并现金流量表", "| 项目 | 附注 | 2024年度 | 2023年度 |",
                                  "| --- | --- | --- | --- |", quote))}
        reference = [{"ref_id": "资料1", "source": "saic.pdf", "pages": [75]}]
        for amount, period, status in [("69,267,789,561.24", "2024年度", "answered"),
                                       ("42,334,422,535.36", "2024年度", "not_found"),
                                       ("42,334,422,535.36", "2023年", "answered")]:
            with self.subTest(amount=amount, period=period):
                result = _base_result("上汽经营现金流", "fact", {})
                data = {"status": "answered", "facts": [{"label": "经营现金流", "period": period, "value": amount,
                                                          "quote": quote, "unit": "元", "ref": 1}]}
                _apply_grounded_answer(result, data, result["query"], sources, reference)
                self.assertEqual(result["status"], status)
                if status == "not_found":
                    self.assertFalse(result["references"])
                    self.assertTrue(result["missing"])


class FactSnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory(prefix="v40-facts-")
        cls.addClassCleanup(temporary.cleanup)
        cls.path = Path(temporary.name).resolve()
        cls.kb = KnowledgeBase(cls.path / "facts-kb")
        initial = cls.kb.init(vector_backend="bm25")
        if initial["status"] != "published":
            raise AssertionError(initial)
        cls.jobs = {}
        reports = [
            (BYD, 2023, "100", "80", "10"), (BYD, 2024, "90", "100", "10"), (BYD, 2025, "121", "90", "10"),
            (CHANGAN, 2023, "100", "80", "10"), (CHANGAN, 2024, "150", "100", ""),
            (SAIC, 2023, "(50)", "20", "10"), (SAIC, 2024, "89", "(50)", "10"),
        ]
        for i, (company, year, revenue, previous, research) in enumerate(reports):
            source = report_pdf(cls.path / f"case-{i}.pdf", company=company, year=year, revenue=revenue,
                                previous=previous, research=research,
                                explanation=BASE_YEAR_CAUSE if year == 2023 else CAUSE)
            job = cls.kb.add(source, filing_date=f"{year + 1}-04-01")
            if job["status"] != "published":
                raise AssertionError(job)
            cls.jobs[(company, year)] = job
        cls.identity = read_index_identity(cls.kb.root)
        cls.directory = Path(cls.identity["snapshot_dir"])
        cls.catalog = json.loads((cls.directory / "catalog.json").read_text())

    def _execute(self, question, *, as_of_date=None):
        plan = build_query_plan(question, documents=self.catalog, as_of_date=as_of_date)
        self.assertIsNotNone(plan, question)
        return execute_plan(self.directory / "facts.sqlite", plan, documents=self.catalog,
                            as_of_date=as_of_date, kb_version_id=self.identity["kb_version_id"])

    def _ask(self, query, *, model=None, dry_run=False):
        config = lambda pinned: RoutedRetriever(RoutedRetrieverConfig(index_dir=pinned.index_dir,
                                                                        retrieval_mode="bm25", rerank_mode="off"))
        return answer_question(config, query, index_dir=self.kb.root, kb_version=self.identity["kb_version_id"],
                               client_factory=lambda: model, dry_run=dry_run)

    def test_eight_metrics_text_scale_rows_and_read_only(self):
        with closing(connect_fact_store(self.directory / "facts.sqlite")) as db:
            columns = {row["name"]: row["type"] for row in db.execute("PRAGMA table_info(fact_observations)")}
            for key in ("raw_value", "normalized_value_yuan", "scale_to_cny_yuan"):
                self.assertEqual(columns[key], "TEXT")
            self.assertNotIn("REAL", columns.values())
            rows = db.execute("SELECT * FROM fact_observations WHERE doc_id=? AND source_role=?",
                              (self.jobs[(BYD, 2024)]["doc_id"], "primary_period")).fetchall()
            self.assertEqual({r["metric_code"] for r in rows if r["verification_status"] == "verified"}, {
                "revenue", "operating_cost", "net_profit", "net_profit_attributable", "total_assets", "total_liabilities",
                "operating_cash_flow", "investing_cash_flow", "rd_expense"})
            self.assertTrue(all(row["col_header"] and row["raw_row_quote"] and row["physical_page"] > 0 for row in rows))
            with self.assertRaises(sqlite3.OperationalError):
                db.execute("DELETE FROM fact_observations")
        result = self._execute(LOOKUP)
        self.assertEqual(result["observations_used"][0]["normalized_value_yuan"], "90")
        for metric, value, original in [("净利润", "24", "30"), ("归母净利润", "19", "22")]:
            result = self._execute(f"比亚迪2024年{metric}是多少？")
            item = result["observations_used"][0]
            self.assertEqual(item["normalized_value_yuan"], value)
            self.assertEqual(item["original_value_yuan"], original)
            self.assertTrue(item["differs_from_original"])
            before = self._execute(f"比亚迪2024年{metric}是多少？", as_of_date="2026-03-31")
            self.assertEqual(before["observations_used"][0]["normalized_value_yuan"], original)

    def test_market_missing_blank_selection_and_growth_guards(self):
        market = self._execute("2025年全市场营业收入Top 5")
        self.assertTrue(market["coverage_summary"]["full_market_refused"])
        self.assertNotEqual(market["status"], "answered")
        self.assertTrue(any(gap.get("company") == CHANGAN and gap.get("period") == 2025
                            for gap in market["coverage_gaps"]))
        self.assertLessEqual(len(market["ranking"]), 3)
        blank = self._execute("长安汽车2024年合并研发费用是多少？")
        self.assertEqual(blank["status"], "not_found")
        self.assertFalse(blank["observations_used"])
        cagr = self._execute("比亚迪2023—2025年营业收入CAGR是多少？")
        self.assertTrue(any(row.get("n") == 2 and row["status"] == "verified" for row in cagr["calculations"]))
        negative = self._execute("上汽集团2023至2024年营业收入CAGR是多少？")
        self.assertTrue(any(row["status"] == "rejected" for row in negative["calculations"]))
        filtered = self._execute("筛选库内2024年营业收入大于100元的公司")
        self.assertEqual([row["company"] for row in filtered["ranking"]], [CHANGAN])
        ratio = self._execute("比亚迪2024年资产负债率是多少？")
        operation = ratio["calculations"][0]
        self.assertEqual(ratio["plan"]["formula_spec"]["denominator"], "total_assets")
        self.assertEqual(operation["computed_value"], "39.58")  # later comparative 190 / 480
        original = self._execute("比亚迪2024年资产负债率是多少？", as_of_date="2026-03-31")
        self.assertEqual(original["calculations"][0]["computed_value"], "40.00")
        self.assertIsNone(build_query_plan("筛选库内2024年资产负债率大于30%的公司", documents=self.catalog))

    def test_unavailable_operand_preserves_valid_facts_through_answer_contract(self):
        row, execution = self._ask("长安汽车2024至2025年营业收入同比增长是多少？")
        self.assertIsNone(execution)
        self.assertEqual(row["status"], "partial")
        self.assertEqual(len(row["facts"]), 1)
        self.assertEqual(row["calculations"][0]["status"], "rejected")
        self.assertIn(None, row["calculations"][0]["operands"])
        self.assertTrue(row["missing"])

    def test_date_registry_fails_closed_and_comparative_does_not_anticipate(self):
        exact = self._execute(LOOKUP, as_of_date="2025-04-02")
        self.assertEqual(exact["observations_used"][0]["doc_id"], self.jobs[(BYD, 2024)]["doc_id"])
        future = self._execute(LOOKUP, as_of_date="2025-03-31")
        self.assertFalse(future["observations_used"])
        self.assertEqual(future["status"], "not_found")

    def test_sql_without_model_or_retrieval_and_trace_playback(self):
        prohibit = Mock(side_effect=AssertionError("structured lookup must not open a document retriever or model"))
        result, execution = answer_question(prohibit, LOOKUP, index_identity=self.identity, client_factory=prohibit)
        self.assertIsNone(execution)
        self.assertEqual(result["status"], "answered", result)
        self.assertEqual(result["facts"][0]["value"], "90")
        self.assertEqual(result["generation_requests"], 0)
        self.assertEqual(result["references"][0]["pages"], [1])
        self.assertEqual(tuple(current_trace_stages(result["pipeline_trace"])), PIPELINE_STAGES)
        self.assertEqual(result["pipeline_trace"]["fact_layer"]["kb_version_id"], self.identity["kb_version_id"])
        self.assertEqual(replay(result["pipeline_trace"], "answer")["generation_requests"], 0)
        prohibit.assert_not_called()

    def test_same_snapshot_hybrid_explanation_and_guard_for_unsupported_cause(self):
        model = offline_model()
        result, execution = self._ask(COMPOUND, model=model, dry_run=True)
        self.assertIsNotNone(execution)
        self.assertEqual(result["fact_layer"]["narrative_target"]["company"], BYD)
        self.assertEqual(result["fact_layer"]["dual_engine"]["kb_version_id"], self.identity["kb_version_id"])
        self.assertEqual(result["pipeline_trace"]["kb_version_id"], self.identity["kb_version_id"])
        self.assertTrue(all(row["doc_id"] in result["fact_layer"]["dual_engine"]["allowed_doc_ids"]
                            for row in execution["formatted"].references))
        model.generate_response.assert_not_called()
        self.assertTrue(replay(result["pipeline_trace"], "answer")["messages_match"])
        verified, _ = self._ask(COMPOUND, model=model)
        self.assertEqual(verified["fact_layer"]["dual_engine"]["status"], "verified", verified["answer"])
        self.assertEqual(verified["analysis"][0]["point"], CAUSE)
        self.assertNotEqual(verified["analysis"][0]["refs"], [verified["facts"][0]["ref"]])
        signed, _ = self._ask(COMPOUND, model=offline_model("本句从未出现在任何财报。"))
        self.assertEqual(signed["status"], "partial")
        self.assertEqual(signed["fact_layer"]["dual_engine"]["status"], "not_disclosed")
        self.assertFalse(signed["analysis"])
        self.assertTrue(signed["facts"])

    def test_yoy_explanation_excludes_base_year_from_retrieval_and_signing(self):
        for question in ("比亚迪2024年营业收入同比增长多少，并解释变动原因。", COMPOUND):
            with self.subTest(question=question):
                result, execution = self._ask(question, model=offline_model(CAUSE, BASE_YEAR_CAUSE))
                self.assertEqual(result["status"], "answered", result["answer"])
                layer = result["fact_layer"]
                target = layer["narrative_target"]
                self.assertEqual(target["company"], BYD)
                self.assertEqual(target["arithmetic_periods"], [2023, 2024])
                self.assertEqual(target["explanation_periods"], [2024])
                dual = result["pipeline_trace"]["fact_layer"]["dual_engine"]
                self.assertEqual(dual, layer["dual_engine"])
                self.assertEqual(dual["arithmetic_periods"], [2023, 2024])
                self.assertEqual(dual["explanation_periods"], [2024])
                current_id = self.jobs[(BYD, 2024)]["doc_id"]
                prior_id = self.jobs[(BYD, 2023)]["doc_id"]
                self.assertEqual(dual["allowed_doc_ids"], [current_id])
                self.assertNotIn("2023年", dual["query"])
                self.assertEqual({ref["doc_id"] for ref in execution["formatted"].references}, {current_id})
                self.assertIn(prior_id, {row["doc_id"] for row in layer["observations_used"]})
                self.assertEqual([item["point"] for item in result["analysis"]], [CAUSE])
                prior_narrative = {
                    "references": [{"ref_id": "资料1", "doc_id": prior_id}],
                    "analysis": [{"kind": "source_fact", "refs": [1], "quotes": [BASE_YEAR_CAUSE]}],
                }
                self.assertEqual(_proven_explanations(target, prior_narrative), [])

    def test_cagr_explanation_covers_change_years_only(self):
        row, execution = self._ask("比亚迪2023至2025年营业收入CAGR是多少，并解释变动原因。", dry_run=True)
        calc = row["calculations"][0]
        self.assertEqual((calc["computed_value"], calc["n"]), ("10.00", 2))
        dual = row["pipeline_trace"]["fact_layer"]["dual_engine"]
        self.assertEqual(dual["arithmetic_periods"], [2023, 2024, 2025])
        self.assertEqual(dual["explanation_periods"], [2024, 2025])
        self.assertNotIn("2023年", dual["query"])
        self.assertIn("2024年、2025年", dual["query"])
        self.assertEqual(set(dual["allowed_doc_ids"]), {self.jobs[(BYD, year)]["doc_id"] for year in (2024, 2025)})
        self.assertNotIn(self.jobs[(BYD, 2023)]["doc_id"], {ref["doc_id"] for ref in execution["formatted"].references})

    def test_api_sse_cli_and_streamlit_expose_fact_sources(self):
        app = create_app(index_dir=self.kb.root, session_db=self.path / "sessions.sqlite",
                         ops_db=self.path / "ops.sqlite", feedback_dir=self.path / "feedback",
                         client_factory=offline_model)
        payload = {"question": LOOKUP, "retrieval_mode": "bm25", "dry_run": True}
        with TestClient(app) as client:
            row = client.post("/v1/qa", json=payload).json()
            self.assertEqual(row["status"], "answered")
            self.assertEqual(row["fact_layer"]["observations_used"][0]["physical_page"], 1)
            response = client.post("/v1/qa/stream", json=payload)
            self.assertIn("event: final", response.text)
            self.assertIn('"fact_layer"', response.text)
            self.assertIn("可追溯财务事实", response.text)
            compound = client.post("/v1/qa", json={**payload, "question": COMPOUND, "dry_run": False}).json()
            self.assertEqual(compound["fact_layer"]["dual_engine"]["status"], "verified")
            self.assertIn("销量减少所致", compound["answer"])
        output = self.path / "qa.jsonl"
        command = [sys.executable, "-B", str(ROOT / "scripts/generation/generate_answers.py"),
                   "--index-dir", str(self.kb.root), "--query", COMPOUND, "--retrieval-mode", "bm25",
                   "--dry-run", "--output", str(output), "--ops-db", str(self.path / "cli-ops.sqlite")]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(output.read_text())["fact_layer"]["dual_engine"]["status"], "dry_run")
        with patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": str(self.kb.root),
                                     "FINANCIAL_RAG_QUERY_LOG_DIR": str(self.path / "receipts"),
                                     "FINANCIAL_RAG_OPS_DB": str(self.path / "ui-ops.sqlite")}):
            demo = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=20).run()
            next(field for field in demo.text_area if field.label == "问题").set_value(COMPOUND)
            demo = demo.button(key="run_answer").click().run()
            self.assertFalse(demo.exception)
            self.assertTrue(any("结构化财务来源" == heading.value for heading in demo.subheader))


class FactWriteTests(unittest.TestCase):
    def test_comparative_only_amount_does_not_borrow_later_report_explanation(self):
        with TemporaryDirectory(prefix="v40-comparative-only-") as directory:
            root = Path(directory).resolve()
            kb = KnowledgeBase(root / "kb")
            self.assertEqual(kb.init(vector_backend="bm25")["status"], "published")
            later = report_pdf(root / "later.pdf", year=2025, revenue="121", previous="90")
            job = kb.add(later, filing_date="2026-04-01")
            self.assertEqual(job["status"], "published", job)
            forbidden = Mock(side_effect=AssertionError("missing explanation report must skip the document engine"))
            row, execution = answer_question(
                forbidden, "比亚迪2024年合并营业收入是多少，并解释变动原因。",
                index_dir=kb.root, client_factory=forbidden,
            )
            self.assertEqual(row["status"], "partial", row["answer"])
            self.assertEqual(row["facts"][0]["value"], "90")
            fact = row["fact_layer"]["observations_used"][0]
            self.assertEqual((fact["source_role"], fact["doc_id"]), ("comparative_period", job["doc_id"]))
            dual = row["pipeline_trace"]["fact_layer"]["dual_engine"]
            self.assertEqual(dual["arithmetic_periods"], [2024])
            self.assertEqual(dual["explanation_periods"], [2024])
            self.assertEqual(dual["allowed_doc_ids"], [])
            self.assertIn("no_explanation_period_report", {gap["code"] for gap in row["fact_layer"]["coverage_gaps"]})
            self.assertIsNone(execution)
            self.assertFalse(row["analysis"])
            forbidden.assert_not_called()

    def test_explanation_follows_effective_restatement_at_cutoff(self):
        with TemporaryDirectory(prefix="v40-narrative-restatement-") as directory:
            root = Path(directory).resolve()
            kb = KnowledgeBase(root / "kb")
            self.assertEqual(kb.init(vector_backend="bm25")["status"], "published")
            base = kb.add(report_pdf(root / "base.pdf", year=2023, revenue="100"), filing_date="2024-04-01")
            original = kb.add(report_pdf(root / "original.pdf", revenue="90"), filing_date="2025-04-01")
            self.assertEqual(base["status"], "published", base)
            self.assertEqual(original["status"], "published", original)
            corrected = kb.correct(report_pdf(root / "corrected.pdf", revenue="130"), supersedes_doc_id=original["doc_id"],
                                   filing_date="2025-08-15")
            self.assertEqual(corrected["status"], "published", corrected)
            for cutoff, job, percent in (("2025-05-01", original, "-10.00"), ("2025-09-01", corrected, "30.00")):
                with self.subTest(cutoff=cutoff):
                    row, execution = answer_question(
                        None, "比亚迪2024年营业收入同比增长多少，并解释变动原因。",
                        index_dir=kb.root, as_of_date=cutoff, client_factory=Mock(), dry_run=True,
                    )
                    self.assertEqual(row["calculations"][0]["computed_value"], percent)
                    self.assertEqual(row["fact_layer"]["dual_engine"]["as_of_date"], cutoff)
                    self.assertEqual(row["fact_layer"]["dual_engine"]["allowed_doc_ids"], [job["doc_id"]])
                    self.assertTrue(execution["formatted"].references)
                    self.assertEqual({ref["doc_id"] for ref in execution["formatted"].references}, {job["doc_id"]})
                    operands = {term["role"]: term for term in row["calculations"][0]["operands"]}
                    self.assertEqual((operands["prior"]["period_end"], operands["prior"]["value"]), ("2023-12-31", "100"))
                    self.assertEqual(operands["current"]["doc_id"], job["doc_id"])

    def test_new_company_restart_restore_as_of_and_deprecation(self):
        with TemporaryDirectory(prefix="v40-lifecycle-") as directory:
            root = Path(directory).resolve()
            kb = KnowledgeBase(root / "kb")
            self.assertEqual(kb.init(vector_backend="bm25")["status"], "published")
            registered = []
            for i, company in enumerate((BYD, CHANGAN, SAIC, FOURTH)):
                src = report_pdf(root / f"issuer-{i}.pdf", company=company, revenue=str(100 + i * 20))
                command = [sys.executable, "-B", str(ROOT / "scripts/retrieval/manage_kb.py"), "--kb-root",
                           str(kb.root), "--json", "add", str(src), "--filing-date", "2025-04-01"]
                receipt = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
                self.assertEqual(receipt.returncode, 0, receipt.stderr)
                job = json.loads(receipt.stdout)
                self.assertEqual(job["status"], "published", job)
                registered.append(job["doc_id"])
            revision = report_pdf(root / "rectification.pdf", company=FOURTH, revenue="200")
            corrected = kb.correct(revision, supersedes_doc_id=registered[-1], filing_date="2025-08-15")
            self.assertEqual(corrected["status"], "published", corrected)
            pointer = read_index_identity(kb.root)
            fact_file = Path(pointer["financial_facts_path"])
            with fact_file.open("rb") as stream:
                expected_sha = file_digest(stream, "sha256").hexdigest()
            backup_kb(kb.root, root / "backup")
            restore_kb(root / "backup", root / "restored")
            restored = KnowledgeBase(root / "restored")
            identity = read_index_identity(restored.root)
            self.assertEqual(identity["artifact_sha256"]["facts.sqlite"], expected_sha)
            self.assertEqual(identity["kb_version_id"], pointer["kb_version_id"])
            snap = Path(identity["snapshot_dir"])
            catalog = json.loads((snap / "catalog.json").read_text())
            for cutoff, value in [(None, "200"), ("2025-05-01", "160")]:
                plan = build_query_plan("2024年库内车企营业收入从高到低排名", documents=catalog, as_of_date=cutoff)
                ranked = execute_plan(snap / "facts.sqlite", plan, documents=catalog, as_of_date=cutoff,
                                      kb_version_id=identity["kb_version_id"])
                self.assertEqual(len(ranked["ranking"]), 4)
                self.assertEqual(ranked["ranking"][0]["company"], FOURTH)
                self.assertEqual(ranked["ranking"][0]["value"], value)
            self.assertEqual(restored.deprecate(corrected["doc_id"], reason="测试停用")["status"], "published")
            current = read_index_identity(restored.root)
            with closing(connect_fact_store(Path(current["financial_facts_path"]))) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM fact_observations WHERE doc_id=?",
                                            (corrected["doc_id"],)).fetchone()[0], 0)
            self.assertEqual(verify_snapshot_consistency(current["snapshot_dir"])["financial_facts"],
                             current["financial_facts"]["counts"])


class ExpandedMetricsAndAgentTests(unittest.TestCase):
    def test_expanded_ratio_and_statement_plans(self):
        docs = [{"doc_id": "changan_2025", "company": CHANGAN, "companies": [CHANGAN], "aliases": ["长安汽车", "长安"]}]
        plan_pct = build_query_plan("长安汽车2025年末合并报表里，流动负债占总负债的百分比是多少？", documents=docs)
        self.assertIsNotNone(plan_pct)
        self.assertEqual(plan_pct.operation, "ratio")
        self.assertEqual(plan_pct.formula_spec.numerator, "current_liabilities")
        self.assertEqual(plan_pct.formula_spec.denominator, "total_liabilities")
        self.assertEqual(plan_pct.periods, (2025,))

        plan_cr = build_query_plan("长安汽车2025年流动比率是多少？", documents=docs)
        self.assertIsNotNone(plan_cr)
        self.assertEqual(plan_cr.operation, "ratio")
        self.assertEqual(plan_cr.formula_spec.numerator, "current_assets")
        self.assertEqual(plan_cr.formula_spec.denominator, "current_liabilities")

        plan_rd = build_query_plan("长安汽车2025年研发费用率是多少？", documents=docs)
        self.assertIsNotNone(plan_rd)
        self.assertEqual(plan_rd.formula_spec.numerator, "rd_expense")
        self.assertEqual(plan_rd.formula_spec.denominator, "revenue")

        plan_icf = build_query_plan("长安汽车2025年投资活动产生的现金流量净额是多少？", documents=docs)
        self.assertIsNotNone(plan_icf)
        self.assertEqual(plan_icf.metrics, ("investing_cash_flow",))

    def test_bm25_balance_sheet_expansion_and_agent_followups(self):
        from financial_report_rag.agent.bounded_agent import plan_followup_queries
        from financial_report_rag.retrieval.bm25_store import expand_bm25_query

        expanded = expand_bm25_query("长安汽车2025年流动负债占总负债比例")
        self.assertIn("流动负债合计", expanded)
        self.assertIn("负债合计", expanded)

        coverage = {"matched_companies": [BYD], "uncovered_years": [], "documents": []}
        followups = plan_followup_queries(
            "比亚迪2023年营业成本重述原因",
            ["未找到会计政策变更与追溯调整的附注说明", "未披露流动负债期末余额明细"],
            coverage,
            seen_queries=[],
        )
        self.assertEqual(len(followups), 2)
        self.assertIn("重要会计政策变更", followups[0])
        self.assertIn("合并资产负债表", followups[1])

    def test_pressure_p0_cashflow_captions_short_year_and_multiturn_inheritance(self):
        from financial_report_rag.retrieval.bm25_store import expand_bm25_query
        from financial_report_rag.retrieval.query_rewrite import correct_financial_typos
        from financial_report_rag.service.query_contextualizer import contextualize_query

        self.assertIn("投资活动产生的现金流量净额", expand_bm25_query("上汽2025年投资活动现金流量净额是多少"))
        self.assertIn("经营活动产生的现金流量净额", expand_bm25_query("上汽2025年经营活动现金流量净额是多少"))
        self.assertIn("筹资活动产生的现金流量净额", expand_bm25_query("比亚迪2024年筹资活动现金流量净额是多少"))

        fixed, trail = correct_financial_typos("比雅迪23年的营收有多少？")
        self.assertEqual(fixed, "比亚迪2023年的营收有多少？")
        self.assertTrue(any(item == {"from": "23年", "to": "2023年"} for item in trail))

        docs = [
            {"doc_id": "saic_2025", "company": SAIC, "companies": [SAIC], "aliases": ["上汽集团", "上汽"]},
            {"doc_id": "byd_2024", "company": BYD, "companies": [BYD], "aliases": ["比亚迪"]},
            {"doc_id": "changan_2024", "company": CHANGAN, "companies": [CHANGAN], "aliases": ["长安汽车", "长安"]},
        ]
        hist_a = [
            {"turn_id": "a1", "standalone_query": "上海汽车集团股份有限公司2024年母公司口径经营活动产生的现金流量净额是多少？", "status": "answered"}
        ]
        res_a4 = contextualize_query("改回合并口径，还是2024年。", hist_a, documents=docs)
        self.assertTrue(res_a4["rewritten"])
        self.assertEqual(res_a4["standalone_query"], "上海汽车集团股份有限公司2024年合并口径经营活动产生的现金流量净额是多少？")

        hist_b = [
            {"turn_id": "b2", "standalone_query": "比亚迪股份有限公司2023年合并口径营业收入是多少？", "status": "answered"}
        ]
        res_b3 = contextualize_query("换成长安汽车呢？", hist_b, documents=docs)
        self.assertTrue(res_b3["rewritten"])
        self.assertEqual(res_b3["standalone_query"], "重庆长安汽车股份有限公司2023年合并口径营业收入是多少？")

        plan_q2 = build_query_plan("比亚迪2024年研发费用率是多少？并结合年报原文说明研发费用变动原因。", documents=docs)
        self.assertIsNotNone(plan_q2)
        self.assertEqual(plan_q2.intent, "hybrid_explain")
        self.assertEqual(plan_q2.operation, "ratio")
        self.assertEqual(plan_q2.formula_spec.numerator, "rd_expense")
        self.assertEqual(plan_q2.formula_spec.denominator, "revenue")
        self.assertTrue(plan_q2.needs_narrative_explanation)
