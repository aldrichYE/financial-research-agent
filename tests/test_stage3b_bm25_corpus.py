"""Pure BM25 indexing and citation contracts, including a real generated PDF."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pymupdf

from demo import app
from financial_report_rag.generation.answer_service import answer_from_evidence
from financial_report_rag.ingestion.bm25_corpus import build_corpus
from financial_report_rag.retrieval.index_identity import read_index_identity
from financial_report_rag.retrieval.query_service import run_evidence_query
from financial_report_rag.retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig
from scripts.retrieval.build_bm25_corpus import parse_pages
from test_answer_service import receipt

COMPANY = "测试制造股份有限公司"
ROUTED = "financial_report_rag.retrieval.routed_retriever"


def fixture(path):
    with pymupdf.open() as document:
        cover = document.new_page()
        cover.insert_text((70, 96), COMPANY, fontname="china-s")
        cover.insert_text((70, 130), "2024年年度报告", fontname="china-s")
        for page_number in (2, 3, 4):
            page = document.new_page()
            y = 590 if page_number == 2 else 75
            if page_number == 2:
                page.insert_text((60, y - 35), "合并现金流量表", fontname="china-s")
                page.insert_text((60, y - 13), "单位：元 币种：人民币", fontname="china-s")
            rows = [("项目", "2024年", "2023年"), ("经营活动现金净额", "123,456.78", "98.76"),
                    ("其中：子项", "", "")] if page_number == 2 else [
                        ("项目", "2024年", "2023年"), ("续表项目甲", "42.00", "9.00"),
                        ("续表项目乙", "120.00", "37.00")]
            if page_number == 3:
                rows.extend((f"续表行{index}", "2.00", "1.00") for index in range(17))
            if page_number == 4:
                rows = [("续表项目丙", "2.00", "1.00"), ("续表项目丁", "3.00", "4.00"),
                        ("续表项目戊", "1.00", "1.00")]
            for offset, row in enumerate(rows):
                low = y + offset * 32
                for x, value in zip((60, 290, 420), row, strict=True):
                    page.insert_text((x + 5, low + 19), value, fontname="china-s")
                page.draw_line((60, low), (530, low))
            page.draw_line((60, y + len(rows) * 32), (530, y + len(rows) * 32))
            for x in (60, 290, 420, 530):
                page.draw_line((x, y), (x, y + len(rows) * 32))
        document.save(path)


class PureBm25CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workspace = TemporaryDirectory()
        cls.addClassCleanup(workspace.cleanup)
        cls.root = Path(workspace.name)
        cls.pdf = cls.root / "report.pdf"
        fixture(cls.pdf)
        cls.index = cls.root / "index"
        cls.identity = build_corpus([cls.pdf], cls.index, table_chunk_size=174, tokenizer="fallback")
        cls.chunks = [json.loads(row) for row in (cls.index / "chunks_meta.jsonl").read_text().splitlines()]

    def retriever(self, mode="bm25"):
        return RoutedRetriever(RoutedRetrieverConfig(index_dir=str(self.index), retrieval_mode=mode))

    def test_identity_metadata_and_non_destructive_build(self):
        self.assertEqual(self.identity, read_index_identity(self.index))
        self.assertEqual(self.identity["index_mode"], "bm25")
        self.assertEqual((self.identity["model"], self.identity["backend"]), ("bm25_only", "none"))
        self.assertEqual(self.identity["fact_chunk_count"], 0)
        self.assertEqual(self.identity["chunk_count"], len(self.chunks))
        self.assertEqual(set(path.name for path in self.index.iterdir()),
                         {"bm25.pkl", "chunks_meta.jsonl", "index_manifest.json"})
        with self.assertRaises(FileExistsError):
            build_corpus([self.pdf], self.index)
        self.assertEqual(self.identity, read_index_identity(self.index))

    def test_both_artifact_hashes_are_required_and_verified(self):
        for artifact in ("bm25.pkl", "chunks_meta.jsonl"):
            with self.subTest(artifact=artifact), TemporaryDirectory() as temp:
                copy = Path(temp)
                for path in self.index.iterdir():
                    (copy / path.name).write_bytes(path.read_bytes())
                receipt_path = copy / "index_manifest.json"
                manifest = json.loads(receipt_path.read_text())
                del manifest["artifact_sha256"][artifact]
                receipt_path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "哈希登记"):
                    read_index_identity(copy)
                receipt_path.write_bytes((self.index / receipt_path.name).read_bytes())
                (copy / artifact).write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError, artifact):
                    read_index_identity(copy)

    def test_legacy_mainline_requires_faiss(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "index_manifest.json").write_text(json.dumps({
                "schema": "financial.mainline_index.v1", "index_mode": "bm25",
                "embedding": {"model": "model", "backend": "ollama"},
                "artifact_sha256": dict.fromkeys(("faiss_flat.index", "chunks_meta.jsonl", "bm25.pkl"), "hash"),
            }))
            with self.assertRaisesRegex(ValueError, "faiss_flat.index"):
                read_index_identity(directory)

    def test_modes_and_ui(self):
        with patch(f"{ROUTED}.FlagEmbeddingModel") as embed, patch(f"{ROUTED}.open_vector_store") as faiss:
            bm25 = self.retriever().retrieve("经营活动现金净额")
            auto = self.retriever("auto").retrieve("经营活动现金净额")
            with self.assertRaisesRegex(RuntimeError, "^BM25-only index has no dense vectors$"):
                self.retriever("hybrid").retrieve("经营活动现金净额")
        self.assertTrue(bm25.results)
        self.assertEqual(bm25.trace["retrieval_mode_actual"], "bm25")
        self.assertEqual(auto.trace["retrieval_mode_actual"], "bm25_fallback")
        self.assertEqual(auto.trace["fallback_reason"], "BM25-only index has no dense vectors")
        embed.assert_not_called()
        faiss.assert_not_called()
        with patch.object(app.st, "caption") as caption, patch.object(app.st, "expander"), patch.object(app.st, "json"):
            app.render_index_identity(self.identity)
        caption.assert_any_call(
            f'索引模式：纯 BM25（零本地模型） · 片段：{len(self.chunks)} · 表格块：{self.identity["table_chunk_count"]}')

    def test_tables_keep_context_blank_cells_and_headers(self):
        tables = [chunk for chunk in self.chunks if chunk["has_table"]]
        self.assertGreaterEqual(len(tables), 3)
        for chunk in tables:
            with self.subTest(chunk=chunk["chunk_id"]):
                self.assertIn("合并现金流量表", chunk["table_context"])
                self.assertIn("单位：元", chunk["table_context"])
                self.assertIn("| 项目 | 2024年 | 2023年 |", chunk["text"])
                self.assertLess(len(chunk["text"]), 1800)
                self.assertEqual(chunk["text"], chunk["evidence_text"])
                self.assertEqual(chunk["text"], chunk["bm25_text"])
                self.assertEqual(chunk["company"], COMPANY)
                self.assertEqual(chunk["report_period"], {"start": "2024-01-01", "end": "2024-12-31"})
                self.assertEqual(chunk["source"], str(self.pdf.resolve()))
                self.assertEqual(chunk["source_sha256"], hashlib.sha256(self.pdf.read_bytes()).hexdigest())
        self.assertTrue(any("| 其中：子项 |  |  |" in chunk["text"] for chunk in tables))
        self.assertTrue(any("续表项目甲" in chunk["text"] and chunk["pages"] == [2, 3] for chunk in tables))
        self.assertTrue(any("续表项目丙" in chunk["text"] and chunk["pages"] == [2, 3, 4] for chunk in tables))

    def test_formal_retrieval_scope_and_offline_verified_answer(self):
        retriever = self.retriever()
        with patch.object(retriever, "retrieve", wraps=retriever.retrieve) as retrieve:
            skipped = run_evidence_query(retriever, f"{COMPANY}2026 Q1 营收多少？", index_identity=self.identity)
            retrieve.assert_not_called()
        self.assertEqual(skipped["coverage"]["code"], "outside_registered_report_periods")
        query = f"{COMPANY}2024年经营活动现金净额是多少？"
        execution = run_evidence_query(retriever, query, index_identity=self.identity)
        quote = "| 经营活动现金净额 | 123,456.78 | 98.76 |"
        context = next(c for c in execution["formatted"].contexts if quote in c.text)
        client = Mock()
        client.generate_response.return_value = receipt({
            "status": "answered", "facts": [{"label": "经营活动现金净额", "company": COMPANY, "period": "2024年",
                                            "scope": "合并", "unit": "元", "value": "123,456.78",
                                            "ref": context.index, "quote": quote}],
            "calculations": [], "analysis": [], "missing": [],
        })
        with patch.dict("os.environ", {"FINANCIAL_RAG_ANSWER_ENGINE": ""}):
            result = answer_from_evidence(query, "fact", execution, client_factory=lambda: client)
        self.assertEqual(result["status"], "answered", result["answer"])
        self.assertEqual(result["facts"][0]["quote"], quote)
        self.assertEqual(result["references"][0]["pages"], [2])

    def test_report_periods_and_company_override(self):
        for heading, end in (("2025年半年度报告", "2025-06-30"), ("2025年第一季度报告", "2025-03-31"),
                             ("2025年第三季度报告", "2025-09-30"), ("发布日期2025年12月", None)):
            with self.subTest(heading=heading), TemporaryDirectory() as temp:
                path = Path(temp) / "report.pdf"
                with pymupdf.open() as document:
                    cover = document.new_page()
                    cover.insert_text((70, 90), heading, fontname="china-s")
                    document.save(path)
                index = Path(temp) / "index"
                if end is None:
                    with self.assertRaisesRegex(ValueError, "报告期"):
                        build_corpus([path], index, company="上汽", tokenizer="fallback")
                    self.assertFalse(index.exists())
                    continue
                build_corpus([path], index, company="上汽", tokenizer="fallback")
                manifest = json.loads((index / "index_manifest.json").read_text())
                report = manifest["documents"][0]
                self.assertEqual(report["company"], "上海汽车集团股份有限公司")
                self.assertEqual(report["report_period"], {"start": "2025-01-01", "end": end} if end else {})

    def test_physical_page_selector(self):
        self.assertEqual(parse_pages("1,3-5,3"), [1, 3, 4, 5])
        with self.assertRaises(ValueError):
            parse_pages("0")
        with self.assertRaises(ValueError):
            parse_pages("5-2")


class CloseIngestionTests(unittest.TestCase):
    def test_displaced_punctuation_recovers_the_original_glyphs(self):
        from financial_report_rag.ingestion.bm25_corpus import DISPLACED_PUNCTUATION, _read_numeric_cell

        self.assertRegex("133 453 873 , ,", DISPLACED_PUNCTUATION)
        self.assertRegex("(57 967 687) , ,", DISPLACED_PUNCTUATION)
        self.assertRegex("3430660190598\n, , , .", DISPLACED_PUNCTUATION)
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            for x, value in ((50, "133"), (72, "453"), (94, "873"), (68, ","), (90, ",")):
                page.insert_text((x, 110), value, fontsize=10)
            self.assertEqual(_read_numeric_cell(page, (45, 96, 115, 114), "133 453 873 , ,"), "133,453,873")

    def test_five_line_context_and_printed_statement_scope(self):
        from financial_report_rag.ingestion.bm25_corpus import Table, TextLine, _printed_statement_scope, _table_context

        table = Table((50, 214, 500, 310), [], [], 1, 1)
        for title, expected in (("母公司现金流量表", "parent"), ("合并现金流量表", "consolidated"),
                                ("8、公司现金流量表", "parent"), ("主要财务指标", "consolidated"),
                                ("公司研发人员情况", "unspecified")):
            with self.subTest(title=title):
                values = [title, "2025年1—12月", "编制单位：示例", "单位：元", "币种：人民币"]
                lines = [TextLine((50, 80 + 23 * n, 500, 90 + 23 * n), value)
                         for n, value in enumerate(values)]
                context = _table_context(table, lines, [table])
                self.assertEqual(context, tuple(values))
                self.assertEqual(_printed_statement_scope(context), expected)

    def test_financial_statement_unit_uses_explicit_currency_with_source_page(self):
        from financial_report_rag.ingestion.bm25_corpus import TextLine, _statement_unit_by_page

        def page(*values):
            return 842, [TextLine((60, 72, 500, 92), value) for value in values]

        declaration = "本公司编制本财务报表所采用的货币为人民币，除有特别说明外，均以人民币千元为单位表示。"
        self.assertEqual(_statement_unit_by_page({
            2: page("二、财务报表", "财务附注中报表的单位为：千元"),
            3: page("4、合并现金流量表"),
            4: page("三、公司基本情况", declaration),
        }), {2: (4, declaration), 3: (4, declaration)})


class CloseRoutingTests(unittest.TestCase):
    def setUp(self):
        from financial_report_rag.retrieval.bm25_store import BM25Store
        from financial_report_rag.retrieval.evidence import registered_documents
        from financial_report_rag.retrieval.parent_document import ParentDocumentStore

        cash = "经营活动产生的现金流量净额"
        rows = []
        for year in (2023, 2024, 2025):
            common = {"doc_id": str(year), "company": COMPANY,
                      "report_period": {"start": f"{year}-01-01", "end": f"{year}-12-31"}, "pages": [5]}
            rows.extend([
                {**common, "chunk_id": f"{year}-text", "text": f"{cash}变动的主要原因"},
                {**common, "chunk_id": f"{year}-parent", "text": cash, "chunk_type": "table",
                 "statement_scope": "parent"},
                {**common, "chunk_id": f"{year}-consolidated", "text": f"{cash} 会计数据 1234",
                 "chunk_type": "table", "statement_scope": "consolidated"},
            ])
        self.r = object.__new__(RoutedRetriever)
        self.r.config = RoutedRetrieverConfig()
        from financial_report_rag.retrieval.routed_retriever import RoutedRetrievalConfig
        self.r.route_config = RoutedRetrievalConfig()
        self.r.metadata = rows
        self.r.documents = registered_documents(rows)
        self.r.bm25_store = BM25Store.from_chunks(rows, tokenizer="fallback")
        self.r.parent_store = ParentDocumentStore(rows)

    def test_report_year_filter_and_forward_guidance_exception(self):
        query = f"{COMPANY}2025年经营活动产生的现金流量净额是多少？"
        trace = self.r.retrieve(query).trace
        self.assertEqual(trace["requested_years"], [2025])
        self.assertEqual(trace["excluded_older_doc_ids"], ["2023", "2024"])
        self.assertEqual({hit["chunk"]["doc_id"] for hit in trace["bm25_candidates"]}, {"2025"})
        forward = self.r.retrieve(f"{COMPANY} 预计2025年经营现金流").trace
        self.assertEqual(forward["excluded_older_doc_ids"], [])
        self.assertEqual(forward["report_year_weights"], {})
        compared = self.r.retrieve(f"{COMPANY}2023年和2024年经营活动产生的现金流量净额")
        self.assertEqual(compared.trace["requested_years"], [2023, 2024])
        self.assertEqual(compared.trace["table_candidates"][0]["chunk"]["doc_id"], "2024")

    def test_latest_and_explicit_scope_routing(self):
        root = f"{COMPANY}经营活动产生的现金流量净额变动的主要原因"
        trace = self.r.retrieve(root).trace
        self.assertEqual(trace["prose_candidates"][0]["chunk"]["doc_id"], "2025")
        self.assertEqual(trace["table_candidates"][0]["chunk"]["statement_scope"], "consolidated")
        self.assertEqual(trace["query_statement_scope"], "consolidated_default")
        for term in ("母公司", "单体"):
            explicit = self.r.retrieve(f"{COMPANY}{term}经营活动产生的现金流量净额").trace
            self.assertEqual(explicit["table_candidates"][0]["chunk"]["statement_scope"], "parent")
            self.assertEqual(explicit["query_statement_scope"], "parent_explicit")
            self.assertIn("company", explicit["constraints"]["applied"])
        both = self.r.retrieve(f"{COMPANY}合并与母公司经营活动产生的现金流量净额").trace
        self.assertEqual(both["query_statement_scope"], "both")
        self.assertEqual({hit["chunk"]["statement_scope"] for hit in both["table_candidates"]}, {"parent", "consolidated"})
