"""MinerU parser integration tests on the real BYD 2025 middle.json.

Supply the external retained sample with ``MINERU_SAMPLE_JSON``.
No model or network requests are made.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import unittest.mock
import zipfile

import io

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from financial_report_rag.parsing import mineru  # noqa: E402
from financial_report_rag.parsing.mineru_api import MineruApiClient  # noqa: E402
from financial_report_rag.parsing.mineru_merge import MergeError, merge_middle  # noqa: E402
from financial_report_rag.processing.chunker import chunk_pages  # noqa: E402

SAMPLE_JSON = Path(os.environ.get(
    "MINERU_SAMPLE_JSON",
    ROOT / "data/processed/mineru_test_sample/middle.json",
))
SAMPLE_PDF = Path(os.environ.get(
    "MINERU_SAMPLE_PDF",
    ROOT / "data/raw/auto_financial_2023_2025_20261115_v1/byd_2025_annual_1225045351.pdf",
))
TOKENIZER_DIR = Path(os.environ.get(
    "FINANCIAL_RAG_TOKENIZER_DIR",
    ROOT / "learning" / "docling_f01" / "assets" / "qwen3_embedding_06b_tokenizer",
))


def _tables(chunks):
    return [chunk for chunk in chunks if chunk["chunk_type"] == "table"]


class MineruAdmissionTests(unittest.TestCase):
    def test_json_preview_cannot_enter_index_without_a_pdf_binding(self):
        from financial_report_rag.retrieval.index_builder import validate_chunks

        chunk = {
            "chunk_id": "preview-table",
            "chunk_type": "table",
            "text": "3.14%",
            "metadata": {"parser": "mineru"},
            "table": {"source": "mineru_html", "pages": [1], "review_reasons": []},
        }
        with self.assertRaisesRegex(ValueError, "PDF binding"):
            validate_chunks([chunk])

    def test_pending_table_isolated_before_chunking_and_rejected_at_index_writer(self):
        from financial_report_rag.retrieval.index_builder import validate_chunks

        table = {"table_id": "t1", "text": "待审原表", "source": "mineru_html",
                 "review_reasons": ["possible_continuation_missing"], "pages": [1]}
        page = {"doc_id": "d1", "source": "d1.pdf", "page": 1, "text": "正文保留",
                "tables": [table], "metadata": {"parser": "mineru"}}
        self.assertEqual([c["text"] for c in chunk_pages([page], 512, 100)], ["正文保留"])
        stale_chunk = {"chunk_id": "t1", "chunk_type": "table", "text": table["text"],
                       "table": table, "metadata": page["metadata"]}
        with self.assertRaisesRegex(ValueError, "possible_continuation_missing"):
            validate_chunks([stale_chunk])

    def test_per_share_label_does_not_verify_a_whole_amount_table(self):
        grid = mineru.parse_table_html(
            "<table><tr><th>项目</th><th>本期</th></tr>"
            "<tr><td>营业收入</td><td>803,964,958</td></tr>"
            "<tr><td>基本每股收益(元/股)</td><td>2.04</td></tr></table>"
        )
        reasons, _ = mineru._table_reasons(grid, "", [1], 1, 840, None)
        self.assertIn("missing_unit", reasons)

    def test_plain_integer_cells_need_a_unit_but_percentages_do_not(self):
        def reasons(value):
            grid = mineru.parse_table_html(
                "<table><tr><th>项目</th><th>本期</th></tr>"
                f"<tr><td>独立非执行董事</td><td>{value}</td></tr></table>"
            )
            return mineru._table_reasons(grid, "", [1], 1, 840, None)[0]

        self.assertIn("missing_unit", reasons("300"))
        self.assertNotIn("missing_unit", reasons("30.00%"))


@unittest.skipUnless(SAMPLE_JSON.is_file(), "set MINERU_SAMPLE_JSON to the retained real sample")
class MineruParserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = mineru.load_document(SAMPLE_JSON)
        cls.pages, cls.reviews = mineru.build_pages(
            cls.document, doc_id="byd_2025_mineru", source="byd_2025_annual.pdf",
            pages=list(range(25, 32)), source_pdf=SAMPLE_PDF if SAMPLE_PDF.is_file() else None,
        )
        cls.chunks = list(chunk_pages(cls.pages, 512, 100))
        cls.table_chunks = _tables(cls.chunks)
        cls.tables = [table for page in cls.pages for table in page["tables"]]

    def table(self, table_id):
        return next(table for table in self.tables if table["table_id"] == table_id)

    def table_parts(self, table_id):
        return [chunk for chunk in self.table_chunks
                if chunk["table"]["parent_table_id"] == table_id]

    def test_page_range_and_markers(self):
        self.assertEqual([page["page"] for page in self.pages], list(range(25, 32)))
        self.assertEqual(self.document.version, "3.4.4")
        self.assertGreater(self.document.page_count, 31)
        self.assertTrue(all(page["metadata"]["parser"] == "mineru" for page in self.pages))

    def test_cross_page_prose_keeps_both_pages(self):
        chunk = next(chunk for chunk in self.chunks if "开自动驾驶" in chunk["text"])
        self.assertEqual(chunk["pages"], [27, 28])
        self.assertIn("还将展开自动驾驶", chunk["text"])

    @unittest.skipUnless(SAMPLE_PDF.is_file(), "source PDF unit labels are unavailable")
    def test_product_cost_table_is_cross_page_and_repeats_unit_and_header(self):
        table = self.table("byd_2025_mineru:p030:t11")
        self.assertEqual(table["pages"], [30, 31])
        self.assertEqual(table["header_rows"], 2)
        self.assertEqual(table["unit"], "单位：元")
        self.assertEqual(table["provenance"]["unit_source"]["page"], 30)
        self.assertGreater(table["provenance"]["unit_source"]["bbox"][3], 630)
        parts = self.table_parts(table["table_id"])
        self.assertGreaterEqual(len(parts), 2)
        joined = "\n".join(part["text"] for part in parts)
        for part in parts:
            self.assertTrue(part["text"].startswith("单位：元"))
            self.assertIn("2025年 - 金额", part["text"])
        self.assertEqual(parts[0]["pages"], [30])
        target_row = next(part for part in parts if "13,179,877,000.00" in part["text"])
        self.assertEqual(target_row["pages"], [30, 31])
        self.assertEqual(joined.count("13,179,877,000.00"), 1)
        self.assertEqual(joined.count("68,232,000.00"), 1)
        self.assertIn("18.42%", joined)
        self.assertIn("-29.20%", joined)

    def test_industry_cost_table_is_not_falsely_cross_page(self):
        table = self.table("byd_2025_mineru:p030:t10")
        self.assertEqual(table["pages"], [30])
        self.assertIn("交通运输设备及电气制造业", table["text"])

    def test_revenue_table_keeps_values_and_unit_together(self):
        table = self.table("byd_2025_mineru:p029:t07")
        self.assertEqual(table["unit"], "单位：元")
        self.assertEqual(self.table_parts(table["table_id"]), [])
        joined = table["text"]
        self.assertIn("310,740,988,000.00", joined)
        self.assertIn("38.65%", joined)
        self.assertIn("40.05%", joined)
        self.assertIn("0,01%", joined)

    def test_source_anomaly_is_preserved_and_reviewed(self):
        table = self.table("byd_2025_mineru:p029:t07")
        self.assertIn("comma_decimal", table["review_reasons"])
        review = next(item for item in self.reviews if item["table_id"] == table["table_id"])
        self.assertTrue(any(item["code"] == "comma_decimal" for item in review["anomalies"]))

    def test_customer_and_supplier_summaries_have_no_header(self):
        for table_id, values in {
            "byd_2025_mineru:p031:t09": ("145,648,095,000.00", "18.12%", "0.00%"),
            "byd_2025_mineru:p031:t15": ("98,700,166,000.00", "15.31%", "1.15%"),
        }.items():
            table = self.table(table_id)
            self.assertEqual(table["header_rows"], 0)
            for value in values:
                self.assertIn(value, table["text"])

    def test_customer_detail_row_count_and_pages(self):
        table = self.table("byd_2025_mineru:p031:t11")
        self.assertEqual(table["rows"], 7)
        self.assertEqual(table["pages"], [31])
        joined = table["text"]
        self.assertIn("12.53%", joined)
        self.assertIn("客户一", joined)

    def test_chunks_have_unique_ids_and_provenance(self):
        ids = [chunk["chunk_id"] for chunk in self.chunks]
        self.assertEqual(len(ids), len(set(ids)))
        for chunk in self.chunks:
            self.assertTrue(chunk["text"].strip())
            self.assertTrue(chunk["pages"])
            self.assertEqual(chunk["pages"], sorted(chunk["pages"]))
            self.assertTrue(set(chunk["pages"]) <= set(range(25, 32)))

    def test_chunks_fit_token_budget_when_tokenizer_is_available(self):
        token_file = TOKENIZER_DIR / "tokenizer.json"
        if not token_file.exists():
            self.skipTest("tokenizer is not available")
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(token_file))
        tokenizer.no_padding()
        counts = [len(tokenizer.encode(chunk["text"]).ids) for chunk in self.chunks]
        self.assertLessEqual(max(counts), 512)


    def test_mineru_chunks_enter_official_index_writer(self):
        if not SAMPLE_PDF.is_file():
            self.skipTest("Require the source PDF for the index fixture")
        import numpy as np
        from financial_report_rag.retrieval.embeddings import EmbeddingConfig
        from financial_report_rag.retrieval.index_builder import build_index

        class Embedder:
            config = EmbeddingConfig(model_name="mock-only", backend="mock")
            model_digest = "mock-only"

            def encode_passages(self, texts):
                return np.eye(len(texts), dtype="float32")

        output = Path(tempfile.mkdtemp(prefix="mineru_index_test_"))
        pdf_hash = mineru.file_sha256(SAMPLE_PDF)
        bound_chunks = [
            {**chunk, "metadata": {**chunk["metadata"], "mineru_pdf_sha256": pdf_hash}}
            for chunk in self.chunks[:30]
        ]
        manifest = build_index(bound_chunks, output, Embedder(), tokenizer="fallback")
        self.assertEqual(manifest["chunk_count"], 30)
        self.assertEqual(manifest["fact_chunk_count"], 0)
        self.assertTrue((output / "index_manifest.json").exists())


class MineruMergeTests(unittest.TestCase):
    def test_merges_missing_tail_pages(self):
        base = {"_version_name": "base", "pdf_info": [{"page_idx": 0, "v": "a"}, {"page_idx": 1, "v": "b"}]}
        extra = {"_version_name": "extra", "pdf_info": [{"page_idx": 0, "v": "c"}, {"page_idx": 1, "v": "d"}]}
        merged = merge_middle(base, extra, start_page=3)
        self.assertEqual([page["page_idx"] for page in merged["pdf_info"]], [0, 1, 2, 3])
        self.assertEqual([page["v"] for page in merged["pdf_info"]], ["a", "b", "c", "d"])
        self.assertEqual(merged["_merge"]["offset"], 2)

    def test_overlapping_page_is_replaced(self):
        base = {"pdf_info": [{"page_idx": 0, "v": "old"}, {"page_idx": 1, "v": "keep"}]}
        extra = {"pdf_info": [{"page_idx": 0, "v": "new"}]}
        merged = merge_middle(base, extra, start_page=1)
        self.assertEqual(len(merged["pdf_info"]), 2)
        self.assertEqual(merged["pdf_info"][0]["v"], "new")
        self.assertEqual(merged["pdf_info"][1]["v"], "keep")

    def test_noncontiguous_merge_is_rejected(self):
        base = {"pdf_info": [{"page_idx": 0}, {"page_idx": 1}]}
        extra = {"pdf_info": [{"page_idx": 0}]}
        with self.assertRaises(MergeError):
            merge_middle(base, extra, start_page=5)


class MineruApiClientTests(unittest.TestCase):
    def test_submit_wait_download_with_fake_transport(self):
        calls = []
        middle = {"pdf_info": [{"page_idx": 0}], "_version_name": "test"}
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("result/layout.json", json.dumps(middle))
        zip_bytes = buffer.getvalue()

        def transport(method, url, *, headers, data, timeout=60):
            calls.append((method, url, headers, data))
            if url.endswith("/file-urls/batch"):
                return 200, json.dumps({
                    "code": 0, "data": {"batch_id": "batch-1",
                                        "file_urls": ["https://upload.example/x"]},
                }).encode()
            if "/extract-results/batch/" in url:
                return 200, json.dumps({
                    "code": 0, "data": {"extract_result": [
                        {"file_name": "report.pdf", "state": "done",
                         "full_zip_url": "https://zip.example/x"},
                    ]},
                }).encode()
            if url == "https://upload.example/x":
                return 200, b""
            if url == "https://zip.example/x":
                return 200, zip_bytes
            raise AssertionError(f"unexpected URL {url}")

        client = MineruApiClient("token", transport=transport)
        with tempfile.TemporaryDirectory() as folder:
            pdf = Path(folder) / "report.pdf"
            pdf.write_bytes(b"%PDF-fake")
            batch_id = client.submit_file(pdf, model_version="vlm", page_ranges="201-268")
            self.assertEqual(batch_id, "batch-1")
            results = client.wait(batch_id, timeout=1, interval=0)
            self.assertEqual([item.state for item in results], ["done"])
            path = client.download(results[0].full_zip_url, Path(folder) / "out")
            self.assertEqual(json.loads(path.read_text())["pdf_info"], middle["pdf_info"])

        submit = next(call for call in calls if call[1].endswith("/file-urls/batch"))
        payload = json.loads(submit[3])
        self.assertEqual(payload["model_version"], "vlm")
        self.assertEqual(payload["page_ranges"], "201-268")
        self.assertEqual(payload["files"][0]["name"], "report.pdf")
        upload = next(call for call in calls if call[0] == "PUT")
        self.assertEqual(upload[3], b"%PDF-fake")

    def test_missing_token_is_rejected(self):
        from financial_report_rag.parsing.mineru_api import MineruApiError
        with unittest.mock.patch.dict(os.environ, {"MINERU_API_TOKEN": ""}):
            with self.assertRaises(MineruApiError):
                MineruApiClient("", transport=lambda *args, **kwargs: None)


if __name__ == "__main__":
    unittest.main()
