"""MinerU 4.2.3 local Standard integration: schema, maps, continuations, units.

Synthetic documents pin the conversion rules; the retained real sample (set
``MINERU4_SAMPLE_JSON``) is checked when available.  No model or network call
is made here.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from financial_report_rag.parsing import mineru, mineru4, mineru_source  # noqa: E402
from financial_report_rag.processing.chunker import chunk_pages  # noqa: E402

SAMPLE_JSON = Path(os.environ.get(
    "MINERU4_SAMPLE_JSON",
    "/private/tmp/mineru_local_compare_20261117/out/bundle/middle_json.json",
))
SAMPLE_PDF = Path(os.environ.get(
    "MINERU4_SAMPLE_PDF",
    "<LOCAL_HOME>/Projects/financial_research_assistant/data/raw/"
    "auto_financial_2023_2025_20261115_v1/byd_2025_annual_1225045351.pdf",
))


def _page(blocks, width=595.2, height=842.04):
    return {"page_idx": None, "blocks": blocks}


def _middle(pages, *, tier="standard", parse_mode="txt", version="4.2.3"):
    return {
        "schema": "docvortex.middle",
        "schema_version": "2.0",
        "metadata": {"file_suffix": "pdf", "producer": {"name": "mineru", "version": version},
                     "document": {"page_count": len(pages), "page_count_kind": "physical"}},
        "extensions": {
            "mineru": {"tier": tier, "parse_mode": parse_mode},
            "docvortex_layout": {"version": 1, "pages": [
                {"page_idx": i, "width_pt": 595.2, "height_pt": 842.04} for i in range(len(pages))
            ]},
        },
        "pages": [dict(page, page_idx=i) for i, page in enumerate(pages)],
    }


def table_block(html, *, y0=0.5, y1=0.9, caption=None, footnote=None, continues=False):
    content = []
    if caption:
        content.append({"type": "table_caption", "index": 0, "bbox": [0.1, y0 - 0.02, 0.3, y0],
                        "content": [{"type": "text", "content": caption}]})
    content.append({"type": "table_body", "index": 1, "bbox": [0.07, y0, 0.93, y1], "content": html})
    if footnote:
        content.append({"type": "table_footnote", "index": 2, "bbox": [0.07, y1, 0.6, y1 + 0.02],
                        "content": [{"type": "text", "content": footnote}]})
    block = {"type": "table", "index": 0, "bbox": [0.07, y0, 0.93, y1], "content": content}
    if continues:
        block["continues_prev"] = True
    return block


def text_block(text, *, y=0.2):
    return {"type": "text", "index": 0, "bbox": [0.09, y, 0.6, y + 0.02],
            "content": [{"type": "text", "content": text}]}


def _write_middle(tmpdir, payload):
    path = Path(tmpdir) / "middle_json.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _base_doc(tmpdir, pages):
    path = _write_middle(tmpdir, _middle(pages))
    return mineru.load_document(path)


def _tables(records):
    return [table for record in records for table in record["tables"]]


class Mineru4ConversionTests(unittest.TestCase):
    HEADER = ("<tr><td rowspan=\"2\">项目</td><td colspan=\"2\">2025年</td></tr>"
              "<tr><td>金额</td><td>占比</td></tr>")
    ROW = "<tr><td>境外</td><td>310,740,988,000.00</td><td>38.65%</td></tr>"

    def test_schema_detection_and_zero_based_mapping(self):
        html = f"<table>{self.HEADER}{self.ROW}</table>"
        with tempfile.TemporaryDirectory() as tmp:
            document = _base_doc(tmp, [_page([text_block("页一"), table_block(html)])])
            self.assertEqual(document.schema, "mineru4")
            self.assertEqual(document.schema_version, "2.0")
            self.assertEqual(document.version, "4.2.3")
            records, _ = mineru.build_pages(
                document, doc_id="d1", page_map={1: 28})
            self.assertEqual([record["page"] for record in records], [28])
            table = records[0]["tables"][0]
            self.assertEqual(table["page"], 28)
            self.assertEqual(table["pages"], [28])
            self.assertEqual(table["header_rows"], 2)

    def test_continuation_borrows_header_and_keeps_both_pages(self):
        first = f"<table>{self.HEADER}{self.ROW}</table>"
        second = "<table><tr><td>其他</td><td>82,794,000.00</td><td>0.01%</td></tr></table>"
        with tempfile.TemporaryDirectory() as tmp:
            document = _base_doc(tmp, [
                _page([text_block("表前说明"), table_block(first, y0=0.4, y1=0.9)]),
                _page([table_block(second, y0=0.1, y1=0.3, continues=True)]),
            ])
            labels = {30: (842.04, [{"page": 30, "unit": "单位：元", "text": "单位：元",
                                     "bbox": [490.0, 320.0, 540.0, 332.0]}])}
            with mock.patch.object(mineru, "_pdf_unit_labels", return_value=labels):
                records, _ = mineru.build_pages(document, doc_id="d1", page_map={1: 30, 2: 31},
                                                source_pdf="/tmp/fake.pdf")
            tables = _tables(records)
            self.assertEqual(len(tables), 2)
            continuation = tables[1]
            self.assertEqual(continuation["page"], 31)
            self.assertEqual(continuation["pages"], [30, 31])
            self.assertEqual(continuation["header_rows"], 2)
            self.assertEqual(continuation["provenance"]["header_source"]["page"], 30)
            self.assertIn("0.01%", continuation["text"])
            parts = list(chunk_pages(records, 512, 100))
            target = [part for part in parts if part["chunk_type"] == "table"
                      and "82,794,000.00" in part["text"]]
            self.assertEqual(target[0]["pages"], [30, 31])
            self.assertIn("2025年 - 金额", target[0]["text"])
            self.assertIn("2025年 - 占比", target[0]["text"])

    def test_partial_page_map_cannot_reuse_native_page_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            document = _base_doc(tmp, [_page([]), _page([])])
            with self.assertRaisesRegex(ValueError, "page map"):
                mineru.build_pages(document, doc_id="d1", page_map={1: 2})

    def test_continuation_chain_keeps_the_original_header_and_unit_page(self):
        first = f"<table>{self.HEADER}{self.ROW}</table>"
        second = "<table><tr><td>其他</td><td>82,794,000.00</td><td>0.01%</td></tr></table>"
        third = "<table><tr><td>境内</td><td>22,794,000.00</td><td>0.02%</td></tr></table>"
        with tempfile.TemporaryDirectory() as tmp:
            document = _base_doc(tmp, [
                _page([table_block(first, y0=0.4)]),
                _page([table_block(second, continues=True)]),
                _page([table_block(third, continues=True)]),
            ])
            labels = {30: (842.04, [{"page": 30, "unit": "单位：元", "text": "单位：元",
                                     "bbox": [490.0, 320.0, 540.0, 332.0]}])}
            with mock.patch.object(mineru, "_pdf_unit_labels", return_value=labels):
                records, _ = mineru.build_pages(document, doc_id="d1",
                                                page_map={1: 30, 2: 31, 3: 32}, source_pdf="/tmp/fake.pdf")
            part = _tables(records)[2]
            self.assertEqual(part["provenance"]["header_source"]["page"], 30)
            self.assertEqual(part["pages"], [30, 32])
            self.assertEqual(mineru.index_review_reasons(part), [])

    def test_continuation_chain_admits_split_header_and_unit_pages(self):
        first = f"<table>{self.HEADER}<tr><td>说明项</td><td>不适用</td><td>0.00%</td></tr></table>"
        second = "<table><tr><td>其他</td><td>82,794,000.00</td><td>0.01%</td></tr></table>"
        third = "<table><tr><td>境内</td><td>22,794,000.00</td><td>0.02%</td></tr></table>"
        with tempfile.TemporaryDirectory() as tmp:
            document = _base_doc(tmp, [
                _page([table_block(first, y0=0.4)]),
                _page([table_block(second, y0=0.4, continues=True)]),
                _page([table_block(third, y0=0.4, continues=True)]),
            ])
            labels = {31: (842.04, [{"page": 31, "unit": "单位：元", "text": "单位：元",
                                     "bbox": [490.0, 320.0, 540.0, 332.0]}])}
            with mock.patch.object(mineru, "_pdf_unit_labels", return_value=labels):
                records, _ = mineru.build_pages(document, doc_id="d1",
                                                page_map={1: 30, 2: 31, 3: 32}, source_pdf="/tmp/fake.pdf")
            part = _tables(records)[2]
            self.assertEqual(part["provenance"]["header_source"]["page"], 30)
            self.assertEqual(part["provenance"]["unit_source"]["page"], 31)
            self.assertEqual(part["pages"], [30, 31, 32])
            self.assertEqual(mineru.index_review_reasons(part), [])
            parts = [c for c in chunk_pages(records, 512, 100)
                     if c["chunk_type"] == "table" and "22,794,000.00" in c["text"]]
            self.assertEqual(parts[0]["pages"], [30, 31, 32])

    def test_mixed_currency_table_cannot_be_admitted_under_one_unit(self):
        html = ("<table><tr><td>国内采购额（元）</td><td>1,000.00</td></tr>"
                "<tr><td>国际采购额（美元）</td><td>2,000.00</td></tr></table>")
        with tempfile.TemporaryDirectory() as tmp:
            document = _base_doc(tmp, [_page([table_block(html)])])
            records, _ = mineru.build_pages(document, doc_id="d1")
            self.assertIn("conflicting_amount_units", mineru.index_review_reasons(_tables(records)[0]))
            self.assertFalse(any(c["chunk_type"] == "table" for c in chunk_pages(records, 512, 100)))

    def test_declared_block_index_is_not_the_array_position(self):
        html = "<table><tr><td>项目</td><td>金额</td></tr><tr><td>境外</td><td>1.00</td></tr></table>"
        block = table_block(html, y0=0.2, y1=0.4)
        block["index"] = 9
        with tempfile.TemporaryDirectory() as tmp:
            document = _base_doc(tmp, [_page([text_block("前文"), block])])
            records, _ = mineru.build_pages(document, doc_id="d1")
            table = records[0]["tables"][0]
            self.assertEqual(table["provenance"]["block_index"], 1)
            self.assertEqual(table["provenance"]["block_declared_index"], 9)
            self.assertTrue(table["table_id"].endswith(":t01"))

    def test_table_provenance_uses_the_unfiltered_source_array_offset(self):
        block = table_block(f"<table>{self.HEADER}{self.ROW}</table>")
        with tempfile.TemporaryDirectory() as tmp:
            document = _base_doc(tmp, [_page([{"type": "image"}, block])])
            records, _ = mineru.build_pages(document, doc_id="d1")
            self.assertEqual(_tables(records)[0]["provenance"]["block_index"], 1)

    def test_table_chunks_use_full_character_budget_without_splitting_rows(self):
        rows = ["甲" * 205, "乙" * 205, "丙" * 530, "丁" * 20]
        page = {
            "page": 31, "doc_id": "d1", "source": "report.pdf",
            "metadata": {"parser": "mineru", "mineru_schema": "mineru4"},
            "tables": [{
                "table_id": "t1", "source": "mineru_html", "review_reasons": [],
                "caption": "单位：元", "pages": [30, 31],
                "protected_rows": [{"row": 0, "text": "项目 | 2025年", "is_header": True}]
                + [{"row": i, "text": value} for i, value in enumerate(rows, 1)],
            }],
        }
        prefix = ["单位：元", "项目 | 2025年"]
        for schema in ("mineru3", "mineru4"):
            with self.subTest(schema=schema):
                page["metadata"]["mineru_schema"] = schema
                chunks = list(chunk_pages([page], 512, 100))
                self.assertEqual([c["text"].splitlines() for c in chunks],
                                 [prefix + rows[:2], prefix + rows[2:3], prefix + rows[3:]])
                self.assertEqual([(c["table"]["row_start"], c["table"]["row_end"]) for c in chunks],
                                 [(1, 2), (3, 3), (4, 4)])
                self.assertTrue(all(c["pages"] == [30, 31] for c in chunks))

    def test_mineru_prose_respects_sentence_boundaries_and_character_budget(self):
        sentences = [char * 52 + "。" for char in "甲乙丙"]
        for schema in ("mineru3", "mineru4"):
            for layout in ("text", "title", None):
                with self.subTest(schema=schema, layout=layout):
                    page = {"page": 30, "doc_id": "d1", "source": "report.pdf",
                            "text": "".join(sentences),
                            "metadata": {"parser": "mineru", "mineru_schema": schema}}
                    if layout is not None:
                        page["sections"] = [{"section_id": "s1", "text": page["text"],
                                             "layout_type": layout, "pages": [30, 31]}]
                    chunks = list(chunk_pages([page], 64, 0))
                    self.assertEqual([c["text"] for c in chunks], sentences)
                    self.assertTrue(all(c["pages"] == ([30, 31] if layout else [30]) for c in chunks))
                    self.assertTrue(all(c["chunk_type"] == (layout or "text") for c in chunks))

    def test_orphan_continuation_is_quarantined(self):
        row = "<table><tr><td>项目</td><td>金额</td></tr><tr><td>境外</td><td>1.00</td></tr></table>"
        with tempfile.TemporaryDirectory() as tmp:
            document = _base_doc(tmp, [_page([table_block(row, continues=True)])])
            records, _ = mineru.build_pages(document, doc_id="d1")
            self.assertIn("orphan_continuation", records[0]["tables"][0]["review_reasons"])
            self.assertEqual([c for c in chunk_pages(records, 512, 100) if c["chunk_type"] == "table"], [])

    def test_footnote_unit_does_not_leak_to_the_next_table(self):
        first = ("<table><tr><td>行业分类</td><td>项目</td><td>金额</td></tr>"
                 "<tr><td>汽车</td><td>主营业务成本</td><td>502,583,063,000.00</td></tr></table>")
        second = ("<table><tr><td>产品分类</td><td>项目</td><td>金额</td></tr>"
                  "<tr><td>汽车</td><td>其他业务成本</td><td>13,179,877,000.00</td></tr></table>")
        with tempfile.TemporaryDirectory() as tmp:
            document = _base_doc(tmp, [
                _page([text_block("营业成本构成"),
                       table_block(first, y0=0.3, y1=0.6, footnote="单位:元")]),
                _page([text_block("产品分类"),
                       table_block(second, y0=0.1, y1=0.4)]),
            ])
            records, _ = mineru.build_pages(document, doc_id="d1", page_map={1: 30, 2: 31})
            tables = _tables(records)
            self.assertEqual(tables[0]["unit"], "")
            self.assertIn("missing_unit", tables[0]["review_reasons"])
            self.assertEqual(tables[1]["unit"], "")
            self.assertIn("missing_unit", tables[1]["review_reasons"])

    def test_cell_label_currency_is_a_unit_but_per_share_is_not(self):
        grid = mineru.parse_table_html(
            "<table><tr><td>前五名供应商合计采购金额（元）</td><td>98,700,166,000.00</td></tr></table>")
        self.assertEqual(mineru._money_units_in_cells(grid), {"单位：元"})
        per_share = mineru.parse_table_html(
            "<table><tr><td>基本每股收益(元/股)</td><td>2.04</td></tr></table>")
        self.assertEqual(mineru._money_units_in_cells(per_share), set())


class Mineru3CompatibilityTests(unittest.TestCase):
    def test_3x_pdf_info_still_builds_and_chunks(self):
        middle = {
            "_version_name": "3.4.4", "_backend": "hybrid", "_effort": "medium",
            "pdf_info": [{
                "page_idx": 0, "page_size": [595.2, 842.04],
                "para_blocks": [
                    {"type": "text", "index": 0, "lines": [
                        {"spans": [{"type": "text", "content": "营业收入构成"}]}]},
                    {"type": "table", "index": 1, "bbox": [40, 400, 550, 500], "lines": [
                        {"spans": [{"type": "table", "html":
                                    "<table><tr><th>项目</th><th>金额</th></tr>"
                                    "<tr><td>境外</td><td>310,740,988,000.00</td></tr></table>"}]}]},
                ],
            }],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "middle.json"
            path.write_text(json.dumps(middle), encoding="utf-8")
            document = mineru.load_document(path)
            self.assertEqual(document.schema, "mineru3")
            self.assertEqual(document.version, "3.4.4")
            records, _ = mineru.build_pages(document, doc_id="d1", pages=[1])
            self.assertEqual(records[0]["page"], 1)
            self.assertEqual(records[0]["tables"][0]["page"], 1)
            chunks = list(chunk_pages(records, 512, 100))
            self.assertTrue(any(chunk["text"].startswith("营业收入构成") for chunk in chunks))
            self.assertTrue(all(chunk["pages"] == [1] for chunk in chunks))

    def test_3x_table_label_unit_is_not_adopted(self):
        middle = {
            "_version_name": "3.4.4", "pdf_info": [{
                "page_idx": 0, "page_size": [595.2, 842.04],
                "para_blocks": [{"type": "table", "index": 0, "bbox": [40, 400, 550, 500], "lines": [
                    {"spans": [{"type": "table", "html":
                                "<table><tr><td>采购额（元）</td><td>98,700,166,000.00</td></tr></table>"}]}]}],
            }],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "middle.json"
            path.write_text(json.dumps(middle), encoding="utf-8")
            document = mineru.load_document(path)
            records, _ = mineru.build_pages(document, doc_id="d1", pages=[1])
            self.assertIn("missing_unit", records[0]["tables"][0]["review_reasons"])

    def test_plain_page_chunk_ids_are_unchanged(self):
        page = {"doc_id": "plain", "source": "plain.pdf", "page": 3,
                "text": "普通正文。第二句。", "sections": [], "tables": [], "metadata": {}}
        chunks = list(chunk_pages([page], 512, 100))
        self.assertEqual([chunk["chunk_id"] for chunk in chunks], ["plain-p003-c001"])
        self.assertEqual(chunks[0]["pages"], [3])


@unittest.skipUnless(SAMPLE_JSON.is_file(), "set MINERU4_SAMPLE_JSON to the retained 4.2.3 sample")
class Mineru4RealSampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = mineru.load_document(SAMPLE_JSON)
        cls.pages, cls.reviews = mineru.build_pages(
            cls.document, doc_id="byd_2025_710d8b2e08e3", source="byd_2025_annual.pdf",
            page_map={1: 28, 2: 29, 3: 30, 4: 31, 5: 32},
            source_pdf=SAMPLE_PDF if SAMPLE_PDF.is_file() else None,
        )
        cls.tables = {table["table_id"]: table for page in cls.pages for table in page["tables"]}
        cls.chunks = list(chunk_pages(cls.pages, 512, 100))

    def test_physical_pages_and_continuations(self):
        self.assertEqual([page["page"] for page in self.pages], [28, 29, 30, 31, 32])
        revenue = self.tables["byd_2025_710d8b2e08e3:p030:t01"]
        self.assertEqual(revenue["page"], 30)
        self.assertEqual(revenue["pages"], [29, 30])
        self.assertEqual(revenue["provenance"]["header_source"]["page"], 29)
        cost = self.tables["byd_2025_710d8b2e08e3:p031:t01"]
        self.assertEqual(cost["page"], 31)
        self.assertEqual(cost["pages"], [30, 31])
        self.assertEqual(cost["header_rows"], 2)
        self.assertIn("13,179,877,000.00", cost["text"])

    def test_continuation_chunks_cite_both_pages(self):
        target = [chunk for chunk in self.chunks if chunk["chunk_type"] == "table"
                  and "13,179,877,000.00" in chunk["text"] and chunk["table"]["header_rows"] == 2]
        self.assertTrue(target)
        self.assertTrue(any(chunk["pages"] == [30, 31] for chunk in target))
        self.assertTrue(all(chunk["text"].startswith("单位：元") for chunk in target))

    @unittest.skipUnless(SAMPLE_PDF.is_file(), "source PDF is unavailable")
    def test_product_table_unit_is_verified_at_pdf_position(self):
        cost = self.tables["byd_2025_710d8b2e08e3:p030:t12"]
        self.assertEqual(cost["unit"], "单位：元")
        self.assertEqual(cost["provenance"]["unit_source"]["page"], 30)
        self.assertNotEqual(cost["provenance"]["unit_source"].get("method"), "cell_label")

    def test_supplier_summary_unit_comes_from_cell_label(self):
        table = self.tables["byd_2025_710d8b2e08e3:p031:t15"]
        self.assertEqual(table["unit"], "单位：元")
        self.assertEqual(table["provenance"]["unit_source"]["method"], "cell_label")
        self.assertEqual(table["review_reasons"], [])

    def test_p32_research_table_stays_in_review(self):
        table = self.tables["byd_2025_710d8b2e08e3:p032:t09"]
        self.assertIn("unverified_amount_unit", table["review_reasons"])


class MineruSourceManifestTests(unittest.TestCase):
    def test_wrong_page_map_is_rejected(self):
        pdf = SAMPLE_PDF
        if not pdf.is_file():
            self.skipTest("source PDF is unavailable")
        import pymupdf
        with tempfile.TemporaryDirectory() as tmp:
            sub = Path(tmp) / "sub.pdf"
            with pymupdf.open(pdf) as source:
                extract = pymupdf.open()
                extract.insert_pdf(source, from_page=27, to_page=31)
                extract.save(sub)
                extract.close()
            middle = Path(tmp) / "middle.json"
            middle.write_text(json.dumps(_middle([_page([]) for _ in range(5)])), encoding="utf-8")
            manifest = mineru_source.build_manifest(
                sub_pdf=sub, parent_pdf=pdf, pages=[28, 29, 30, 31, 32], middle_json=middle)
            with self.assertRaises(mineru_source.MineruSourceError):
                mineru_source.build_manifest(
                    sub_pdf=sub, parent_pdf=pdf, pages=[27, 28, 29, 30, 31], middle_json=middle)

    def test_manifest_binds_hashes_and_map(self):
        pdf = SAMPLE_PDF
        if not pdf.is_file():
            self.skipTest("source PDF is unavailable")
        import pymupdf
        with tempfile.TemporaryDirectory() as tmp:
            sub = Path(tmp) / "sub.pdf"
            with pymupdf.open(pdf) as source:
                extract = pymupdf.open()
                extract.insert_pdf(source, from_page=27, to_page=31)
                extract.save(sub)
                extract.close()
            middle = Path(tmp) / "middle.json"
            middle.write_text(json.dumps(_middle([_page([]) for _ in range(5)])), encoding="utf-8")
            manifest = mineru_source.build_manifest(
                sub_pdf=sub, parent_pdf=pdf, pages=[28, 29, 30, 31, 32], middle_json=middle)
            written = mineru_source.write_manifest(Path(tmp) / "source.json", manifest)
            verified = mineru_source.verify_manifest(mineru_source.load_manifest(written["path"]),
                                                     middle_json=middle)
            self.assertEqual(verified["page_map"]["1"], 28)
            self.assertEqual(verified["parent_sha256"], mineru.file_sha256(pdf))
            middle.write_text("{\"tampered\": true}", encoding="utf-8")
            with self.assertRaises(mineru_source.MineruSourceError):
                mineru_source.verify_manifest(mineru_source.load_manifest(written["path"]),
                                              middle_json=middle)


if __name__ == "__main__":
    unittest.main()
