"""Keep accepted non-MinerU chunk IDs and JSON stable."""

import json
import unittest

from financial_report_rag.parsing.table_structure import split_protected_table_rows
from financial_report_rag.processing.chunker import chunk_page


class LegacyChunkingTests(unittest.TestCase):
    def test_table_preserves_chunk_boundary_id_and_json(self):
        rows = [
            {"row": 0, "text": "指标 金额", "is_header": True},
            {"row": 1, "text": "本年 " + "1" * 99},
            {"row": 2, "text": "上年 " + "2" * 106},
        ]
        table = {"caption": "经营情况", "rows": 3, "columns": 2, "protected_rows": rows,
                 "source": "pymupdf_layout_table", "unit": "元", "pages": [7, 8]}
        page = {"doc_id": "report", "source": "report.pdf", "page": 7, "tables": [table]}
        expected = {
            "chunk_id": "report-p007-t001",
            "doc_id": "report",
            "source": "report.pdf",
            "pages": [7],
            "text": "经营情况\n指标 金额\n" + rows[1]["text"] + "\n" + rows[2]["text"],
            "chunk_type": "table",
            "has_table": True,
            "metadata": {},
            "table": {
                "table_id": "report-p007-t001",
                "parent_table_id": "report-p007-t001",
                "part_index": 1,
                "part_count": 1,
                "rows": 3,
                "columns": 2,
                "row_start": 1,
                "row_end": 2,
                "row_count": 2,
                "bbox": None,
                "caption": "经营情况",
                "html": "",
                "source": "pymupdf_layout_table",
                "cells": [],
                "protected_rows": rows,
                "table_protection": "row_boundary",
            },
        }
        self.assertEqual(
            json.dumps(chunk_page(page, chunk_size=240, overlap=20), ensure_ascii=False),
            json.dumps([expected], ensure_ascii=False),
        )

    def test_long_legacy_table_row_stays_whole(self):
        body = ("研发投入与成果。" * 65).rstrip()
        table = {"table_id": "t1", "protected_rows": [{"row": 0, "text": body}]}
        page = {"doc_id": "report", "source": "report.pdf", "page": 7, "tables": [table]}
        result = chunk_page(page, chunk_size=240, overlap=20)
        self.assertEqual([(chunk["chunk_id"], chunk["text"]) for chunk in result], [("t1", body)])

    def test_legacy_and_docling_prose_preserve_section_json(self):
        for parser, input_pages in (("pymupdf", {"pages": [7, 8]}), ("docling_native", {})):
            with self.subTest(parser=parser):
                metadata = {"parser": parser}
                section = {"section_id": "note", "text": "公司年报正文。", "layout_type": "text", **input_pages}
                page = {"doc_id": "report", "source": "report.pdf", "page": 7,
                        "sections": [section], "metadata": metadata}
                expected = {
                    "chunk_id": "note-c001",
                    "doc_id": "report",
                    "source": "report.pdf",
                    "pages": [7],
                    "text": "公司年报正文。",
                    "chunk_type": "text",
                    "has_table": False,
                    "metadata": metadata,
                    "section": {
                        "section_id": "note", "layout_type": "text", "layoutno": None,
                        "col_id": None, "bbox": None, "box_ids": [],
                    },
                }
                self.assertEqual(
                    json.dumps(chunk_page(page, chunk_size=240, overlap=20), ensure_ascii=False),
                    json.dumps([expected], ensure_ascii=False),
                )

    def test_row_splitter_keeps_legacy_part_shape(self):
        table = {"caption": "项目", "protected_rows": [{"row": 0, "text": "存货 123"}]}
        self.assertEqual(split_protected_table_rows(table, 240), [
            {"text": "项目\n存货 123", "row_start": 0, "row_end": 0, "row_count": 1},
        ])

    def test_mineru_prose_keeps_cross_page_span(self):
        section = {"section_id": "continued", "text": "跨页正文。", "pages": [7, 8]}
        page = {"doc_id": "report", "source": "report.pdf", "page": 7,
                "sections": [section], "metadata": {"parser": "mineru"}}
        chunk, = chunk_page(page, chunk_size=240, overlap=20)
        self.assertEqual(chunk["pages"], [7, 8])
        self.assertEqual(chunk["section"]["pages"], [7, 8])
