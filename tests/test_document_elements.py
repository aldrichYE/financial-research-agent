from dataclasses import FrozenInstanceError
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pypdfium2 as pdfium


class DocumentElementsTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.pdf = self.root / "report.pdf"
        pdf = pdfium.PdfDocument.new()
        for _ in range(3):
            pdf.new_page(100, 200).close()
        pdf.save(self.pdf)
        pdf.close()
        self.pdf_sha256 = hashlib.sha256(self.pdf.read_bytes()).hexdigest()
        self.native = self.root / "source.json"

    def write(self, data):
        self.native.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def docling(self):
        bbox = {"l": 10, "t": 190, "r": 90, "b": 180, "coord_origin": "BOTTOMLEFT"}
        prov = [{"page_no": 2, "bbox": bbox, "charspan": [0, 4]}]
        heading = {"self_ref": "#/texts/0", "label": "section_header", "level": 1,
                   "text": "主要指标", "prov": prov}
        unit = {"self_ref": "#/texts/1", "label": "caption", "text": "单位：元", "prov": prov}
        cell = {"start_row_offset_idx": 0, "end_row_offset_idx": 1, "start_col_offset_idx": 0,
                "end_col_offset_idx": 1, "row_span": 1, "col_span": 1, "column_header": False,
                "bbox": None, "text": " 1,000.00 "}
        table = {"self_ref": "#/tables/0", "label": "table", "captions": [{"$ref": "#/texts/1"}],
                 "prov": prov, "data": {"num_rows": 1, "num_cols": 1, "table_cells": [cell]}}
        return {
            "schema_name": "DoclingDocument", "version": "1.11.0", "name": "Test",
            "origin": {"mimetype": "application/pdf", "binary_hash": int(self.pdf_sha256[-16:], 16)},
            "pages": {"2": {"page_no": 2, "size": {"width": 100, "height": 200}}},
            "body": {"children": [{"$ref": "#/texts/0"}, {"$ref": "#/texts/1"}, {"$ref": "#/tables/0"}]},
            "texts": [heading, unit], "tables": [table],
        }

    def test_docling_keeps_raw_cell_and_immutable_source(self):
        from financial_report_rag.parsing.document_elements import load_docling

        self.write(self.docling())
        elements = load_docling(self.pdf, self.native, "report", [2], pdf_sha256=self.pdf_sha256)
        by_type = {item.element_type: item for item in elements}
        self.assertEqual(
            set(by_type),
            {"Document", "Page", "Section", "Heading", "UnitDeclaration", "TableFragment", "TableRow", "TableCell"},
        )
        section, unit = by_type["Section"], by_type["UnitDeclaration"]
        table, row, cell = (by_type[kind] for kind in ("TableFragment", "TableRow", "TableCell"))
        self.assertTrue(section.flags["derived"])
        self.assertEqual(unit.raw_text, "单位：元")
        self.assertEqual(table.flags["captions"], ("#/texts/1",))
        self.assertEqual(table.bbox, (10, 10, 90, 20))
        self.assertEqual((row.parent_id, cell.parent_id), (table.element_id, table.element_id))
        self.assertEqual(cell.raw_text, " 1,000.00 ")
        self.assertIsNone(cell.bbox)
        self.assertEqual((cell.physical_page, cell.row_index, cell.column_index), (2, 0, 0))
        self.assertEqual(cell.source_ref.object_ref, "#/tables/0")
        self.assertEqual(cell.source_ref.cell_index, 0)
        self.assertEqual(cell.source_ref.pdf_sha256, self.pdf_sha256)
        self.assertEqual(cell.to_dict()["source_ref"]["native_sha256"], hashlib.sha256(self.native.read_bytes()).hexdigest())
        self.assertEqual(list(elements), sorted(elements, key=lambda item: item.reading_order))
        self.assertEqual(load_docling(self.pdf, self.native, "report", [2]), elements)
        with self.assertRaises(FrozenInstanceError):
            cell.raw_text = "1000"
        with self.assertRaises(TypeError):
            cell.flags["column_header"] = True
        with self.assertRaises(TypeError):
            cell.source_ref.provenance[0]["page_no"] = 1

    def test_docling_rejects_wrong_parse_pdf_and_page(self):
        from financial_report_rag.parsing.document_elements import load_docling

        data = self.docling()
        self.write(data)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_docling(self.pdf, self.native, "report", [2], native_sha256="a" * 64)
        with self.assertRaisesRegex(ValueError, "page"):
            load_docling(self.pdf, self.native, "report", [1])
        data["origin"]["binary_hash"] = 1
        self.write(data)
        with self.assertRaisesRegex(ValueError, "origin"):
            load_docling(self.pdf, self.native, "report", [2])

    def test_mineru_4_keeps_native_html_cells_and_uses_explicit_map(self):
        from financial_report_rag.parsing.document_elements import load_mineru

        html = '<table><tr><th colspan="2"> 期间 </th></tr><tr><td>营业收入</td><td> 1,000.00 </td></tr></table>'
        self.write({
            "schema": "docvortex.middle", "schema_version": "2.0",
            "metadata": {"producer": {"version": "4.2.3"}},
            "extensions": {"docvortex_layout": {"pages": [{"width_pt": 100, "height_pt": 200}]}},
            "pages": [{"page_idx": 0, "blocks": [
                {"type": "table", "index": 12, "bbox": [0.1, 0.2, 0.9, 0.5], "continues_prev": True,
                 "content": [
                     {"type": "table_caption", "content": [{"type": "text", "content": "单位：元"}]},
                     {"type": "table_body", "content": html},
                     {"type": "table_footnote", "content": "注：范围"},
                 ]},
            ]}],
        })
        elements = load_mineru(self.pdf, self.native, "report", [2], physical_page_map={1: 2})
        table = next(item for item in elements if item.element_type == "TableFragment")
        cells = [item for item in elements if item.element_type == "TableCell"]
        self.assertEqual(table.bbox, (10, 40, 90, 100))
        self.assertTrue(table.flags["continues_prev"])
        self.assertEqual(table.source_ref.object_ref, "#/pages/0/blocks/0/content/1")
        self.assertEqual([item.raw_text for item in cells], [" 期间 ", "营业收入", " 1,000.00 "])
        self.assertEqual((cells[0].column_span, cells[0].flags["column_header"]), (2, True))
        self.assertTrue(all(item.physical_page == 2 and item.bbox is None for item in cells))
        self.assertEqual([item.raw_text for item in elements if item.element_type == "Footnote"], ["注：范围"])
        with self.assertRaisesRegex(ValueError, "page map"):
            load_mineru(self.pdf, self.native, "report", [2])
        with self.assertRaisesRegex(ValueError, "page"):
            load_mineru(self.pdf, self.native, "report", [2], physical_page_map={1: 3})

    def test_mineru_3_keeps_raw_location_and_missing_coordinate_system(self):
        from financial_report_rag.parsing.document_elements import load_mineru

        self.write({"_version_name": "3.4.4", "pdf_info": [
            {"page_idx": 0, "page_size": None, "para_blocks": [
                {"type": "text", "bbox": [1, 2, 3, 4], "lines": [{"spans": [
                    {"type": "text", "content": " 资料 "},
                ]}]},
            ]},
        ]})
        elements = load_mineru(self.pdf, self.native, "report", [2], physical_page_map={"1": 2})
        paragraph = next(item for item in elements if item.element_type == "Paragraph")
        self.assertEqual(paragraph.raw_text, " 资料 ")
        self.assertEqual(paragraph.physical_page, 2)
        self.assertIsNone(paragraph.bbox)
        self.assertEqual(paragraph.flags["native_bbox"], (1, 2, 3, 4))
        self.assertEqual(paragraph.source_ref.object_ref, "#/pdf_info/0/para_blocks/0")

    def test_mineru_3_uses_unmerged_preprocessing_fragments(self):
        from financial_report_rag.parsing.document_elements import load_mineru

        def table(*values):
            html = "<table>" + "".join(f"<tr><td>{text}</td></tr>" for text in values) + "</table>"
            return {"type": "table", "blocks": [
                {"type": "table_body", "lines": [{"spans": [{"type": "table", "html": html}]}]},
            ]}

        first, second = table("甲"), table("乙")
        self.write({"_version_name": "3.4.4", "pdf_info": [
            {"page_idx": 0, "preproc_blocks": [first], "para_blocks": [table("甲", "乙")]},
            {"page_idx": 1, "preproc_blocks": [second], "para_blocks": []},
        ]})
        elements = load_mineru(self.pdf, self.native, "doc", [1, 2], physical_page_map={1: 1, 2: 2})
        cells = [item for item in elements if item.element_type == "TableCell"]
        self.assertEqual([(item.raw_text, item.physical_page) for item in cells], [("甲", 1), ("乙", 2)])
        self.assertTrue(all("/preproc_blocks/" in item.source_ref.object_ref for item in cells))

    def test_source_readback_rejects_changed_native_bytes(self):
        from financial_report_rag.parsing.document_elements import load_docling, read_source_ref

        self.write(self.docling())
        items = load_docling(self.pdf, self.native, "doc", [2])
        cell = next(item for item in items if item.element_type == "TableCell")
        self.assertEqual(read_source_ref(cell.source_ref), " 1,000.00 ")
        with self.native.open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            read_source_ref(cell.source_ref)

    def test_docling_does_not_invent_missing_native_coordinates(self):
        from financial_report_rag.parsing.document_elements import load_docling

        data = self.docling()
        data["texts"][0]["prov"] = [{"bbox": {"l": 10, "t": 10, "r": 90, "b": 20, "coord_origin": "TOPLEFT"}}]
        self.write(data)
        elements = load_docling(self.pdf, self.native, "report", [2])
        heading = next(item for item in elements if item.element_type == "Heading")
        self.assertIsNone(heading.physical_page)
        self.assertIsNone(heading.bbox)
        self.assertEqual(heading.source_ref.physical_pages, ())
        self.assertEqual(heading.source_ref.provenance[0]["bbox"]["coord_origin"], "TOPLEFT")
