from pathlib import Path
import json
import tempfile
import unittest

import pypdfium2 as pdfium

from financial_rag_v3.ingestion import build_snapshot, digest, normalize, text_spans
from financial_rag_v3.structure import table_structure


def cell(text, row, col, *, width=1, header=False):
    return dict(text=text, start_row_offset_idx=row, end_row_offset_idx=row + 1,
                start_col_offset_idx=col, end_col_offset_idx=col + width, row_span=1, col_span=width,
                column_header=header, row_header=False, row_section=False)


def native(pdf_sha, pages=1):
    def pointer(ref):
        return {"$ref":ref}
    head, para = "#/texts/0", "#/texts/1"
    texts = [dict(self_ref=ref, parent=pointer("#/body"), children=[], label=label, text=text, orig=text,
                  prov=[dict(page_no=1, charspan=[0,len(text)])])
             for ref,label,text in ((head,"section_header","第一节 研究"), (para,"text","原文。"*310))]
    return dict(schema_name="DoclingDocument", version="1.11.0",
                origin=dict(mimetype="application/pdf", binary_hash=int(pdf_sha[-16:],16)),
                body=dict(self_ref="#/body", children=[pointer(head),pointer(para)]),
                furniture=dict(self_ref="#/furniture",children=[]),
                pages={str(n):dict(page_no=n, size=dict(width=200,height=200)) for n in range(1,pages+1)},
                texts=texts, tables=[])


class StructureTest(unittest.TestCase):
    def test_all_original_chars_survive_reading_order_and_chunking(self):
        doc = native("1"*64)
        data = normalize(doc, [dict(page=1,pdf_size=[200,200],rotation=0)])
        paragraph = doc["texts"][1]["orig"]
        parts = [x for x in data["chunks"] if x["source_refs"] == ["#/texts/1"]]
        self.assertEqual("".join(x["source_text"] for x in parts), paragraph)
        self.assertTrue(all(x["parent_id"] == "#/texts/0" for x in parts))
        for x in parts:
            a,b = x["charspan"]
            self.assertEqual(x["source_text"], paragraph[a:b])
        self.assertEqual(len(data["elements"]),4)
        self.assertTrue(all(b-a<=700 for a,b in text_spans("甲"*1401)))

    def test_unknown_orphan_missing_or_invalid_page_is_explicit(self):
        doc = native("1"*64)
        orphan = dict(doc["texts"][1],self_ref="#/texts/2")
        doc["texts"].append(orphan)
        doc["texts"][1]["prov"]=[{"page_no":8}]
        data=normalize(doc,[dict(page=1,pdf_size=[200,200],rotation=0),dict(page=2,pdf_size=[200,200],rotation=0)])
        objs={x["id"]:x for x in data["elements"]}
        self.assertIn("not_reachable_from_native_roots",objs["#/texts/2"]["reason"])
        self.assertIn("invalid_physical_page",objs["#/texts/1"]["reason"])
        self.assertEqual(data["pages"][1]["reason"],"native_page_missing")
        self.assertFalse(any("#/texts/2" in c["source_refs"] for c in data["chunks"]))

    def test_grid_binds_headers_by_column_and_unit_only_to_its_cell(self):
        items=[cell("年度",0,1,width=2,header=True), cell("前年",1,1,header=True),
               cell("本年",1,2,header=True),cell("数量（人）",2,0),cell("18",2,1),cell("1%",2,2)]
        obj=dict(id="#/tables/0",pages=[1],section_path=[],status="limited")
        result,issues=table_structure(obj,{"data":dict(num_rows=3,num_cols=3,table_cells=items)})
        self.assertFalse(issues)
        edges={(e["source"],e["type"],e["target"]) for e in result["edges"]}
        ci=[x["id"] for x in result["cells"]]
        self.assertIn((ci[4],"HAS_HEADER",ci[1]),edges)
        self.assertIn((ci[4],"HAS_HEADER",ci[0]),edges)
        self.assertNotIn((ci[4],"HAS_HEADER",ci[2]),edges)
        self.assertEqual({(x["cell_id"],x["text"]) for x in result["units"]},{(ci[3],"人"),(ci[5],"%")})
        self.assertFalse(any(x["verified_facts"] for x in result["chunks"]))
        self.assertEqual(result["rows"][2]["cell_ids"],ci[3:])

    def test_overlap_quarantines_derived_headers_and_preserves_both_cells(self):
        items=[cell("本年",0,0,header=True),cell("300",1,0),cell("900",1,0)]
        obj=dict(id="#/tables/0",pages=[1],section_path=[],status="limited")
        result,issues=table_structure(obj,{"data":dict(num_rows=2,num_cols=1,table_cells=items)})
        self.assertIn("overlapping_native_cells",issues)
        self.assertEqual(len(result["cells"]),3)
        self.assertFalse(any(x["type"]=="HAS_HEADER" for x in result["edges"]))
        self.assertTrue(all(x["quality"]=="quarantined" for x in result["chunks"]))

    def test_two_originals_identical_shapes_cannot_be_interchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            pdf=root/"sample.pdf"
            with pdfium.PdfDocument.new() as new:
                new.new_page(200,200).close()
                new.save(str(pdf))
            parsed=root/"sample.json"
            doc=native(digest(pdf))
            parsed.write_text(json.dumps(doc))
            kwargs=dict(document_id="sample",expected_pdf_sha256=digest(pdf),expected_native_sha256=digest(parsed))
            output=root/"snapshot"
            receipt=build_snapshot(pdf,parsed,output,**kwargs)
            self.assertEqual(receipt["counts"]["pages"],1)
            self.assertEqual(receipt["status"],"complete")
            self.assertEqual(json.loads((output/"receipt.json").read_text())["snapshot_id"],receipt["snapshot_id"])
            for name,h in receipt["outputs"].items():
                self.assertEqual(digest(output/name),h)
            with self.assertRaises(FileExistsError):
                build_snapshot(pdf,parsed,output,**kwargs)
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                build_snapshot(pdf,parsed,root/"wrong",**(kwargs|{"expected_pdf_sha256":"0"*64}))
            registration = root / "registration.json"
            registration.write_text(json.dumps({"pdf_sha256":digest(pdf), "parse_json_sha256":"0"*64,
                                                "document_json_sha256":digest(parsed)}))
            with self.assertRaisesRegex(ValueError, "conflicting identity"):
                build_snapshot(pdf,parsed,root/"wrong",registration=registration,**kwargs)
            registration.write_text(json.dumps({"pdf_sha256":digest(pdf), "parse_json_sha256":digest(parsed)}))
            self.assertEqual(build_snapshot(pdf,parsed,root/"alias",registration=registration,**kwargs)["status"],
                             "complete")
            doc["origin"]["binary_hash"] ^= 1
            parsed.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError,"origin"):
                build_snapshot(pdf,parsed,root/"wrong",**(kwargs|{"expected_native_sha256":digest(parsed)}))
            self.assertFalse((root/"wrong").exists())
