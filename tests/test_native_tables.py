"""Synthetic native-source regressions. Temporary fixtures are retained, never deleted."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest
import uuid
import os
import tempfile

import pypdfium2
from importlib.util import find_spec

if find_spec("docling_core") is None:
    raise unittest.SkipTest("Optional native tables require requirements-docling.txt")

from docling_core.types.doc.document import DoclingDocument, TableCell, TableData, ProvenanceItem
from docling_core.types.doc.base import BoundingBox, CoordOrigin, Size
from docling_core.types.doc.labels import DocItemLabel
from docling_core.transforms.chunker.hierarchical_chunker import ChunkingDocSerializer

from financial_report_rag.parsing import native_tables as m


class NativeTableAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tokenizer_path = os.environ.get("FINANCIAL_RAG_TOKENIZER_DIR")
        if not tokenizer_path:
            raise unittest.SkipTest("Set FINANCIAL_RAG_TOKENIZER_DIR for frozen real tokenizer tests")
        cls.tokenizer = m.load_tokenizer(tokenizer_path)
        cls.fixture_root = Path(tempfile.mkdtemp(prefix="financial_native_test_"))

    def fixture(self, pairs=None, *, mutation=None, suffix="", extra_table=False, add_unit_text=False):
        """This PDF/Docling fixture is intentionally synthetic, never real evidence."""
        pairs = pairs or [("前五名客户合计销售金额（元）", "12,345.00"),
                          ("前五名客户合计销售金额占年度销售总额比例", "+30.50%"),
                          ("前五名客户销售额中关联方销售额占年度销售总额比例", "0.00%")]
        doc = DoclingDocument(name="SYNTHETIC_NATIVE_FIXTURE" + suffix)
        for page in (1, 2):
            doc.add_page(page_no=page, size=Size(width=600, height=800))
        prov = ProvenanceItem(page_no=1, bbox=BoundingBox(l=0, t=790, r=580, b=600, coord_origin=CoordOrigin.BOTTOMLEFT), charspan=(0, 0))
        source = doc.add_text(label=DocItemLabel.TEXT, text="示例公司2025年年度报告；本表为2025年度；金额单位：万元", prov=prov)
        cells = []
        for r, pair in enumerate(pairs):
            for c, value in enumerate(pair):
                cells.append(TableCell(text=value, start_row_offset_idx=r, end_row_offset_idx=r + 1,
                                       start_col_offset_idx=c, end_col_offset_idx=c + 1,
                                       column_header=(r == 0 and c == 1),
                                       bbox=BoundingBox(l=10 + c * 250, t=20 + r * min(30, 700 / len(pairs)), r=250 + c * 250,
                                                        b=20 + (r + 1) * min(30, 700 / len(pairs)), coord_origin=CoordOrigin.TOPLEFT)))
        table = doc.add_table(data=TableData(num_rows=len(pairs), num_cols=2, table_cells=cells), prov=prov)
        if extra_table:
            doc.add_table(data=TableData(num_rows=len(pairs), num_cols=2, table_cells=copy.deepcopy(cells)), prov=prov)
        if mutation:
            mutation(doc, table)
        sub = self.fixture_root / ("synthetic_" + uuid.uuid4().hex)
        sub.mkdir()
        pdf_path, json_path = sub / "synthetic.pdf", sub / "native.json"
        pdf = pypdfium2.PdfDocument.new()
        for _ in (1, 2):
            page = pdf.new_page(600, 800)
            page.close()
        pdf.save(str(pdf_path))
        pdf.close()
        json_path.write_text(json.dumps(doc.export_to_dict(), ensure_ascii=False), encoding="utf-8")
        record = m.make_document_record(pdf_path, json_path, "synthetic-doc" + suffix, company="示例公司", split="development", allowed_pages=[1, 2])
        assoc = [m.make_association(doc, record, table.self_ref, association_id="scope", kind="table_scope", value="standalone_simple_key_value",
                                   source_ref=table.self_ref, source_quote=pairs[0][0], reviewer="synthetic test author",
                                   note="Synthetic fixture deliberately standalone; no real PDF semantic claim"),
                 m.make_association(doc, record, table.self_ref, association_id="report", kind="report_period", value="2025年年度报告",
                                   source_ref=source.self_ref, source_quote="2025年年度报告", reviewer="synthetic test author", note="Separate report title source"),
                 m.make_association(doc, record, table.self_ref, association_id="metric", kind="metric_period", value="2025年度",
                                   source_ref=source.self_ref, source_quote="本表为2025年度", reviewer="synthetic test author", note="Explicit synthetic period association")]
        if add_unit_text:
            assoc.append(m.make_association(doc, record, table.self_ref, association_id="unit", kind="row_unit", value="万元", target_rows=[0],
                                            source_ref=source.self_ref, source_quote="金额单位：万元", reviewer="synthetic test author", note="Explicit row 0 scope"))
        return doc, table, record, assoc

    def adapt(self, fixture, **kwargs):
        return m.adapt_simple_table(*fixture, self.tokenizer, **kwargs)

    def resolver(self, fixture):
        doc, table, record, assoc = fixture
        return m.EvidenceResolver([record], self.tokenizer, {record["doc_id"]: {table.self_ref: assoc}})

    def scope(self, fixture, **kwargs):
        return {"doc_ids": [fixture[2]["doc_id"]], "split": "development", "allowed_pages": [1, 2], "mode": "table", **kwargs}

    def test_false_header_first_row_and_related_party_are_preserved(self):
        fixture = self.fixture()
        result = self.adapt(fixture)
        self.assertEqual(result["status"], "accepted", result)
        self.assertEqual(len(result["chunks"]), 1)
        chunk = result["chunks"][0]
        self.assertEqual([r["row_index"] for r in chunk["rows"]], [0, 1, 2])
        self.assertIn("12,345.00", chunk["embedding_text"])
        self.assertIn("关联方销售额占年度销售总额比例", chunk["embedding_text"])
        self.assertEqual(chunk["rows"][1]["value"], "+30.50%")
        self.assertEqual(chunk["corrections"][0]["row_index"], 0)
        self.assertEqual(chunk["corrections"][0]["before_column_header"], [False, True])
        self.assertEqual(chunk["corrections"][0]["after_derived_column_header"], [False, False])
        self.assertEqual(chunk["raw_original"]["derived_serialization_span_refs"], [fixture[1].self_ref])
        self.assertIn("12,345.00", chunk["raw_original"]["default_docling_serialization"])
        self.assertEqual(chunk["periods"]["report_date"], None)
        self.assertEqual(chunk["periods"]["report_period"], "2025年年度报告")
        self.assertLessEqual(chunk["token_count"], 512)

    def test_blank_does_not_become_zero_and_sign_is_preserved(self):
        fixture = self.fixture([("净变化（元）", "-100.00"), ("某金额占总金额比例（%）", ""), ("另一金额占总金额比例（%）", "0.00%")])
        result = self.adapt(fixture)
        chunk = result["chunks"][0]
        self.assertEqual(chunk["rows"][1]["value"], "")
        self.assertTrue(chunk["rows"][1]["value_is_blank"])
        self.assertFalse(chunk["rows"][2]["value_is_blank"])
        self.assertIn("-100.00", chunk["embedding_text"])
        self.assertIn("[空白；原单元格未提供数值]", chunk["embedding_text"])

    def test_roundtrip_native_refs_cells_and_coordinate_origins(self):
        fixture = self.fixture()
        chunk = self.adapt(fixture)["chunks"][0]
        ref = json.loads(json.dumps(chunk["chunk_ref"]))
        result = self.resolver(fixture).resolve_evidence(ref, self.scope(fixture), 512)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["evidence"]["native_table"], fixture[1].model_dump(mode="json"))
        self.assertEqual(ref["table_provenance"][0]["bbox"]["coord_origin"], "BOTTOMLEFT")
        self.assertEqual(ref["cells"][0]["cells"][0]["bbox"]["coord_origin"], "TOPLEFT")
        self.assertEqual(ref["coordinate_metadata"]["rotation_degrees_from_pdf"], 0)
        self.assertEqual(result["evidence"]["text"], chunk["embedding_text"])

    def test_native_serializer_retains_original_table_span(self):
        doc, table, _, _ = self.fixture()
        serializer = ChunkingDocSerializer(doc=doc, table_serializer=m.SimpleKeyValueTableSerializer())
        result = serializer.serialize(item=table)
        self.assertIn("12,345.00", result.text)
        self.assertTrue(result.spans)
        self.assertEqual(result.spans[0].item.self_ref, table.self_ref)

    def test_swapped_values_cannot_pass_reference_reconstruction(self):
        fixture = self.fixture()
        ref = copy.deepcopy(self.adapt(fixture)["chunks"][0]["chunk_ref"])
        ref["cells"][0]["cells"][1]["text"], ref["cells"][1]["cells"][1]["text"] = ref["cells"][1]["cells"][1]["text"], ref["cells"][0]["cells"][1]["text"]
        result = self.resolver(fixture).resolve_evidence(ref, self.scope(fixture), 512)
        self.assertFalse(result["ok"])
        self.assertEqual(result["failure"]["code"], "reference_content_mismatch")

    def test_wrong_table_reference_rejected(self):
        fixture = self.fixture(extra_table=True)
        ref = copy.deepcopy(self.adapt(fixture)["chunks"][0]["chunk_ref"])
        ref["object_ref"] = "#/tables/1"
        result = self.resolver(fixture).resolve_evidence(ref, self.scope(fixture), 512)
        self.assertFalse(result["ok"])

    def test_missing_unit_is_review_without_borrowing_unrelated_unit(self):
        fixture = self.fixture([("金额", "100"), ("金额占总金额比例（%）", "2.00%")])
        result = self.adapt(fixture)
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["review_reasons"][0]["code"], "missing_row_unit")
        self.assertEqual(result["chunks"], [])

    def test_explicit_scoped_unit_supported_and_not_applied_to_percent(self):
        fixture = self.fixture([("金额", "100"), ("金额占总金额比例（%）", "2.00%")], add_unit_text=True)
        chunk = self.adapt(fixture)["chunks"][0]
        self.assertEqual([r["unit"]["unit"] for r in chunk["rows"]], ["万元", "%"])

    def test_source_quote_or_review_failure_blocks_acceptance(self):
        fixture = self.fixture()
        fixture[3][1]["source_quote"] = "not in source"
        self.assertEqual(self.adapt(fixture)["review_reasons"][0]["code"], "association_quote_missing")
        fixture[3][1]["source_quote"] = "2025年年度报告"
        fixture[3][1]["review"]["status"] = "unreviewed"
        self.assertEqual(self.adapt(fixture)["review_reasons"][0]["code"], "association_not_reviewed")

    def test_missing_metric_period_and_ambiguous_denominator_are_review(self):
        fixture = self.fixture()
        fixture[3][:] = [a for a in fixture[3] if a["kind"] != "metric_period"]
        self.assertEqual(self.adapt(fixture)["review_reasons"][0]["code"], "metric_period_review_required")
        ambiguous = self.fixture([("金额（元）", "100"), ("某比例（%）", "2.00%")])
        self.assertEqual(self.adapt(ambiguous)["review_reasons"][0]["code"], "missing_row_denominator")

    def test_sales_and_procurement_denominators_cannot_cross_bind(self):
        fixture = self.fixture([("销售金额占年度销售总额比例（%）", "30.0%"), ("采购金额占年度采购总额比例（%）", "40.0%")])
        doc, table, record, associations = fixture
        valid = self.adapt(fixture)
        self.assertEqual([r["unit"]["denominator_text"] for r in valid["chunks"][0]["rows"]], ["年度销售总额", "年度采购总额"])
        associations.append(m.make_association(doc, record, table.self_ref, association_id="bad-denominator", kind="row_denominator",
                                              value="年度采购总额", target_rows=[0], source_ref=table.self_ref, cell_index=2,
                                              source_quote="年度采购总额", reviewer="synthetic test author", note="Deliberately wrong binding for negative test"))
        self.assertEqual(self.adapt(fixture)["review_reasons"][0]["code"], "conflicting_row_denominator")

    def test_scoped_denominator_is_in_embedding_bm25_and_resolved_text(self):
        fixture = self.fixture([("金额（元）", "100"), ("某比例（%）", "2.00%"), ("另一金额占年度销售总额比例（%）", "3.00%")])
        doc, table, record, associations = fixture
        associations.append(m.make_association(doc, record, table.self_ref, association_id="denominator", kind="row_denominator",
                                              value="年度销售总额", target_rows=[1], source_ref=table.self_ref, cell_index=4,
                                              source_quote="年度销售总额", reviewer="synthetic test author",
                                              note="Synthetic author explicitly scopes the named denominator to row 1; exact source check is not semantic proof"))
        result = self.adapt(fixture)
        self.assertEqual(result["status"], "accepted", result)
        chunk = result["chunks"][0]
        line = "某比例（%）：2.00% [单位：%] [分母：年度销售总额]"
        self.assertIn(line, chunk["embedding_text"])
        self.assertIn(line, chunk["bm25_text"])
        resolved = self.resolver(fixture).resolve_evidence(chunk["chunk_ref"], self.scope(fixture), 512)
        self.assertTrue(resolved["ok"], resolved)
        self.assertIn(line, resolved["evidence"]["text"])

    def test_metric_period_conflicting_with_literal_row_year_is_review(self):
        fixture = self.fixture([("2024年销售金额（元）", "100"), ("2024年采购金额（元）", "20")])
        self.assertEqual(self.adapt(fixture)["review_reasons"][0]["code"], "metric_period_conflicts_with_row")

    def test_cross_document_version_split_and_scope_fail_closed(self):
        fixture = self.fixture()
        ref = self.adapt(fixture)["chunks"][0]["chunk_ref"]
        resolver, scope = self.resolver(fixture), self.scope(fixture)
        for key, value in (("doc_id", "another-doc"), ("document_version", "bad"), ("parse_json_sha256", "bad"), ("pdf_sha256", "bad")):
            with self.subTest(key=key):
                altered = {**ref, key: value}
                self.assertFalse(resolver.resolve_evidence(altered, scope, 512)["ok"])
        self.assertFalse(resolver.resolve_evidence(ref, {**scope, "split": "test"}, 512)["ok"])
        self.assertFalse(resolver.resolve_evidence(ref, {**scope, "allowed_pages": [2]}, 512)["ok"])
        self.assertFalse(resolver.resolve_evidence(ref, {}, 512)["ok"])

    def test_modified_pdf_and_json_originals_are_rejected(self):
        fixture = self.fixture()
        ref = self.adapt(fixture)["chunks"][0]["chunk_ref"]
        pdf_path = Path(fixture[2]["pdf_path"])
        pdf_path.write_bytes(pdf_path.read_bytes() + b"\n% synthetic modification")
        result = self.resolver(fixture).resolve_evidence(ref, self.scope(fixture), 512)
        self.assertEqual(result["failure"]["code"], "pdf_sha256_mismatch")
        fixture2 = self.fixture(suffix="other")
        ref2 = self.adapt(fixture2)["chunks"][0]["chunk_ref"]
        json_path = Path(fixture2[2]["json_path"])
        json_path.write_text(json_path.read_text() + "\n")
        result = self.resolver(fixture2).resolve_evidence(ref2, self.scope(fixture2), 512)
        self.assertEqual(result["failure"]["code"], "parse_json_sha256_mismatch")

    def test_no_arbitrary_source_path_substitution(self):
        fixture = self.fixture()
        ref = copy.deepcopy(self.adapt(fixture)["chunks"][0]["chunk_ref"])
        ref["json_path"] = "/tmp/untrusted-file.json"
        result = self.resolver(fixture).resolve_evidence(ref, self.scope(fixture), 512)
        self.assertEqual(result["failure"]["code"], "reference_content_mismatch")





    def test_one_overlong_row_rejects_whole_table(self):
        fixture = self.fixture([("长指标" * 1000 + "（元）", "100.00"), ("短指标（元）", "20.00")])
        result = self.adapt(fixture)
        self.assertEqual(result["review_reasons"][0]["code"], "single_row_over_budget")
        self.assertFalse(result["chunks"])

    def test_unsupported_crosspage_merged_onecell_missinggrid_and_continuation_review(self):
        def crosspage(doc, table):
            other = copy.deepcopy(table.prov[0])
            other.page_no = 2
            table.prov.append(other)
        def merged(doc, table):
            table.data.table_cells[0].row_span = 2
            table.data.table_cells[0].end_row_offset_idx = 2
        def onecell(doc, table):
            table.data.num_cols = table.data.num_rows = 1
            table.data.table_cells = table.data.table_cells[:1]
        def missing(doc, table):
            table.data.table_cells.pop()
        for name, mutation, code in (("crosspage", crosspage, "crosspage_or_missing_provenance"), ("merged", merged, "merged_cell_requires_review"),
                                     ("onecell", onecell, "unsupported_shape"), ("missing", missing, "missing_native_cells")):
            with self.subTest(name=name):
                result = self.adapt(self.fixture(mutation=mutation))
                self.assertEqual(result["review_reasons"][0]["code"], code)
        continuation = self.adapt(self.fixture([("续表：金额（元）", "100"), ("金额（元）", "10")]))
        self.assertEqual(continuation["review_reasons"][0]["code"], "continuation_requires_review")
        multiyear = self.adapt(self.fixture([("2024年与2025年金额（元）", "100"), ("金额（元）", "10")]))
        self.assertEqual(multiyear["review_reasons"][0]["code"], "multiyear_requires_review")
        multiyear_rows = self.adapt(self.fixture([("2024年金额（元）", "100"), ("2025年金额（元）", "10")]))
        self.assertEqual(multiyear_rows["review_reasons"][0]["code"], "multiyear_requires_review")

    def test_actual_header_not_silently_dropped(self):
        result = self.adapt(self.fixture([("项目", "金额"), ("销售金额（元）", "100.00")]))
        self.assertEqual(result["review_reasons"][0]["code"], "non_numeric_or_header_requires_review")

    def test_encoding_hash_and_cache_identity_follow_actual_text(self):
        fixture = self.fixture()
        chunk = self.adapt(fixture)["chunks"][0]
        self.assertEqual(chunk["embedding_text_sha256"], m.text_hash(chunk["embedding_text"]))
        original = m.cache_identity(chunk)
        changed = {**chunk, "embedding_text": chunk["embedding_text"] + "\n变化"}
        self.assertNotEqual(original, m.cache_identity(changed))
        changed = {**chunk, "bm25_text": chunk["bm25_text"] + "\n变化"}
        self.assertNotEqual(original, m.cache_identity(changed))


if __name__ == "__main__":
    unittest.main(verbosity=2)
