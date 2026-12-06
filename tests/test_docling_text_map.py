import unittest

from financial_rag_v3.docling_text_map import narrative_chunks


def native_body(*items):
    texts = [{"self_ref": f"#/texts/{i}", "label": label, "text": text, "prov": [{"page_no": page}]}
             for i, (label, text, page) in enumerate(items)]
    return {"texts": texts, "body": {"children": [{"$ref": t["self_ref"]} for t in texts]}}


def chunk(cid, text, pages, ids=(), headings=(), split=False):
    return {"chunk_id": cid, "chunk_type": "text", "text": text, "pages": pages,
            "block_ids": [f"#/texts/{i}" for i in ids], "section_path": list(headings),
            "whole_blocks": not split, "split": split}


class NarrativeMappingTests(unittest.TestCase):
    def test_legacy_matches_repeated_lines_in_order_and_keeps_heading_out_of_page_evidence(self):
        native = native_body(("section_header", "第一节 公司", 1), ("text", "单 位：元", 2),
                             ("text", "单位：元", 3), ("page_footer", "3", 3))
        # Frozen render collapses CJK layout spaces, including between 节 and 公.
        rows = [chunk("a", "第一节公司\n单位：元\n单位：元", [2, 3])]
        result, = narrative_chunks(rows, native, "T0")
        self.assertEqual(result["source_refs"], ["#/texts/1", "#/texts/2"])
        self.assertEqual(result["section_path"], ["第一节公司"])
        self.assertEqual(result["section_refs"], ["#/texts/0"])
        self.assertEqual(result["source_text"], "单 位：元\n单位：元")
        self.assertEqual([(s["page"], s["text"]) for s in result["page_segments"]],
                         [(2, "单 位：元"), (3, "单位：元")])

    def test_explicit_ids_bind_actual_headers_when_labels_repeat(self):
        native = native_body(("section_header", "一、经营", 1), ("text", "甲", 1),
                             ("section_header", "一、经营", 2), ("text", "乙", 2))
        rows = [chunk("x", "一、经营\n甲\n乙", [1, 2], [1, 3], ["一、经营"])]
        result, = narrative_chunks(rows, native, "T0")
        self.assertEqual(result["section_refs"], ["#/texts/0", "#/texts/2"])
        self.assertEqual(result["page_segments"][1]["section_refs"], ["#/texts/2"])

    def test_native_page_ref_order_content_and_scope_are_required(self):
        native = native_body(("section_header", "一、经营", 1), ("text", "原文", 2), ("text", "原文", 3))
        row = chunk("x", "一、经营\n原文\n原文", [2, 3], [1, 2], ["一、经营"])
        for change in ({"block_ids": ["#/texts/2", "#/texts/1"]}, {"pages": [2]},
                       {"section_path": ["其他"]}, {"text": "一、经营\n原文\n额外"},
                       {"whole_blocks": False}, {"text": "一、经营\n原文", "block_ids": ["#/texts/1"], "pages": [2]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                narrative_chunks([dict(row, **change)], native, "T0")

    def test_t2_exact_split_never_exposes_other_parts_of_source_object(self):
        native = native_body(("text", "ABCD", 2))
        rows = [chunk("1", "AB", [2], [0], split=True), chunk("2", "CD", [2], [0], split=True)]
        result = narrative_chunks(rows, native, "T2")
        self.assertEqual([r["source_text"] for r in result], ["AB", "CD"])
        for altered in (rows[:1], [rows[0], dict(rows[1], text="AB")], [rows[0], dict(rows[1], chunk_id="1")]):
            with self.subTest(altered=altered), self.assertRaises(ValueError):
                narrative_chunks(altered, native, "T2")

    def test_multipage_native_ref_without_per_page_spans_is_rejected(self):
        native = native_body(("text", "AB", 1))
        native["texts"][0]["prov"].append({"page_no": 2})
        with self.assertRaises(ValueError):
            narrative_chunks([chunk("a", "AB", [1, 2], [0])], native, "T0")


if __name__ == "__main__":
    unittest.main()
