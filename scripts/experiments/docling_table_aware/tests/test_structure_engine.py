"""Structure engine tests on the frozen B0 parse (real Docling data)."""
from __future__ import annotations
import json, os, sys, unittest
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
ROOT = Path(os.environ["DOCLING_B0_ASSETS"]) if os.environ.get("DOCLING_B0_ASSETS") else None
sys.path.insert(0, str(PKG))

import native, header, linker, build

@unittest.skipUnless(ROOT is not None, "set DOCLING_B0_ASSETS to the frozen BYD 2025 B0 inputs")
class StructureEngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.output = Path(temp.name) / "reconstruction"
        build.main(ROOT, cls.output)
        cls.objs = {o["table_id"]: o for o in (json.loads(l) for l in open(cls.output / "tables_normalized.jsonl"))}
        cls.links = [json.loads(l) for l in open(cls.output / "table_links.jsonl")]
        cls.valid = json.load(open(cls.output / "validation.json"))
        cls.doc = native.load(ROOT / "data/processed/docling_d2_byd2025/document.json")
        cls.byref = {t.ref: t for t in cls.doc.tables}

    def link(self, a, b):
        return next((x for x in self.links if x["a"] == a and x["b"] == b), None)

    def test_b0_counts(self):
        self.assertEqual(len(self.doc.tables), 271)
        self.assertEqual(len(self.doc.page_sizes), 268)

    def test_p29_multilevel_header_and_groups(self):
        o = self.objs["p029:tn015"]
        self.assertEqual(len(o["native_table_refs"]), 1)  # same-page second table is independent
        self.assertIn("2025年 / 金额", o["column_header_paths"])
        self.assertEqual(len(o["rows"]), 11)
        groups = {g["path"][0] for g in o["groups"]}
        self.assertEqual(groups, {"分行业", "分产品", "分地区", "分销售模式"})
        total = o["rows"][0]
        raw = {c["header"]: c["raw"] for c in total["cells"]}
        self.assertEqual(raw["2025年 / 金额"], "803,964,958,000.00")

    def test_p29_two_tables_are_separate(self):
        self.assertIn("p029:tn016", self.objs)
        self.assertEqual(self.objs["p029:tn016"]["pages"], [29, 30])
        self.assertNotEqual(self.objs["p029:tn015"]["table_id"], self.objs["p029:tn016"]["table_id"])

    def test_p31_key_value_orientation(self):
        o = self.objs["p031:tn021"]
        self.assertEqual(o["header_correction"]["orientation"], "key_value")
        self.assertEqual(o["column_header_paths"], ["项目", "金额"])
        self.assertEqual(o["units"]["table_unit"], "元")
        self.assertEqual(len(o["rows"]), 3)
        self.assertEqual(o["rows"][0]["cells"][1]["raw"], "145,648,095,000.00")

    def test_p42_fair_value(self):
        o = self.objs["p042:tn039"]
        self.assertEqual(len(o["column_header_paths"]), 9)
        self.assertEqual(len(o["rows"]), 8)
        first = {c["header"]: c["raw"] for c in o["rows"][0]["cells"]}
        self.assertEqual(first["期末数"], "54,532,541,000.00")
        self.assertEqual(o["periods"]["column_periods"]["期末数"], "2025年末")

    def test_p43_p44_continuation_header_correction(self):
        o = self.objs["p043:tn041"]
        self.assertEqual(o["pages"], [43, 44])
        child = next(x for x in o["continuation_headers"] if x["table_ref"] == "#/tables/42")
        self.assertEqual(child["reason"], "continuation_first_row_is_data")
        self.assertEqual(child["rows"], [])
        last = {c["header"]: c["raw"] for c in o["rows"][-3]["cells"]}
        self.assertEqual(last["期末账面价值"], "3,425,082,000.00")
        self.assertEqual(self.link("#/tables/41", "#/tables/42")["decision"], "link")

    def test_p63_p65_fragment_row_recovery(self):
        o = self.objs["p063:tn052"]
        self.assertEqual(o["pages"], [63, 64, 65])
        labels = [r["label"] for r in o["rows"]]
        self.assertTrue(any("深圳市正轩前瞻创业投资有限公司" in x for x in labels))
        self.assertEqual(self.link("#/tables/53", "#/tables/54")["evidence"]["first_row"]["kind"], "fragment")

    def test_p233_header_inference(self):
        o = self.objs["p233:tn233"]
        self.assertEqual(o["header_correction"]["reason"], "single_date_row_then_labels")
        self.assertEqual(o["header_correction"]["rows"], [1])
        self.assertEqual(o["header_correction"]["period_row"], 0)
        self.assertEqual(len(o["rows"]), 19)
        self.assertEqual(o["rows"][0]["label"], "银行借款及其他抵押借款")

    def test_p184_borderless_table(self):
        o = self.objs["p184:tn159"]
        self.assertEqual(len(o["rows"]), 16)
        self.assertEqual(o["column_header_paths"][0], "项目")
        self.assertIn("合计", o["column_header_paths"])

    def test_linker_negative_and_positive(self):
        self.assertEqual(self.link("#/tables/51", "#/tables/52")["decision"], "reject")  # p62 -> p63
        self.assertEqual(self.link("#/tables/104", "#/tables/105")["decision"], "reject")  # col count
        self.assertEqual(self.link("#/tables/78", "#/tables/79")["decision"], "link")  # p89
        self.assertEqual(self.link("#/tables/16", "#/tables/17")["decision"], "link")  # p29 -> p30

    def test_unknown_is_kept(self):
        self.assertEqual(self.link("#/tables/5", "#/tables/6")["decision"], "unknown")
        self.assertEqual(self.link("#/tables/73", "#/tables/74")["decision"], "unknown")

    def test_validation_all_pass(self):
        self.assertEqual(len(self.valid), 237)
        self.assertTrue(all(v["status"] == "pass" for v in self.valid))
        raw_checks = [c for v in self.valid for c in v["checks"] if c["check"] == "raw_cell_preservation"]
        self.assertTrue(all(c["ok"] for c in raw_checks))

    def test_chunk_preview_contains_context(self):
        with open(self.output / "chunks_preview.jsonl") as f:
            rows = [json.loads(l) for l in f]
        hit = next(x for x in rows if x["table_id"] == "p029:tn015" and x["type"] == "row_child")
        self.assertIn("营业收入构成", hit["text"])
        self.assertIn("单位：元", hit["text"])
        self.assertIn("2025年 / 金额", hit["text"])

if __name__ == "__main__":
    unittest.main()
