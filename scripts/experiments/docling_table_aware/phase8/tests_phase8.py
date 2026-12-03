"""Phase 8 contracts."""
import json, hashlib, os, unittest
from pathlib import Path
OUT = Path(os.environ["DOCLING_PHASE8_OUTPUT"]) if os.environ.get("DOCLING_PHASE8_OUTPUT") else None

@unittest.skipUnless(OUT is not None, "set DOCLING_PHASE8_OUTPUT to the rebuilt Phase 8 result")
class Phase8Test(unittest.TestCase):
    def test_units_all_docs(self):
        for d in ("byd_2025", "changan_2025", "saic_2025", "byd_2023"):
            rows = [json.loads(l) for l in open(OUT / f"{d}_units.jsonl")]
            self.assertEqual(sum(1 for r in rows if r["status"] == "unknown") > 0, True)
            for r in rows:
                self.assertIn(r["status"], ("explicit", "inherited", "mixed", "not_applicable", "unknown", "conflict"))

    def test_headers_all_docs(self):
        for d in ("byd_2025", "changan_2025", "saic_2025", "byd_2023"):
            rows = [json.loads(l) for l in open(OUT / f"{d}_headers.jsonl")]
            self.assertGreater(len(rows), 0)
            self.assertTrue(any(h["generic_paths"] for h in rows))

    def test_fields_parent_readback(self):
        for d in ("byd_2025", "changan_2025", "saic_2025", "byd_2023"):
            rows = [json.loads(l) for l in open(OUT / f"{d}_field_chunks.jsonl")]
            for r in rows[:20]:
                self.assertIn(r["entity"], r["parent_row_text"])
                self.assertIn(r["field_name"], r["parent_row_text"])

    def test_c0_unchanged(self):
        def sha(p):
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
            return h.hexdigest()
        self.assertEqual(sha(Path(os.environ["DOCLING_C0_CHUNKS"])),
                         "0a24b82ba60cc93a60cb7acb271307f3497a36b4b0b8a1649f7866f053e60c27")

    def test_review(self):
        self.assertTrue((OUT / "review.html").exists())

if __name__ == "__main__":
    unittest.main()
