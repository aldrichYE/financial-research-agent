import hashlib
import json
import os
from pathlib import Path
import unittest


@unittest.skipUnless(os.environ.get("DOCLING_PHASE7_OUTPUT") and os.environ.get("DOCLING_PHASE7_MANIFEST"),
                     "set DOCLING_PHASE7_MANIFEST and DOCLING_PHASE7_OUTPUT to run with frozen inputs")
class RebuiltTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output = Path(os.environ["DOCLING_PHASE7_OUTPUT"])
        cls.manifest = Path(os.environ["DOCLING_PHASE7_MANIFEST"]).resolve()
        cls.reports = json.loads(cls.manifest.read_text())["reports"]

    def test_all_report_statistics_match(self):
        for report in self.reports:
            with self.subTest(report=report["document"]):
                stats = self.output / report["document"] / "table_stats.json"
                self.assertEqual(json.loads(stats.read_bytes()), report["stats"])

    def test_all_table_contents_and_relocated_source(self):
        for report in self.reports:
            with self.subTest(report=report["document"]):
                digest = hashlib.sha256()
                with (self.output / report["document"] / "tables_normalized.jsonl").open() as stream:
                    for line in stream:
                        table = json.loads(line)
                        self.assertEqual(Path(table["provenance"]["document_json"]),
                                         self.manifest.parent / report["native"])
                        table["provenance"]["document_json"] = "<registered native>"
                        data = json.dumps(table, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                        digest.update(data.encode() + b"\n")
                self.assertEqual(digest.hexdigest(), report["normalized_sha256"])
