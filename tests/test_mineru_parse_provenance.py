"""The offline CLI must not attach unverified bytes to a registered PDF."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pymupdf

PARSE = Path(__file__).resolve().parents[1] / "scripts/data/parse_mineru.py"


class MineruParseProvenanceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.pdf = self.directory / "report.pdf"
        with pymupdf.open() as document:
            document.new_page()
            document.save(self.pdf)
        self.middle = self.directory / "middle.json"
        self.middle.write_text(json.dumps({
            "pdf_info": [{"page_idx": 0, "page_size": [595, 842], "para_blocks": []}],
        }))

    def run_parser(self, *source_args):
        output = self.directory / "parsed"
        result = subprocess.run([
            sys.executable, "-B", str(PARSE), "--middle-json", str(self.middle),
            "--doc-id", "report", "--out-dir", str(output), *source_args,
        ], capture_output=True, text=True, check=False)
        return result, output

    def receipt_for_sample(self):
        receipt = self.directory / "middle.json.receipt.json"
        data = {
            "schema": "financial.mineru_api_receipt.v2",
            "pdf_sha256": hashlib.sha256(self.pdf.read_bytes()).hexdigest(),
            "pdf_pages": 1,
            "middle_json_sha256": hashlib.sha256(self.middle.read_bytes()).hexdigest(),
            "middle_page_count": 1,
            "model_version": "vlm",
            "language": "ch",
            "page_ranges": None,
            "extract_pages": None,
            "physical_pages": [1],
            "complete_for_request": True,
        }
        receipt.write_text(json.dumps(data))
        return data

    def test_pdf_binding_requires_a_receipt(self):
        result, output = self.run_parser("--pdf", str(self.pdf))
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("receipt", result.stderr.lower())
        self.assertFalse((output / "pages.jsonl").exists())

    def test_same_size_page_from_another_pdf_is_rejected(self):
        self.receipt_for_sample()
        other = self.directory / "other.pdf"
        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((40, 40), "Other report")
            document.save(other)
        result, output = self.run_parser("--pdf", str(other))
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("pdf", result.stderr.lower())
        self.assertFalse((output / "pages.jsonl").exists())

    def test_receipt_and_bytes_allow_pdf_binding(self):
        receipt = self.receipt_for_sample()
        result, output = self.run_parser("--pdf", str(self.pdf))
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads((output / "pages.jsonl").read_text())
        self.assertEqual(row["metadata"]["mineru_pdf_sha256"], receipt["pdf_sha256"])

    def test_json_only_preview_still_works(self):
        result, output = self.run_parser()
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads((output / "pages.jsonl").read_text())
        self.assertNotIn("mineru_pdf_sha256", row["metadata"])
