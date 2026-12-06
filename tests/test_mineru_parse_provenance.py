"""The offline CLI must not attach unverified bytes to a registered PDF."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pymupdf
from financial_report_rag.parsing.mineru_source import build_manifest, write_manifest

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
        self.middle = self.directory / "middle_json.json"
        self.middle.write_text(json.dumps({
            "schema": "docvortex.middle", "schema_version": "2.0",
            "metadata": {"producer": {"version": "4.2.3"}},
            "pages": [{"page_idx": 0, "blocks": []}],
        }))

    def run_parser(self, *source_args):
        output = self.directory / "parsed"
        result = subprocess.run([
            sys.executable, "-B", str(PARSE), "--middle-json", str(self.middle),
            "--doc-id", "report", "--out-dir", str(output), *source_args,
        ], capture_output=True, text=True, check=False)
        return result, output

    def source_manifest_for_sample(self):
        data = build_manifest(sub_pdf=self.pdf, parent_pdf=self.pdf, pages=[1], middle_json=self.middle)
        data["local_parse"] = {"command": ["mineru-kit", "parse", str(self.pdf)],
                               "model_source": "local", "returncode": 0, "input_origin": "parent_pdf"}
        path = self.directory / "source_manifest.json"
        return path, write_manifest(path, data)

    def test_pdf_binding_requires_a_physical_page_range(self):
        result, output = self.run_parser("--parent-pdf", str(self.pdf))
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("--page-range", result.stderr)
        self.assertFalse((output / "pages.jsonl").exists())

    def test_same_size_page_from_another_pdf_is_rejected(self):
        other = self.directory / "other.pdf"
        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((40, 40), "Other report")
            document.save(other)
        result, output = self.run_parser("--parent-pdf", str(self.pdf), "--sub-pdf", str(other), "--page-range", "1")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("pdf", result.stderr.lower())
        self.assertFalse((output / "pages.jsonl").exists())

    def test_source_manifest_and_bytes_allow_pdf_binding(self):
        path, manifest = self.source_manifest_for_sample()
        result, output = self.run_parser("--source-manifest", str(path))
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads((output / "pages.jsonl").read_text())
        self.assertEqual(row["metadata"]["mineru_pdf_sha256"], manifest["parent_sha256"])

    def test_unattested_json_cannot_be_bound_to_a_pdf(self):
        result, output = self.run_parser("--parent-pdf", str(self.pdf), "--page-range", "1")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("source-manifest", result.stderr)
        self.assertFalse((output / "pages.jsonl").exists())

    def test_manifest_cannot_bind_more_parsed_pages_than_pdf_pages(self):
        payload = json.loads(self.middle.read_text())
        payload["pages"].append({"page_idx": 1, "blocks": []})
        self.middle.write_text(json.dumps(payload))
        from financial_report_rag.parsing.mineru_source import MineruSourceError
        with self.assertRaisesRegex(MineruSourceError, "page count"):
            build_manifest(sub_pdf=self.pdf, parent_pdf=self.pdf, pages=[1], middle_json=self.middle)

    def test_json_only_preview_still_works(self):
        result, output = self.run_parser()
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads((output / "pages.jsonl").read_text())
        self.assertNotIn("mineru_pdf_sha256", row["metadata"])

    def test_3x_json_requires_reparsing_with_4x(self):
        self.middle.write_text(json.dumps({
            "pdf_info": [{"page_idx": 0, "page_size": [595, 842], "para_blocks": []}],
        }))
        result, output = self.run_parser()
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("MinerU 4.x", result.stderr)
        self.assertFalse((output / "pages.jsonl").exists())
