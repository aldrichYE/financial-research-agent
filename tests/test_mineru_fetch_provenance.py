"""Exercise MinerU receipts and local reuses with offline cloud responses."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pymupdf


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/data/fetch_mineru.py"
SPEC = importlib.util.spec_from_file_location("mineru_fetch_for_test", SCRIPT)
fetch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fetch)


class MineruFetchProvenanceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="mineru-fetch-provenance-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / "cache"
        self.pdf = self.write_pdf("original", 3)

    def write_pdf(self, name, pages):
        target = self.root / f"{name}.pdf"
        with pymupdf.open() as pdf:
            for index in range(pages):
                pdf.new_page().insert_text((40, 40), f"{name} physical page {index + 1}")
            pdf.save(target)
        return target

    def fetch_result(self, output, *args, pdf=None, fetched_pages=None):
        command = [str(SCRIPT), "--pdf", str(pdf or self.pdf), "--out-dir", str(output),
                   "--cache-dir", str(self.cache), *args]
        with patch("sys.argv", command), patch.object(fetch, "MineruApiClient") as client:
            if fetched_pages is None:
                client.side_effect = AssertionError("No upload should be attempted")
            else:
                result = self.root / "fake-cloud-middle.json"
                result.write_text(json.dumps({"pdf_info": [{"page_idx": i} for i in fetched_pages]}))
                client.return_value.submit_file.return_value = "fake-batch"
                client.return_value.wait.return_value = [SimpleNamespace(state="done", full_zip_url="mock")]
                client.return_value.download.return_value = result
            with redirect_stdout(io.StringIO()):
                fetch.main()
            if fetched_pages is not None:
                client.assert_called_once()

    def test_existing_output_without_receipt_is_rejected(self):
        output = self.root / "out"
        output.mkdir()
        previous = output / "middle.json"
        previous.write_text('{"pdf_info": [{"page_idx": 0}]}')
        with self.assertRaisesRegex(SystemExit, "receipt"):
            self.fetch_result(output)
        self.assertFalse((output / "api_receipt.json").exists())

    def test_verified_output_rejects_changed_pdf_range_or_language(self):
        output = self.root / "out"
        self.fetch_result(output, fetched_pages=range(3))
        receipt = output / "api_receipt.json"
        original_bytes = receipt.read_bytes()
        self.fetch_result(output)
        other = self.write_pdf("different", 3)
        for options, pdf in [([], other), (["--page-ranges", "1-2"], self.pdf),
                             (["--language", "en"], self.pdf), (["--model-version", "pipeline"], self.pdf)]:
            with self.subTest(options=options, pdf=pdf.name), self.assertRaisesRegex(SystemExit, "receipt"):
                self.fetch_result(output, *options, pdf=pdf)
        self.assertEqual(receipt.read_bytes(), original_bytes)

    def test_attested_output_rejects_changed_middle_json_bytes(self):
        output = self.root / "out"
        self.fetch_result(output, fetched_pages=range(3))
        with (output / "middle.json").open("a") as middle:
            middle.write("\n")
        with self.assertRaisesRegex(SystemExit, "middle JSON hash"):
            self.fetch_result(output)

    def test_shared_cache_reuses_verified_bytes_and_rejects_legacy_receipt(self):
        first = self.root / "first"
        self.fetch_result(first, fetched_pages=range(3))
        second = self.root / "second"
        self.fetch_result(second)
        receipt = json.loads((second / "api_receipt.json").read_text())
        self.assertTrue(receipt["cache_hit"])
        self.assertEqual((first / "middle.json").read_bytes(), (second / "middle.json").read_bytes())
        shared_receipt = next(self.cache.glob("*/receipt.json"))
        shared_receipt.write_text(json.dumps({"pdf_sha256": receipt["pdf_sha256"]}))
        with self.assertRaisesRegex(SystemExit, "receipt schema"):
            self.fetch_result(self.root / "third")

    def test_explicit_force_can_replace_unverified_output(self):
        output = self.root / "out"
        output.mkdir()
        (output / "middle.json").write_text("stale")
        self.fetch_result(output, "--force", fetched_pages=range(3))
        self.fetch_result(output)

    def test_merge_rejects_verified_base_from_another_pdf(self):
        base = self.root / "base"
        other = self.write_pdf("different", 3)
        self.fetch_result(base, "--extract-pages", "1-2", pdf=other, fetched_pages=range(2))
        with self.assertRaisesRegex(SystemExit, "receipt.*PDF"):
            self.fetch_result(self.root / "tail", "--extract-pages", "3-3", "--merge-into", str(base / "middle.json"))

    def test_verified_partials_merge_and_seed_a_full_shared_receipt(self):
        base = self.root / "base"
        tail = self.root / "tail"
        self.fetch_result(base, "--extract-pages", "1-2", fetched_pages=range(2))
        self.fetch_result(tail, "--extract-pages", "3-3", "--merge-into", str(base / "middle.json"),
                          fetched_pages=range(1))
        self.fetch_result(self.root / "full")
        receipt = json.loads((self.root / "full" / "api_receipt.json").read_text())
        self.assertEqual(receipt.get("physical_pages"), [1, 2, 3])
        self.assertTrue(receipt["cache_hit"])
        self.assertTrue((tail / "middle_merged.json.receipt.json").is_file())
