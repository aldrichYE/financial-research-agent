import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/evaluation/evaluate_document_relations.py"
spec = importlib.util.spec_from_file_location("f01_evaluation", SCRIPT)
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


class PortableProtocolTests(unittest.TestCase):
    def test_freeze_checks_current_sources_and_selected_config_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            configs = Path(tmp)
            sources = [Path(module.__file__) for module in
                       (evaluation.model, evaluation.rules, evaluation.document_elements)]
            for name in ("development", "mineru"):
                source = configs / f"document_relation_f01_{name}.json"
                source.write_text("{}")
                sources.append(source)
            old_paths = {f"/previous/checkout/{p.name}": evaluation.file_hash(p) for p in sources}
            evaluation.verify_protocol_sources(old_paths, configs)
            old_paths[f"/previous/checkout/{sources[0].name}"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "Frozen source hash mismatch"):
                evaluation.verify_protocol_sources(old_paths, configs)

    def test_asset_override_preserves_hash_and_rejects_label_or_source_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            config = root / "config.json"
            config.write_text(json.dumps({"labels": [], "cases": [
                {"case_id": "public", "pdf_path": "/original/data.pdf", "pdf_sha256": "frozen"}
            ]}))
            opts = {"public": {"pdf_path": "elsewhere.pdf"}}
            result = evaluation.load_dataset(config, root, opts)
            self.assertEqual(result["cases"][0]["pdf_path"], str(root / "elsewhere.pdf"))
            self.assertEqual(result["cases"][0]["pdf_sha256"], "frozen")
            with self.assertRaisesRegex(ValueError, "only specify input paths"):
                evaluation.load_dataset(config, root, {"public": {"pdf_sha256": "forged"}})
            with self.assertRaisesRegex(ValueError, "unknown case"):
                evaluation.load_dataset(config, root, {"other": {}})
