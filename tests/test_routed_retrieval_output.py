"""Offline tests for routed evaluation output paths and overwrite protection."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts" / "evaluation"), *sys.path]):
    import evaluate_routed_retrieval as evaluation


class RoutedRetrievalOutputTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.root = Path(directory).resolve()
        self.enterContext(patch.object(evaluation, "ROOT", self.root))

    def paths(self, *options):
        with patch.object(sys, "argv", ["evaluate_routed_retrieval.py", *options]):
            return evaluation.resolve_output_paths(evaluation.parse_args())

    def test_default_runs_have_separate_paired_outputs(self):
        report, details = self.paths()
        following_report, following_details = self.paths()
        self.assertEqual(report.parent, details.parent)
        self.assertEqual(following_report.parent, following_details.parent)
        self.assertNotEqual(report.parent, following_report.parent)
        self.assertEqual(report.parent.parent, self.root / "work" / "routed_retrieval")
        self.assertEqual((report.name, details.name), ("report.md", "details.json"))

    def test_explicit_relative_and_absolute_paths_are_preserved(self):
        explicit_details = self.root / "other" / "data.json"
        self.assertEqual(
            self.paths("--output", "custom/report.md", "--details-output", str(explicit_details)),
            (self.root / "custom" / "report.md", explicit_details),
        )
        self.assertFalse((self.root / "work").exists())
        report, details = self.paths("--details-output", str(explicit_details))
        self.assertEqual(details, explicit_details)
        self.assertEqual(report.parent.parent, self.root / "work" / "routed_retrieval")

    def test_existing_details_stop_cli_before_loading_evaluation_inputs(self):
        prior = self.root / "details.json"
        prior.write_text("previous details", encoding="utf-8")
        argv = ["evaluate_routed_retrieval.py", "--details-output", str(prior)]
        with patch.object(sys, "argv", argv), patch.object(evaluation.eval_base, "load_eval_samples") as load:
            with self.assertRaisesRegex(SystemExit, "输出路径已存在"):
                evaluation.main()
        load.assert_not_called()
        self.assertFalse((self.root / "work").exists())
        self.assertEqual(prior.read_text(encoding="utf-8"), "previous details")

    def test_same_path_and_late_collisions_do_not_overwrite(self):
        with self.assertRaisesRegex(ValueError, "不同的输出路径"):
            self.paths("--output", "result", "--details-output", str(self.root / "result"))
        report, details = self.paths()
        evaluation.write_new_output(report, "first report")
        evaluation.write_details(details, {}, {}, {})
        with self.assertRaises(FileExistsError):
            evaluation.write_new_output(report, "second report")
        with self.assertRaises(FileExistsError):
            evaluation.write_details(details, {}, {}, {"new": "route"})
        self.assertEqual(report.read_text(encoding="utf-8"), "first report")
        self.assertNotIn("new", details.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
