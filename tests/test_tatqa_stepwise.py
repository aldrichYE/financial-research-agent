import importlib
import json
from pathlib import Path
import unittest

from financial_report_rag import tatqa_data, tatqa_evaluation as entry
from financial_report_rag.tatqa_data import file_hash

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = ROOT / "configs/tatqa/stepwise-prompt.txt"
RESPONSE = """| step | output |
| --- | --- |
| 1 | Multiple spans |
| 2 | North # South |
| 3 | N.A. |
| 4 | North # South |
| 5 | none |

The answer is: North # South #### and its corresponding scale is: none
"""


class StepwiseTests(unittest.TestCase):
    def setUp(self):
        self.stepwise = importlib.import_module("financial_report_rag.tatqa_stepwise")

    def test_gold_mutation_cannot_change_request_or_prediction(self):
        fields = ("answer", "derivation", "answer_type", "answer_from", "rel_paragraphs", "scale")
        original = {"uid": "q", "question": "Which regions?", **dict.fromkeys(fields, "secret1")}
        changed = {**original, **dict.fromkeys(fields, "secret2")}
        context = tatqa_data.DatasetContext.from_raw({
            "table": {"uid": "t", "table": [["Label", "", "2019"], ["North", "1,000", "(4.20)"]]},
            "paragraphs": [{"uid": "b", "order": 2, "text": "South"},
                           {"uid": "a", "order": 1, "text": "North"},
                           {"uid": "c", "order": 3, "text": ""}],
            "questions": [original],
        }, "dev")
        template = TEMPLATE_PATH.read_text(encoding="utf-8")
        first = tatqa_data.public_input(context, original)
        second = tatqa_data.public_input(context, changed)
        self.assertEqual(first, second)
        self.assertEqual(first["table"], context.table)
        self.assertEqual(first["paragraphs"], context.paragraphs)
        self.assertEqual(self.stepwise.messages(template, first), self.stepwise.messages(template, second))
        text = self.stepwise.messages(template, first)[0]["content"]
        self.assertNotIn("secret", text)
        self.assertNotIn("### Response", text)
        self.assertNotIn("{gold_", text)
        self.assertIn('["North", "1,000", "(4.20)"]', text)
        self.assertIn("North\n\nSouth", text)
        for case in (first, second):
            self.assertNotIn("answer_type", case)
            self.assertEqual(self.stepwise.parse_prediction(RESPONSE)["answer"], ["North", "South"])
            self.assertEqual(self.stepwise.parse_prediction(RESPONSE)["question_type"], "multiple spans")

    def test_extracts_only_reported_values_and_never_evaluates_equations(self):
        original = RESPONSE.replace("Multiple spans", "Arithmetic")
        response = original.replace("N.A.", 'raise_exception()').replace(
            "The answer is: North # South #### and its corresponding scale is: none",
            "The answer is: -2.50 #### and its corresponding scale is: percent",
        )
        prediction = self.stepwise.parse_prediction(response)
        self.assertEqual(prediction["answer"], ["-2.50"])
        self.assertEqual(prediction["scale"], "percent")
        self.assertEqual(prediction["steps"]["3"], "raise_exception()")
        # The summary line is the designated final answer, even when a row differs.
        self.assertEqual(prediction["steps"]["4"], "North # South")

    def test_missing_or_ambiguous_final_fields_are_format_failures(self):
        for response in (
            RESPONSE + RESPONSE,
            RESPONSE.replace("scale is: none", "scale is: unknown"),
            RESPONSE.replace("####", ""),
            RESPONSE.replace("| 1 | Multiple spans |", ""),
            RESPONSE.replace("North # South ####", "North ## South ####"),
        ):
            with self.subTest(response=response), self.assertRaises(ValueError):
                self.stepwise.parse_prediction(response)

    def test_truncated_output_is_preserved_but_not_scored_as_prediction(self):
        raw = {"choices": [{"message": {"content": RESPONSE}, "finish_reason": "length"}]}
        self.assertEqual(self.stepwise.interpret_response(raw)["status"], "truncated")
        self.assertNotIn("prediction", self.stepwise.interpret_response(raw))
        raw["choices"][0]["finish_reason"] = "stop"
        parsed = self.stepwise.interpret_response(raw)
        self.assertEqual(parsed["status"], "parsed")
        self.assertEqual(parsed["prediction"]["scale"], "")

    def test_score_refuses_unfrozen_or_tampered_predictions_before_loading_gold(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            generated = run_dir / "generation"
            generated.mkdir()
            path = generated / "predictions.json"
            path.write_text(json.dumps([{"status": "parsed", "prediction": {"answer": ["9"]}}]))
            (generated / "freeze.json").write_text(json.dumps({"predictions_sha256": file_hash(path)}))
            path.write_text("[]")
            with patch.object(entry, "load_split") as load:
                with self.assertRaisesRegex(ValueError, "predictions.*hash"):
                    entry.score(run_dir, Path("unused"))
                load.assert_not_called()

    def test_paired_final_answer_and_missing_steps_are_independent(self):
        text = RESPONSE.replace("| 2 | North # South |", "| 2 |   |")
        body = {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
        result = self.stepwise.interpret_response(body, method="stepwise")
        self.assertEqual(result["status"], "parsed")
        self.assertEqual(result["prediction"]["answer"], ["North", "South"])
        self.assertEqual(result["missing_steps"], [2])
        self.assertFalse(result["steps_complete"])
        self.assertNotIn("2", result["prediction"]["steps"])
        body["choices"][0]["message"]["content"] = text.replace("The answer is:", "Summary:")
        result = self.stepwise.interpret_response(body, method="stepwise")
        self.assertEqual(result["status"], "parse_error")
        self.assertEqual(result["missing_steps"], [2])

    def test_frozen_paired_dev10_replays_recorded_responses(self):
        import hashlib
        from tempfile import TemporaryDirectory

        if not (entry.DATA / "tatqa_dataset_dev.json").exists():
            self.skipTest("Install the pinned public Dev snapshot for the paired replay")
        if not entry.SCORER.exists():
            self.skipTest("Install the pinned official scorer for the paired replay")

        archive = entry.read(ROOT / "tests/fixtures/tatqa_paired_dev10_responses.json")
        with TemporaryDirectory() as tmp:
            run = Path(tmp) / "paired"
            entry.prepare(run, entry.DATA, paired=True)
            receipt, cases = entry.verified_inputs(run)
            self.assertEqual(receipt["inputs_sha256"], archive["inputs_sha256"])
            self.assertEqual(receipt["experiment_mode"], "paired")
            templates = {method: (run / filename).read_text(encoding="utf-8")
                         for method, filename in (("direct", "direct-prompt.txt"),
                                                  ("stepwise", "prompt.txt"))}
            golds = {q["uid"]: q for context in entry.load_split(entry.DATA, "dev")
                     for q in context.questions}
            metric = entry.official_scorer()
            predictions = []
            for (case, method), raw in zip(entry.request_plan(cases, True),
                                           archive["responses"], strict=True):
                with self.subTest(question=case["question_id"], method=method):
                    self.assertEqual((case["question_id"], method), (raw["question_id"], raw["method"]))
                    prompt = entry.messages(templates[method], case)[0]["content"]
                    self.assertEqual(hashlib.sha256(prompt.encode()).hexdigest(), raw["prompt_sha256"])
                    choice = {"finish_reason": raw["finish_reason"], "message": {"content": raw["content"]}}
                    result = entry.interpret_response({"choices": [choice]}, method=method)
                    self.assertEqual(result["status"], "parsed")
                    if method == "stepwise":
                        self.assertTrue(result["steps_complete"])
                    prediction = result["prediction"]
                    predictions.append(prediction)
                    scorer = metric()
                    scorer(golds[case["question_id"]], prediction["answer"], prediction["scale"])
                    self.assertEqual(list(scorer.get_overall_metric()[:3]), raw["official_scores"])

            # Canonical list of prediction objects in the original paired generation/predictions.json.
            serialized = json.dumps(predictions, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            self.assertEqual(hashlib.sha256(serialized.encode()).hexdigest(),
                             "dc66ea8d1ba76c2e0ffde91b76adb899aae9636bd84988d99a5917e05e574de3")

    def test_generation_public_api_in_a_fresh_interpreter(self):
        import subprocess
        import sys
        import textwrap

        # Other tests may have already imported retrieval. Check the first import in isolation.
        script = textwrap.dedent("""
            import sys
            from importlib import import_module
            import financial_report_rag.generation as package

            expected = {
                "ContextFormatConfig": "context_formatter", "format_contexts": "context_formatter",
                "OpenAIChatConfig": "llm_client", "OpenAIChatClient": "llm_client",
                "build_answer_messages": "prompt_builder",
            }
            assert set(package.__all__) == set(expected)
            assert set(expected.values()) | set(expected) <= set(dir(package))
            from financial_report_rag.generation import OpenAIChatClient
            assert not any(n.startswith("financial_report_rag.retrieval") for n in sys.modules)
            for module_name in expected.values():
                assert getattr(package, module_name) is import_module(f"{package.__name__}.{module_name}")
            from financial_report_rag.generation import *
            for name, module_name in expected.items():
                assert globals()[name] is getattr(getattr(package, module_name), name)
            assert not hasattr(package, "unknown_export")
        """)
        subprocess.run([sys.executable, "-B", "-c", script], cwd=ROOT / "src", check=True)

    def test_legacy_text_client_with_injected_transport(self):
        import httpx
        from financial_report_rag.generation import OpenAIChatClient, OpenAIChatConfig

        def completion(request):
            body = json.loads(request.content)
            self.assertEqual(body["messages"], [{"role": "user", "content": "Example"}])
            self.assertNotIn("response_format", body)
            return httpx.Response(200, json={"choices": [
                {"message": {"role": "assistant", "content": "  final answer  "}, "index": 0,
                 "finish_reason": "stop"}]})

        with httpx.Client(transport=httpx.MockTransport(completion)) as http:
            client = OpenAIChatClient(OpenAIChatConfig(api_key="offline", model="test",
                                      base_url="https://example.invalid/v1"), http_client=http)
            self.assertEqual(client.generate([{"role": "user", "content": "Example"}]), "final answer")

    def test_paired_direct_uses_same_final_parser(self):
        line = RESPONSE.splitlines()[-1]
        body = {"choices": [{"message": {"content": line}, "finish_reason": "stop"}]}
        result = self.stepwise.interpret_response(body, method="direct")
        self.assertEqual(result["prediction"], {"answer": ["North", "South"], "scale": ""})
        self.assertNotIn("steps_complete", result)


if __name__ == "__main__":
    unittest.main()
