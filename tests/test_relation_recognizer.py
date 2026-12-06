import json
import unittest

from financial_report_rag.generation import relation_recognizer as model
from financial_report_rag.processing.document_relations import make_candidate


def cell(id_, column, text):
    return {"element_id": id_, "element_type": "TableCell", "document_id": "example",
            "physical_page": 2, "bbox": None, "reading_order": column + 1,
            "parent_id": None, "row_index": 0, "column_index": column, "row_span": 1, "column_span": 1,
            "flags": {}, "raw_text": text, "source_ref": {"pdf_path": "/local/not-for-prompt"}}


class ModelContractTest(unittest.TestCase):
    def setUp(self):
        a, b, c = cell("stable_a", 0, "指标（元）"), cell("stable_b", 1, "1,234.56"), cell("stable_c", 2, "7,890.12")
        self.elements = {row["element_id"]: row for row in (a, b, c)}
        first, second = make_candidate("row_label_of", a, b), make_candidate("row_label_of", a, c)
        self.candidates = {row["relation_id"]: row for row in (first, second)}
        self.requests = model.plan_requests(
            list(self.candidates.values()), self.elements, model="local-model",
            token_counter=lambda text: len(text),
        )

    def test_plan_uses_same_observations_and_output_allowance(self):
        a, b, joint = self.requests
        self.assertEqual([r["mode"] for r in self.requests], ["independent", "independent", "joint"])
        self.assertEqual(len({r["context_hash"] for r in self.requests}), 1)
        contexts = [json.loads(r["messages"][1]["content"])["observations"] for r in self.requests]
        self.assertEqual(contexts[0], contexts[2])
        self.assertEqual(contexts[1], contexts[2])
        self.assertEqual(a["max_tokens"] + b["max_tokens"], joint["max_tokens"])
        self.assertNotIn("/local/not-for-prompt", json.dumps(self.requests))

    def test_model_aliases_are_resolved_to_existing_stable_ids(self):
        request = self.requests[0]
        alias, ref = next(iter(request["candidate_aliases"].items()))
        candidate = self.candidates[ref]
        aliases = {key: shorthand for shorthand, key in request["evidence_aliases"].items()}
        evidence = [aliases[candidate[k]] for k in ("source_id", "target_id")]
        text = json.dumps({"decisions": [[alias, "positive", evidence, [], "grid_binding"]]})
        result, = model._parse_output(text, request, self.candidates)
        self.assertEqual(result["decision"], "positive")
        self.assertEqual(result["evidence_refs"], [candidate["source_id"], candidate["target_id"]])
        self.assertEqual(result["validation_status"], "proposed")

    def test_schema_failure_and_invalid_alias_do_not_become_unknown(self):
        request = self.requests[0]
        alias = next(iter(request["candidate_aliases"]))
        malformed = json.dumps({"decisions": [[alias, "unknown", [], "", "insufficient_evidence"]]})
        invented = json.dumps({"decisions": [[alias, "positive", ["e99"], [], "grid_binding"]]})
        for raw, error in ((malformed, "invalid_decision_fields"), (invented, "evidence_not_in_request")):
            row, = model._parse_output(raw, request, self.candidates)
            self.assertIsNone(row["decision"])
            self.assertEqual(row["technical_error"], error)


if __name__ == "__main__":
    unittest.main()
