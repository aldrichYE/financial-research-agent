import unittest

from run import project_parts


class TestPhysicalPageProjection(unittest.TestCase):
    def test_thirteen_context_budget_boundaries(self):
        sample = {"chunk_id": "public", "segments": [
            {"page": 1, "text": "abc"}, {"page": 1, "text": "def"}, {"page": 2, "text": "ghi"},
        ]}
        for cap in range(13):
            with self.subTest(cap=cap):
                sent = "abc\ndef\nghi"[:cap]
                evidence = project_parts(sample, sent)
                self.assertEqual([entry["text"] for entry in evidence], [text for text in (sent[:7], sent[8:]) if text])
                self.assertEqual([entry["physical_page"] for entry in evidence], list(range(1, len(evidence) + 1)))
