"""Public N1a controls from the original evidence-binding probe."""
import unittest

from binding import bind_citations


def check(page, sent, claimed_page, quote):
    packet = {
        "payload": {"evidence": [{"chunk_id": "c", "physical_page": 1, "text": sent}]},
        "trace": [{"chunk_id": "c", "physical_page": 1, "start": 0, "end": len(page), "sent_chars": len(sent)}],
    }
    raw = {"status": "answered", "gaps": [], "findings": [{
        "text": "公开控制", "citations": [{"chunk_id": "c", "physical_page": claimed_page, "quote": quote}],
    }]}
    rebound, audit = bind_citations(raw, packet, [page])
    return raw, rebound, audit[0]


class TestN1a(unittest.TestCase):
    def test_unique_span_restores_original_whitespace(self):
        raw, result, audit = check("合计\n120 万元。", "合计\n120 万元。", 1, "合计120万元")
        self.assertTrue(audit["bound"])
        self.assertEqual(result["findings"][0]["citations"][0]["quote"], "合计\n120 万元")
        self.assertEqual(raw["findings"][0]["citations"][0]["quote"], "合计120万元")

    def test_unbound_quote_keeps_model_response_and_reports_reason(self):
        controls = [
            ("收入120元。收入120元。", "收入120元。收入120元。", 1, "收入120元", "引用不唯一"),
            ("收入120元。", "收入120元。", 2, "收入120元", "页码不一致"),
            ("收到120元", "改成120元", 1, "120元", "发送跨度与页面原文不符"),
            ("合计120元尾部999元", "合计120元", 1, "999元", "引用未出现在发送跨度"),
        ]
        for page, sent, claimed_page, quote, reason in controls:
            with self.subTest(reason=reason):
                raw, result, audit = check(page, sent, claimed_page, quote)
                self.assertFalse(audit["bound"])
                self.assertEqual(audit["reason"], reason)
                self.assertEqual(result, raw)
