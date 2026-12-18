"""Exercise the shipped CLI and fixture across the actual stdio boundary."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


def request(method, **params):
    return {"jsonrpc": "2.0", "method": method, "params": params}


class DemoProtocolTest(unittest.TestCase):
    def test_scoped_stdio(self):
        messages = [
            request("initialize", protocolVersion="2025-03-26", capabilities={},
                    clientInfo={"name": "offline-check", "version": "1"}),
            request("notifications/initialized"),
            request("tools/list"),
            request("tools/call", name="list_kb_coverage", arguments={}),
            request("tools/call", name="lookup_audited_facts",
                    arguments={"question": "比亚迪 2023 年合并营业成本是多少？", "as_of_date": "2025-03-24"}),
            request("tools/call", name="lookup_audited_facts",
                    arguments={"question": "上汽集团2025年合并投资活动产生的现金流量净额是多少？"}),
        ]
        for i, message in enumerate(messages):
            if i != 1:
                message["id"] = i
        run = subprocess.run(
            [sys.executable, "scripts/service/run_mcp.py", "--offline-only", "--index-dir", "demo/public_demo_kb"],
            cwd=ROOT, env=dict(os.environ, FINANCIAL_RAG_ALLOWED_COMPANIES="比亚迪", FINANCIAL_RAG_PUBLIC_DEMO_MODE="1"),
            input="".join(json.dumps(m) + "\n" for m in messages), capture_output=True,
            encoding="utf-8", timeout=45, check=True,
        )
        responses = [json.loads(line) for line in run.stdout.splitlines()]
        self.assertEqual([r["id"] for r in responses], [0, 2, 3, 4, 5])
        self.assertTrue(all(r["jsonrpc"] == "2.0" for r in responses))
        init, listing, coverage, lookup, denied = [r["result"] for r in responses]
        self.assertEqual(init["protocolVersion"], "2025-03-26")
        self.assertCountEqual([t["name"] for t in listing["tools"]], [
            "list_kb_coverage", "lookup_audited_facts", "get_report_evidence",
            "diff_report_versions", "query_financial_report", "run_financial_analysis"])
        for tool in listing["tools"]:
            self.assertEqual(tool["annotations"], dict(readOnlyHint=True, destructiveHint=False,
                                                       idempotentHint=True, openWorldHint=False))
        self.assertEqual(coverage["structuredContent"]["active_companies"], ["比亚迪股份有限公司"])
        self.assertFalse(lookup["isError"])
        fact, = lookup["structuredContent"]["facts"]
        self.assertEqual((fact["value"], fact["unit"]), ("480558350", "千元"))
        self.assertTrue(denied["isError"])
        self.assertEqual(denied["structuredContent"]["error"]["code"], "invalid_arguments")
        self.assertEqual(set(denied["structuredContent"]), {"error"})
        self.assertEqual(json.loads(denied["content"][0]["text"]), denied["structuredContent"])
