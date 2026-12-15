"""Exercise the read-only MCP surface against local indexes and real stdio."""

from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from financial_report_rag.retrieval.bm25_store import BM25Store
from financial_report_rag.retrieval.index_identity import BM25_INDEX_SCHEMA
from financial_report_rag.service.mcp_server import FinancialRagMCPServer
from tests.test_broad_query_handling import COMPANY, ISSUERS, OVERVIEW, make_index
from tests.test_v40_m1_fact_layer import LOOKUP, report_pdf


ROOT = Path(__file__).resolve().parents[1]
URI = "financial-rag://kb/coverage"
TOOLS = {"list_kb_coverage", "get_report_evidence", "lookup_audited_facts",
         "query_financial_report", "diff_report_versions", "run_financial_analysis"}


def request(method, params=None, request_id=1):
    message = {"jsonrpc": "2.0", "method": method}
    if request_id is not None:
        message["id"] = request_id
    if params is not None:
        message["params"] = params
    return message


def make_plain_index(path):
    path.mkdir()
    with_mock_data = make_index(path)
    chunks = with_mock_data.metadata
    with_mock_data.close()
    for chunk in chunks:
        chunk["source"] = str(path / chunk["source"])
    (path / "chunks_meta.jsonl").write_text(
        "".join(json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks), encoding="utf-8")
    BM25Store.from_chunks(chunks, tokenizer="jieba").save(path / "bm25.pkl")
    tables = sum(chunk["has_table"] for chunk in chunks)
    manifest = {"schema": BM25_INDEX_SCHEMA, "status": "complete", "index_mode": "bm25",
                "chunk_count": len(chunks), "table_chunk_count": tables,
                "prose_chunk_count": len(chunks) - tables,
                "artifact_sha256": {name: sha256((path / name).read_bytes()).hexdigest()
                                    for name in ("chunks_meta.jsonl", "bm25.pkl")}}
    (path / "index_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return path


class ReadonlyMCPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory(prefix="financial-mcp-")
        cls.addClassCleanup(temp.cleanup)
        cls.path = Path(temp.name).resolve()
        cls.index = make_plain_index(cls.path / "index")
        kb = KnowledgeBase(cls.path / "kb")
        kb.init(vector_backend="bm25")
        original = kb.add(report_pdf(cls.path / "original.pdf", revenue="90", previous="80"),
                          filing_date="2025-03-25")
        assert original["status"] == "published", original
        corrected = kb.correct(report_pdf(cls.path / "restated.pdf", revenue="95", previous="80"),
                               supersedes_doc_id=original["doc_id"], filing_date="2025-06-01",
                               report_version="restated")
        assert corrected["status"] == "published", corrected
        cls.kb = kb
        cls.original, cls.corrected = original["kb_version_id"], corrected["kb_version_id"]

    def server(self, directory=None, **kwargs):
        options = {"client_factory": Mock(side_effect=AssertionError("Unexpected generation")), **kwargs}
        server = FinancialRagMCPServer(index_dir=directory or self.index, **options)
        self.addCleanup(server.close)
        return server

    def responses(self, server, *messages):
        source = StringIO("\n".join(item if isinstance(item, str) else json.dumps(item) for item in messages))
        stdout = StringIO()
        server.serve_stdio(source, stdout)
        return [json.loads(line) for line in stdout.getvalue().splitlines()]

    def rpc(self, server, method, params=None):
        response, = self.responses(server, request(method, params))
        self.assertEqual(response["id"], 1)
        return response

    def call(self, server, name, arguments=None, *, error=False):
        params = {"name": name, "arguments": arguments} if arguments is not None else {"name": name}
        result = self.rpc(server, "tools/call", params)["result"]
        self.assertIs(result["isError"], error, result)
        self.assertEqual(result["content"], [{"type": "text", "text": json.dumps(
            result["structuredContent"], ensure_ascii=False)}])
        return result["structuredContent"]

    def test_protocol_and_resources(self):
        server = self.server()
        for version, expected in [("2025-03-26", "2025-03-26"), ("2024-11-05", "2024-11-05"),
                                  ("2099-01-01", "2025-03-26")]:
            init = self.rpc(server, "initialize", {"protocolVersion": version})["result"]
            self.assertEqual(init["protocolVersion"], expected)
            self.assertEqual(init["serverInfo"], {"name": "financial-report-rag", "version": "1.0.0"})
            self.assertIn("只读", init["instructions"])
            self.assertEqual(init["capabilities"], {"tools": {"listChanged": False},
                             "resources": {"subscribe": False, "listChanged": False}})
        self.assertEqual(self.responses(server, request("notifications/initialized", request_id=None),
                                        request("unknown", request_id=None), request("tools/call", request_id=None),
                                        request("ping", request_id="hello")),
                         [{"jsonrpc": "2.0", "id": "hello", "result": {}}])
        resource, = self.rpc(server, "resources/list")["result"]["resources"]
        self.assertEqual((resource["uri"], resource["mimeType"]), (URI, "application/json"))
        content, = self.rpc(server, "resources/read", {"uri": URI})["result"]["contents"]
        self.assertEqual(content["uri"], URI)
        self.assertEqual(json.loads(content["text"]), self.call(server, "list_kb_coverage"))
        self.assertEqual(self.rpc(server, "resources/read", {"uri": "financial-rag://kb/unknown"})
                         ["error"]["code"], -32002)

    def test_protocol_errors_and_batch(self):
        server = self.server()
        responses = self.responses(
            server, "{bad json}", '{"jsonrpc":"2.0","id":NaN,"method":"ping"}',
            {"jsonrpc": "1.0", "id": 8, "method": "ping"}, {"jsonrpc": "2.0", "id": True, "method": "ping"},
            request("unknown"), request("tools/list", []), request("resources/read", {}),
            request("tools/call", {"name": "list_kb_coverage", "arguments": []}),
            request("initialize", {"protocolVersion": 2025}),
        )
        self.assertEqual([row["error"]["code"] for row in responses],
                         [-32700, -32700, -32600, -32600, -32601, -32602, -32602, -32602, -32602])
        self.assertIsNone(responses[0]["id"])
        self.assertIsNone(responses[3]["id"])
        batch, = self.responses(server, [request("ping", request_id=2), request("ping", request_id=None)])
        self.assertEqual(batch, [{"jsonrpc": "2.0", "id": 2, "result": {}}])

    def test_schema_and_strict_inputs(self):
        server = self.server()
        definitions = self.rpc(server, "tools/list")["result"]["tools"]
        self.assertEqual(len(definitions), len(TOOLS))
        self.assertEqual({row["name"] for row in definitions}, TOOLS)
        for row in definitions:
            self.assertEqual(row["annotations"], {"readOnlyHint": True, "destructiveHint": False,
                                                  "idempotentHint": True, "openWorldHint": False})
            self.assertIs(row["inputSchema"]["additionalProperties"], False)
            for key in row["inputSchema"]["properties"]:
                self.assertFalse(any(word in key for word in ("index_dir", "path", "file", "version_registry", "output")))
        for name, args in [
            ("get_report_evidence", {"index_dir": "/etc"}),
            ("get_report_evidence", {"version_registry": "/etc/passwd"}),
            ("get_report_evidence", {"kb_version": "../escape"}),
            ("get_report_evidence", {"question_type": "other"}),
            ("get_report_evidence", {"retrieval_mode": "other"}),
            ("get_report_evidence", {"graph_mode": "other"}),
            ("query_financial_report", {"question": True}),
            ("query_financial_report", {"agent_mode": "on"}),
            ("query_financial_report", {"max_agent_steps": True}),
            ("query_financial_report", {"max_agent_steps": 3}),
            ("query_financial_report", {"dry_run": "true"}),
            ("list_kb_coverage", {"as_of_date": "2025-02-30"}),
            ("list_kb_coverage", {"as_of_date": "20250325"}),
            ("list_kb_coverage", {"as_of_date": 1742860800}),
            ("diff_report_versions", {"from_version": "../escape"}),
            ("diff_report_versions", {"period_year": "2024"}),
        ]:
            with self.subTest(name=name, args=args):
                if name in {"get_report_evidence", "query_financial_report"}:
                    args = {"question": LOOKUP, **args}
                payload = self.call(server, name, args, error=True)
                self.assertEqual(payload["error"]["code"], "invalid_arguments")
                self.assertNotIn("/etc", json.dumps(payload))
        self.assertEqual(self.call(server, "add_document", error=True)["error"]["code"], "unknown_tool")

    def test_coverage_uses_registered_disclosure_dates_and_lists_versions(self):
        plain = self.server()
        coverage = self.call(plain, "list_kb_coverage")
        self.assertEqual(coverage["active_companies"], sorted(ISSUERS))
        self.assertEqual(coverage["report_years"], [2023, 2024])
        self.assertEqual(coverage["document_count"], 4)
        self.assertEqual(coverage["vector_backend"], "bm25")
        self.assertFalse(coverage["audited_facts_available"])
        self.assertEqual(self.call(plain, "list_kb_coverage", {"as_of_date": "2025-08-01"})
                         ["document_count"], 0)

        server = self.server(self.kb.root)
        coverage = self.call(server, "list_kb_coverage")
        self.assertEqual(coverage["kb_version_id"], self.corrected)
        self.assertEqual(coverage["active_companies"], [COMPANY])
        self.assertEqual(coverage["report_years"], [2024])
        self.assertEqual(coverage["document_count"], 1)
        self.assertTrue(coverage["audited_facts_available"])
        self.assertTrue(coverage["graph_available"])
        self.assertTrue({self.original, self.corrected} <= {v["kb_version_id"] for v in coverage["versions"]})
        old = self.call(server, "list_kb_coverage", {"kb_version": self.original, "as_of_date": "2025-03-24"})
        self.assertEqual(old["kb_version_id"], self.original)
        self.assertEqual(old["document_count"], 0)
        self.assertEqual(old["report_years"], [])
        restored = self.call(server, "list_kb_coverage", {"as_of_date": "2025-03-25"})
        self.assertEqual(restored["document_count"], 1)

    def test_evidence_for_fact_broad_clarification_and_future_year(self):
        prohibit = Mock(side_effect=AssertionError("Unexpected generation"))
        server = self.server(client_factory=prohibit, retrieval_mode="dense")
        with patch("financial_report_rag.retrieval.routed_retriever.RoutedRetriever.vector_search",
                   side_effect=AssertionError("Unexpected online retrieval")) as vectors:
            fact = self.call(server, "get_report_evidence", {"question": LOOKUP, "retrieval_mode": "hybrid"})
        prohibit.assert_not_called()
        vectors.assert_not_called()
        self.assertEqual(fact["retrieval_mode_actual"], "bm25")
        self.assertTrue(fact["run_id"])
        self.assertTrue(any("营业收入" in ev["text"] for ev in fact["evidences"]))
        self.assertTrue(all(ev["doc_id"] == "0-2024" and ev["pages"] for ev in fact["evidences"]))
        self.assertTrue(all(ref["source"] == "0-2024.pdf" for ref in fact["references"]))
        self.assertNotEqual(fact["status"], "answered")

        broad = self.call(server, "get_report_evidence", {"question": OVERVIEW})
        self.assertEqual(broad["broad_query"]["mode"], "broad_overview")
        self.assertTrue(broad["follow_up_suggestions"])
        self.assertTrue(broad["evidences"])
        clarifying = self.call(server, "get_report_evidence", {"question": "营收多少？"})
        self.assertEqual(clarifying["status"], "not_found")
        self.assertEqual(clarifying["coverage"]["code"], "clarification_required")
        self.assertTrue(clarifying["clarification"]["needed"])
        self.assertFalse(clarifying["evidences"])
        future = self.call(server, "get_report_evidence", {"question": "比亚迪2026年营业收入是多少？"})
        self.assertEqual(future["coverage"]["uncovered_years"], [2026])
        self.assertFalse(future["coverage"]["allow_context"])
        self.assertFalse(future["references"])

        managed = self.call(self.server(self.kb.root), "get_report_evidence", {
            "question": LOOKUP, "kb_version": self.original, "as_of_date": "2025-04-01"})
        self.assertEqual(managed["kb_version_id"], self.original)
        self.assertTrue(managed["evidences"])
        self.assertTrue(all(ref["pages"] for ref in managed["references"]))
        early = self.call(self.server(self.kb.root), "get_report_evidence", {
            "question": LOOKUP, "kb_version": self.original, "as_of_date": "2025-03-24"})
        self.assertEqual(early["coverage"]["code"], "no_effective_report_version")
        self.assertFalse(early["evidences"])

    def test_audited_facts_calculate_and_observe_as_of(self):
        prohibit = Mock(side_effect=AssertionError("Unexpected generation"))
        server = self.server(self.kb.root, client_factory=prohibit)
        query = "比亚迪2024年营业收入同比增长多少？"
        result = self.call(server, "lookup_audited_facts", {"question": query, "as_of_date": "2025-04-01"})
        self.assertTrue(result["supported"])
        self.assertEqual(result["status"], "answered")
        calc, = result["calculations"]
        self.assertEqual((calc["status"], calc["computed_value"], calc["result_unit"]), ("verified", "12.50", "%"))
        self.assertEqual({fact["value"] for fact in result["facts"]}, {"80", "90"})
        self.assertTrue(all(ref["pages"] == [1] for ref in result["references"]))
        current = self.call(server, "lookup_audited_facts", {"question": LOOKUP})
        self.assertEqual(current["facts"][0]["value"], "95")
        too_early = self.call(server, "lookup_audited_facts", {"question": LOOKUP, "as_of_date": "2025-03-24"})
        self.assertNotEqual(too_early["status"], "answered")
        self.assertFalse(too_early["references"])
        for target, question in [(server, OVERVIEW), (self.server(), LOOKUP)]:
            unsupported = self.call(target, "lookup_audited_facts", {"question": question})
            self.assertFalse(unsupported["supported"])
            self.assertIn("get_report_evidence", unsupported["hint"])
        prohibit.assert_not_called()

    def test_query_grounding_metadata_clarification_and_offline_only(self):
        def grounded_model(**overrides):
            def respond(messages, **kwargs):
                ref = next(int(block.split("]", 1)[0]) for block in messages[-1]["content"].split("[资料")[1:]
                           if "| 营业收入 | 120 |" in block)
                fact = {"company": COMPANY, "period": "2024年", "scope": "合并", "label": "营业收入",
                        "unit": "元", "ref": ref, "value": "120", "quote": "| 营业收入 | 120 |", **overrides}
                body = {"status": "answered", "facts": [fact], "analysis": [], "calculations": [], "missing": []}
                return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
                    message=SimpleNamespace(content=json.dumps(body, ensure_ascii=False)))])
            return SimpleNamespace(generate_response=respond)

        client_factory = Mock(return_value=grounded_model())
        server = self.server(client_factory=client_factory)
        answered = self.call(server, "query_financial_report", {"question": OVERVIEW})
        self.assertEqual(answered["facts"][0]["quote"], "| 营业收入 | 120 |")
        self.assertEqual(answered["references"][0]["pages"], [2])
        self.assertTrue(answered["context_references"])
        self.assertIn(answered["status"], {"answered", "partial"})
        self.assertEqual(answered["pipeline_trace_summary"]["generation_requests"], 1)
        for override in ({"company": "特斯拉"}, {"period": "2023年"}, {"unit": "万元"}, {"quote": "捏造的引文"}):
            with self.subTest(override=override):
                client_factory.return_value = grounded_model(**override)
                invalid = self.call(server, "query_financial_report", {"question": OVERVIEW})
                self.assertEqual(invalid["status"], "not_found")
                self.assertFalse(invalid["references"])
                self.assertFalse(invalid["facts"])

        client_factory.reset_mock()
        clarify = self.call(server, "query_financial_report", {"question": "看看财报", "agent_mode": "auto"})
        self.assertEqual(clarify["status"], "not_found")
        self.assertEqual(clarify["pipeline_trace_summary"]["retrieval_calls"], 0)
        self.assertTrue(clarify["clarification"]["needed"])
        offline = self.server(offline_only=True, client_factory=client_factory)
        dry = self.call(offline, "query_financial_report", {"question": OVERVIEW, "dry_run": False,
                                                          "retrieval_mode": "dense"})
        self.assertTrue(dry["offline_only_enforced"])
        self.assertEqual(dry["pipeline_trace_summary"]["generation_requests"], 0)
        self.assertEqual(dry["pipeline_trace_summary"]["embedding_requests"], 0)
        self.assertEqual(dry["retrieval_mode_actual"], "bm25")
        managed = self.call(self.server(self.kb.root, client_factory=client_factory),
                            "query_financial_report", {"question": LOOKUP, "kb_version": self.original})
        self.assertEqual(managed["status"], "answered")
        self.assertEqual(managed["kb_version_id"], self.original)
        self.assertEqual(managed["facts"][0]["value"], "90")
        self.assertEqual(managed["fact_layer"]["status"], "answered")
        self.assertNotIn(str(self.path), json.dumps(managed))
        client_factory.assert_not_called()

    def test_managed_snapshot_diff_and_restatement_scan(self):
        server = self.server(self.kb.root, offline_only=True)
        diff = self.call(server, "diff_report_versions", {"from_version": self.original,
                         "to_version": self.corrected, "company": "比亚迪", "period_year": 2024, "dry_run": False})
        self.assertEqual(diff["mode"], "snapshot_diff")
        self.assertEqual(diff["target_kb_version_id"], self.corrected)
        revenue, = [row for row in diff["diff_items"] if row["metric_code"] == "revenue"]
        self.assertEqual(revenue["delta_yuan"], "5")
        self.assertIsNone(diff["semantic_analysis"])
        scan = self.call(server, "diff_report_versions", {"kb_version": self.corrected, "from_version": self.original})
        self.assertEqual(scan["mode"], "restatement_scan")
        self.assertTrue(any(row["restatement_kind"] == "filing_restatement" for row in scan["diff_items"]))
        error = self.call(self.server(), "diff_report_versions", error=True)
        self.assertEqual(error["error"]["code"], "kb_unavailable")

    def test_root_is_pinned_and_pool_reuses_then_releases_the_same_snapshot(self):
        with patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": str(self.kb.root)}):
            with FinancialRagMCPServer(offline_only=True) as server:
                with patch.dict(os.environ, {"FINANCIAL_RAG_INDEX_DIR": str(self.index)}):
                    before = (self.kb.root / "current.json").read_bytes()
                    snapshot = self.kb.root / "snapshots" / self.corrected
                    store = (snapshot / "facts.sqlite").read_bytes()
                    for _ in range(2):
                        evidence = self.call(server, "get_report_evidence", {"question": LOOKUP})
                        self.assertEqual(evidence["kb_version_id"], self.corrected)
                    self.assertEqual(server.pool.stats()["hits"], 1)
                    self.assertEqual(server.pool.stats()["active_leases"], 0)
                    self.assertEqual((self.kb.root / "current.json").read_bytes(), before)
                    self.assertEqual((snapshot / "facts.sqlite").read_bytes(), store)
                    self.assertFalse(list((self.kb.root / ".active_leases").glob("*.json")))
            self.assertEqual(server.pool.stats()["cached_handles"], 0)

    def test_secrets_are_scrubbed_from_success_and_failures(self):
        secrets = {"DEEPSEEK_API_KEY": "deepseek-fixture-key", "DASHSCOPE_API_KEY": "dashscope-fixture-key",
                   "QDRANT_API_KEY": "qdrant-fixture-key", "FINANCIAL_RAG_API_TOKEN": "api-fixture-key"}
        sensitive = " ".join(secrets.values()) + " Bearer secret-token"
        server = self.server(client_factory=Mock(side_effect=RuntimeError(sensitive)))
        with patch.dict(os.environ, secrets):
            failure = self.call(server, "query_financial_report", {"question": OVERVIEW}, error=True)
            self.assertEqual(failure["error"]["code"], "answer_failed")
            with patch("financial_report_rag.service.mcp_server.read_index_identity",
                       side_effect=OSError(sensitive)):
                problem = self.rpc(server, "resources/read", {"uri": URI})
            self.assertIn("error", problem)
            with patch("financial_report_rag.service.mcp_server.read_index_identity",
                       return_value={"identity_id": sensitive}):
                success = self.call(server, "list_kb_coverage")
        for payload in (failure, problem, success):
            encoded = json.dumps(payload)
            for secret in (*secrets.values(), "secret-token", "Traceback"):
                self.assertNotIn(secret, encoded)
        self.assertIn("[REDACTED]", json.dumps(success))

    def test_stray_stdout_is_redirected_and_real_cli_uses_json_lines(self):
        server = self.server()
        stderr = StringIO()
        with patch("sys.stderr", stderr), patch("financial_report_rag.service.mcp_server.read_index_identity",
                side_effect=lambda *args, **kwargs: print("dependency initialization") or {"identity_id": "test"}):
            self.assertIn("result", self.rpc(server, "tools/call", {"name": "list_kb_coverage"}))
        self.assertIn("dependency initialization", stderr.getvalue())

        command = [sys.executable, str(ROOT / "scripts/service/run_mcp.py"),
                   "--index-dir", str(self.index), "--offline-only"]
        messages = [request("initialize", {"protocolVersion": "2025-03-26"}),
                    request("notifications/initialized", request_id=None), request("tools/list", request_id=2),
                    request("tools/call", {"name": "list_kb_coverage"}, 3),
                    request("tools/call", {"name": "get_report_evidence", "arguments": {"question": LOOKUP}}, 4)]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, encoding="utf-8", cwd=ROOT) as process:
            stdout, stderr = process.communicate("".join(json.dumps(row) + "\n" for row in messages), timeout=30)
            self.assertEqual(process.returncode, 0, stderr)
        rows = [json.loads(line) for line in stdout.splitlines()]
        self.assertEqual([row["id"] for row in rows], [1, 2, 3, 4])
        self.assertTrue(all(row["jsonrpc"] == "2.0" and "result" in row for row in rows))
        self.assertTrue(rows[-1]["result"]["structuredContent"]["evidences"])
        check = subprocess.run([*command, "--self-check"], stdin=subprocess.DEVNULL, capture_output=True,
                               text=True, encoding="utf-8", cwd=ROOT, timeout=30)
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertTrue(json.loads(check.stdout)["ready"])


if __name__ == "__main__":
    unittest.main()
