"""Tests for two-stage anti-hallucination financial fact version & restatement diff."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from financial_report_rag.facts.version_diff import (
    diff_kb_snapshots,
    scan_snapshot_restatements,
)
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase
from financial_report_rag.service.api import create_app
from test_stage12_kb_lifecycle import BYD, CHANGAN
from test_v40_m1_fact_layer import report_pdf


ROOT = Path(__file__).resolve().parents[1]
RESTATEMENT_NOTE = "本年度营业收入重述主要系新收入准则追溯调整所致。"
CHANGAN_NOTE = "本年度营业收入重述主要系长安汽车会计政策变更所致。"


def _mock_diff_llm(*, quote: str = RESTATEMENT_NOTE, bad_ref: int | None = None,
                   extra_fake_diff_id: bool = False):
    model = Mock(config=SimpleNamespace(model="offline-diff-model"))

    def respond(messages, **options):
        user_text = "\n".join(msg["content"] for msg in messages)
        diff_ids = re.findall(r"diff_id=(\S+)", user_text)
        before, sep, _ = user_text.partition(quote)
        refs = re.findall(r"\[资料(\d+)\] source=", before) if sep else []
        ref = bad_ref if bad_ref is not None else (int(refs[-1]) if refs else 1)
        assessments = []
        for diff_id in diff_ids:
            assessments.append({
                "diff_id": diff_id,
                "cause_status": "disclosed",
                "explanation": "因新收入准则追溯调整导致营业收入重述增加。",
                "citations": [{"ref": ref, "quote": quote}],
            })
        if extra_fake_diff_id:
            assessments.append({
                "diff_id": "nonexistent|metric|2099|consolidated",
                "cause_status": "disclosed",
                "explanation": "编造的差异项。",
                "citations": [{"ref": ref, "quote": quote}],
            })
        payload = {
            "executive_summary": "本次版本比对发现营业收入发生重述变动。",
            "item_assessments": assessments,
        }
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=40, completion_tokens=25, total_tokens=65),
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(
                content=json.dumps(payload, ensure_ascii=False)))],
        )

    model.generate_response.side_effect = respond
    return model


class FactVersionDiffTests(unittest.TestCase):
    def _build_restatement_kb(self, tmp: Path):
        kb = KnowledgeBase(tmp / "kb")
        kb.init(vector_backend="bm25")
        orig_pdf = report_pdf(
            tmp / "byd_2024_orig.pdf", company=BYD, year=2024,
            revenue="90", previous="80", net="30",
            explanation="本年度营业收入增长主要系销量增加所致。",
        )
        r1 = kb.add(orig_pdf, filing_date="2025-03-25")
        v1 = r1["kb_version_id"]
        orig_doc_id = r1["doc_id"]

        restated_pdf = report_pdf(
            tmp / "byd_2024_restated.pdf", company=BYD, year=2024,
            revenue="95", previous="80", net="30",
            explanation=RESTATEMENT_NOTE,
        )
        r2 = kb.correct(
            restated_pdf, supersedes_doc_id=orig_doc_id,
            filing_date="2025-06-01", report_version="restated",
        )
        v2 = r2["kb_version_id"]
        return kb, v1, v2, orig_doc_id, r2["doc_id"]

    def test_snapshot_diff_detects_modified_unchanged_added_removed_and_candidate(self):
        with TemporaryDirectory() as directory:
            tmp = Path(directory)
            kb, v1, v2, orig_id, restated_id = self._build_restatement_kb(tmp)

            # 1) v1 -> v2: BYD 2024 revenue modified 90 -> 95 (+5, +5.56%), net_profit unchanged
            diff_v1_v2 = diff_kb_snapshots(kb.root, base_kb_version=v1, target_kb_version=v2, changed_only=False)
            self.assertEqual(diff_v1_v2["schema"], "financial.fact_version_diff.v1")
            self.assertEqual(diff_v1_v2["mode"], "snapshot_diff")
            self.assertEqual(diff_v1_v2["base_kb_version_id"], v1)
            self.assertEqual(diff_v1_v2["target_kb_version_id"], v2)
            self.assertEqual(diff_v1_v2["summary"]["modified"], 1)
            self.assertEqual(diff_v1_v2["summary"]["added"], 0)
            self.assertEqual(diff_v1_v2["summary"]["removed"], 0)
            self.assertGreater(diff_v1_v2["summary"]["unchanged"], 0)

            modified = [item for item in diff_v1_v2["diff_items"] if item["change_type"] == "modified"]
            self.assertEqual(len(modified), 1)
            rev = modified[0]
            self.assertEqual(rev["company"], BYD)
            self.assertEqual(rev["metric_code"], "revenue")
            self.assertEqual(rev["period_year"], 2024)
            self.assertEqual(rev["statement_scope"], "consolidated")
            self.assertEqual(rev["base"]["normalized_value_yuan"], "90")
            self.assertEqual(rev["base"]["doc_id"], orig_id)
            self.assertEqual(rev["base"]["report_version"], "original")
            self.assertEqual(rev["target"]["normalized_value_yuan"], "95")
            self.assertEqual(rev["target"]["doc_id"], restated_id)
            self.assertEqual(rev["target"]["report_version"], "restated")
            self.assertEqual(rev["delta_yuan"], "5")
            self.assertEqual(rev["pct_change"], "5.56")
            self.assertEqual(rev["pct_change_unit"], "%")
            self.assertEqual(rev["direction"], "increase")
            self.assertGreaterEqual(rev["base"]["physical_page"], 1)
            self.assertGreaterEqual(rev["target"]["physical_page"], 1)
            self.assertIn("90", rev["base"]["raw_row_quote"])
            self.assertIn("95", rev["target"]["raw_row_quote"])

            # changed_only=True filters out unchanged rows
            only_changed = diff_kb_snapshots(kb.root, base_kb_version=v1, target_kb_version=v2, changed_only=True)
            self.assertEqual(len(only_changed["diff_items"]), 1)

            # 2) Candidate-only addition: diff current v2 -> candidate v3 without promoting v3
            changan_pdf = report_pdf(
                tmp / "changan_2024.pdf", company=CHANGAN, year=2024,
                revenue="120", previous="110", explanation=CHANGAN_NOTE,
            )
            r3 = kb.add(changan_pdf, filing_date="2025-04-10", candidate_only=True)
            v3_cand = r3["kb_version_id"]
            diff_cand = diff_kb_snapshots(
                kb.root, base_kb_version=v2, target_kb_version=v3_cand,
                company=CHANGAN, metric_code="revenue",
            )
            self.assertEqual(diff_cand["summary"]["added"], 2)  # 2024 primary + 2023 comparative
            self.assertTrue(all(item["change_type"] == "added" for item in diff_cand["diff_items"]))

            # 3) Publish Changan, then deprecate -> diff shows removed items
            r3_pub = kb.add(
                report_pdf(tmp / "changan_2024_pub.pdf", company=CHANGAN, year=2024,
                           revenue="121", previous="110", explanation=CHANGAN_NOTE),
                filing_date="2025-04-11",
            )
            v3 = r3_pub["kb_version_id"]
            r4 = kb.deprecate(r3_pub["doc_id"], reason="测试停用")
            v4 = r4["kb_version_id"]
            diff_rem = diff_kb_snapshots(kb.root, base_kb_version=v3, target_kb_version=v4, company=CHANGAN)
            self.assertGreater(diff_rem["summary"]["removed"], 0)
            self.assertEqual(diff_rem["summary"]["added"], 0)
            self.assertEqual(diff_rem["summary"]["modified"], 0)

    def test_scan_snapshot_restatements_catches_filing_and_comparative_restatements(self):
        with TemporaryDirectory() as directory:
            tmp = Path(directory)
            kb = KnowledgeBase(tmp / "kb")
            kb.init(vector_backend="bm25")

            # 2023 annual report reports 2023 revenue = 100
            r2023 = kb.add(
                report_pdf(tmp / "byd_2023.pdf", company=BYD, year=2023, revenue="100", previous="90"),
                filing_date="2024-03-27",
            )
            # 2024 annual report comparative column restates 2023 revenue = 102
            r2024 = kb.add(
                report_pdf(tmp / "byd_2024.pdf", company=BYD, year=2024, revenue="130", previous="102"),
                filing_date="2025-03-25",
            )
            # 2024 restated filing updates 2024 revenue 130 -> 135
            r2024_re = kb.correct(
                report_pdf(tmp / "byd_2024_restated.pdf", company=BYD, year=2024,
                           revenue="135", previous="102", explanation=RESTATEMENT_NOTE),
                supersedes_doc_id=r2024["doc_id"],
                filing_date="2025-06-01",
                report_version="restated",
            )

            scan = scan_snapshot_restatements(kb.root, kb_version=r2024_re["kb_version_id"])
            self.assertEqual(scan["mode"], "restatement_scan")
            by_key = {(item["metric_code"], item["period_year"], item["restatement_kind"]): item
                      for item in scan["diff_items"]}

            self.assertIn(("revenue", 2024, "filing_restatement"), by_key)
            filing_item = by_key[("revenue", 2024, "filing_restatement")]
            self.assertEqual(filing_item["base"]["normalized_value_yuan"], "130")
            self.assertEqual(filing_item["target"]["normalized_value_yuan"], "135")
            self.assertEqual(filing_item["delta_yuan"], "5")

            self.assertIn(("revenue", 2023, "comparative_restatement"), by_key)
            comp_item = by_key[("revenue", 2023, "comparative_restatement")]
            self.assertEqual(comp_item["base"]["doc_id"], r2023["doc_id"])
            self.assertEqual(comp_item["base"]["normalized_value_yuan"], "100")
            self.assertEqual(comp_item["target"]["normalized_value_yuan"], "102")
            self.assertEqual(comp_item["delta_yuan"], "2")
            self.assertEqual(comp_item["pct_change"], "2.00")

    def test_zero_denominator_and_sign_flip_edge_cases(self):
        with TemporaryDirectory() as directory:
            tmp = Path(directory)
            kb = KnowledgeBase(tmp / "kb")
            kb.init(vector_backend="bm25")
            r1 = kb.add(
                report_pdf(tmp / "byd_zero.pdf", company=BYD, year=2024, revenue="0", net="-10"),
                filing_date="2025-03-25",
            )
            r2 = kb.correct(
                report_pdf(tmp / "byd_nonzero.pdf", company=BYD, year=2024, revenue="10", net="10"),
                supersedes_doc_id=r1["doc_id"], filing_date="2025-06-01", report_version="restated",
            )
            diff = diff_kb_snapshots(kb.root, base_kb_version=r1["kb_version_id"], target_kb_version=r2["kb_version_id"])
            by_metric = {item["metric_code"]: item for item in diff["diff_items"] if item["period_year"] == 2024}

            self.assertEqual(by_metric["revenue"]["delta_yuan"], "10")
            self.assertIsNone(by_metric["revenue"]["pct_change"])
            self.assertIn("0", by_metric["revenue"]["pct_change_unavailable_reason"])

            self.assertEqual(by_metric["net_profit"]["delta_yuan"], "20")
            self.assertEqual(by_metric["net_profit"]["direction"], "sign_flip")

    def test_caption_mismatch_and_short_company_alias_filter(self):
        from financial_report_rag.facts.version_diff import _compute_pair_diff

        base = {
            "observation_id": "o1", "doc_id": "d1", "source": "a.pdf", "report_version": "original",
            "version_rank": 1, "filing_date": "2025-03-25", "source_role": "primary_period",
            "metric_code": "revenue", "metric_label_raw": "营业收入", "raw_value": "100",
            "unit": "元", "currency": "CNY", "normalized_value_yuan": "100", "physical_page": 1,
            "chunk_id": "c1", "table_title": "合并利润表", "row_label": "营业收入",
            "col_index": 1, "col_header": "2024年度", "raw_row_quote": "| 营业收入 | 100 |",
            "verification_status": "verified",
        }
        target = {**base, "observation_id": "o2", "doc_id": "d2", "metric_label_raw": "营业总收入",
                  "raw_value": "105", "normalized_value_yuan": "105", "row_label": "营业总收入"}
        pair = _compute_pair_diff(
            company=BYD, metric_code="revenue", period_year=2024,
            statement_scope="consolidated", base=base, target=target,
        )
        self.assertEqual(pair["change_type"], "modified")
        self.assertTrue(pair["caption_mismatch"])
        self.assertIsNone(pair["delta_yuan"])
        self.assertIn("原始科目不一致", pair["delta_unavailable_reason"])

        with TemporaryDirectory() as directory:
            tmp = Path(directory)
            kb, v1, v2, _, _ = self._build_restatement_kb(tmp)
            short_alias = diff_kb_snapshots(kb.root, base_kb_version=v1, target_kb_version=v2, company="比亚迪")
            self.assertEqual(short_alias["filters"]["company"], BYD)
            self.assertEqual(short_alias["summary"]["modified"], 1)

    def test_stage2_anti_hallucination_short_circuit_dry_run_verify_and_reject(self):
        with TemporaryDirectory() as directory:
            tmp = Path(directory)
            kb, v1, v2, _, _ = self._build_restatement_kb(tmp)
            # Also add Changan with its own restatement note to prove cross-company isolation
            ch_r = kb.add(
                report_pdf(tmp / "changan.pdf", company=CHANGAN, year=2024,
                           revenue="200", previous="190", explanation=CHANGAN_NOTE),
                filing_date="2025-04-10",
            )
            v3 = ch_r["kb_version_id"]

            # 1) Zero changes -> short-circuit, zero LLM calls
            idle_llm = _mock_diff_llm()
            no_change = diff_kb_snapshots(
                kb.root, base_kb_version=v1, target_kb_version=v1,
                with_analysis=True, llm_client=idle_llm,
            )
            self.assertEqual(no_change["semantic_analysis"]["status"], "no_changes")
            self.assertEqual(no_change["semantic_analysis"]["generation_requests"], 0)
            idle_llm.generate_response.assert_not_called()

            # 2) Dry-run -> retrieves target evidence, zero LLM calls
            dry_llm = _mock_diff_llm()
            dry = diff_kb_snapshots(
                kb.root, base_kb_version=v1, target_kb_version=v3,
                company=BYD, with_analysis=True, dry_run=True, llm_client=dry_llm,
            )
            self.assertEqual(dry["semantic_analysis"]["status"], "dry_run")
            self.assertEqual(dry["semantic_analysis"]["generation_requests"], 0)
            self.assertGreater(len(dry["semantic_analysis"]["references"]), 0)
            # Cross-company isolation: only BYD documents in references
            self.assertTrue(all(ref["company"] == BYD for ref in dry["semantic_analysis"]["references"]))
            dry_llm.generate_response.assert_not_called()

            # 3) Grounded LLM response passes verbatim citation check; Stage 1 numbers immutable
            good_llm = _mock_diff_llm(quote=RESTATEMENT_NOTE)
            verified = diff_kb_snapshots(
                kb.root, base_kb_version=v1, target_kb_version=v3,
                company=BYD, with_analysis=True, llm_client=good_llm,
            )
            self.assertEqual(verified["semantic_analysis"]["status"], "verified")
            self.assertEqual(verified["semantic_analysis"]["generation_requests"], 1)
            self.assertEqual(len(verified["semantic_analysis"]["item_assessments"]), 1)
            item_a = verified["semantic_analysis"]["item_assessments"][0]
            self.assertEqual(item_a["cause_status"], "disclosed")
            self.assertEqual(len(item_a["verified_citations"]), 1)
            self.assertEqual(item_a["verified_citations"][0]["quote"], RESTATEMENT_NOTE)
            # Stage 1 deterministic diff stays exact
            self.assertEqual(verified["diff_items"][0]["delta_yuan"], "5")

            # 4) Hallucinated quote or unknown diff_id is deterministically rejected
            bad_llm = _mock_diff_llm(quote="这是模型编造的不存在于年报中的虚假原因。", extra_fake_diff_id=True)
            rejected = diff_kb_snapshots(
                kb.root, base_kb_version=v1, target_kb_version=v3,
                company=BYD, with_analysis=True, llm_client=bad_llm,
            )
            self.assertEqual(rejected["semantic_analysis"]["status"], "partial_rejected")
            self.assertEqual(len(rejected["semantic_analysis"]["item_assessments"]), 1)
            self.assertEqual(rejected["semantic_analysis"]["item_assessments"][0]["cause_status"], "unverified_rejected")
            self.assertEqual(rejected["semantic_analysis"]["item_assessments"][0]["verified_citations"], [])
            self.assertGreaterEqual(len(rejected["semantic_analysis"]["rejected_claims"]), 2)
            # Stage 1 numbers still 100% preserved
            self.assertEqual(rejected["diff_items"][0]["delta_yuan"], "5")

    def test_cli_api_and_streamlit_entrypoints(self):
        with TemporaryDirectory() as directory:
            tmp = Path(directory)
            kb, v1, v2, _, _ = self._build_restatement_kb(tmp)

            # 1) CLI: manage_kb.py diff (snapshot & restatements)
            env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
            cli_snap = subprocess.run(
                [sys.executable, "-B", str(ROOT / "scripts/retrieval/manage_kb.py"),
                 "--kb-root", str(kb.root), "diff",
                 "--base-version", v1, "--target-version", v2, "--json"],
                cwd=ROOT, env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(cli_snap.returncode, 0, cli_snap.stderr + cli_snap.stdout)
            cli_data = json.loads(cli_snap.stdout)
            self.assertEqual(cli_data["summary"]["modified"], 1)
            self.assertEqual(cli_data["diff_items"][0]["delta_yuan"], "5")

            cli_rest = subprocess.run(
                [sys.executable, "-B", str(ROOT / "scripts/retrieval/manage_kb.py"),
                 "--kb-root", str(kb.root), "diff", "--restatements", "--json"],
                cwd=ROOT, env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(cli_rest.returncode, 0, cli_rest.stderr + cli_rest.stdout)
            rest_data = json.loads(cli_rest.stdout)
            self.assertEqual(rest_data["mode"], "restatement_scan")
            self.assertEqual(rest_data["summary"]["modified"], 1)

            # 2) FastAPI: POST /v1/kb/diff
            token = "test-diff-token-12345"
            app = create_app(
                index_dir=kb.root,
                session_db=tmp / "sessions.sqlite",
                memory_db=tmp / "memory.sqlite",
                feedback_dir=tmp / "feedback",
                ops_db=tmp / "ops.sqlite",
                api_token=token,
                execution_mode="thread",
            )
            headers = {"Authorization": f"Bearer {token}", "X-Request-ID": "req-diff-001"}
            with TestClient(app) as client:
                unauth = client.post("/v1/kb/diff", json={"mode": "restatement_scan"})
                self.assertEqual(unauth.status_code, 401)

                resp = client.post(
                    "/v1/kb/diff", headers=headers,
                    json={"mode": "snapshot_diff", "base_kb_version": v1, "target_kb_version": v2,
                          "with_analysis": True, "dry_run": True},
                )
                self.assertEqual(resp.status_code, 200, resp.text)
                self.assertEqual(resp.headers["X-Request-ID"], "req-diff-001")
                body = resp.json()
                self.assertEqual(body["summary"]["modified"], 1)
                self.assertEqual(body["semantic_analysis"]["status"], "dry_run")

                bad = client.post(
                    "/v1/kb/diff", headers=headers,
                    json={"mode": "snapshot_diff", "base_kb_version": "kb_v9999_000000000000"},
                )
                self.assertEqual(bad.status_code, 422)

            # 3) Streamlit UI renders KB diff section cleanly
            prev = os.environ.get("FINANCIAL_RAG_INDEX_DIR")
            os.environ["FINANCIAL_RAG_INDEX_DIR"] = str(kb.root)
            try:
                at = AppTest.from_file(str(ROOT / "demo/app.py"), default_timeout=30)
                at.run()
                self.assertFalse(at.exception, at.exception)
                subheaders = [item.value for item in at.subheader]
                self.assertIn("版本与重述比对", subheaders)
            finally:
                if prev is None:
                    os.environ.pop("FINANCIAL_RAG_INDEX_DIR", None)
                else:
                    os.environ["FINANCIAL_RAG_INDEX_DIR"] = prev


if __name__ == "__main__":
    unittest.main()
