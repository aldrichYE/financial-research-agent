#!/usr/bin/env python3
"""Manage a local financial report knowledge base and its immutable snapshots."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from financial_report_rag.facts.version_diff import diff_kb_snapshots, scan_snapshot_restatements  # noqa: E402
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase  # noqa: E402
from financial_report_rag.ingestion.kb_maintenance import backup_kb, gc_snapshots, restore_kb  # noqa: E402
from financial_report_rag.evaluation.feedback_loop import FeedbackStore  # noqa: E402
from financial_report_rag.governance.quality_gate import GateStore  # noqa: E402


def _ops_paths(root, inputs):
    def choose(key, variable, relative, default):
        return inputs.get(key) or os.getenv(variable) or (root / relative if (root / relative).exists() else default)

    ops = Path(choose("ops_db", "FINANCIAL_RAG_OPS_DB", "ops/ops.sqlite", ROOT / "work/governance/ops.sqlite"))
    sessions = Path(choose("sessions_db", "FINANCIAL_RAG_SESSION_DB", "ops/sessions.sqlite", ROOT / "work/service/sessions.sqlite"))
    return {"ops_db": ops, "sessions_db": sessions,
            "memory_db": choose("memory_db", "FINANCIAL_RAG_MEMORY_DB", "ops/memory.sqlite",
                                ROOT / "work/service/memory.sqlite"),
            "feedback_dir": choose("feedback_dir", "FINANCIAL_RAG_FEEDBACK_DIR", "ops/feedback", ROOT / "work/feedback"),
            "gates_dir": choose("gates_dir", "FINANCIAL_RAG_GATES_DIR", "ops/gates", ops.parent / "gates"),
            "sample_pool": choose("sample_pool", "FINANCIAL_RAG_SAMPLE_POOL", "ops/sample_pool.jsonl",
                                  ops.parent / "sample_pool.jsonl"),
            "trace_dir": choose("trace_dir", "FINANCIAL_RAG_TRACE_DIR", "ops/traces", sessions.parent / "traces")}


def run_command(kb, action, args):
    if action == "gc":
        paths = _ops_paths(kb.root, args)
        return gc_snapshots(kb.root, retain_recent=args["retain_recent"], dry_run=args["dry_run"],
                            gate_store=GateStore(paths["gates_dir"]), feedback_store=FeedbackStore(paths["feedback_dir"]),
                            sample_pool=paths["sample_pool"])
    if action == "backup":
        return backup_kb(kb.root, args["backup_dir"], include_ops=_ops_paths(kb.root, args) if args["include_ops"] else False)
    if action == "restore":
        return restore_kb(args["backup_dir"], kb.root)
    if action == "diff":
        if args.pop("restatements"):
            return scan_snapshot_restatements(
                kb.root, kb_version=args["target_version"], as_of_date=args["as_of_date"],
                company=args["company"], metric_code=args["metric"],
                statement_scope=args["statement_scope"], period_year=args["period_year"],
                changed_only=not args["include_unchanged"], with_analysis=args["with_analysis"],
                dry_run=args["dry_run"],
            )
        if not args["base_version"]:
            raise ValueError("版本比对须指定 --base-version，或使用 --restatements 扫描单快照重述")
        return diff_kb_snapshots(
            kb.root, base_kb_version=args["base_version"], target_kb_version=args["target_version"],
            as_of_date=args["as_of_date"], company=args["company"], metric_code=args["metric"],
            statement_scope=args["statement_scope"], period_year=args["period_year"],
            changed_only=not args["include_unchanged"], with_analysis=args["with_analysis"],
            dry_run=args["dry_run"],
        )
    return getattr(kb, action)(**args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb-root", type=Path, required=True)
    parser.add_argument("--json", action="store_true", help="Output a compact JSON object")
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name):
        child = sub.add_parser(name)
        child.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
        return child

    init = command("init")
    init.add_argument("--from-index", type=Path)
    init.add_argument("--vector-backend", choices=("bm25", "faiss", "qdrant"))
    init.add_argument("--embedding", choices=("deterministic", "cloud"))
    init.add_argument("--qdrant-url")
    batch = command("add-batch")
    batch.set_defaults(command="add_batch")
    batch.add_argument("pdfs", type=Path, nargs="+")
    batch.add_argument("--manifest", type=Path)
    batch.add_argument("--skip-invalid", action="store_true")
    batch.add_argument("--candidate-only", action="store_true")
    for name in ("add", "correct"):
        child = command(name)
        child.add_argument("pdf", type=Path)
        child.add_argument("--filing-date", required=name == "correct")
        child.add_argument("--report-version", choices=("original", "restated", "revised", "corrected"),
                           default="restated" if name == "correct" else "original")
        child.add_argument("--version-rank", type=int)
        child.add_argument("--candidate-only", action="store_true")
        if name == "add":
            child.add_argument("--company-override")
            child.add_argument("--report-period-override")
            child.add_argument("--aliases-override", nargs="+")
        if name == "correct":
            child.add_argument("--supersedes-doc-id", required=True)
    deprecate = command("deprecate")
    deprecate.add_argument("doc_id")
    deprecate.add_argument("--reason", required=True)
    deprecate.add_argument("--candidate-only", action="store_true")
    command("resume").add_argument("job_id")
    command("rollback").add_argument("kb_version_id")
    command("status")
    command("versions")
    gc = command("gc")
    gc.add_argument("--dry-run", action="store_true")
    gc.add_argument("--retain-recent", type=int, default=3)
    backup = command("backup")
    backup.add_argument("backup_dir", type=Path)
    backup.add_argument("--include-ops", action="store_true")
    for child in (gc, backup):
        for option in ("ops-db", "feedback-dir", "gates-dir", "sample-pool"):
            child.add_argument(f"--{option}", type=Path)
    backup.add_argument("--sessions-db", type=Path)
    backup.add_argument("--memory-db", type=Path)
    backup.add_argument("--trace-dir", type=Path)
    command("restore").add_argument("backup_dir", type=Path)
    diff = command("diff")
    diff.add_argument("--base-version")
    diff.add_argument("--target-version")
    diff.add_argument("--restatements", action="store_true")
    diff.add_argument("--as-of-date")
    diff.add_argument("--company")
    diff.add_argument("--metric")
    diff.add_argument("--statement-scope", choices=("consolidated", "parent"))
    diff.add_argument("--period-year", type=int)
    diff.add_argument("--include-unchanged", action="store_true")
    diff.add_argument("--with-analysis", action="store_true")
    diff.add_argument("--dry-run", action="store_true")
    args = vars(parser.parse_args())
    kb = KnowledgeBase(args.pop("kb_root"))
    compact = args.pop("json")
    action = args.pop("command")
    try:
        # Some PDF parser dependencies emit diagnostics on stdout.
        with redirect_stdout(sys.stderr):
            result = run_command(kb, action, args)
    except (ValueError, OSError, sqlite3.Error) as exc:
        result = {"status": "error", "error": str(exc)}
    print(json.dumps(result, ensure_ascii=False, indent=None if compact else 2))
    if isinstance(result, dict) and result.get("status") in {"error", "failed"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
