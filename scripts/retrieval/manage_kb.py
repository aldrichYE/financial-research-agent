#!/usr/bin/env python3
"""Manage a local financial report knowledge base and its immutable snapshots."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase  # noqa: E402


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
    for name in ("add", "correct"):
        child = command(name)
        child.add_argument("pdf", type=Path)
        child.add_argument("--filing-date", required=name == "correct")
        child.add_argument("--report-version", choices=("original", "restated", "revised", "corrected"),
                           default="restated" if name == "correct" else "original")
        child.add_argument("--version-rank", type=int)
        child.add_argument("--candidate-only", action="store_true")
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
    args = vars(parser.parse_args())
    kb = KnowledgeBase(args.pop("kb_root"))
    compact = args.pop("json")
    action = args.pop("command")
    try:
        result = getattr(kb, action)(**args)
    except (ValueError, OSError) as exc:
        result = {"status": "error", "error": str(exc)}
    print(json.dumps(result, ensure_ascii=False, indent=None if compact else 2))
    if isinstance(result, dict) and result.get("status") in {"error", "failed"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
