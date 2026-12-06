#!/usr/bin/env python3
"""Inspect operations, evaluate release candidates and control Canary rollout."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from financial_report_rag.evaluation.feedback_loop import FeedbackStore  # noqa: E402
from financial_report_rag.governance.runtime import OpsRuntime  # noqa: E402
from financial_report_rag.retrieval.index_identity import default_index_dir  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb-root", type=Path, default=default_index_dir(ROOT))
    parser.add_argument("--ops-db", type=Path)
    parser.add_argument("--feedback-dir", type=Path)
    parser.add_argument("--json", action="store_true")
    actions = parser.add_subparsers(dest="action", required=True)

    def command(name):
        child = actions.add_parser(name)
        child.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
        return child

    for name in ("summary", "alerts"):
        child = command(name)
        child.add_argument("--window-hours", type=float, default=24)
        child.add_argument("--kb-version-id")
    child = command("sample")
    child.add_argument("--window-hours", type=float, default=24)
    child.add_argument("--limit", type=int, default=50)
    child.add_argument("--normal-sample-rate", type=float, default=.1)
    child.add_argument("--latency-threshold-ms", type=float)
    child.add_argument("--export", action="store_true")
    child = command("gate")
    child.add_argument("candidate_version_id")
    child.add_argument("--baseline-version-id")
    child.add_argument("--eval", dest="eval_paths", type=Path, action="append")
    child.add_argument("--max-regression-count", type=int, default=0)
    command("rollout-status")
    child = command("rollout-start")
    child.add_argument("candidate_version_id")
    child.add_argument("--canary-percent", type=int, required=True)
    child.add_argument("--gate-id", required=True)
    child = command("rollout-evaluate")
    child.add_argument("--window-hours", type=float, default=24)
    child.add_argument("--auto-rollback", action="store_true")
    command("rollout-promote").add_argument("--reason", required=True)
    command("rollout-rollback").add_argument("--reason", required=True)

    args = vars(parser.parse_args())
    action, compact = args.pop("action"), args.pop("json")
    feedback_dir = args.pop("feedback_dir")
    try:
        ops = OpsRuntime(args.pop("kb_root"), ops_db=args.pop("ops_db"),
                         feedback=FeedbackStore(feedback_dir) if feedback_dir else None)
        callbacks = {"summary": ops.summary, "alerts": ops.summary, "sample": ops.samples, "gate": ops.gate,
                     "rollout-status": ops.rollout.status, "rollout-start": ops.rollout.start_canary,
                     "rollout-evaluate": ops.rollout.evaluate_canary_health,
                     "rollout-promote": ops.rollout.promote_canary, "rollout-rollback": ops.rollout.rollback_canary}
        result = callbacks[action](**args)
        if action == "alerts":
            result = {"slo": result["slo"], "by_kb_version": {key: row["slo"] for key, row in result["by_kb_version"].items()}}
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        print(json.dumps({"status": "error", "error_type": type(exc).__name__}, ensure_ascii=False))
        raise SystemExit(1) from None
    print(json.dumps(result, ensure_ascii=False, indent=None if compact else 2))
    if isinstance(result, dict) and result.get("decision") == "block":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
