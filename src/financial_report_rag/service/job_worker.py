"""Run one durable service job in the knowledge-base writer process."""

import argparse
from pathlib import Path
import re

from ..ingestion.kb_lifecycle import KnowledgeBase, _read, _write


_JOB_ID = re.compile(r"[0-9a-f]{32}")
SUCCESS = {"published", "noop_duplicate", "prepared"}


def receipt_path(root, job_id):
    if not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id):
        raise KeyError("job")
    return root / "service_jobs" / job_id / "task.json"


def engine_job(root, job_id):
    path = root / "jobs" / f"{job_id}.json"
    return _read(path) if path.is_file() else None


def execute_job(kb, job_id):
    receipt = receipt_path(kb.root, job_id)
    row = _read(receipt)
    if row["job_id"] != job_id or row["status"] not in {"queued", "pending"}:
        raise ValueError("job receipt is not pending")
    _write(receipt, {**row, "status": "pending"})
    operation = row["operation"]
    if operation == "rollback":
        options = row["options"]
        if type(kb) is KnowledgeBase:
            options = {**options, "event_id": job_id}
        result = kb.rollback(**options)
        result = {"status": "published", "kb_version_id": result["kb_version_id"]}
    elif engine_job(kb.root, job_id) is not None:
        result = kb.resume(job_id)
    elif operation in {"add", "add_batch", "correct", "deprecate"}:
        result = getattr(kb, operation)(**row["options"], job_id=job_id)
    else:
        raise ValueError("unsupported operation")
    _write(receipt, {**row, "status": result["status"], "kb_version_id": result.get("kb_version_id"),
                     "results": result.get("results"), "stats": result.get("stats"), "failed_phase": result.get("failed_phase"),
                     "doc_id": result.get("doc_id")})


def committed_version(root, row):
    """The atomically replaced pointer wins if a worker died after publishing."""
    path = root / "current.json"
    if not path.is_file():
        return None
    current = _read(path)
    if row["operation"] == "rollback":
        committed = current.get("event") == "rollback" and current.get("event_id") == row["job_id"]
    else:
        committed = current.get("job_id") == row["job_id"]
    return current["kb_version_id"] if committed else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb-root", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    args = parser.parse_args(argv)
    try:
        execute_job(KnowledgeBase(args.kb_root), args.job_id)
    except Exception:
        # The supervisor records a sanitized resumable failure.
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
