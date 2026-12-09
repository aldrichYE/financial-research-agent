#!/usr/bin/env python
"""Build and verify a standalone financial graph beside an existing index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from financial_report_rag.graph.store import build_graph_store, verify_graph_store  # noqa: E402
from financial_report_rag.retrieval.index_identity import resolve_snapshot  # noqa: E402
from financial_report_rag.utils import read_jsonl  # noqa: E402


def _read_optional_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--kb-version")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    try:
        source = args.index_dir.expanduser().resolve(strict=True)
        target = args.output.expanduser()
        if target.is_symlink():
            raise ValueError("输出不得为符号链接")
        target = target.resolve()
        pinned = args.kb_version if (source / "current.json").is_file() else None
        directory, kb_root, snapshot_version = resolve_snapshot(source, pinned)
        if target.is_relative_to(kb_root or source):
            raise ValueError("输出必须位于源索引或受管知识库目录之外")
        if target.exists():
            raise FileExistsError(target)
        if snapshot_version and args.kb_version and snapshot_version != args.kb_version:
            raise ValueError("--kb-version 与选定快照不一致")

        manifest = _read_optional_json(directory / "index_manifest.json")
        version = args.kb_version or snapshot_version or manifest.get("kb_version_id") or "standalone"
        chunks = list(read_jsonl(directory / "chunks_meta.jsonl"))
        catalog = _read_optional_json(directory / "catalog.json")
        target.parent.mkdir(parents=True, exist_ok=True)

        start = perf_counter()
        counts = build_graph_store(target, kb_version_id=version, chunks=chunks, catalog=catalog)
        built = perf_counter()
        verify_graph_store(target, kb_version_id=version, chunks=chunks, catalog=catalog)
        summary = {"output": str(target), "kb_version_id": version, "counts": counts,
                   "build_seconds": round(built - start, 4), "verify_seconds": round(perf_counter() - built, 4)}
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(summary, ensure_ascii=False, indent=None if args.json else 2))


if __name__ == "__main__":
    main()
