#!/usr/bin/env python
"""管理显式研究偏好与会话研究白板。"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from financial_report_rag.retrieval.index_identity import default_index_dir, resolve_snapshot  # noqa: E402
from financial_report_rag.service.context_mode import recap_session_findings  # noqa: E402
from financial_report_rag.service.memory_store import ProfileMemoryStore, SessionWorkingMemory, evaluate_findings  # noqa: E402
from financial_report_rag.service.session_store import SessionStore  # noqa: E402


def _json_object(value: str) -> dict:
    try:
        payload = json.loads(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("需要合法的 JSON 对象。") from exc
    if not isinstance(payload, dict):
        raise argparse.ArgumentTypeError("需要 JSON 对象。")
    return payload


def _iso_date(value: str) -> str:
    try:
        if date.fromisoformat(value).isoformat() == value:
            return value
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("日期必须为 YYYY-MM-DD。")


def _common_options(parser, *, subcommand=False) -> None:
    default = argparse.SUPPRESS if subcommand else None
    parser.add_argument("--session-db", type=Path, default=default, help="会话和研究白板 SQLite 路径。")
    parser.add_argument("--memory-db", type=Path, default=default, help="长期偏好 SQLite 路径。")
    parser.add_argument("--json", action="store_true", default=default, help="输出紧凑 JSON。")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    _common_options(parser)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("profile-get", "profile-set", "profile-forget",
                    "session-memory", "session-constraints", "session-clear", "session-recap"):
        action = commands.add_parser(command)
        _common_options(action, subcommand=True)
        action.add_argument("profile_id" if command.startswith("profile-") else "session_id")
        if command in {"profile-set", "session-constraints"}:
            action.add_argument("--data", type=_json_object, default={}, help="局部更新 JSON 对象，null 清除指定约束。")
        if command == "profile-set":
            action.add_argument("--watchlist-companies", nargs="*")
            action.add_argument("--default-statement-scope", choices=("consolidated", "parent"))
            action.add_argument("--default-display-unit", choices=("auto", "yuan", "yi_yuan"))
            action.add_argument("--default-metrics", nargs="*")
            action.add_argument("--explicit-notes", nargs="*")
        if command == "session-constraints":
            action.add_argument("--focus-companies", nargs="*")
            action.add_argument("--statement-scope", choices=("consolidated", "parent"))
            action.add_argument("--display-unit", choices=("auto", "yuan", "yi_yuan"))
            action.add_argument("--as-of-date", type=_iso_date)
        if command in {"session-memory", "session-recap"}:
            action.add_argument("--index-dir", type=Path, help="用于校验书签有效性的索引或受管 KB 目录。")
            action.add_argument("--kb-version", help="选择用于校验书签的已发布快照。")
            action.add_argument("--as-of-date", type=_iso_date)
    return parser, parser.parse_args(argv)


def _updates(args, names) -> dict:
    return {**args.data, **{key: getattr(args, key) for key in names if getattr(args, key) is not None}}


def _profile_command(args):
    profiles = ProfileMemoryStore(args.memory_db or os.getenv("FINANCIAL_RAG_MEMORY_DB")
                                  or ROOT / "work/service/memory.sqlite")
    if args.command == "profile-get":
        return profiles.get_profile(args.profile_id)
    if args.command == "profile-forget":
        return {"profile_id": args.profile_id, "forgotten": profiles.delete_profile(args.profile_id)}
    return profiles.upsert_profile(args.profile_id, _updates(args, ("watchlist_companies", "default_statement_scope",
                                                                   "default_display_unit", "default_metrics",
                                                                   "explicit_notes")))


def _session_command(args):
    sessions = SessionStore(args.session_db or os.getenv("FINANCIAL_RAG_SESSION_DB")
                            or ROOT / "work/service/sessions.sqlite")
    board = SessionWorkingMemory(sessions)
    if args.command == "session-clear":
        board.clear(args.session_id)
        return {"session_id": args.session_id, "cleared": True}
    if args.command == "session-constraints":
        updates = _updates(args, ("focus_companies", "statement_scope", "display_unit", "as_of_date"))
        return board.set_constraints(args.session_id, updates) if updates else board.get_constraints(args.session_id)

    memory = board.get(args.session_id)
    _, _, version = resolve_snapshot(args.index_dir or default_index_dir(ROOT), args.kb_version)
    cutoff = args.as_of_date or memory["session_constraints"].get("as_of_date")
    findings = memory["pinned_findings"]
    if args.command == "session-recap":
        return {"session_id": args.session_id, **recap_session_findings(findings, version, cutoff)}
    return {"session_id": args.session_id, "kb_version_id": version, "as_of_date": cutoff,
            "session_constraints": memory["session_constraints"],
            "pinned_findings": evaluate_findings(findings, version, cutoff)}


def main(argv=None) -> None:
    parser, args = parse_args(argv)
    try:
        result = _profile_command(args) if args.command.startswith("profile-") else _session_command(args)
    except KeyError:
        parser.error("会话不存在。")
    except (OSError, sqlite3.Error):
        parser.error("记忆存储暂不可用。")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=None if args.json else 2))


if __name__ == "__main__":
    main()
