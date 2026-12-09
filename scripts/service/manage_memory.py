#!/usr/bin/env python
"""管理长期研究记忆、偏好提议与会话研究白板。"""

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
from financial_report_rag.service.memory_store import (  # noqa: E402
    BOOKMARK_PROGRESS, ProfileMemoryStore, SessionWorkingMemory, evaluate_bookmark, evaluate_findings,
    resolve_bookmark_snapshot, restore_bookmark_to_session,
)
from financial_report_rag.service.session_store import SessionStore  # noqa: E402


_LIFECYCLE_COMMANDS = (
    "proposals-list", "proposal-create", "proposal-confirm", "proposal-reject", "memories-list",
    "memory-update", "memory-revoke", "memory-delete",
)


def _json_object(value: str) -> dict:
    try:
        payload = json.loads(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("需要合法的 JSON 对象。") from exc
    if not isinstance(payload, dict):
        raise argparse.ArgumentTypeError("需要 JSON 对象。")
    return payload


def _value_arg(value: str) -> str | list[str]:
    if not value.lstrip().startswith(("[", '"', "{")):
        return value
    try:
        decoded = json.loads(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("需要文本或合法的 JSON 文本列表。") from exc
    if isinstance(decoded, str) or isinstance(decoded, list):
        return decoded
    raise argparse.ArgumentTypeError("需要文本或 JSON 文本列表。")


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
    for command in _LIFECYCLE_COMMANDS:
        action = commands.add_parser(command)
        _common_options(action, subcommand=True)
        action.add_argument("profile_id")
        if command == "proposals-list":
            action.add_argument("--status", choices=("pending", "confirmed", "rejected", "revoked", "deleted"))
        if command == "memories-list":
            action.add_argument("--status", choices=("active", "revoked", "all"), default="active")
        if command == "proposal-create":
            action.add_argument("--memory-type", required=True)
            action.add_argument("--source-session-id")
            action.add_argument("--source-run-id")
            action.add_argument("--source-excerpt", default="")
        if command in {"proposal-create", "memory-update"}:
            action.add_argument("--value", required=True, type=_value_arg, help="文本或 JSON 文本列表。")
        if command in {"proposal-confirm", "proposal-reject"}:
            action.add_argument("proposal_id")
        if command.startswith("memory-"):
            action.add_argument("memory_id")
    for command in ("bookmark-create", "bookmark-list", "bookmark-get", "bookmark-update", "bookmark-delete",
                    "bookmark-restore"):
        action = commands.add_parser(command)
        _common_options(action, subcommand=True)
        action.add_argument("profile_id")
        if command not in {"bookmark-create", "bookmark-list"}:
            action.add_argument("bookmark_id")
        if command == "bookmark-restore":
            action.add_argument("target_session_id")
        if command in {"bookmark-create", "bookmark-list", "bookmark-get", "bookmark-restore"}:
            action.add_argument("--index-dir", type=Path)
            action.add_argument("--kb-version")
            action.add_argument("--as-of-date", type=_iso_date)
        if command in {"bookmark-create", "bookmark-update"}:
            action.add_argument("--data", type=_json_object, default={}, help="书签字段 JSON 对象。")
            action.add_argument("--title")
            action.add_argument("--user-notes")
        if command == "bookmark-create":
            action.add_argument("--original-query")
            action.add_argument("--standalone-query")
        if command in {"bookmark-create", "bookmark-list", "bookmark-update"}:
            action.add_argument("--progress-status", choices=BOOKMARK_PROGRESS)
    return parser, parser.parse_args(argv)


def _updates(args, names) -> dict:
    return {**args.data, **{key: getattr(args, key) for key in names if getattr(args, key) is not None}}


def _profile_command(args, profiles):
    if args.command == "profile-get":
        return profiles.get_profile(args.profile_id)
    if args.command == "profile-forget":
        return {"profile_id": args.profile_id, "forgotten": profiles.delete_profile(args.profile_id)}
    return profiles.upsert_profile(args.profile_id, _updates(args, ("watchlist_companies", "default_statement_scope",
                                                                   "default_display_unit", "default_metrics",
                                                                   "explicit_notes")))


def _lifecycle_command(args, profiles):
    profile_id = args.profile_id
    audit = {"actor": "cli", "method": "CLI", "path": f"manage_memory {args.command}"}
    if args.command == "proposals-list":
        return profiles.list_proposals(profile_id, status=args.status)
    if args.command == "memories-list":
        return profiles.list_memories(profile_id, status=args.status)
    if args.command == "proposal-create":
        return profiles.propose_memory(profile_id, memory_type=args.memory_type, value=args.value, source_kind="cli",
                                       source_session_id=args.source_session_id, source_run_id=args.source_run_id,
                                       source_excerpt=args.source_excerpt, audit_context={**audit, "status_code": 201})
    if args.command == "proposal-confirm":
        return profiles.confirm_proposal(profile_id, args.proposal_id, audit_context=audit)
    if args.command == "proposal-reject":
        return profiles.reject_proposal(profile_id, args.proposal_id, audit_context=audit)
    if args.command == "memory-update":
        return profiles.update_memory(profile_id, args.memory_id, value=args.value, audit_context=audit)
    if args.command == "memory-revoke":
        return profiles.revoke_memory(profile_id, args.memory_id, audit_context=audit)
    deleted = profiles.delete_memory(profile_id, args.memory_id, audit_context={**audit, "status_code": 204})
    return {"profile_id": profile_id, "memory_id": args.memory_id, "deleted": deleted}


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


def _bookmark_command(args, profiles):
    profile_id = args.profile_id
    audit = {"actor": "cli", "method": "CLI", "path": f"manage_memory {args.command}"}
    editable = ("title", "user_notes", "progress_status")
    if args.command == "bookmark-create":
        fields = _updates(args, (*editable, "original_query", "standalone_query", "as_of_date"))
        if args.kb_version or not fields.get("kb_version_id"):
            (_, _, version), _ = resolve_bookmark_snapshot(args.index_dir or default_index_dir(ROOT), args.kb_version)
            fields["kb_version_id"] = version
        fields.setdefault("title", None)
        fields.setdefault("original_query", None)
        try:
            return profiles.create_bookmark(profile_id, **fields, audit_context={**audit, "status_code": 201})
        except TypeError as exc:
            raise ValueError("不支持的书签字段。") from exc
    if args.command == "bookmark-update":
        fields = _updates(args, editable)
        if set(fields) - set(editable):
            raise ValueError("仅允许修改书签标题、备注与进度。")
        return profiles.update_bookmark(profile_id, args.bookmark_id, **fields, audit_context=audit)
    if args.command == "bookmark-delete":
        deleted = profiles.delete_bookmark(profile_id, args.bookmark_id, audit_context={**audit, "status_code": 204})
        return {"profile_id": profile_id, "bookmark_id": args.bookmark_id, "deleted": deleted}
    if args.command == "bookmark-list":
        bookmarks = profiles.list_bookmarks(profile_id, progress_status=args.progress_status)
        if not bookmarks:
            return []
    else:
        bookmark = profiles.get_bookmark(profile_id, args.bookmark_id)
    (_, _, version), catalog = resolve_bookmark_snapshot(args.index_dir or default_index_dir(ROOT), args.kb_version)
    current = {"current_kb_version_id": version, "current_as_of_date": args.as_of_date, "current_catalog": catalog}
    if args.command == "bookmark-list":
        return [evaluate_bookmark(row, **current) for row in bookmarks]
    if args.command == "bookmark-get":
        return evaluate_bookmark(bookmark, **current)
    sessions = SessionStore(args.session_db or os.getenv("FINANCIAL_RAG_SESSION_DB")
                            or ROOT / "work/service/sessions.sqlite")
    return restore_bookmark_to_session(
        profiles, SessionWorkingMemory(sessions), profile_id=profile_id, bookmark_id=args.bookmark_id,
        target_session_id=args.target_session_id, audit_context=audit, **current,
    )


def main(argv=None) -> None:
    parser, args = parse_args(argv)
    try:
        if args.command.startswith("session-"):
            result = _session_command(args)
        else:
            profiles = ProfileMemoryStore(args.memory_db or os.getenv("FINANCIAL_RAG_MEMORY_DB")
                                          or ROOT / "work/service/memory.sqlite")
            if args.command.startswith("bookmark-"):
                command = _bookmark_command
            else:
                command = _lifecycle_command if args.command in _LIFECYCLE_COMMANDS else _profile_command
            result = command(args, profiles)
    except KeyError as exc:
        if args.command.startswith("bookmark-"):
            parser.error("会话不存在。" if exc.args == ("session",) else "书签不存在。")
        parser.error("会话不存在。" if args.command.startswith("session-") else "提议或记忆不存在。")
    except (OSError, sqlite3.Error):
        parser.error("记忆存储暂不可用。")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=None if args.json else 2))


if __name__ == "__main__":
    main()
