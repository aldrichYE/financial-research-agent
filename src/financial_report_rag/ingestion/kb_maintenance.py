"""Conservative snapshot retirement and relocatable, verified local KB backups."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sqlite3
from uuid import uuid4

from .kb_lifecycle import (
    KBValidationError, KnowledgeBase, _FINAL, _active_documents, _fsync_dir,
    _managed_pointer, _manifest_files, _now, _read, _write,
    append_kb_history, verify_snapshot_consistency,
)
from ..evaluation.feedback_loop import FeedbackStore, load_run_trace
from ..governance.quality_gate import GateStore
from ..retrieval.bm25_store import BM25Store
from ..retrieval.index_identity import KB_VERSION_RE, _file_hash, index_identity_digest, read_index_identity, read_kb_history
from ..retrieval.snapshot_leases import active_snapshot_leases, lease_registry
from ..retrieval.vector_store import load_chunk_metadata, save_chunk_metadata


_BACKUP_SCHEMA = "financial.kb_backup.v1"
_JOB_ID = re.compile(r"[a-f0-9]{32}")
_PUBLISHED = {"publish", "rollback", "canary_promote"}
_TERMINAL_FEEDBACK = {"verified_regression", "wont_fix"}
_OPS = {"sessions_db": "sessions.sqlite", "ops_db": "ops.sqlite", "memory_db": "memory.sqlite", "feedback_dir": "feedback",
        "gates_dir": "gates", "sample_pool": "sample_pool.jsonl", "trace_dir": "traces"}


def _require_managed(kb):
    kb._check_root()
    pointer = _managed_pointer(kb.root)
    if not pointer or not KB_VERSION_RE.fullmatch(pointer.get("kb_version_id", "")):
        raise KBValidationError("需要已初始化的受管 KB")
    return pointer


def _tree_files(directory):
    if directory.is_symlink() or not directory.is_dir():
        raise KBValidationError(f"预期真实目录：{directory.name}")
    for base, directories, files in os.walk(directory, followlinks=False):
        for name in sorted(directories + files):
            path = Path(base) / name
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise KBValidationError(f"维护范围包含不支持的文件：{path.name}")
            if path.is_file():
                yield path


def _snapshot_dirs(root):
    snapshots = root / "snapshots"
    if snapshots.is_symlink() or not snapshots.is_dir():
        raise KBValidationError("快照目录缺失或非法")
    result = {}
    for path in sorted(snapshots.iterdir()):
        if not KB_VERSION_RE.fullmatch(path.name):
            continue
        if not path.is_dir() or path.is_symlink():
            raise KBValidationError(f"快照目录非法：{path.name}")
        manifest = path / "index_manifest.json"
        if manifest.is_symlink() or not manifest.is_file() or _read(manifest).get("kb_version_id") != path.name:
            raise KBValidationError(f"快照身份缺失或不符：{path.name}")
        result[path.name] = path
    return result


def _jobs(root):
    return {
        path.stem: _read(path)
        for path in (root / "jobs").glob("*.json")
        if _JOB_ID.fullmatch(path.stem) and not path.is_symlink()
    }


def _existing_path(root, value, name):
    return Path(value).expanduser().resolve() if value is not None else root / name


def _reference_paths(root, gate_store, feedback_store, sample_pool):
    gate_store = gate_store or GateStore(os.getenv("FINANCIAL_RAG_GATES_DIR") or root / "gates")
    feedback_store = feedback_store or FeedbackStore(os.getenv("FINANCIAL_RAG_FEEDBACK_DIR") or root / "feedback")
    sample_pool = _existing_path(root, sample_pool or os.getenv("FINANCIAL_RAG_SAMPLE_POOL"), "sample_pool.jsonl")
    return gate_store, feedback_store, sample_pool


def _references(root, reasons, gate_store, feedback_store, sample_pool):
    for gate in gate_store.list():
        if gate.get("decision") == "pass" and gate.get("kb_root") == str(root):
            for key in ("candidate_version_id", "baseline_version_id"):
                if version := gate.get(key):
                    reasons[version].add("gate")
    for item in feedback_store.list():
        if item.get("status") in _TERMINAL_FEEDBACK:
            continue
        version = item.get("kb_version_id")
        if not version:
            trace_path = item.get("trace_path")
            if not trace_path or not Path(trace_path).is_file():
                raise KBValidationError("未完结反馈的 Trace 无法读取，请修复引用后重试 GC")
            trace = load_run_trace(Path(trace_path), item.get("run_id"))
            if trace.get("kb_root") not in (None, str(root)):
                continue
            version = trace.get("kb_version_id")
        if version:
            reasons[version].add("feedback")
    if sample_pool.is_file():
        for line in sample_pool.read_text(encoding="utf-8").splitlines():
            if line.strip() and (version := json.loads(line).get("kb_version_id")):
                reasons[version].add("sample_pool")


def _recent_versions(history, existing, count):
    versions = list(dict.fromkeys(row["kb_version_id"] for row in reversed(history)
                                  if row.get("event") in _PUBLISHED and row.get("kb_version_id") in existing))
    return versions[:count]


def _protected_versions(kb, pointer, snapshots, retain_recent, protect_referenced, reference_paths):
    reasons = defaultdict(set)
    reasons[pointer["kb_version_id"]].add("current")
    rollout_path = kb.root / "rollout.json"
    if rollout_path.is_file() and (rollout := _read(rollout_path)).get("status") == "active":
        for key in ("stable_version_id", "canary_version_id"):
            reasons[rollout[key]].add("rollout")
    for version in _recent_versions(read_kb_history(kb.root), snapshots, retain_recent):
        reasons[version].add("recent")
    if protect_referenced:
        _references(kb.root, reasons, *reference_paths)
    for job in _jobs(kb.root).values():
        if job.get("status") not in _FINAL:
            for version in (job.get("base_version_id"), job.get("target_version_id")):
                if version in snapshots:
                    reasons[version].add("resumable_job")
    for version, path in snapshots.items():
        if _read(path / "index_manifest.json")["vector_store"].get("storage_mode") == "remote":
            reasons[version].add("remote_collection")
    for version, labels in reasons.items():
        if version not in snapshots and labels.intersection({"rollout", "current"}):
            raise KBValidationError(f"受保护快照缺失：{version}")
    return reasons


def _stage_candidates(root, orphan_after_seconds):
    jobs = _jobs(root)
    now = datetime.now(timezone.utc).timestamp()
    staging = root / "staging"
    if not staging.exists():
        return []
    if staging.is_symlink() or not staging.is_dir():
        raise KBValidationError("入库暂存目录非法")
    candidates = []
    for path in sorted(staging.iterdir()):
        if not _JOB_ID.fullmatch(path.name):
            continue
        job = jobs.get(path.name)
        if job and job.get("status") in _FINAL:
            candidates.append(path)
        elif job is None and now - path.stat().st_mtime >= orphan_after_seconds:
            receipt = root / "service_jobs" / path.name / "task.json"
            if not receipt.is_file() or _read(receipt).get("status") in _FINAL:
                candidates.append(path)
    return candidates


def _reclaim_plan(path):
    files = sorted(_tree_files(path))
    if path.parent.name == "snapshots":
        manifest = _read(path / "index_manifest.json")
        expected = set(manifest["artifact_sha256"]) | {"index_manifest.json", "qdrant/.lock"}
        if any(file.relative_to(path).as_posix() not in expected for file in files):
            raise KBValidationError(f"快照含未登记文件，未回收：{path.name}")
    return {"name": path.name, "kind": path.parent.name, "files": [
        {"path": file.relative_to(path).as_posix(), "size": file.stat().st_size} for file in files
    ]}


def _purge_retired(directory):
    recovered = 0
    if directory.is_symlink():
        raise KBValidationError("退役记录不可为符号链接")
    for plan in _read(directory / "plan.json")["candidates"]:
        kind, name = plan["kind"], plan["name"]
        pattern = {"snapshots": KB_VERSION_RE, "staging": _JOB_ID}.get(kind)
        if not pattern or not pattern.fullmatch(name):
            raise KBValidationError("退役记录含非法路径")
        retired = directory / kind / name
        if retired.resolve() != retired:
            raise KBValidationError("退役目录不可为符号链接")
        if not retired.is_dir():
            continue
        for item in plan["files"]:
            path = _safe_member(retired, item["path"])
            if path.exists():
                if path.stat().st_size != item["size"]:
                    raise KBValidationError(f"退役文件与回收计划不符：{path.name}")
                path.unlink()
                recovered += item["size"]
    return recovered


def _check_document_paths(root, snapshot):
    for row in _read(snapshot / "catalog.json").values():
        pdf = Path(row["stored_pdf"])
        if pdf.parent != root / "documents" or pdf.resolve() != pdf or pdf.is_symlink():
            raise KBValidationError("文档目录或原件引用越界")


def gc_snapshots(kb_root, *, retain_recent=3, dry_run=True, protect_referenced=True,
                 gate_store=None, feedback_store=None, sample_pool=None, pool=None,
                 orphan_after_seconds=86400):
    """Preview or retire only named, audited KB data without deleting directories."""
    if type(retain_recent) is not int or retain_recent < 0 or orphan_after_seconds < 0:
        raise ValueError("保留数量和暂存过期时间须为非负值")
    kb = KnowledgeBase(kb_root)
    _require_managed(kb)
    refs = _reference_paths(kb.root, gate_store, feedback_store, sample_pool)
    if dry_run:
        return _gc(kb, retain_recent, protect_referenced, refs, pool, orphan_after_seconds, dry_run=True)
    with kb._writer():
        return _gc(kb, retain_recent, protect_referenced, refs, pool, orphan_after_seconds, dry_run=False)


def _gc(kb, retain_recent, protect_referenced, refs, pool, orphan_after_seconds, *, dry_run):
    pointer = _require_managed(kb)
    root = kb.root
    snapshots = _snapshot_dirs(root)
    reasons = _protected_versions(kb, pointer, snapshots, retain_recent, protect_referenced, refs)
    plans = [_reclaim_plan(path) for version, path in snapshots.items() if version not in reasons]
    plans.extend(_reclaim_plan(path) for path in _stage_candidates(root, orphan_after_seconds))
    retired_root = root / ".gc_retired"
    if retired_root.is_symlink():
        raise KBValidationError("退役审计目录不可为符号链接")
    if not dry_run:
        # Verify currently accessible data before retirement, then repeat after.
        for version, path in snapshots.items():
            if version in reasons:
                _check_document_paths(root, path)
                if "remote_collection" not in reasons[version]:
                    verify_snapshot_consistency(path)
        retired_root.mkdir(exist_ok=True)

    retired = None
    with lease_registry(root, create=not dry_run) as registry:
        live, stale = active_snapshot_leases(registry)
        if pool is not None:
            live.update(pool.active_versions(root))
        for version in live:
            reasons[version].add("lease")
        plans = [plan for plan in plans if plan["kind"] != "snapshots" or plan["name"] not in live]
        if not dry_run:
            for path in stale:
                path.unlink(missing_ok=True)
            if plans:
                retired = retired_root / uuid4().hex
                for kind in ("snapshots", "staging"):
                    (retired / kind).mkdir(parents=True)
                _write(retired / "plan.json", {"candidates": plans})
                for plan in plans:
                    kind, name = plan["kind"], plan["name"]
                    os.replace(root / kind / name, retired / kind / name)
                    _fsync_dir(root / kind)
                    _fsync_dir(retired / kind)

    estimated = sum(file["size"] for plan in plans for file in plan["files"])
    reclaimed = 0
    if not dry_run:
        for version, labels in reasons.items():
            if version in snapshots:
                _check_document_paths(root, snapshots[version])
                if "remote_collection" not in labels:
                    verify_snapshot_consistency(snapshots[version])
        for directory in sorted(retired_root.iterdir()):
            if (_JOB_ID.fullmatch(directory.name) and (directory / "plan.json").is_file()
                    and not (directory / "purged.json").exists()):
                amount = _purge_retired(directory)
                _write(directory / "purged.json", {"reclaimed_bytes": amount})
                reclaimed += amount
        append_kb_history(root, {"event": "gc", "event_id": uuid4().hex,
                                "kb_version_id": pointer["kb_version_id"], "created_at": _now(),
                                "retirement_id": retired.name if retired else None, "reclaimed_bytes": reclaimed,
                                "retired_snapshots": [p["name"] for p in plans if p["kind"] == "snapshots"],
                                "retired_staging": [p["name"] for p in plans if p["kind"] == "staging"]})
    return {"status": "preview" if dry_run else "collected", "dry_run": dry_run,
            "protected": {key: sorted(labels) for key, labels in sorted(reasons.items()) if key in snapshots},
            "candidate_snapshots": [p["name"] for p in plans if p["kind"] == "snapshots"],
            "candidate_staging": [p["name"] for p in plans if p["kind"] == "staging"],
            "stale_leases": [path.name for path in stale], "estimated_bytes": estimated,
            "reclaimed_bytes": reclaimed}


def _safe_member(root, name):
    relative = PurePosixPath(name)
    if (not relative.parts or relative.is_absolute() or relative.as_posix() != name
            or ".." in relative.parts or "\\" in name):
        raise KBValidationError("维护清单含不合法文件路径")
    path = root.joinpath(*relative.parts)
    if path.resolve() != path or (path.exists() and not path.is_file()):
        raise KBValidationError(f"清单项不是独立常规文件：{name}")
    return path


def _new_target(path, source):
    path = Path(path).expanduser().absolute()
    if path.exists() or path.is_symlink() or not path.parent.is_dir():
        raise KBValidationError("目标须为已存在父目录下的全新独立路径")
    path = path.parent.resolve() / path.name
    if path.is_relative_to(source) or source.is_relative_to(path):
        raise KBValidationError("源目录与目标目录须相互独立")
    return path


def _staging_for(target):
    staging = target.with_name(f".{target.name}.partial-{uuid4().hex}")
    staging.mkdir(mode=0o700)
    return staging


def _sqlite_backup(source, target):
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, timeout=30)) as reader:
        with closing(sqlite3.connect(target)) as writer:
            reader.backup(writer)
            writer.execute("PRAGMA journal_mode=DELETE")
            if writer.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise KBValidationError(f"SQLite 热备一致性校验失败：{source.name}")


def _copy_file(source, target, *, sqlite=False):
    if source.is_symlink() or not source.is_file():
        raise KBValidationError(f"未找到独立常规文件：{source.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if sqlite:
        _sqlite_backup(source, target)
    else:
        shutil.copyfile(source, target)
    with target.open("rb") as handle:
        os.fsync(handle.fileno())


def _copy_tree(source, target, *, omit=(), hot_sqlite=False):
    if not source.exists():
        return
    for file in _tree_files(source):
        if file.name not in omit and not file.name.endswith(("-wal", "-shm", "-journal", ".tmp")):
            _copy_file(file, target / file.relative_to(source), sqlite=hot_sqlite and file.suffix == ".sqlite")


def _copy_jobs(kb, staging):
    jobs = _jobs(kb.root)
    for job_id, job in jobs.items():
        _copy_file(kb._job_path(job_id), staging / "jobs" / f"{job_id}.json")
        if job["status"] in _FINAL:
            continue
        _copy_tree(kb.root / "staging" / job_id, staging / "staging" / job_id)
        source = job.get("options", {}).get("pdf")
        if source:
            source = Path(source)
            if not (staging / "staging" / job_id / source.name).is_file():
                _copy_file(source, staging / "staging" / job_id / source.name)
        imported = job.get("options", {}).get("from_index")
        if imported:
            raise KBValidationError("未完成的外部索引导入不能作为独立备份")
    _copy_tree(kb.root / "service_jobs", staging / "service_jobs", omit=(".upload.part",))


def _copy_ops(root, staging, include_ops):
    archived = {}
    if not include_ops:
        return archived
    overrides = include_ops if isinstance(include_ops, Mapping) else {}
    if set(overrides) - set(_OPS):
        raise ValueError("未知运行数据备份项")
    for key, name in _OPS.items():
        selected = overrides.get(key)
        if key == "memory_db" and selected is None:
            selected = os.getenv("FINANCIAL_RAG_MEMORY_DB")
            if not selected and not (root / name).exists():
                restored = root / "ops" / name
                selected = restored if restored.is_file() else Path("work/service") / name
        source = _existing_path(root, selected, name)
        target = staging / "ops" / name
        if source.is_dir():
            if staging.is_relative_to(source):
                raise KBValidationError("运行数据目录不可包括备份目标")
            _copy_tree(source, target, omit=(".feedback.lock", ".receipts.lock"))
        elif source.is_file():
            _copy_file(source, target, sqlite=key.endswith("_db"))
            if key == "memory_db":
                target.chmod(0o600)
        if target.exists():
            archived[key] = str(source)
    return archived


def backup_kb(kb_root, backup_dir, *, include_ops=False):
    """Capture all retained snapshots and recoverable jobs with a file-by-file receipt."""
    kb = KnowledgeBase(kb_root)
    _require_managed(kb)
    target = _new_target(backup_dir, kb.root)
    with kb._writer():
        pointer = _require_managed(kb)
        kb._recover_publication(pointer)
        staging = _staging_for(target)
        snapshots = _snapshot_dirs(kb.root)
        for version, path in snapshots.items():
            if _read(path / "index_manifest.json")["vector_store"].get("storage_mode") == "remote":
                raise KBValidationError("本地备份不包含远端 Qdrant 集合")
            _check_document_paths(kb.root, path)
            verify_snapshot_consistency(path)
            _copy_tree(path, staging / "snapshots" / version, omit=(".lock",))
        for name in ("current.json", "catalog.json", "history.jsonl", "rollout.json"):
            if (kb.root / name).is_file():
                _copy_file(kb.root / name, staging / name)
        for name in ("documents", ".embedding_cache", ".parse_cache"):
            _copy_tree(kb.root / name, staging / name, hot_sqlite=name == ".embedding_cache")
        _copy_jobs(kb, staging)
        archived_ops = _copy_ops(kb.root, staging, include_ops)
        files = {path.relative_to(staging).as_posix(): _file_hash(path) for path in sorted(_tree_files(staging))}
        receipt = {"schema": _BACKUP_SCHEMA, "tool_version": "3.1", "source_root": str(kb.root),
                   "kb_version_id": pointer["kb_version_id"], "snapshot_ids": sorted(snapshots),
                   "created_at": _now(), "ops_sources": archived_ops, "files_sha256": files}
        _write(staging / "backup_manifest.json", receipt)
        _publish_directory(staging, target)
    return {"status": "backed_up", "path": str(target), "kb_version_id": pointer["kb_version_id"],
            "files": len(files), "snapshot_ids": receipt["snapshot_ids"], "ops": sorted(archived_ops),
            "manifest_sha256": _file_hash(target / "backup_manifest.json")}


def _publish_directory(staging, target):
    for directory, _, _ in os.walk(staging, topdown=False):
        _fsync_dir(directory)
    if target.exists() or target.is_symlink():
        raise KBValidationError("目标目录已存在")
    os.rename(staging, target)
    _fsync_dir(target.parent)


def _check_backup(directory):
    manifest = _read(_safe_member(directory, "backup_manifest.json"))
    if manifest.get("schema") != _BACKUP_SCHEMA or not isinstance(manifest.get("files_sha256"), dict):
        raise KBValidationError("备份 manifest 格式无效")
    expected = manifest["files_sha256"]
    actual = {path.relative_to(directory).as_posix() for path in _tree_files(directory)}
    if not expected or actual != set(expected) | {"backup_manifest.json"} or "backup_manifest.json" in expected:
        raise KBValidationError("备份清单与文件集合不一致")
    for filename, digest in expected.items():
        if _file_hash(_safe_member(directory, filename)) != digest:
            raise KBValidationError(f"备份文件 SHA-256 不一致：{filename}")
    return manifest


def _relocate(value, mappings):
    if isinstance(value, dict):
        return {key: _relocate(item, mappings) for key, item in value.items()}
    if isinstance(value, list):
        return [_relocate(item, mappings) for item in value]
    if isinstance(value, str):
        for source, target in mappings:
            if value == source or value.startswith(source + "/"):
                return target + value[len(source):]
    return value


def _rewrite_lines(path, mappings):
    if path.is_file():
        rows = [_relocate(json.loads(line), mappings) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _restore_paths(staging, target, receipt):
    previous = receipt["source_root"]
    mappings = [(source, str(target / "ops" / _OPS[key])) for key, source in receipt["ops_sources"].items()]
    mappings.sort(key=lambda pair: len(pair[0]), reverse=True)
    mappings.append((previous, str(target)))
    snapshots = _snapshot_dirs(staging)
    if sorted(snapshots) != receipt["snapshot_ids"]:
        raise KBValidationError("恢复快照集合与备份清单不一致")
    identities, old_hashes = {}, {}
    for version, path in snapshots.items():
        manifest_path = path / "index_manifest.json"
        old_hashes[version] = read_index_identity(path)["manifest_sha256"]
        manifest = _relocate(_read(manifest_path), mappings)
        if manifest["vector_store"].get("storage_mode") == "remote":
            raise KBValidationError("无法从本地备份恢复远端 Qdrant 集合")
        catalog_file = path / "catalog.json"
        catalog = _relocate(_read(catalog_file), mappings)
        chunks_path = path / "chunks_meta.jsonl"
        sparse_path = path / "bm25.pkl"
        old_sparse = BM25Store.load(sparse_path)
        chunks = load_chunk_metadata(chunks_path)
        if chunks != old_sparse.chunks:
            raise KBValidationError(f"备份 BM25 与块元数据不一致：{version}")
        chunks = _relocate(chunks, mappings)
        save_chunk_metadata(chunks, chunks_path)
        BM25Store(chunks, old_sparse.tokenized_corpus, old_sparse.tokenizer, old_sparse.include_source).save(sparse_path)
        _write(catalog_file, catalog)
        manifest["documents"] = _active_documents(catalog)
        manifest["artifact_sha256"] = _manifest_files(path, manifest["vector_store"])
        _write(manifest_path, manifest)
        verify_snapshot_consistency(path, relocated_documents=(target / "documents", staging / "documents"))
        identity = read_index_identity(path)
        final_identity = _relocate(identity, [(str(staging), str(target))])
        final_identity["identity_id"] = index_identity_digest(final_identity)
        identities[version] = final_identity
    pointer = _relocate(_read(staging / "current.json"), mappings)
    current = pointer["kb_version_id"]
    if current != receipt["kb_version_id"] or current not in identities:
        raise KBValidationError("当前指针与备份清单不一致")
    pointer.update(index_identity=identities[current], snapshot_dir=str(target / "snapshots" / current))
    _write(staging / "current.json", pointer)
    _write(staging / "catalog.json", _read(snapshots[current] / "catalog.json"))
    _rewrite_lines(staging / "history.jsonl", mappings)

    for job_id, old in _jobs(staging).items():
        job = _relocate(old, mappings)
        if old["status"] not in _FINAL and (source := old.get("options", {}).get("pdf")):
            filename = Path(source).name
            staged_pdf = Path("staging") / job_id / filename
            if not (staging / staged_pdf).is_file():
                raise KBValidationError(f"恢复任务缺少原 PDF：{job_id}")
            job["options"]["pdf"] = str(target / staged_pdf)
        _write(staging / "jobs" / f"{job_id}.json", job)
    rollout = staging / "rollout.json"
    if rollout.is_file():
        _write(rollout, _relocate(_read(rollout), mappings))
    for path in (staging / "service_jobs").glob("*/task.json"):
        _write(path, _relocate(_read(path), mappings))
    _restore_ops(staging, mappings, previous, target, old_hashes, identities)
    return current


def _restore_ops(staging, mappings, previous, target, old_hashes, identities):
    ops = staging / "ops"
    for name in ("feedback/feedback_log.jsonl", "feedback/regression_cases.jsonl", "sample_pool.jsonl"):
        _rewrite_lines(ops / name, mappings)
    for path in (ops / "traces").glob("*.json"):
        _write(path, _relocate(_read(path), mappings))
    for path in (ops / "traces").glob("*.jsonl"):
        _rewrite_lines(path, mappings)
    _restore_sqlite_records(ops / "sessions.sqlite", "turns", "turn_id", mappings)
    _restore_sqlite_records(ops / "sessions.sqlite", "pinned_findings", "finding_id", mappings)
    _restore_sqlite_records(ops / "ops.sqlite", "runs", "run_id", mappings)
    memory = ops / "memory.sqlite"
    if memory.is_file():
        memory.chmod(0o600)
    gates = GateStore(ops / "gates")
    key = gates.directory / ".receipt-key"
    if key.is_file():
        key.chmod(0o600)
    for row in gates.list():
        candidate, baseline = row.get("candidate_version_id"), row.get("baseline_version_id")
        if (row.get("kb_root") == previous and candidate in identities and baseline in identities
                and row.get("candidate_manifest_sha256") == old_hashes[candidate]
                and row.get("baseline_manifest_sha256") == old_hashes[baseline]):
            gates.save({**row, "kb_root": str(target), "candidate_manifest_sha256": identities[candidate]["manifest_sha256"],
                        "baseline_manifest_sha256": identities[baseline]["manifest_sha256"]})


def _restore_sqlite_records(db_path, table, row_id, mappings):
    if not db_path.is_file():
        return
    with closing(sqlite3.connect(db_path)) as db, db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
            return
        # SQL identifiers come from the fixed schema call sites above.
        for key, data in db.execute(f"SELECT {row_id}, record FROM {table}").fetchall():
            record = json.loads(data)
            relocated = _relocate(record, mappings)
            if relocated != record:
                db.execute(f"UPDATE {table} SET record=? WHERE {row_id}=?",
                           (json.dumps(relocated, ensure_ascii=False), key))


def restore_kb(backup_dir, target_root):
    """Verify the full inventory, then atomically publish an independently usable KB."""
    source = Path(backup_dir).expanduser().resolve(strict=True)
    target = _new_target(target_root, source)
    receipt = _check_backup(source)
    staging = _staging_for(target)
    for name, digest in sorted(receipt["files_sha256"].items()):
        file = _safe_member(staging, name)
        _copy_file(_safe_member(source, name), file)
        if _file_hash(file) != digest:
            raise KBValidationError(f"复制期间备份文件 SHA-256 变化：{name}")
    for name in ("documents", "jobs", "staging", "snapshots", ".embedding_cache", ".parse_cache"):
        (staging / name).mkdir(exist_ok=True)
    current = _restore_paths(staging, target, receipt)
    append_kb_history(staging, {"event": "restore", "event_id": uuid4().hex, "created_at": _now(),
                                "kb_version_id": current, "backup_manifest_sha256": _file_hash(source / "backup_manifest.json")})
    _publish_directory(staging, target)
    return {"status": "restored", "kb_root": str(target), "kb_version_id": current,
            "snapshot_ids": receipt["snapshot_ids"], "files": len(receipt["files_sha256"])}
