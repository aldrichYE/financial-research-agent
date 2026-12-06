"""Cross-process leases for immutable, local KB snapshots."""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
import fcntl
from functools import wraps
import json
import os
from pathlib import Path
import re
import stat
from uuid import uuid4

from .index_identity import KB_VERSION_RE, resolve_snapshot


_HELD = ContextVar("managed_snapshot_leases", default=frozenset())
_MARKER = re.compile(r"([1-9][0-9]*)-[0-9a-zA-Z_-]+\.json")


@contextmanager
def lease_registry(root, *, create=True):
    registry = root / ".active_leases"
    if registry.is_symlink():
        raise ValueError("快照租约目录不可为符号链接")
    if not create and not (registry / ".registry.lock").is_file():
        yield registry if registry.is_dir() else None
        return
    if create:
        registry.mkdir(exist_ok=True)
    fd = os.open(registry / ".registry.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield registry


@contextmanager
def snapshot_lease(directory, root, version, *, enabled=True):
    """Register before opening a handle. Only metadata registration takes the shared lock."""
    key = (root, version)
    if not root or not enabled or key in _HELD.get():
        yield
        return
    label = f"{os.getpid()}-{uuid4().hex}.json"
    marker = None
    try:
        with lease_registry(root) as registry:
            if (not isinstance(version, str) or not KB_VERSION_RE.fullmatch(version)
                    or directory != root / "snapshots" / version or directory.resolve() != directory
                    or not (directory / "index_manifest.json").is_file()):
                raise ValueError(f"所选 KB 快照已不可用：{version}")
            path = registry / label
            marker = path.open("x", encoding="utf-8")
            # A live OS file lock survives long queries and process scheduling delays.
            # A non-cooperating receipt instead expires at its last advertised deadline.
            fcntl.flock(marker, fcntl.LOCK_EX)
            now = datetime.now(timezone.utc)
            marker.write(json.dumps({"kb_version_id": version, "pid": os.getpid(),
                                     "acquired_at": now.isoformat(),
                                     "expires_at": (now + timedelta(minutes=5)).isoformat()}))
            marker.flush()
        state = _HELD.set(_HELD.get() | {key})
        try:
            yield
        finally:
            _HELD.reset(state)
    finally:
        if marker is not None:
            try:
                path.unlink(missing_ok=True)
            finally:
                marker.close()


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def active_snapshot_leases(registry):
    """Return live versions and precisely identified stale receipts under the registry lock."""
    versions, stale = set(), []
    if registry is None:
        return versions, stale
    now = datetime.now(timezone.utc)
    for path in sorted(registry.iterdir()):
        match = _MARKER.fullmatch(path.name)
        if not match:
            continue
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:  # Release can finish outside the registry lock.
            continue
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise ValueError("快照租约不是常规文件")
        with os.fdopen(fd, encoding="utf-8") as receipt:
            try:
                row = json.load(receipt)
            except json.JSONDecodeError:
                if not _pid_alive(int(match[1])):
                    stale.append(path)
                    continue
                raise ValueError("快照租约登记未写完") from None
            pid, version = row["pid"], row["kb_version_id"]
            deadline = datetime.fromisoformat(row["expires_at"])
            if type(pid) is not int or pid != int(match[1]) or not KB_VERSION_RE.fullmatch(version):
                raise ValueError("快照租约登记不一致")
            try:
                fcntl.flock(receipt, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                versions.add(version)
            else:
                if not _pid_alive(pid) or deadline <= now:
                    stale.append(path)
                else:
                    versions.add(version)
    return versions, stale


def lease_managed_answer(answer):
    """Cover direct UI, benchmark and CLI reads as well as the pooled server path."""
    @wraps(answer)
    def guarded(*args, **kwargs):
        identity = kwargs.get("index_identity") or {}
        source = kwargs.get("index_dir")
        if identity.get("kb_root") and identity.get("kb_version_id"):
            root = Path(identity["kb_root"])
            version = identity["kb_version_id"]
            resolved = (root / "snapshots" / version, root, version)
        elif source is not None:
            resolved = resolve_snapshot(source, kwargs.get("kb_version"))
            if resolved[1] is not None:
                kwargs = {**kwargs, "index_dir": resolved[0], "kb_version": None}
        else:
            return answer(*args, **kwargs)
        with snapshot_lease(*resolved):
            return answer(*args, **kwargs)

    return guarded
