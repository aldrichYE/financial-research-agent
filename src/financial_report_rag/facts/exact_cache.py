"""Process-local exact reuse of verified results from a pinned fact store."""

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from decimal import getcontext
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import stat
from threading import Lock


def fact_cache_enabled():
    return os.getenv("FINANCIAL_RAG_FACT_CACHE", "on").strip().lower() in {"on", "true", "1"}


def _json_bytes(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _stamp(path):
    try:
        info = Path(path).stat()
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _verified_stamp(path, digest):
    stamp = _stamp(path)
    if stamp is None or not isinstance(digest, str):
        return None
    try:
        with Path(path).open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != digest:
                return None
    except OSError:
        return None
    return stamp if _stamp(path) == stamp else None


def bind_external_registry(registry):
    """Pin the same registry content used to build the key and to execute SQL."""
    source = None
    try:
        if isinstance(registry, (str, Path)):
            source = "external_file"
            registry = json.loads(Path(registry).expanduser().read_text(encoding="utf-8"))
            if not isinstance(registry, dict):
                return None
        elif isinstance(registry, dict):
            source = "external_mapping"
            registry = deepcopy(registry)
        if registry is not None and not isinstance(registry, dict):
            return None
        digest = sha256(_json_bytes([source, registry])).hexdigest()
    except (ValueError, OSError, TypeError, RecursionError):
        return None
    return registry, digest, source


def fact_cache_key(identity, plan, catalog_bytes, registry_digest, namespace, *, planner_mode="rules"):
    """Bind exact structured slots and the authority that may sign their result."""
    if not (identity.get("is_managed_kb") and identity.get("kb_version_id")
            and identity.get("identity_id") and identity.get("recorded_artifacts_verified")):
        return None
    hashes = identity.get("artifact_sha256", {})
    if sha256(catalog_bytes).hexdigest() != hashes.get("catalog.json") or not hashes.get("facts.sqlite"):
        return None
    stamp = _stamp(identity["financial_facts_path"])
    if stamp is None:
        return None
    official_digest = None
    if plan.as_of_date is not None:
        from ..retrieval.report_governance import official_filing_registry_digest

        official_digest = official_filing_registry_digest()
    mode, session_id, profile_id = namespace
    if mode == "stateless":
        session_id, profile_id = None, None
    numeric = getcontext()
    arithmetic = (numeric.prec, numeric.rounding, numeric.Emin, numeric.Emax, numeric.capitals, numeric.clamp,
                  tuple(sorted((signal.__name__, enabled) for signal, enabled in numeric.traps.items())))
    return (identity["kb_version_id"], plan.as_of_date, mode, planner_mode, sha256(_json_bytes(plan.to_dict())).hexdigest(),
            identity["identity_id"], identity["snapshot_dir"], identity["financial_facts_path"],
            hashes["facts.sqlite"], stamp, registry_digest, official_digest,
            sha256(_json_bytes([session_id, profile_id])).hexdigest(), arithmetic)


@dataclass(frozen=True)
class _Entry:
    payload: bytes
    sources: tuple


class VerifiedFactCache:
    """Share signed fact data while leaving each request's execution and audit fresh."""

    def __init__(self, max_entries=256, max_entry_bytes=128 * 1024):
        if max_entries < 1 or max_entry_bytes < 1:
            raise ValueError("精确缓存上限须为正数")
        self._max_entries = max_entries
        self._max_entry_bytes = max_entry_bytes
        self._entries = OrderedDict()
        self._lock = Lock()

    def get(self, key):
        with self._lock:
            entry = self._entries.get(key)
        if entry is None:
            return None
        valid = all(_stamp(path) == stamp for path, stamp in entry.sources)
        with self._lock:
            if self._entries.get(key) is not entry:
                return None
            if not valid:
                self._entries.pop(key)
                return None
            self._entries.move_to_end(key)
        return json.loads(entry.payload)

    def put(self, key, result, identity, catalog):
        observations = result["observations_used"]
        if (result["status"] != "answered" or result["coverage_gaps"] or not observations
                or any(row["verification_status"] != "verified" for row in observations)
                or any(row["status"] != "verified" for row in result["calculations"])):
            return False
        payload = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        if len(payload) > self._max_entry_bytes:
            return False
        # Check PDF hashes on insertion and revalidate file fingerprints on
        # hits. A restored or replaced source cannot serve an old cache entry.
        registered = {(row["source"], catalog[row["doc_id"]].get("source_sha256")) for row in observations}
        facts = identity["financial_facts_path"]
        registered.add((facts, identity["artifact_sha256"]["facts.sqlite"]))
        sources = tuple((path, _verified_stamp(path, digest)) for path, digest in registered)
        if any(stamp is None for _, stamp in sources):
            return False
        with self._lock:
            self._entries[key] = _Entry(payload, sources)
            self._entries.move_to_end(key)
            if len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
        return True


FACT_CACHE = VerifiedFactCache()
