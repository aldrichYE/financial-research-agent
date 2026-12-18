"""Cache immutable retriever handles and close them only after the last lease."""
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from .. import access
from ..retrieval.index_identity import read_index_identity, resolve_snapshot
from ..retrieval.snapshot_leases import snapshot_lease
from ..retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig


@dataclass
class _Entry:
    ready: Future
    leases: int = 0


class RetrieverPool:
    def __init__(self, max_size=4, *, factory=RoutedRetriever, register_leases=True):
        if max_size < 1:
            raise ValueError("RetrieverPool requires a positive capacity")
        self.max_size = max_size
        self._factory = factory
        self._register_leases = register_leases
        self._entries = {}
        self._lru = OrderedDict()
        self._lock = Lock()
        self._hits = self._misses = 0
        self._closed = False

    @contextmanager
    def acquire(self, index_dir, kb_version=None, *, index_type="flat", bm25_path=None):
        resolved = resolve_snapshot(index_dir, kb_version)
        with snapshot_lease(*resolved, enabled=self._register_leases):
            with self._acquire(resolved, index_type, bm25_path) as handle:
                yield handle

    @contextmanager
    def _acquire(self, resolved, index_type, bm25_path):
        directory, root, version = resolved
        sparse = Path(bm25_path).expanduser().resolve() if bm25_path else directory / "bm25.pkl"
        key = (directory, version, index_type, sparse, access.companies())
        with self._lock:
            if self._closed:
                raise RuntimeError("RetrieverPool is closed")
            entry = self._entries.get(key)
            create = entry is None
            if create:
                self._misses += 1
                entry = self._entries[key] = _Entry(Future())
            else:
                self._hits += 1
            entry.leases += 1
            if not entry.ready.done() or entry.ready.exception() is None:
                self._lru[key] = None
                self._lru.move_to_end(key)
            evicted = []
            while len(self._lru) > self.max_size:
                old, _ = self._lru.popitem(last=False)
                if self._entries[old].leases == 0:
                    evicted.append(self._entries.pop(old))
        try:
            self._close(evicted)
            if create:
                try:
                    identity = read_index_identity(directory, index_type=index_type, bm25_path=sparse,
                                                   _resolved=(directory, root, version))
                    retriever = self._factory(RoutedRetrieverConfig(index_dir=str(directory), index_type=index_type,
                                                                     bm25_path=str(sparse)))
                except BaseException as exc:
                    entry.ready.set_exception(exc)
                    with self._lock:
                        self._lru.pop(key, None)
                else:
                    entry.ready.set_result((retriever, identity))
            retriever, identity = entry.ready.result()
            yield retriever, identity
        finally:
            release = []
            with self._lock:
                entry.leases -= 1
                if entry.leases == 0 and key not in self._lru:
                    release.append(self._entries.pop(key))
            self._close(release)

    @staticmethod
    def _close(entries):
        for entry in entries:
            if entry.ready.done() and entry.ready.exception() is None:
                entry.ready.result()[0].close()

    def stats(self):
        with self._lock:
            return {"hits": self._hits, "misses": self._misses,
                    "active_leases": sum(entry.leases for entry in self._entries.values()),
                    "cached_versions": [key[1] for key in self._lru],
                    "cached_handles": len(self._lru), "max_size": self.max_size}

    def active_versions(self, root):
        with self._lock:
            return {key[1] for key, entry in self._entries.items()
                    if key[1] and key[0].parent.parent == root and entry.leases}

    def close_all(self):
        with self._lock:
            self._closed = True
            self._lru.clear()
            idle = [self._entries.pop(key) for key, entry in list(self._entries.items()) if entry.leases == 0]
        self._close(idle)
