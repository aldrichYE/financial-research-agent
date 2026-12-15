"""Publish recoverable, immutable financial report index snapshots."""
from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
from uuid import uuid4

import numpy as np
import pymupdf

from . import bm25_corpus, hybrid_index
from ..facts.fact_store import build_fact_store, verify_fact_store
from ..graph.store import GRAPH_MANIFEST_SCHEMA, GRAPH_STORE_NAME, build_graph_store, verify_graph_store
from ..retrieval.bm25_store import BM25Store, is_table_chunk
from ..retrieval.deterministic_vectors import DIMENSION, MODEL, DeterministicVectors
from ..retrieval.embeddings import CLOUD_BACKEND, CLOUD_MODEL, EmbeddingConfig, cloud_embedding_config, prepare_embedding_text
from ..retrieval.index_identity import (BM25_INDEX_SCHEMA, HYBRID_INDEX_SCHEMA, KB_VERSION_RE, _file_hash,
                                       hybrid_embedding_config, read_index_identity, read_kb_history, resolve_snapshot)
from ..retrieval.parent_document import ParentDocumentStore, parse_pages
from ..retrieval.report_governance import _metadata, _registry, index_version_metadata, resolve_document_versions
from ..retrieval.routed_retriever import retrieval_error_detail
from ..retrieval.vector_backends import build_vector_store, open_vector_store, qdrant_settings
from ..retrieval.vector_store import load_chunk_metadata, save_chunk_metadata


class KBValidationError(ValueError):
    """A knowledge-base rule rejected a mutation or snapshot."""


_PHASES = ("pending", "validating", "parsing", "embedding", "indexing", "verifying")
_FINAL = {"published", "noop_duplicate", "prepared"}
_PARSE_SIGNATURE = "bm25-corpus-v2-prose800-table1200"
_GOVERNANCE_FIELDS = ("report_version", "version_rank", "filing_date", "status", "supersedes_doc_id",
                      "deprecated_at", "deprecation_reason", "restatement_note")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(path, row):
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    with temp.open("x", encoding="utf-8") as output:
        json.dump(row, output, ensure_ascii=False, indent=2)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(temp, path)
    _fsync_dir(path.parent)


def _name(value):
    if not isinstance(value, str) or value in {"", ".", ".."} or Path(value).name != value or "\\" in value:
        raise KBValidationError("无效的文档或任务标识")
    return value


def _managed_pointer(root):
    path = root / "current.json"
    return _read(path) if path.is_file() else None


def append_kb_history(root, event):
    """Append one durable KB audit event while holding the KB writer lock."""
    if event["event_id"] in {row["event_id"] for row in read_kb_history(root)}:
        return
    with (root / "history.jsonl").open("a+b") as output:
        output.seek(0)
        data = output.read()
        if data and not data.endswith(b"\n"):
            output.truncate(data.rfind(b"\n") + 1)
        output.write((json.dumps(event, ensure_ascii=False) + "\n").encode())
        output.flush()
        os.fsync(output.fileno())
    _fsync_dir(root)


def _source_row(document):
    return {**document, "source": document["stored_pdf"]}


def _version_rows(catalog):
    return {key: {name: row[name] for name in _GOVERNANCE_FIELDS if name in row} for key, row in catalog.items()}


def _active_documents(catalog):
    return [_source_row(row) for row in catalog.values() if row["status"] == "active"]


def _dates_and_links(catalog):
    # Check the whole graph, including deprecated ancestors, before taking a
    # subset for online retrieval.
    for key, row in catalog.items():
        meta = _metadata(row, None)
        for old in meta["supersedes_doc_id"]:
            previous = catalog.get(old)
            if (previous is None or meta["version_rank"] <= previous["version_rank"]
                    or row["company"] != previous["company"] or row["report_period"] != previous["report_period"]
                    or not meta["filing_date"] or (previous["filing_date"] and meta["filing_date"] <= previous["filing_date"])):
                raise KBValidationError(f"财报更正需同公司同报告期，且披露日与版本排序递增：{key}")
    resolve_document_versions(list(catalog.values()), version_metadata={"documents": _version_rows(catalog)})


def _manifest_files(directory, spec):
    names = ["bm25.pkl", "catalog.json", "chunks_meta.jsonl"]
    if (directory / "facts.sqlite").is_file():
        names.append("facts.sqlite")
    if (directory / GRAPH_STORE_NAME).is_file():
        names.append(GRAPH_STORE_NAME)
    if spec["backend"] == "faiss":
        names.extend((spec["index_file"], "vector_chunk_ids.json"))
    elif spec["backend"] == "qdrant" and spec["storage_mode"] == "local":
        names.extend(str(path.relative_to(directory)) for path in sorted((directory / "qdrant").rglob("*"))
                     if path.is_file() and path.name != ".lock")
    return {name: _file_hash(directory / name) for name in names}


def verify_snapshot_consistency(snapshot_dir, *, relocated_documents=None):
    """Read all stores and require one closed evidence graph before publication."""
    directory = Path(snapshot_dir).resolve()
    identity = read_index_identity(directory)
    manifest = _read(directory / "index_manifest.json")
    catalog = _read(directory / "catalog.json")
    if not isinstance(catalog, dict) or any(row.get("doc_id") != key for key, row in catalog.items()):
        raise KBValidationError("文档台账 ID 不一致")
    _dates_and_links(catalog)
    active = {row["doc_id"]: row for row in _active_documents(catalog)}
    deprecated = sorted(set(catalog) - set(active))
    if (manifest["documents"] != list(active.values()) or manifest["deprecated_doc_ids"] != deprecated
            or manifest["version_metadata"] != {"documents": _version_rows(catalog)}):
        raise KBValidationError("快照文档登记、版本元数据或停用审计不一致")

    chunks = load_chunk_metadata(directory / "chunks_meta.jsonl")
    sparse = BM25Store.load(directory / "bm25.pkl")
    chunk_ids = [row.get("chunk_id") for row in chunks]
    if (sparse.chunks != chunks or len(chunks) != identity["chunk_count"]
            or len(set(chunk_ids)) != len(chunk_ids) or not all(isinstance(key, str) and key for key in chunk_ids)):
        raise KBValidationError("BM25 与块元数据的数量、顺序或内容不一致")
    table_count = sum(is_table_chunk(row) for row in chunks)
    if (table_count, len(chunks) - table_count) != (identity["table_chunk_count"], identity["prose_chunk_count"]):
        raise KBValidationError("正文与表格通道计数不一致")
    pages = {}
    for key, row in active.items():
        pdf = Path(row["stored_pdf"])
        _name(row.get("source_filename", pdf.name))
        if relocated_documents:
            final, staged = relocated_documents
            if pdf.parent != final:
                raise KBValidationError(f"恢复快照的原 PDF 路径越界：{key}")
            pdf = staged / pdf.name
        if pdf.name != f"{_name(key)}.pdf" or _file_hash(pdf) != row["source_sha256"]:
            raise KBValidationError(f"原 PDF 不存在或哈希错误：{key}")
        with pymupdf.open(pdf) as document:
            if not document.is_pdf:
                raise KBValidationError(f"原件不是 PDF：{key}")
            pages[key] = len(document)
    expected_links = set()
    covered = set()
    for row in chunks:
        key = row.get("doc_id")
        doc = active.get(key)
        physical = parse_pages(row.get("pages"))
        if (not doc or row.get("source") != doc["stored_pdf"] or row.get("source_file") != doc["stored_pdf"]
                or row.get("source_sha256") != doc["source_sha256"] or row.get("company") != doc["company"]
                or row.get("aliases", []) != doc.get("aliases", [])
                or row.get("report_period") != doc["report_period"] or not physical
                or min(physical) < 1 or max(physical) > pages[key]):
            raise KBValidationError(f"块与原 PDF 或物理页映射不闭合：{row.get('chunk_id')}")
        covered.add(key)
        expected_links.update((row["source"], page, row["chunk_id"]) for page in physical)
    parents = ParentDocumentStore(chunks, structured=True)
    actual_links = {(source, page, chunk["chunk_id"]) for source, by_page in parents.page_chunks.items()
                    for page, children in by_page.items() for chunk in children}
    if expected_links != actual_links or covered != set(active):
        raise KBValidationError("父子或活跃文档存在悬空映射")

    facts = None
    if identity.get("financial_facts_path"):
        facts = verify_fact_store(directory / "facts.sqlite", kb_version_id=manifest["kb_version_id"],
                                 chunks=chunks, catalog=catalog, relocated_documents=relocated_documents)
        if facts != manifest["financial_facts"]["counts"]:
            raise KBValidationError("财务事实计数与快照登记不匹配")
    graph = None
    if identity.get("financial_graph_path"):
        graph = verify_graph_store(directory / GRAPH_STORE_NAME, kb_version_id=manifest["kb_version_id"],
                                   chunks=chunks, catalog=catalog)
        if graph != manifest["financial_graph"]["counts"]:
            raise KBValidationError("财报知识图谱计数与快照登记不匹配")
    vector = manifest["vector_store"]["backend"]
    if vector != "bm25":
        with closing(open_vector_store(directory, manifest, chunks=chunks)) as store:
            if store.dimension != identity["dimension"]:
                raise KBValidationError("向量实际维度与快照登记不一致")
            store.verify_integrity(chunk_ids)
    return {"doc_count": len(covered), "chunk_count": len(chunks), "vector_backend": vector,
            **({"financial_facts": facts} if facts is not None else {}),
            **({"financial_graph": graph} if graph is not None else {})}


class KnowledgeBase:
    """The pointer is the commit record. Catalog and job files are recoverable projections."""

    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()

    def _check_root(self):
        if any((parent / "index_manifest.json").is_file() for parent in (self.root, *self.root.parents)):
            raise KBValidationError("受管 KB 须位于既有索引目录之外")

    @contextmanager
    def _writer(self):
        self._check_root()
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "kb.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for folder in ("documents", "jobs", "staging", "snapshots", ".parse_cache", ".embedding_cache"):
                (self.root / folder).mkdir(exist_ok=True)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _job_path(self, job_id):
        if not isinstance(job_id, str) or len(job_id) != 32 or any(c not in "0123456789abcdef" for c in job_id):
            raise KBValidationError("无效的 job_id")
        return self.root / "jobs" / f"{job_id}.json"

    def _persist(self, job, phase, **updates):
        if phase in _PHASES[1:] and job["status"] in _PHASES and job["status"] != phase:
            job["completed_phases"] = list(dict.fromkeys([*job["completed_phases"], job["status"]]))
        job.update(updates, status=phase, updated_at=_now())
        _write(self._job_path(job["job_id"]), job)

    def _protect_active_rollout(self):
        path = self.root / "rollout.json"
        if path.is_file():
            state = _read(path)
            current = _managed_pointer(self.root)
            if state.get("status") == "active" and current and current["kb_version_id"] == state["stable_version_id"]:
                raise KBValidationError("灰度期间仅允许准备候选，请先结束当前灰度再切换生效版本")

    def _submit(self, kind, *, job_id=None, **options):
        with self._writer():
            pointer = _managed_pointer(self.root)
            self._recover_publication(pointer)
            if (kind == "init") != (pointer is None):
                raise KBValidationError("KB 已存在或尚未初始化")
            current = pointer["kb_version_id"] if pointer else None
            seen = {path.name for path in (self.root / "snapshots").iterdir()}
            seen.update(row.get("kb_version_id", "") for row in read_kb_history(self.root))
            counter = max((int(version.split("_")[1][1:]) for version in seen
                           if KB_VERSION_RE.fullmatch(version)), default=0)
            job_id = job_id or uuid4().hex
            if self._job_path(job_id).exists():
                raise KBValidationError("入库任务已存在")
            job = {"job_id": job_id, "operation": kind, "base_version_id": current, "attempts": 0,
                   "target_version_id": f"kb_v{counter + 1:04d}_{job_id[:12]}", "options": options,
                   "created_at": _now(), "status": "pending", "completed_phases": []}
            self._persist(job, "pending")
            return self._execute(job)

    def init(self, *, from_index=None, vector_backend=None, embedding=None, qdrant_url=None):
        if embedding not in {None, "deterministic", "cloud"} or vector_backend not in {None, "bm25", "faiss", "qdrant"}:
            raise KBValidationError("无效的向量后端或 Embedding 配置")
        if qdrant_url is not None:
            if vector_backend != "qdrant":
                raise KBValidationError("--qdrant-url 需要后端 qdrant")
            qdrant_settings({"storage_mode": "remote", "url": qdrant_url})
        source = Path(from_index).expanduser().resolve() if from_index else None
        if source and (source == self.root or source.is_relative_to(self.root) or self.root.is_relative_to(source)):
            raise KBValidationError("受管 KB 目录与导入索引须相互独立")
        return self._submit("init", from_index=str(source) if source else None, vector_backend=vector_backend,
                            embedding=embedding, qdrant_url=qdrant_url)

    def upload_focus(self, session_id, version):
        """Only the uploading session can inherit a newly published single-document focus."""
        if not session_id or not version:
            return None
        pointer = _managed_pointer(self.root)
        if not pointer or pointer.get("kb_version_id") != version or not pointer.get("job_id"):
            return None
        path = self._job_path(pointer["job_id"])
        job = _read(path) if path.is_file() else {}
        if job.get("options", {}).get("session_id") != str(session_id):
            return None
        docs = [item["doc_id"] for item in job.get("results", []) if item["status"] == "parsed"]
        return docs[0] if len(docs) == 1 else None

    @staticmethod
    def validate_manifest(overrides, filenames):
        allowed = {"company_override", "report_period_override", "aliases_override", "filing_date"}
        if not isinstance(overrides, dict) or any(
                not isinstance(row, dict) or set(row) - allowed for row in overrides.values()):
            raise KBValidationError("manifest 须按 PDF 文件名提供元数据")
        if set(overrides) - set(filenames):
            raise KBValidationError("manifest 包含未上传的文件")

    def add_batch(self, pdfs, *, manifest=None, skip_invalid=False, job_id=None, candidate_only=False,
                  filing_date=None, session_id=None):
        paths = []
        for source in ([pdfs] if isinstance(pdfs, (Path, str)) else pdfs):
            path = Path(source).expanduser().resolve()
            if path.is_dir():
                paths.extend(sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"))
            else:
                paths.append(path)
        if not paths:
            raise KBValidationError("没有可入库的 PDF")
        overrides = _read(Path(manifest)) if isinstance(manifest, (Path, str)) else manifest
        overrides = {} if overrides is None else overrides
        self.validate_manifest(overrides, (p.name for p in paths))
        if any(len({p for p in paths if p.name == key}) > 1 for key in overrides):
            raise KBValidationError("同名文件无法唯一匹配 manifest")
        items = [{"pdf": str(p), "filing_date": filing_date, "report_version": "original",
                  "version_rank": None, **overrides.get(p.name, {})} for p in paths]
        return self._submit("add_batch", job_id=job_id, items=items, skip_invalid=skip_invalid, session_id=session_id,
                            candidate_only=candidate_only)

    def add(self, pdf, *, filing_date=None, report_version="original", version_rank=None, job_id=None,
            candidate_only=False, company_override=None, report_period_override=None, aliases_override=None):
        return self._submit("add", job_id=job_id, pdf=str(Path(pdf).expanduser().resolve()), filing_date=filing_date,
                            company_override=company_override, report_period_override=report_period_override,
                            aliases_override=aliases_override,
                            report_version=report_version, version_rank=version_rank, candidate_only=candidate_only)

    def correct(self, pdf, *, supersedes_doc_id, filing_date, report_version="restated", version_rank=None, job_id=None, candidate_only=False):
        if report_version not in {"restated", "corrected", "revised"} or not filing_date:
            raise KBValidationError("更正需登记 restated/revised/corrected 和披露日期")
        return self._submit("correct", job_id=job_id, pdf=str(Path(pdf).expanduser().resolve()), supersedes_doc_id=supersedes_doc_id,
                            filing_date=filing_date, report_version=report_version, version_rank=version_rank, candidate_only=candidate_only)

    def deprecate(self, doc_id, *, reason, job_id=None, candidate_only=False):
        if not reason.strip():
            raise KBValidationError("须填写停用原因")
        return self._submit("deprecate", job_id=job_id, doc_id=doc_id, reason=reason.strip(), candidate_only=candidate_only)

    def resume(self, job_id):
        with self._writer():
            pointer = _managed_pointer(self.root)
            self._recover_publication(pointer)
            job = _read(self._job_path(job_id))
            if job["status"] in _FINAL:
                return job
            current = pointer["kb_version_id"] if pointer else None
            if current != job["base_version_id"]:
                raise KBValidationError("任务的基线版本已变化，须回到原基线或重新提交")
            return self._execute(job)

    def status(self):
        pointer = _managed_pointer(self.root)
        snapshot = self.root / "snapshots" / pointer["kb_version_id"] if pointer else None
        jobs = [_read(path) for path in sorted((self.root / "jobs").glob("*.json"))]
        return {"kb_root": str(self.root), "current": pointer,
                "documents": list(_read(snapshot / "catalog.json").values()) if snapshot else [],
                "jobs": sorted(jobs, key=lambda row: row["created_at"], reverse=True)}

    def versions(self):
        pointer = _managed_pointer(self.root)
        current = pointer["kb_version_id"] if pointer else None
        # An orphaned final directory is not a published version until the
        # pointer or history names it.
        history = read_kb_history(self.root)
        published = {row["kb_version_id"] for row in history if row.get("event") in {"publish", "rollback", "canary_promote"}}
        published |= {current} if current else set()
        ids = published | {row["kb_version_id"] for row in history if row.get("event") == "candidate_prepared"}
        return [{"kb_version_id": version, "current": current == version,
                 "candidate_only": version not in published,
                 **{field: manifest.get(field) for field in ("parent_version_id", "published_at", "chunk_count")},
                 "doc_count": len(manifest["documents"]), "vector_backend": manifest["vector_store"]["backend"]}
                for version in sorted(ids, reverse=True)
                if (path := self.root / "snapshots" / version / "index_manifest.json").is_file()
                and (manifest := _read(path))]

    def rollback(self, kb_version_id, *, event_id=None):
        if event_id is not None:
            self._job_path(event_id)
        with self._writer():
            pointer = _managed_pointer(self.root)
            self._recover_publication(pointer)
            self._protect_active_rollout()
            if kb_version_id not in {row["kb_version_id"] for row in self.versions() if not row["candidate_only"]}:
                raise KBValidationError("只能回滚到已发布的历史快照")
            target, _, _ = resolve_snapshot(self.root, kb_version_id)
            counts = verify_snapshot_consistency(target)
            return self._publish(target, counts, event="rollback", previous=pointer, event_id=event_id or uuid4().hex)

    def _recover_publication(self, pointer):
        if not pointer:
            return
        snapshot = self.root / "snapshots" / pointer["kb_version_id"]
        job_id = pointer.get("job_id")
        if job_id is not None and not self._job_path(job_id).is_file():
            raise KBValidationError("发布指针关联的入库任务不存在")
        self._finalize(pointer, snapshot)

    def _finalize(self, pointer, snapshot):
        catalog = _read(snapshot / "catalog.json")
        projection = self.root / "catalog.json"
        if not projection.is_file() or _read(projection) != catalog:
            _write(projection, catalog)
        append_kb_history(self.root, {key: value for key, value in pointer.items() if key != "index_identity"})
        if job_id := pointer.get("job_id"):
            job = _read(self._job_path(job_id))
            if job["status"] != "published":
                self._persist(job, "published", kb_version_id=pointer["kb_version_id"], error=None,
                              completed_phases=list(dict.fromkeys([*job["completed_phases"], "verifying"])))

    def _publish(self, snapshot, counts, *, event, previous, event_id, job_id=None):
        manifest = _read(snapshot / "index_manifest.json")
        identity = read_index_identity(snapshot)
        pointer = {**counts, "kb_version_id": manifest["kb_version_id"], "snapshot_dir": str(snapshot),
                   "parent_version_id": manifest.get("parent_version_id"), "published_at": _now(),
                   "index_identity": identity, "event": event, "event_id": event_id, "job_id": job_id,
                   "previous_version_id": previous["kb_version_id"] if previous else None}
        _write(self.root / "current.json", pointer)
        self._finalize(pointer, snapshot)
        return pointer

    def _execute(self, job):
        prior = _managed_pointer(self.root)
        attempt = job["attempts"] + 1
        job_dir = self.root / "staging" / job["job_id"]
        job_dir.mkdir(exist_ok=True)
        target = self.root / "snapshots" / job["target_version_id"]
        self._persist(job, "validating", attempts=attempt, error=None)
        try:
            candidate_only = job["options"].get("candidate_only", False)
            if not candidate_only:
                self._protect_active_rollout()
            if not target.exists():
                staged = job_dir / f"attempt-{attempt}"
                staged.mkdir()
                self._build(job, job_dir, staged)
                self._persist(job, "verifying")
                counts = verify_snapshot_consistency(staged)
                for directory, _, paths in os.walk(staged, topdown=False):
                    for filename in paths:
                        with (Path(directory) / filename).open("rb") as handle:
                            os.fsync(handle.fileno())
                    _fsync_dir(directory)
                os.replace(staged, target)
                _fsync_dir(target.parent)
                _fsync_dir(job_dir)
            else:
                self._persist(job, "verifying")
                counts = verify_snapshot_consistency(target)
            if candidate_only:
                append_kb_history(self.root, {**counts, "event": "candidate_prepared", "event_id": job["job_id"],
                                              "kb_version_id": target.name, "parent_version_id": job["base_version_id"],
                                              "published_at": _now()})
                self._persist(job, "prepared", kb_version_id=target.name,
                              completed_phases=list(dict.fromkeys([*job["completed_phases"], "verifying"])))
            else:
                self._publish(target, counts, event="publish", previous=prior, event_id=job["job_id"], job_id=job["job_id"])
        except _Duplicate as duplicate:
            self._persist(job, "noop_duplicate", doc_id=duplicate.doc_id, kb_version_id=job["base_version_id"],
                          stats={"parse_calls": 0, "embedded_chunks": 0, "request_count": 0})
        except (Exception, KeyboardInterrupt) as error:
            current = _managed_pointer(self.root)
            if current and current["kb_version_id"] == job["target_version_id"]:
                # A crash after the atomic switch leaves a published snapshot.
                # Resume repairs the audit projection without rebuilding.
                raise
            self._persist(job, "failed", failed_phase=job["status"], error=(str(error) if isinstance(error, KBValidationError) else
                                                         retrieval_error_detail(error) or type(error).__name__))
        return _read(self._job_path(job["job_id"]))

    def _build(self, job, job_dir, staged):
        kind = job["operation"]
        options = job["options"]
        imported = kind == "init" and options["from_index"]
        snapshot = self.root / "snapshots" / job["base_version_id"] if job["base_version_id"] else None
        source = Path(imported) if imported else snapshot
        source_manifest, chunks, tokens, vectors = {}, [], [], None
        tokenizer, include_source = "jieba", False
        if source:
            source_identity = read_index_identity(source)
            source_manifest = _read(source / "index_manifest.json")
            chunks = load_chunk_metadata(source / "chunks_meta.jsonl")
            sparse = BM25Store.load(source / "bm25.pkl")
            if sparse.chunks != chunks or len(chunks) != source_identity["chunk_count"]:
                raise KBValidationError("源索引的 BM25 与 chunk 元数据不一致")
            tokens = sparse.tokenized_corpus
            tokenizer, include_source = sparse.tokenizer, sparse.include_source
        config = self._index_config(job, source_manifest)
        spec, embedding = config
        if snapshot:
            catalog = _read(snapshot / "catalog.json")
        elif imported:
            catalog = self._import_documents(job, source_manifest, chunks)
        else:
            catalog = {}
        new_chunks = []
        stats = {"parse_calls": 0, "parse_cache_hits": 0, "cached_chunks": 0, "embedded_chunks": 0,
                 "request_count": 0, "truncated_chunks": 0, "reused_snapshot_vectors": 0}
        if kind in {"add", "correct"}:
            report, new_chunks = self._parse(job, job_dir, catalog, stats)
            catalog[report["doc_id"]] = report
        elif kind == "add_batch":
            results = job["results"] = []
            for index, item in enumerate(options["items"]):
                folder = job_dir / f"item-{index}"
                folder.mkdir(exist_ok=True)
                entry = {"filename": Path(item["pdf"]).name}
                results.append(entry)
                try:
                    report, rows = self._parse(job, folder, catalog, stats, item)
                except _Duplicate as duplicate:
                    entry.update(status="skipped_duplicate", doc_id=duplicate.doc_id)
                    continue
                except (ValueError, FileNotFoundError, pymupdf.FileDataError, TypeError) as error:
                    detail = str(error) if isinstance(error, KBValidationError) else "PDF 或元数据无效"
                    entry.update(status="skipped_invalid" if options["skip_invalid"] else "invalid", error=detail)
                    if not options["skip_invalid"]:
                        raise KBValidationError(f"{entry['filename']}: {detail}") from error
                    continue
                catalog[report["doc_id"]] = report
                new_chunks.extend(rows)
                entry.update(status="parsed", doc_id=report["doc_id"], company=report["company"])
            job.pop("doc_id", None)
            if not new_chunks:
                if all(r["status"] == "skipped_duplicate" for r in results):
                    raise _Duplicate(results[0]["doc_id"])
                raise KBValidationError("无有效新增文档")
        elif kind == "deprecate":
            key = options["doc_id"]
            if key not in catalog or catalog[key]["status"] != "active":
                raise KBValidationError("找不到可停用的活跃文档")
            catalog[key].update(status="deprecated", deprecated_at=_now(), deprecation_reason=options["reason"])
            job["doc_id"] = key
        _dates_and_links(catalog)

        selected = [index for index, row in enumerate(chunks) if catalog[row["doc_id"]]["status"] == "active"]
        all_chunks = [self._align(chunks[index], catalog) for index in selected]
        all_chunks.extend(self._align(row, catalog) for row in new_chunks)
        token_rows = [tokens[index] for index in selected]
        if new_chunks:
            token_rows.extend(BM25Store.from_chunks(all_chunks[len(selected):], tokenizer=tokenizer,
                                                   include_source=include_source).tokenized_corpus)
        if embedding:
            self._persist(job, "embedding", stats=stats)
            if source_manifest.get("index_mode") == "hybrid":
                with closing(open_vector_store(source, source_manifest, chunks=chunks)) as old:
                    old.verify_integrity([row["chunk_id"] for row in chunks])
                    previous = old.vectors()
                reused = previous[selected]
                stats["reused_snapshot_vectors"] = len(reused)
            else:
                reused = np.empty((0, embedding.dimension), dtype=np.float32)
            try:
                vectors = self._vectors(all_chunks, reused, embedding, stats)
            finally:
                self._persist(job, "embedding", stats=stats)
        self._persist(job, "indexing", stats=stats)
        save_chunk_metadata(all_chunks, staged / "chunks_meta.jsonl")
        BM25Store(all_chunks, token_rows, tokenizer, include_source).save(staged / "bm25.pkl")
        _write(staged / "catalog.json", catalog)
        fact_counts = build_fact_store(staged / "facts.sqlite", kb_version_id=job["target_version_id"],
                                       chunks=all_chunks, catalog=catalog)
        graph_counts = build_graph_store(staged / GRAPH_STORE_NAME, kb_version_id=job["target_version_id"],
                                         chunks=all_chunks, catalog=catalog)
        table_count = sum(is_table_chunk(chunk) for chunk in all_chunks)
        manifest = {"schema": HYBRID_INDEX_SCHEMA if embedding else BM25_INDEX_SCHEMA, "status": "complete",
                    "index_mode": "hybrid" if embedding else "bm25", "kb_version_id": job["target_version_id"],
                    "parent_version_id": job["base_version_id"], "published_at": _now(),
                    "documents": _active_documents(catalog), "vector_store": spec, "tokenizer": tokenizer,
                    "version_metadata": {"documents": _version_rows(catalog)},
                    "deprecated_doc_ids": sorted(key for key, row in catalog.items() if row["status"] == "deprecated"),
                    "financial_facts": {"schema": "financial.fact_store.v1", "counts": fact_counts},
                    "financial_graph": {"schema": GRAPH_MANIFEST_SCHEMA, "counts": graph_counts},
                    "chunk_count": len(all_chunks), "table_chunk_count": table_count,
                    "prose_chunk_count": len(all_chunks) - table_count}
        if embedding:
            spec.update(dimension=embedding.dimension, count=len(all_chunks))
            manifest["embedding"] = hybrid_index._registered_embedding(embedding)
            build_vector_store(staged, spec, all_chunks, vectors, dimension=embedding.dimension)
            if spec["backend"] == "faiss":
                manifest["faiss"] = {"type": "flat", "metric": "ip", "dimension": embedding.dimension,
                                     "ntotal": len(all_chunks)}
        manifest["artifact_sha256"] = _manifest_files(staged, spec)
        _write(staged / "index_manifest.json", manifest)

    def _index_config(self, job, previous):
        options = job["options"]
        prior = previous.get("vector_store") or {}
        backend = options.get("vector_backend") or prior.get("backend") or (
            "faiss" if previous.get("index_mode") == "hybrid" else "bm25")
        spec = {"backend": backend}
        if backend == "bm25":
            if options.get("embedding"):
                raise KBValidationError("纯 BM25 无需 Embedding 配置")
            return spec, None
        if backend == "faiss":
            spec["index_file"] = "faiss_flat.index"
        else:
            version = job["target_version_id"]
            spec.update(collection_name=f"kb_{version}", kb_version_id=version)
            url = options.get("qdrant_url") or prior.get("url")
            spec.update({"storage_mode": "remote", "url": url} if url else
                        {"storage_mode": "local", "storage_path": "qdrant"})
        old_embedding = previous.get("embedding") or {}
        requested = options.get("embedding")
        if previous.get("index_mode") == "hybrid":
            method = "deterministic" if old_embedding.get("backend") == "deterministic" else "cloud"
            if requested and requested != method:
                raise KBValidationError("导入已有向量时不能切换 Embedding 模型")
            if method == "cloud":
                return spec, hybrid_embedding_config(previous)
        elif requested != "deterministic":
            if previous.get("index_mode") == "bm25" and not requested:
                raise KBValidationError("纯 BM25 源没有向量。选用向量后端时须显式指定 --embedding")
            return spec, cloud_embedding_config(EmbeddingConfig(backend=CLOUD_BACKEND, model_name=CLOUD_MODEL, batch_size=10))
        return spec, EmbeddingConfig(model_name=MODEL, dimension=DIMENSION, backend="deterministic",
                                     batch_size=10, endpoint="offline", query_instruction="",
                                     max_input_chars=2048, max_input_tokens=8192, text_version=MODEL)

    @staticmethod
    def _align(chunk, catalog):
        doc = catalog[chunk["doc_id"]]
        if (chunk.get("source_sha256") and chunk["source_sha256"] != doc["source_sha256"]
                or chunk.get("company") != doc["company"] or chunk.get("report_period") != doc["report_period"]):
            raise KBValidationError(f"源块与文档登记不一致：{chunk['chunk_id']}")
        return {**chunk, "source": doc["stored_pdf"], "source_file": doc["stored_pdf"],
                "source_sha256": doc["source_sha256"]}

    def _store_pdf(self, source, doc_id, digest):
        target = self.root / "documents" / f"{_name(doc_id)}.pdf"
        if not target.is_file():
            temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
            shutil.copyfile(source, temporary)
            if _file_hash(temporary) != digest:
                raise KBValidationError("复制期间原 PDF 已变化")
            with temporary.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary, target)
            _fsync_dir(target.parent)
        if _file_hash(target) != digest:
            raise KBValidationError("同一 doc_id 的原 PDF 哈希不匹配")
        return str(target)

    def _import_documents(self, job, manifest, chunks):
        catalog = {}
        versions, default_date = _registry(index_version_metadata(manifest), "index version_metadata")
        for row in manifest.get("documents", []):
            key, digest = row["doc_id"], row["source_sha256"]
            if key in catalog:
                raise KBValidationError(f"导入索引包含重复文档 ID：{key}")
            registered = _metadata(versions.get(key, {}), default_date)
            if registered["status"] == "superseded":
                registered["status"] = "active"
            catalog[key] = {**row, **registered,
                            "stored_pdf": self._store_pdf(Path(row["source"]), key, digest),
                            "source_filename": row.get("source_filename") or Path(row["source"]).name,
                            "report_year": int(row["report_period"]["end"][:4]), "added_in_version": job["target_version_id"]}
            catalog[key]["source"] = catalog[key]["stored_pdf"]
        if set(catalog) != {row["doc_id"] for row in chunks}:
            raise KBValidationError("源索引文档台账与块元数据不一致")
        return catalog

    def _parse(self, job, job_dir, catalog, stats, options=None):
        options = options or job["options"]
        source = Path(options["pdf"])
        copy = job_dir / _name(source.name)
        if not copy.is_file():
            if source.suffix.lower() != ".pdf":
                raise KBValidationError("知识库仅接收 PDF")
            source_hash = _file_hash(source)
            if job["operation"] in {"add", "add_batch"}:
                self._reject_duplicate(catalog, source_hash)
            temporary = job_dir / f".upload-{uuid4().hex}.tmp"
            shutil.copyfile(source, temporary)
            if _file_hash(temporary) != source_hash:
                raise KBValidationError("复制期间输入 PDF 已变化")
            with temporary.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary, copy)
            _fsync_dir(job_dir)
        digest = _file_hash(copy)
        if job["operation"] in {"add", "add_batch"}:
            self._reject_duplicate(catalog, digest)
        link = options.get("supersedes_doc_id")
        old = catalog.get(link) if link else None
        if link and (not old or old["status"] != "active"):
            raise KBValidationError("被更正的文档必须存在且处于活跃状态")
        if old and any(row["status"] == "active" and row["source_sha256"] == digest for row in catalog.values()):
            raise KBValidationError("更正版 PDF 已登记，须提交内容有变化的原件")
        rank = options["version_rank"] if options["version_rank"] is not None else old["version_rank"] + 1 if old else 1
        fields = _metadata({"report_version": options["report_version"], "filing_date": options["filing_date"],
                            "version_rank": rank, "supersedes_doc_id": [link] if link else []}, None)
        self._persist(job, "parsing", stats=stats)
        overrides = {k: options[k] for k in ("company_override", "report_period_override", "aliases_override")
                     if options.get(k) is not None}
        signature = hashlib.sha256(json.dumps(overrides, sort_keys=True).encode()).hexdigest() if overrides else ""
        cache = self.root / ".parse_cache" / f"{digest}_{_PARSE_SIGNATURE}{signature}.json"
        if cache.is_file():
            parsed = _read(cache)
            stats["parse_cache_hits"] += 1
        else:
            stats["parse_calls"] += 1
            try:
                report, chunks = bm25_corpus._report_chunks(
                    copy, None, overrides.pop("company_override", None), 800, 1200, **overrides)
            except ValueError as error:
                raise KBValidationError("无法确认公司、报告期或 PDF 内容，请检查 company_override / report_period_override / aliases_override") from error
            if not report.get("report_period"):
                raise KBValidationError("缺失报告期，请指定 report_period_override")
            parsed = {"report": report, "chunks": chunks}
            _write(cache, parsed)
        report = parsed["report"]
        chunks = parsed["chunks"]
        if not chunks or not report.get("company") or not report.get("report_period", {}).get("end"):
            raise KBValidationError("无法从 PDF 确认公司、报告期或可检索内容")
        key = report["doc_id"]
        if key in catalog:
            raise KBValidationError("该 PDF 已登记，包括停用记录。请通过历史快照回溯")
        stored = self._store_pdf(copy, key, digest)
        job["doc_id"] = key
        self._persist(job, "parsing", stats=stats)
        return {**report, **fields, "source": stored, "stored_pdf": stored, "source_filename": source.name,
                "report_year": int(report["report_period"]["end"][:4]), "added_in_version": job["target_version_id"]}, chunks

    @staticmethod
    def _reject_duplicate(catalog, digest):
        for key, row in catalog.items():
            if row["source_sha256"] == digest and row["status"] == "active":
                raise _Duplicate(key)

    def _vectors(self, chunks, reused, config, stats):
        jobs, keys = {}, []
        seed = {}
        for index, row in enumerate(chunks):
            text, truncation = prepare_embedding_text(row["text"], config)
            stats["truncated_chunks"] += int(truncation is not None)
            key = hybrid_index._cache_key(config, text)
            if index < len(reused):
                seed.setdefault(key, reused[index])
            else:
                jobs.setdefault(key, (text, []))[1].append(row["chunk_id"])
                keys.append(key)
        with closing(sqlite3.connect(self.root / ".embedding_cache" / "embeddings.sqlite", timeout=30)) as db:
            with db:
                db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB NOT NULL)")
                db.executemany("INSERT OR IGNORE INTO vectors VALUES (?, ?)",
                               [(key, vector.astype("<f4").tobytes()) for key, vector in seed.items()])
            factory = (lambda cfg: DeterministicVectors(cfg.dimension)) if config.backend == "deterministic" else None
            cached = hybrid_index._fill_vectors(db, jobs, config, stats, model_factory=factory)
        if not keys:
            return reused
        return np.concatenate((reused, np.stack([cached[key] for key in keys])))


class _Duplicate(Exception):
    def __init__(self, doc_id):
        self.doc_id = doc_id
