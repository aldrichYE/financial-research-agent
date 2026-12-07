"""Resolve report versions before any retrieval, without rewriting index files."""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from functools import lru_cache
import hashlib
import json
from pathlib import Path

_VERSIONS = {"original", "revised", "restated", "corrected"}
_STATUSES = {"active", "superseded", "deprecated"}
_FIELDS = ("report_version", "version_rank", "filing_date", "status", "supersedes_doc_id", "restatement_note")
_OFFICIAL_FILING_REGISTRY = Path(__file__).resolve().parents[1] / "data" / "report_filing_dates.json"


class ReportGovernanceError(ValueError):
    """A version configuration error safe to surface in the query receipt."""


def _date(value, field):
    if value is None:
        return None
    try:
        if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
            raise ValueError
    except ValueError:
        raise ReportGovernanceError(f"{field} 须使用 YYYY-MM-DD") from None
    return value


def _registry(value, source):
    if value is None:
        return {}, None
    if isinstance(value, (str, Path)):
        try:
            value = json.loads(Path(value).expanduser().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise ReportGovernanceError("无法读取版本登记表 JSON") from None
    if not isinstance(value, dict):
        raise ReportGovernanceError(f"{source} 须为发版元数据对象")
    default = _date(value.get("default_filing_date"), "default_filing_date")
    rows = value.get("documents", value.get("version_metadata"))
    if rows is None:
        rows = {key: obj for key, obj in value.items() if key not in {"schema", "default_filing_date"}}
    if isinstance(rows, list):
        mapped = {}
        for row in rows:
            key = row.get("doc_id") if isinstance(row, dict) else None
            if not isinstance(key, str) or not key or key in mapped:
                raise ReportGovernanceError(f"{source} 包含无效或重复的 doc_id")
            mapped[key] = row
        rows = mapped
    if not isinstance(rows, dict) or any(not isinstance(k, str) or not isinstance(v, dict) for k, v in rows.items()):
        raise ReportGovernanceError(f"{source} 须按 doc_id 登记版本")
    return rows, default


def _metadata(entry, default_date):
    version = entry.get("report_version", "original")
    rank = entry.get("version_rank", 1)
    status = entry.get("status", "active")
    replaces = entry.get("supersedes_doc_id", [])
    note = entry.get("restatement_note", "")
    if isinstance(replaces, str):
        replaces = [replaces]
    if (not isinstance(version, str) or version not in _VERSIONS or type(rank) is not int or rank < 1
            or not isinstance(status, str) or status not in _STATUSES or not isinstance(replaces, list)
            or not all(isinstance(k, str) and k for k in replaces) or not isinstance(note, str)):
        raise ReportGovernanceError("报告版本、排序、状态或替代关系格式无效")
    return {"report_version": version, "version_rank": rank, "status": status,
            "filing_date": _date(entry.get("filing_date", default_date), "filing_date"),
            "supersedes_doc_id": sorted(set(replaces)), "restatement_note": note}


def index_version_metadata(manifest):
    """Read version annotations from both supported manifest locations."""
    inline = {doc["doc_id"]: doc["version_metadata"] for doc in (manifest.get("documents") or [])
              if isinstance(doc, dict) and doc.get("doc_id") and doc.get("version_metadata")}
    top = manifest.get("version_metadata")
    if not inline:
        return top
    entries, default = _registry(top, "index version_metadata")
    for key, metadata in inline.items():
        if not isinstance(metadata, dict):
            raise ReportGovernanceError("索引文档版本元数据须为对象")
        entries = {**entries, key: {**metadata, **entries.get(key, {})}}
    return {"documents": entries, "default_filing_date": default}


def _identity(document):
    company = document.get("company")
    period = document.get("report_period") or {}
    companies = document.get("companies") or ([company] if isinstance(company, str) and company else [])
    periods = document.get("periods") or ([(period["start"], period["end"])]
                                         if isinstance(period, dict) and period.get("start") and period.get("end") else [])
    if len(companies) == len(periods) == 1:
        return companies[0], tuple(periods[0])
    return None


def _order(key, versions):
    row = versions[key]
    return row["version_rank"], row["filing_date"] or "", key


@lru_cache(maxsize=1)
def _official_filing_registry():
    content = _OFFICIAL_FILING_REGISTRY.read_bytes()
    registry = json.loads(content)
    if registry["schema"] != "financial.official_filing_dates.v1":
        raise ReportGovernanceError("官方披露日登记表版本无效")
    return {entry["source_sha256"]: entry for entry in registry["documents"].values()}, hashlib.sha256(content).hexdigest()


def official_filing_registry_digest():
    """Identify the same shipped date registry used for historical eligibility."""
    return _official_filing_registry()[1]


def _official_filing_date(document, registry):
    digest = document.get("source_sha256") or document.get("_indexed_source_sha256")
    entry = registry.get(digest) if isinstance(digest, str) else None
    if entry is None or _identity(document) != _identity(entry):
        return None
    return {"filing_date": _date(entry["filing_date"], "filing_date"), "source_url": entry["source_url"]}


def resolve_document_versions(documents, *, as_of_date=None, version_registry=None, version_metadata=None):
    """Return an auditable eligible set. Undated reports fail closed at a historical cutoff."""
    cutoff = _date(as_of_date, "as_of_date")
    documents = list(documents)
    manifest, manifest_default = _registry(version_metadata, "index version_metadata")
    registry, default = _registry(version_registry, "版本登记表")
    embedded = {}
    for doc in documents:
        fields = {key: doc[key] for key in _FIELDS if key in doc}
        nested = doc.get("version_metadata") or {}
        if not isinstance(nested, dict):
            raise ReportGovernanceError("文档版本元数据须为对象")
        if fields or nested:
            embedded[doc["doc_id"]] = {**fields, **nested}
    by_id = {doc["doc_id"]: doc for doc in documents}
    summary = {
        "enabled": cutoff is not None or bool(registry or default or manifest or embedded or manifest_default),
        "as_of_date": cutoff,
        "version_registry_source": ("external_file" if isinstance(version_registry, (str, Path))
                                    else "external_mapping" if version_registry is not None
                                    else "index_manifest" if version_metadata is not None
                                    else "index_metadata" if embedded else None),
        "active_doc_ids": sorted(by_id), "superseded_doc_ids": [], "future_excluded_doc_ids": [],
        "deprecated_doc_ids": [], "unknown_filing_date_doc_ids": [], "version_conflicts_resolved": [],
    }
    if not summary["enabled"]:
        return summary

    official_registry = _official_filing_registry()[0] if cutoff else {}
    versions, official_dates = {}, {}
    for key, document in by_id.items():
        explicit = registry.get(key, {})
        fields = {**embedded.get(key, {}), **manifest.get(key, {}), **explicit}
        if cutoff and fields.get("filing_date") is None and "filing_date" not in explicit:
            if (source := _official_filing_date(document, official_registry)) is not None:
                fields["filing_date"] = source["filing_date"]
                official_dates[key] = source
        versions[key] = _metadata(fields, default or manifest_default)
    if official_dates:
        summary["official_filing_date_sources"] = official_dates
        summary["official_filing_registry_sha256"] = official_filing_registry_digest()
        if summary["version_registry_source"] is None:
            summary["version_registry_source"] = "built_in_official_registry"
    groups = defaultdict(list)
    group_for = {key: _identity(doc) or (key,) for key, doc in by_id.items()}
    for key, group in group_for.items():
        groups[group].append(key)
    predecessors = {}
    for key, meta in versions.items():
        edges = [old for old in meta["supersedes_doc_id"] if old in by_id]
        if any(group_for[old] != group_for[key] or
               (versions[old]["filing_date"] and meta["filing_date"] and
                versions[old]["filing_date"] > meta["filing_date"]) for old in edges):
            raise ReportGovernanceError("替代关系须属于同一发行人及报告期，并遵循披露时序")
        predecessors[key] = set(edges)

    def ancestry(key, visited):
        if key in visited:
            raise ReportGovernanceError("报告替代关系存在循环")
        superseded = set(predecessors[key])
        for old in predecessors[key]:
            superseded.update(ancestry(old, visited | {key}))
        return superseded

    ancestors = {key: ancestry(key, set()) for key in by_id}
    deprecated = {k for k, v in versions.items() if v["status"] == "deprecated"}
    future = {k for k, v in versions.items() if cutoff and v["filing_date"] and v["filing_date"] > cutoff} - deprecated
    unknown = {k for k, v in versions.items() if cutoff and not v["filing_date"]} - deprecated
    eligible = set(by_id) - deprecated - future - unknown
    active, superseded, conflicts = set(eligible), set(), []
    for group, ids in groups.items():
        usable = set(ids) & eligible
        replaces = set().union(*(ancestors[k] for k in usable))
        for key in usable:
            if versions[key]["status"] == "superseded" and not any(
                    key in ancestors[later] or _order(later, versions)[:2] > _order(key, versions)[:2]
                    for later in set(ids) & future):
                replaces.add(key)
        winners = usable - replaces
        # Legacy duplicates with no registered version information keep their
        # original coverage. A dated cutoff by itself cannot invent a version.
        versioned = any(k in embedded or k in manifest or k in registry for k in ids)
        if versioned and len(winners) > 1:
            winners = {max(winners, key=lambda key: _order(key, versions))}
        losers = usable - winners
        if losers:
            active.difference_update(losers)
            superseded.update(losers)
            if winners:
                conflicts.append({"company": group[0], "report_period": list(group[1]), "selected_doc_ids": sorted(winners),
                                  "excluded_doc_ids": sorted(losers)})  # Only registered issuer/period groups can conflict.
    summary.update(active_doc_ids=sorted(active), superseded_doc_ids=sorted(superseded),
                   future_excluded_doc_ids=sorted(future), deprecated_doc_ids=sorted(deprecated),
                   unknown_filing_date_doc_ids=sorted(unknown), version_conflicts_resolved=conflicts)
    return summary
