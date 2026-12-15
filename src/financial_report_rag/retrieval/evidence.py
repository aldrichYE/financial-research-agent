"""Native evidence readback and legacy evidence text selection.

Only an explicitly supplied registry selects files. A retrieved chunk cannot
choose a PDF, parse cache, tokenizer, or association file to open.
"""
from __future__ import annotations

from financial_report_rag.data.company_identity import CompanyDirectory

import hashlib
import json
import os
import re
from datetime import date
from pathlib import Path
import subprocess
import sys


def is_native_evidence(chunk: dict) -> bool:
    ref = chunk.get("chunk_ref")
    schema = str(ref.get("schema", "")) if isinstance(ref, dict) else ""
    return bool(
        "source_chunk_ref" in chunk or "facts" in chunk
        or chunk.get("chunk_type") == "table_fact"
        or chunk.get("strategy_version") == "native_reviewed_table_facts_v1"
        or str(chunk.get("schema", "")).startswith("financial.native_table_")
        or schema.startswith(("financial.native_table_", "docling.d2."))
        or str(chunk.get("chunk_id", "")).startswith(("d2_", "native_table_", "table_fact_", "table_view_"))
    )


def native_reference(chunk: dict) -> dict | None:
    return chunk.get("source_chunk_ref", chunk.get("chunk_ref"))


def legacy_evidence_text(chunk: dict) -> str:
    """Preserve the exact indexed B source prefix, including its whitespace."""
    return next((chunk[key] for key in ("embedding_text", "evidence_text", "raw_text", "text")
                 if isinstance(chunk.get(key), str) and chunk[key].strip()), "")


def has_complete_evidence_text(chunk: dict) -> bool:
    return is_native_evidence(chunk) or any(
        isinstance(chunk.get(key), str) and chunk[key].strip()
        for key in ("embedding_text", "evidence_text")
    )


def count_context_tokens(text: str, tokenizer) -> int:
    """Count the complete rendered context once, without tokenizer truncation."""
    if tokenizer is None:
        raise ValueError("A tokenizer is required for an exact context token budget")
    if getattr(tokenizer, "truncation", None) is not None:
        raise ValueError("Context tokenizer truncation must be disabled")
    backend = getattr(tokenizer, "backend", None)
    if getattr(backend, "truncation", None) is not None:
        raise ValueError("Context tokenizer truncation must be disabled")
    try:
        encoded = tokenizer.encode(text, add_special_tokens=True, truncation=False)
    except TypeError:
        encoded = tokenizer.encode(text, add_special_tokens=True)
    return len(encoded.ids if hasattr(encoded, "ids") else encoded)


def load_evidence_resolver(manifest_path: str | Path, *, in_process: bool = False):
    """Load a caller-selected trusted registry; never discover it from chunks."""
    path = Path(manifest_path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not in_process and (manifest.get("native_python") or manifest.get("python_executable")):
        return ProcessEvidenceResolver(path, manifest)
    from financial_report_rag.parsing.native_tables import EvidenceResolver, load_tokenizer

    records = manifest["documents"]
    records = list(records.values()) if isinstance(records, dict) else records
    records = [dict(record) for record in records]
    for record in records:
        for key in ("pdf_path", "json_path"):
            candidate = Path(record[key])
            record[key] = str(candidate if candidate.is_absolute() else path.parent / candidate)
    tokenizer_path = Path(manifest["tokenizer_path"])
    if not tokenizer_path.is_absolute():
        tokenizer_path = path.parent / tokenizer_path
    return EvidenceResolver(records, load_tokenizer(tokenizer_path), manifest["associations"])


class ProcessEvidenceResolver:
    """Keep Docling/Torch outside the FAISS process using the formal package."""
    def __init__(self, path: Path, manifest: dict):
        from tokenizers import Tokenizer

        self.manifest_path = path
        executable = Path(manifest.get("native_python") or manifest["python_executable"])
        self.executable = str(executable if executable.is_absolute() else path.parent / executable)
        records = manifest["documents"]
        self.records = dict(records) if isinstance(records, dict) else {r["doc_id"]: r for r in records}
        tokenizer_path = Path(manifest["tokenizer_path"])
        if not tokenizer_path.is_absolute():
            tokenizer_path = path.parent / tokenizer_path
        tokenizer_file = tokenizer_path / "tokenizer.json" if tokenizer_path.is_dir() else tokenizer_path
        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))
        if self.tokenizer.truncation is not None:
            raise ValueError("Native evidence tokenizer truncation must be disabled")
        self.tokenizer.no_padding()

    def resolve_chunk(self, chunk: dict, scope: dict | None, token_budget: int) -> dict:
        request = {"manifest_path": str(self.manifest_path), "chunk": chunk,
                   "scope": scope, "token_budget": token_budget}
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        try:
            process = subprocess.run(
                [self.executable, "-m", "financial_report_rag.retrieval.evidence"],
                input=json.dumps(request, ensure_ascii=False), text=True,
                capture_output=True, check=False, timeout=180, env=env,
            )
            if process.returncode:
                return _failure("native_worker_failure", f"Native worker exit {process.returncode}: {process.stderr[-1000:]}")
            return json.loads(process.stdout)
        except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
            return _failure("native_worker_failure", str(exc))


def resolver_scope(resolver, mode: str = "table", *, doc_id: str | None = None) -> dict:
    """Derive scope only from registered records, optionally for one hit document.

    The reference chooses an identity to validate, never its split or page scope.
    Explicit caller scopes retain their original independent restrictions.
    """
    if doc_id is not None:
        if doc_id not in resolver.records:
            raise ValueError('Unregistered evidence document')
        records = [resolver.records[doc_id]]
    else:
        records = list(resolver.records.values())
    splits = {record["split"] for record in records}
    if len(splits) != 1:
        raise ValueError("Mixed registry splits require an explicit retrieval evidence_scope")
    return {"doc_ids": [record["doc_id"] for record in records], "split": next(iter(splits)),
            "allowed_pages": {record["doc_id"]: record["allowed_pages"] for record in records}, "mode": mode}


def _failure(code: str, detail: str) -> dict:
    return {"ok": False, "failure": {"code": code, "detail": detail, "action": "skip_whole_evidence"}}


def resolve_chunk_evidence(chunk: dict, resolver, scope: dict | None, token_budget: int) -> dict:
    """Validate a native reference and return whole native table/row evidence.

    Fact chunks are additionally checked against freshly reconstructed facts;
    stale facts, renderer text, and source mappings cannot fall back to raw text.
    """
    if resolver is None:
        return _failure("evidence_resolver_required", "Native evidence requires a trusted registry")
    if isinstance(resolver, ProcessEvidenceResolver):
        return resolver.resolve_chunk(chunk, scope, token_budget)
    try:
        reference = native_reference(chunk)
        if not isinstance(reference, dict):
            return _failure('native_resolution_failure', 'Native reference required')
        scope = scope if scope is not None else resolver_scope(resolver, doc_id=reference.get('doc_id'))
        result = resolver.resolve_evidence(reference, scope, token_budget)
        if not result["ok"]:
            return result
        if "source_chunk_ref" not in chunk and "facts" not in chunk:
            return result
        from docling_core.types.doc.document import DoclingDocument
        from financial_report_rag.parsing import native_tables as native
        from financial_report_rag.processing import table_facts as facts

        stored = chunk.get("facts")
        native.require(isinstance(stored, list) and bool(stored), "missing_fact_records", "Native fact chunk requires facts")
        facts.require_releasable(stored)
        ref = chunk.get("chunk_ref") or {}
        native.require(ref.get("source_chunk_ref_sha256") == native.object_hash(reference),
                       "fact_source_reference_mismatch", str(chunk.get("chunk_id")))
        native.require(chunk.get("fact_ids") == [fact["fact_id"] for fact in stored] == ref.get("fact_ids"),
                       "fact_ids_mismatch", str(chunk.get("chunk_id")))
        for key in ("embedding_text", "bm25_text"):
            actual_hash = native.text_hash(str(chunk.get(key, "")))
            native.require(ref.get(key + "_sha256") == actual_hash == chunk.get(key + "_sha256"),
                           "fact_rendering_mismatch", key)
        record = resolver.records[reference["doc_id"]]
        doc = DoclingDocument.load_from_json(record["json_path"], allow_local_images=False)
        table = native._resolve(doc, reference["object_ref"])
        associations = resolver._associations(record["doc_id"], table.self_ref)
        regenerated = facts.build_facts(doc, table, record, associations, company_proof=stored[0].get("company_proof"))
        by_row = {}
        for fact in regenerated:
            by_row.setdefault(fact['source']['row_index'], []).append(fact)
        expected = [fact for row in reference["row_indices"] for fact in by_row[row]]
        native.require(facts._json_ready(stored) == facts._json_ready(expected),
                       "fact_source_content_mismatch", str(chunk.get("chunk_id")))
        native.require(chunk["embedding_text"] == facts.render_sentences(expected),
                       "fact_rendering_mismatch", "deterministic renderer differs")
        rows = result["evidence"]["chunk_ref"]["row_indices"]
        selected = [fact for row in rows for fact in by_row[row]]
        text = facts.render_sentences(selected)
        tokens = count_context_tokens(text, resolver.tokenizer)
        native.require(tokens <= token_budget, "evidence_over_budget", f"{tokens}>{token_budget}")
        result["evidence"].update(text=text, tokens=tokens, facts=facts._json_ready(selected),
                                  fact_ids=[fact["fact_id"] for fact in selected])
        return result
    except (OSError, ValueError, KeyError, IndexError, AttributeError, RuntimeError, TypeError) as exc:
        return _failure(getattr(exc, "code", "native_resolution_failure"), str(exc))


def load_index_evidence_resolver(index_dir: str | Path, manifest_path: str | Path | None = None):
    """Load and hash-check the registry bound to a caller-selected index."""
    index_dir = Path(index_dir)
    receipt_path = index_dir / "index_manifest.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
    candidate = Path(manifest_path) if manifest_path is not None else index_dir / "evidence_manifest.json"
    if manifest_path is None and not candidate.is_file() and receipt.get("evidence_manifest"):
        candidate = Path(receipt["evidence_manifest"])
        if not candidate.is_absolute():
            candidate = index_dir / candidate
    if not candidate.is_file():
        if manifest_path is not None or receipt.get("evidence_manifest_sha256"):
            raise ValueError("Index evidence registry is missing")
        return None
    expected = receipt.get("evidence_manifest_sha256")
    if expected and hashlib.sha256(candidate.read_bytes()).hexdigest() != expected:
        raise ValueError("Index evidence registry differs from the build identity")
    return load_evidence_resolver(candidate)


def configure_context_for_index(index_dir: str | Path, config=None):
    """Apply the index-owned evidence registry to existing generation settings.

    Legacy indexes without a registry keep their existing formatter behavior.
    The caller supplies the index path; no retrieved content selects this file.
    """
    from dataclasses import replace
    from financial_report_rag.generation.context_formatter import ContextFormatConfig
    config = config or ContextFormatConfig()
    resolver = load_index_evidence_resolver(index_dir)
    if resolver is None:
        return config
    return replace(config, evidence_resolver=resolver,
                   tokenizer=config.tokenizer or resolver.tokenizer,
                   token_budget=config.token_budget if config.token_budget is not None else 4096)


def registered_documents(chunks: list[dict]) -> list[dict]:
    """Collect document identities and source paths from the selected index."""
    documents = {}
    for chunk in chunks:
        doc_id = chunk.get("doc_id")
        if not doc_id:
            continue
        meta = chunk.get("metadata") or {}
        company = chunk.get("company") or meta.get("company")
        doc = documents.setdefault(str(doc_id), {"doc_id": str(doc_id), "companies": set(),
                                                 "periods": set(), "aliases": set(), "sources": set()})
        if version := chunk.get("version_metadata"):
            if not isinstance(version, dict) or ("version_metadata" in doc and doc["version_metadata"] != version):
                from .report_governance import ReportGovernanceError
                raise ReportGovernanceError("同一文档的索引版本元数据不一致")
            doc["version_metadata"] = version
        if company:
            doc["companies"].add(str(company))
            doc["aliases"].update(chunk.get("aliases", ()))
            doc["aliases"].update((str(company), re.sub(r"(?:股份)?有限公司$", "", str(company))))
        key = str(meta.get("company_key") or "")
        if len(key) >= 3:
            doc["aliases"].add(key)
        period = chunk.get("report_period")
        start = (period.get("start") if isinstance(period, dict) else None) or meta.get("report_period_start")
        end = (period.get("end") if isinstance(period, dict) else None) or meta.get("report_period_end")
        if start and end:
            try:
                first, last = date.fromisoformat(str(start)), date.fromisoformat(str(end))
                if first <= last:
                    doc["periods"].add((first.isoformat(), last.isoformat()))
            except ValueError:
                pass
        if chunk.get("source"):
            doc["sources"].add(str(chunk["source"]))
        if isinstance(chunk.get("source_sha256"), str) and chunk["source_sha256"]:
            doc.setdefault("_source_hashes", set()).add(chunk["source_sha256"])
    result = []
    for doc in documents.values():
        hashes = doc.pop("_source_hashes", ())
        if len(hashes) == 1:
            doc["_indexed_source_sha256"] = next(iter(hashes))
        result.append({key: sorted(value) if isinstance(value, set) else value for key, value in doc.items()})
    return result


FORWARD_LOOKING = re.compile(r"预测|预计|计划|目标|指引|预算|展望")


# Keep the exact spans so an uncovered report year can be removed from BM25
# without changing publication dates or amounts that happen to look like years.
_REPORT_YEAR = re.compile(r"(?<!\d)(20\d{2})(?!\d)(?:\s*年度?)?")
_YEAR_LIST = re.compile(r"\s*(?:[、,，/至到和与及—–-]\s*)+(?=20\d{2}\s*(?:年|[qQ]))")


def _report_year_mentions(query):
    for mention in _REPORT_YEAR.finditer(query):
        following = query[mention.end():]
        if not ("年" in mention.group() or re.match(r"\s*q\s*[1-4]", following, re.I)
                or _YEAR_LIST.match(following)):
            continue
        if re.match(r"\s*(?:发布|披露|公告|报送|印发)", following):
            continue
        if re.search(r"(?:成立|上市|发布|披露|公告|报送)(?:于|在)?\s*$", query[:mention.start()]):
            continue
        yield mention


def remove_uncovered_years(query: str, years: list[int]) -> str:
    """Suppress only confirmed out-of-range reporting periods in the sparse query."""
    if not years:
        return query
    for mention in reversed(list(_report_year_mentions(query))):
        if int(mention[1]) in years:
            query = query[:mention.start()] + " " + query[mention.end():]
    return query


def _query_statement_scope(query):
    # The beneficiary in a consolidated profit/equity caption is not a
    # request for the parent's standalone financial statement.
    query = re.sub(r"归属于?母公司(?:普通股股东|所有者|股东)", "", query)
    if "母公司" in query or "单体" in query:
        if "合并" in query:
            return "both"
        return "parent_explicit"
    return "consolidated_default"


def _report_routing(groups, inventory, years, forward):
    """Exclude provably older reports and compute report-year preferences per issuer."""
    if forward:
        return groups, [], {}
    registered_ends = {
        doc["doc_id"]: doc["periods"][0][1] for doc in inventory if len(doc["periods"]) == 1
    }
    earliest = f"{min(years)}-01-01" if years else ""
    weights, kept, excluded = {}, {}, []
    for company, ids in groups.items():
        dated = {doc_id: registered_ends[doc_id] for doc_id in ids if doc_id in registered_ends}
        older = {doc_id for doc_id, end in dated.items() if end < earliest}
        if len(older) == len(dated):
            older.clear()
        excluded.extend(older)
        kept[company] = [doc_id for doc_id in ids if doc_id not in older]
        recent = sorted({int(end[:4]) for end in dated.values()}, reverse=True)
        if years:
            available = [year for year in years if recent and year <= recent[0]]
            preferred = {max(available): 1.20} if available else {}
        else:
            preferred = dict(zip(recent, (1.20, 1.05)))
        weights.update({doc_id: preferred[int(end[:4])] for doc_id, end in dated.items()
                        if doc_id not in older and int(end[:4]) in preferred})
    return kept, sorted(excluded), weights


def assess_query_coverage(query: str, chunks: list[dict], *, inventory: list[dict] | None = None,
                          as_of_date=None, version_registry=None, version_metadata=None) -> dict:
    """Apply registered-report coverage and, when configured, a publication cutoff."""
    from .report_governance import resolve_document_versions

    inventory = registered_documents(chunks) if inventory is None else inventory
    initial = _assess_coverage(query, inventory)
    if as_of_date is None and version_registry is None and not version_metadata and not any(
            doc.get("version_metadata") for doc in inventory):
        return initial
    governance = resolve_document_versions(inventory, as_of_date=as_of_date,
                                           version_registry=version_registry, version_metadata=version_metadata)
    if not governance["enabled"]:
        return initial
    active = set(governance["active_doc_ids"])
    available = [doc for doc in inventory if doc["doc_id"] in active]
    current = _assess_coverage(query, available)
    current["governance"] = governance

    # Resolve the requested issuer against the complete inventory. An excluded
    # issuer must not become an unscoped query against other issuers.
    matched = initial["matched_companies"]
    excluded = set()
    years = set(initial["requested_years"])
    for company in matched:
        documents = [doc for doc in inventory if company in doc["companies"]]
        requested_period = [doc for doc in documents
                            if any(int(end[:4]) in years for _, end in doc["periods"])]
        relevant = requested_period or documents
        if relevant and not any(doc["doc_id"] in active for doc in relevant):
            excluded.update(doc["doc_id"] for doc in relevant)
    if not active and inventory:
        excluded.update(doc["doc_id"] for doc in inventory)
    # The unfiltered inventory can guard against a missing issuer, but must
    # never supply report dates or refusal text after the disclosure cutoff.
    if excluded or set(matched) - set(current["matched_companies"]):
        cutoff = governance["as_of_date"]
        when = f"截至 {cutoff}" if cutoff else "按当前版本登记"
        current.update(allow_context=False, code="no_effective_report_version",
                       matched_companies=matched, requested_period=initial["requested_period"],
                       message=f"{when}无可用于所问公司或期间的有效财报。")
    return current


def _assess_coverage(query: str, inventory: list[dict]) -> dict:
    """Identify a provable *registered-report* coverage gap, not non-disclosure.

    Only explicit periods beyond all matched issuers’ known report ends are gated.
    Publication dates, retrieval scores and document filenames are never period
    evidence. Annual reports may contain quarterly/prior-year comparisons, so
    absence of a quarterly document alone does not reject those questions.
    Unknown/conflicting inventory remains unknown rather than becoming absent.
    """
    result = {"code": "coverage_not_assessed", "allow_context": True,
              "scope": "registered_report_periods_not_full_metric_validation",
              "requested_period": None, "matched_companies": [], "message": ""}
    # A publication year or an amount/count that resembles a year is not a
    # requested financial period. Future guidance may occur in an older report.
    years = {int(mention[1]) for mention in _report_year_mentions(query)}
    forward = bool(FORWARD_LOOKING.search(query))

    directory = CompanyDirectory(inventory)
    result["documents"] = []
    for doc in inventory:
        public_doc = {key: value for key, value in doc.items() if key != "_indexed_source_sha256"}
        if len(doc["companies"]) == 1:
            public_doc["aliases"] = sorted(set(doc["aliases"]) | directory.aliases_for(doc["companies"][0]))
        result["documents"].append(public_doc)
    match = directory.match_query(query)
    matching = match.companies if match.status in {"unique", "multiple"} else ()
    result["matched_companies"] = list(matching)
    result["company_match_status"] = match.status
    groups = {company: [doc["doc_id"] for doc in inventory if doc["companies"] == [company]]
              for company in matching}
    selected = [doc for doc in inventory if set(doc["companies"]).intersection(matching)]
    reliable_periods = bool(selected) and all(
        len(doc["periods"]) == 1 and len(doc["companies"]) == 1 for doc in selected)
    latest = max(doc["periods"][0][1] for doc in selected) if reliable_periods else ""
    uncovered = {year for year in years if f"{year}-01-01" > latest} if latest and not forward else set()
    covered = years - uncovered if latest and not forward else set()
    groups, excluded, weights = _report_routing(groups, inventory, years - uncovered or years, forward)
    result.update(requested_years=sorted(years), covered_years=sorted(covered), uncovered_years=sorted(uncovered),
                  excluded_older_doc_ids=excluded, query_statement_scope=_query_statement_scope(query),
                  report_year_weights=weights)
    if groups and all(groups.values()):
        result["matched_company_doc_ids"] = groups
        result["matched_doc_ids"] = sorted({doc_id for ids in groups.values() for doc_id in ids})
    if not matching or not years or forward:
        return result
    if not reliable_periods:
        result["code"] = "registered_period_unknown_or_conflicting"
        return result
    result["latest_registered_report_end"] = latest
    company = "、".join(matching)
    if len(years) > 1:
        if uncovered == years:
            labels = "、".join(f"{year}年" for year in sorted(years))
            result.update(code="outside_registered_report_periods", allow_context=False,
                          message=f"{company}已登记报告最晚截至{latest}，未覆盖所问的{labels}。")
        return result
    year = next(iter(years))
    quarter_match = re.search(r"(?:q\s*([1-4])(?!\d)|第?([一二三四1-4])季度|([一二三四])季报)", query, re.I)
    quarter = None
    if quarter_match:
        marker = next(value for value in quarter_match.groups() if value)
        quarter = int(marker) if marker.isdigit() else "一二三四".index(marker) + 1
    start = date(year, (quarter - 1) * 3 + 1 if quarter else 1, 1).isoformat()
    result["requested_period"] = {"year": year, "quarter": quarter, "start": start}
    if start > latest:
        label = f"{year}年第{quarter}季度" if quarter else f"{year}年"
        result.update(code="outside_registered_report_periods", allow_context=False,
                      message=f"根据当前索引无法确定：{company}已登记报告的期间最晚截至{latest}，"
                              f"未覆盖所问的{label}。相邻年度或其他公司的片段不能作为该期间指标的证据。"
                              "这是当前资料库的覆盖缺口，不能据此判断原报告是否披露。")
    else:
        result["code"] = "within_registered_time_range_not_metric_acceptance"
    return result


def _worker_main() -> None:
    request = json.load(sys.stdin)
    resolver = load_evidence_resolver(request["manifest_path"], in_process=True)
    result = resolve_chunk_evidence(request["chunk"], resolver, request.get("scope"), request["token_budget"])
    json.dump(result, sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    _worker_main()
