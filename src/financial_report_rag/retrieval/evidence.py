"""Native evidence readback and legacy evidence text selection.

Only an explicitly supplied registry selects files. A retrieved chunk cannot
choose a PDF, parse cache, tokenizer, or association file to open.
"""
from __future__ import annotations

import hashlib
import json
import os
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


def _worker_main() -> None:
    request = json.load(sys.stdin)
    resolver = load_evidence_resolver(request["manifest_path"], in_process=True)
    result = resolve_chunk_evidence(request["chunk"], resolver, request.get("scope"), request["token_budget"])
    json.dump(result, sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    _worker_main()
