"""Context/parent integration contracts, without a model or Docling service."""
from copy import deepcopy
import unittest

from financial_report_rag.generation.context_formatter import ContextFormatConfig, format_contexts
from financial_report_rag.retrieval.evidence import count_context_tokens, resolver_scope
from financial_report_rag.retrieval.parent_document import ParentDocumentStore, expand_results_to_parents
from financial_report_rag.retrieval.vector_store import SearchResult


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=True, truncation=False):
        assert not truncation
        return list(text) + (["EOS"] if add_special_tokens else [])


class Resolver:
    tokenizer = CharacterTokenizer()
    records = {"report": {"doc_id": "report", "split": "development", "allowed_pages": [31]}}

    def resolve_evidence(self, reference, scope, token_budget):
        if reference.get("bad"):
            return {"ok": False, "failure": {"code": "reference_content_mismatch"}}
        text = "来源公司：比亚迪\n报告期：2025年\n指标 | 数值 | 单位\n销售占比 | 0.00% | %\n采购占比 | 1.15% | %"
        return {"ok": True, "evidence": {"text": text, "dedup_key": "report:table:21",
                "chunk_ref": {**reference, "physical_pages": [31], "row_indices": [0, 1]}}}


def hit(identifier, **fields):
    return SearchResult(score=0.8, rank=1, chunk={"chunk_id": identifier, "doc_id": "report",
                        "source": "report.pdf", "pages": [31], "text": "raw", **fields})


def native_hit(identifier="d2_1", **ref_fields):
    return hit(identifier, chunk_ref={"schema": "financial.native_table_source.v1", **ref_fields})


def config(**values):
    return ContextFormatConfig(max_chars_per_context=0, max_total_chars=0,
                               tokenizer=CharacterTokenizer(), token_budget=4096, **values)


class ContextEvidenceTests(unittest.TestCase):
    def test_native_hit_reads_complete_table_and_preserves_reference(self):
        result = format_contexts([native_hit()], config(evidence_resolver=Resolver()))
        self.assertEqual(result.skipped, [])
        for text in ("0.00%", "1.15%", "2025年", "单位"):
            self.assertIn(text, result.text)
        self.assertEqual(result.references[0]["native_evidence_ref"]["row_indices"], [0, 1])

    def test_native_missing_registry_fails_closed(self):
        result = format_contexts([native_hit()], config())
        self.assertEqual(result.contexts, [])
        self.assertEqual(result.skipped[0]["code"], "evidence_resolver_required")

    def test_invalid_native_ref_does_not_fallback_to_embedding_text(self):
        invalid = native_hit(bad=True)
        invalid.chunk["embedding_text"] = "stale source must not appear"
        result = format_contexts([invalid, hit("valid", embedding_text="safe")], config(evidence_resolver=Resolver()))
        self.assertEqual([c.chunk_id for c in result.contexts], ["valid"])
        self.assertNotIn("stale source", result.text)

    def test_damaged_native_adapter_reference_never_becomes_legacy_text(self):
        damaged = hit("native_table_damaged", embedding_text="must not pass", strategy_version="native_reviewed_table_facts_v1")
        result = format_contexts([damaged], config(evidence_resolver=Resolver()))
        self.assertEqual(result.contexts, [])
        self.assertEqual(result.skipped[0]["code"], "native_resolution_failure")

    def test_native_table_dedup_keeps_rank_and_later_evidence(self):
        result = format_contexts([native_hit(), native_hit("d2_2"), hit("later", embedding_text="later")],
                                 config(evidence_resolver=Resolver()))
        self.assertEqual([c.chunk_id for c in result.contexts], ["d2_1", "later"])
        self.assertEqual(result.skipped[0]["code"], "duplicate_evidence")

    def test_old_b_prefix_exact_and_untruncated(self):
        text = "来源公司：比亚迪\n来源报告期：2025-01-01至2025-12-31\n\n表格正文 0.00%"
        result = format_contexts([hit("B", embedding_text=text, text="表格正文 0.00%")], config(), query="占比", question_type="fact")
        self.assertEqual(result.contexts[0].text, text)

    def test_whole_evidence_budget_skip_does_not_block_later(self):
        cfg = config()
        cfg.token_budget = 100
        result = format_contexts([hit("large", embedding_text="a" * 110), hit("small", embedding_text="ok")], cfg)
        self.assertEqual([c.chunk_id for c in result.contexts], ["small"])
        self.assertEqual(result.skipped[0]["code"], "joined_context_over_budget")
        self.assertEqual(result.token_count, count_context_tokens(result.text, cfg.tokenizer))
        self.assertLessEqual(result.token_count, 100)

    def test_token_budget_includes_reference_headers_and_separators(self):
        h = hit("B", embedding_text="short")
        result = format_contexts([h], config())
        cfg = config()
        cfg.token_budget = result.token_count - 1
        self.assertEqual(format_contexts([h], cfg).contexts, [])
        cfg.token_budget = result.token_count
        self.assertEqual(len(format_contexts([h], cfg).contexts), 1)

    def test_char_budget_cannot_cut_fact(self):
        cfg = config(evidence_resolver=Resolver())
        cfg.max_chars_per_context = 10
        result = format_contexts([native_hit()], cfg)
        self.assertEqual(result.contexts, [])
        self.assertEqual(result.skipped[0]["code"], "whole_evidence_char_budget")

    def test_old_plain_context_behavior_remains(self):
        text = "旧正文中包含营业收入100亿元。"
        result = format_contexts([hit("plain", text=text)], ContextFormatConfig(), question_type="compare")
        self.assertEqual(result.contexts[0].text, text)
        self.assertEqual(result.references[0]["chunk_id"], "plain")

    def test_native_parent_preserves_source_and_distinct_tables(self):
        first, second = native_hit("d2_1"), native_hit("d2_2")
        original = deepcopy(first.chunk)
        expanded = expand_results_to_parents([first, second], ParentDocumentStore([first.chunk, second.chunk]), mode="page")
        self.assertEqual(len(expanded), 2)
        self.assertEqual(expanded[0].chunk, original)

    def test_b_parent_preserves_both_source_prefixes(self):
        first = hit("B1", embedding_text="来源公司：比亚迪\n第一表")
        second = hit("B2", embedding_text="来源报告期：2025年\n第二表")
        expanded = expand_results_to_parents([first], ParentDocumentStore([first.chunk, second.chunk]), mode="page", max_chars=5)
        result = format_contexts(expanded, config())
        self.assertIn(first.chunk["embedding_text"], result.text)
        self.assertIn(second.chunk["embedding_text"], result.text)
        self.assertEqual(expanded[0].chunk["child_hits"][0]["embedding_text"], first.chunk["embedding_text"])

    def test_large_b_parent_keeps_fitting_original_hit_whole(self):
        first = hit("B1", embedding_text="来源公司：比亚迪\n" + "甲" * 1000)
        neighbor = hit("B2", embedding_text="来源公司：比亚迪\n" + "乙" * 1000)
        parent = expand_results_to_parents([first], ParentDocumentStore([first.chunk, neighbor.chunk]), mode="page")
        self.assertGreater(len(parent[0].chunk["text"]), 1800)
        formatted = format_contexts(parent, ContextFormatConfig())
        self.assertEqual([c.chunk_id for c in formatted.contexts], ["B1", "B2"])
        self.assertEqual(formatted.contexts[0].text, first.chunk["embedding_text"])
        self.assertEqual(formatted.contexts[1].text, neighbor.chunk["embedding_text"])
        self.assertEqual(formatted.skipped, [])

    def test_prose_parent_preserves_and_resolves_native_neighbor(self):
        prose = hit("prose", text="本年度业务概况。")
        native = native_hit("native_table_neighbor")
        native.chunk["text"] = "unverified raw text must not appear"
        native.chunk["embedding_text_sha256"] = "preserved-contract-field"
        parents = expand_results_to_parents([prose], ParentDocumentStore([prose.chunk, native.chunk]), mode="page")
        stored = parents[0].chunk["parent_evidence"][0]
        self.assertEqual(stored["chunk_ref"], native.chunk["chunk_ref"])
        self.assertEqual(stored["embedding_text_sha256"], "preserved-contract-field")
        formatted = format_contexts(parents, config(evidence_resolver=Resolver()), question_type="compare")
        self.assertEqual([c.chunk_id for c in formatted.contexts], ["prose", "native_table_neighbor"])
        self.assertEqual(formatted.contexts[0].text, prose.chunk["text"])
        self.assertIn("0.00%", formatted.contexts[1].text)
        self.assertIn("1.15%", formatted.contexts[1].text)
        self.assertNotIn("unverified raw text", formatted.text)

    def test_optional_native_neighbor_failure_does_not_use_raw_text(self):
        prose = hit("prose", text="已验证普通正文")
        native = native_hit("native_table_bad", bad=True)
        native.chunk["embedding_text"] = "unsafe stale table"
        parents = expand_results_to_parents([prose], ParentDocumentStore([prose.chunk, native.chunk]), mode="page")
        formatted = format_contexts(parents, config(evidence_resolver=Resolver()), question_type="compare")
        self.assertEqual([c.chunk_id for c in formatted.contexts], ["prose"])
        self.assertNotIn("unsafe stale table", formatted.text)
        self.assertEqual(formatted.skipped[0]["code"], "reference_content_mismatch")

    def test_optional_neighbor_cannot_take_slot_from_later_ranked_hit(self):
        first = hit("B1", embedding_text="来源公司：甲\n第一条")
        neighbor = hit("neighbor", embedding_text="来源公司：甲\n可选相邻证据")
        second = hit("B2", source="other.pdf", embedding_text="来源公司：乙\n第二条")
        second.rank = 2
        original = [deepcopy(first), deepcopy(second)]
        parents = expand_results_to_parents([first, second], ParentDocumentStore([first.chunk, neighbor.chunk, second.chunk]), mode="page")
        cfg = config()
        cfg.max_contexts = 2
        formatted = format_contexts(parents, cfg)
        self.assertEqual([c.chunk_id for c in formatted.contexts], ["B1", "B2"])
        self.assertEqual(formatted.skipped[0], {"chunk_id": "neighbor", "code": "context_count_limit"})
        self.assertEqual([first, second], original)
        self.assertEqual([r.rank for r in parents], [1, 2])

    def test_optional_native_neighbor_cannot_take_budget_from_ranked_hit(self):
        first = hit("prose", text="第一条正文")
        neighbor = native_hit("native_table_neighbor")
        second = hit("B2", source="other.pdf", embedding_text="来源公司：乙\n第二条完整证据")
        second.rank = 2
        parents = expand_results_to_parents([first, second], ParentDocumentStore([first.chunk, neighbor.chunk, second.chunk]), mode="page")
        cfg = config(evidence_resolver=Resolver())
        cfg.max_contexts = 3
        expected = format_contexts([first, second], cfg, question_type="compare")
        cfg.token_budget = expected.token_count
        formatted = format_contexts(parents, cfg, question_type="compare")
        self.assertEqual([c.chunk_id for c in formatted.contexts], ["prose", "B2"])
        self.assertEqual(formatted.token_count, expected.token_count)
        self.assertTrue(any(s["chunk_id"] == "native_table_neighbor" and s["code"] == "joined_context_over_budget" for s in formatted.skipped))

    def test_native_neighbor_already_ranked_is_deduplicated(self):
        prose = hit("prose", text="普通正文")
        native = native_hit("native_table_neighbor")
        native.rank = 2
        parents = expand_results_to_parents([prose, native], ParentDocumentStore([prose.chunk, native.chunk]), mode="page")
        formatted = format_contexts(parents, config(evidence_resolver=Resolver()), question_type="compare")
        self.assertEqual([c.chunk_id for c in formatted.contexts], ["prose", "native_table_neighbor"])
        self.assertEqual(formatted.skipped[0]["code"], "duplicate_evidence")

    def test_multiple_child_hits_keep_original_rank_and_clean_prose(self):
        for ordinary_first in (True, False):
            with self.subTest(ordinary_first=ordinary_first):
                ordinary = hit("plain", text="独立普通正文")
                protected = hit("B1", embedding_text="来源公司：甲\n受保护数据")
                other = hit("B2", source="other.pdf", embedding_text="来源公司：乙\n中间排名命中")
                ordered = [ordinary, other, protected] if ordinary_first else [protected, other, ordinary]
                for rank, result in enumerate(ordered, 1):
                    result.rank = rank
                    result.score = 1 - rank / 10
                originals = deepcopy(ordered)
                parents = expand_results_to_parents(ordered, ParentDocumentStore([ordinary.chunk, protected.chunk, other.chunk]), mode="page")
                cfg = config()
                cfg.max_contexts = 3
                formatted = format_contexts(parents, cfg, question_type="compare")
                self.assertEqual([c.chunk_id for c in formatted.contexts], [r.chunk["chunk_id"] for r in ordered])
                self.assertEqual([c.score for c in formatted.contexts], [r.score for r in ordered])
                self.assertEqual(next(c.text for c in formatted.contexts if c.chunk_id == "plain"), "独立普通正文")
                self.assertEqual(ordered, originals)
                self.assertEqual(len(formatted.contexts), 3)

    def test_plain_parent_supplement_does_not_repeat_original_hit(self):
        original = hit("plain", text="原始正文命中")
        plain_neighbor = hit("plain_neighbor", text="可选其他正文")
        native = native_hit("native_table_neighbor")
        parents = expand_results_to_parents([original], ParentDocumentStore([original.chunk, plain_neighbor.chunk, native.chunk]), mode="page")
        formatted = format_contexts(parents, config(evidence_resolver=Resolver()), question_type="compare")
        self.assertEqual([c.chunk_id for c in formatted.contexts], ["plain", "native_table_neighbor", "plain_neighbor"])
        self.assertEqual(formatted.text.count("原始正文命中"), 1)
        self.assertEqual(len({ref["chunk_id"] for ref in formatted.references}), 3)

    def test_direct_result_input_order_is_unchanged(self):
        first = hit("first", text="第一条")
        second = hit("second", text="第二条")
        first.rank, second.rank = 9, 2
        formatted = format_contexts([first, second], config(), question_type="compare")
        self.assertEqual([c.chunk_id for c in formatted.contexts], ["first", "second"])

    def test_final_context_count_bound_includes_parent_expansion(self):
        first = hit("B1", embedding_text="来源公司：甲\n原始命中")
        neighbors = [hit(f"N{i}", embedding_text=f"来源公司：甲\n相邻证据{i}").chunk for i in range(4)]
        parents = expand_results_to_parents([first], ParentDocumentStore([first.chunk, *neighbors]), mode="page")
        cfg = config()
        cfg.max_contexts = 2
        formatted = format_contexts(parents, cfg)
        self.assertEqual([c.chunk_id for c in formatted.contexts], ["B1", "N0"])
        self.assertEqual([s["code"] for s in formatted.skipped], ["context_count_limit"] * 3)

    def test_mixed_splits_need_explicit_scope(self):
        resolver = Resolver()
        resolver.records = {"a": {"split": "development"}, "b": {"split": "holdout"}}
        with self.assertRaises(ValueError):
            resolver_scope(resolver)

    def test_budget_requires_exact_tokenizer(self):
        with self.assertRaises(ValueError):
            format_contexts([hit("x")], ContextFormatConfig(token_budget=4096))


class MainlineConfigurationTests(unittest.TestCase):
    def test_nested_embedding_identity_restores_query_and_service(self):
        from financial_report_rag.retrieval.embeddings import EmbeddingConfig, embedding_config_from_manifest
        manifest = {"model": "old-name", "backend": "ollama", "embedding": {
            "model": "qwen3-embedding:0.6b", "model_digest": "frozen-digest", "query_instruction": "Instruct: frozen\nQuery: ",
            "endpoint": "http://127.0.0.1:11434", "normalization": "explicit_l2_float32"}}
        result = embedding_config_from_manifest(manifest, EmbeddingConfig(normalize=False))
        self.assertEqual(result.model_name, "qwen3-embedding:0.6b")
        self.assertEqual(result.backend, "ollama")
        self.assertEqual(result.expected_digest, "frozen-digest")
        self.assertEqual(result.query_instruction, "Instruct: frozen\nQuery: ")
        self.assertTrue(result.normalize)
        manifest["embedding"]["normalization"] = "none"
        self.assertFalse(embedding_config_from_manifest(manifest).normalize)

    def test_legacy_embedding_config_preserves_defaults_and_flat_values(self):
        from financial_report_rag.retrieval.embeddings import EmbeddingConfig, embedding_config_from_manifest
        defaults = EmbeddingConfig(query_instruction="legacy instruction", batch_size=3)
        result = embedding_config_from_manifest({"model": "legacy-model", "normalize": False}, defaults)
        self.assertEqual(result.model_name, "legacy-model")
        self.assertEqual(result.query_instruction, defaults.query_instruction)
        self.assertEqual(result.batch_size, 3)
        self.assertFalse(result.normalize)

    def test_routed_consumer_uses_nested_identity(self):
        from pathlib import Path
        from unittest.mock import patch
        from financial_report_rag.retrieval.routed_retriever import RoutedRetriever, RoutedRetrieverConfig
        retriever = object.__new__(RoutedRetriever)
        retriever.config = RoutedRetrieverConfig()
        retriever.base_dir = Path.cwd()
        retriever.manifest = {"backend": "ollama", "embedding": {
            "model": "qwen3-embedding:0.6b", "query_instruction": "frozen-query:", "model_digest": "digest"}}
        with patch("financial_report_rag.retrieval.routed_retriever.FlagEmbeddingModel") as model:
            retriever._load_embedder()
        restored = model.call_args.args[0]
        self.assertEqual(restored.query_instruction, "frozen-query:")
        self.assertEqual(restored.expected_digest, "digest")
        self.assertEqual(restored.backend, "ollama")

    def test_registry_missing_or_tampered_is_not_silent(self):
        import hashlib
        import json
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from financial_report_rag.retrieval.evidence import configure_context_for_index
        directory = Path(tempfile.mkdtemp(prefix="financial_context_config_"))
        base = ContextFormatConfig(max_contexts=5)
        self.assertIs(configure_context_for_index(directory, base), base)
        registry = directory / "evidence_manifest.json"
        registry.write_text("{}")
        receipt = directory / "index_manifest.json"
        receipt.write_text(json.dumps({"evidence_manifest_sha256": hashlib.sha256(registry.read_bytes()).hexdigest()}))
        with patch("financial_report_rag.retrieval.evidence.load_evidence_resolver", return_value=Resolver()):
            restored = configure_context_for_index(directory, base)
            self.assertEqual(restored.max_contexts, 5)
            self.assertEqual(restored.token_budget, 4096)
        registry.write_text("{ } ")
        with self.assertRaises(ValueError):
            configure_context_for_index(directory, base)


class RealNativeContextTests(unittest.TestCase):
    """Real PDF/native artifact readback, with no model request."""
    @classmethod
    def setUpClass(cls):
        import importlib.util
        import json
        import os
        from pathlib import Path
        if importlib.util.find_spec("docling_core") is None:
            raise unittest.SkipTest("Real native context tests require the Docling environment")
        cls.tokenizer_path = os.environ.get("FINANCIAL_RAG_TOKENIZER_DIR")
        if not cls.tokenizer_path:
            raise unittest.SkipTest("Set FINANCIAL_RAG_TOKENIZER_DIR for real native context tests")
        from docling_core.types.doc.document import DoclingDocument
        from financial_report_rag.parsing import native_tables as native
        from financial_report_rag.processing import table_facts as facts
        cls.inputs = json.loads((Path(__file__).parent / "fixtures/byd_2025_native_tables.json").read_text())
        fixture_record = cls.inputs["record"]
        manifest_path = os.environ.get("FINANCIAL_RAG_NATIVE_MANIFEST")
        if not manifest_path:
            raise unittest.SkipTest("Set FINANCIAL_RAG_NATIVE_MANIFEST for real native context tests")
        manifest = json.loads(Path(manifest_path).read_text())
        doc_id = fixture_record["doc_id"]
        record = next(item for item in manifest["documents"] if item["doc_id"] == doc_id)
        for key in ("pdf_sha256", "parse_json_sha256", "document_version"):
            if record[key] != fixture_record[key]:
                raise ValueError(f"Native fixture identity mismatch: {key}")
        associations = manifest["associations"][doc_id]
        if associations != cls.inputs["associations"]:
            raise ValueError("Native fixture associations differ from the registered source")
        if not all(Path(record[key]).is_file() for key in ("pdf_path", "json_path")):
            raise FileNotFoundError("Real source artifacts specified by the manifest are unavailable")
        cls.inputs["record"] = record
        cls.tokenizer = native.load_tokenizer(cls.tokenizer_path)
        cls.resolver = native.EvidenceResolver([record], cls.tokenizer, {record["doc_id"]: cls.inputs["associations"]})
        doc = DoclingDocument.load_from_json(record["json_path"], allow_local_images=False)
        cls.chunks = []
        for ref in cls.inputs["table_refs"]:
            table = native._resolve(doc, ref)
            associations = cls.inputs["associations"][ref]
            proof = facts.company_proof_from_association(doc, record, next(a for a in associations if a["kind"] == "report_period"))
            rows = facts.build_facts(doc, table, record, associations, company_proof=proof)
            adapted = native.adapt_simple_table(doc, table, record, associations, cls.tokenizer)
            for source in adapted["chunks"]:
                cls.chunks.extend(facts.make_fact_chunks(rows, source, cls.tokenizer))

    def test_real_six_facts_read_back_and_forged_fact_is_rejected(self):
        from financial_report_rag.retrieval.evidence import resolve_chunk_evidence
        for chunk in self.chunks:
            result = resolve_chunk_evidence(chunk, self.resolver, None, 4096)
            self.assertTrue(result["ok"], result)
            for fact in chunk["facts"]:
                self.assertIn(fact["value_raw"], result["evidence"]["text"])
            self.assertEqual(result["evidence"]["fact_ids"], chunk["fact_ids"])
        forged = deepcopy(self.chunks[0])
        forged["facts"][0]["value_raw"] = "1.00"
        self.assertFalse(resolve_chunk_evidence(forged, self.resolver, None, 4096)["ok"])

    def test_real_process_boundary_restores_full_context(self):
        import json
        from pathlib import Path
        import sys
        import tempfile
        from financial_report_rag.retrieval.evidence import load_evidence_resolver, ProcessEvidenceResolver
        path = Path(tempfile.mkdtemp(prefix="financial_native_readback_")) / "evidence_manifest.json"
        record = self.inputs["record"]
        path.write_text(json.dumps({"documents": [record], "associations": {record["doc_id"]: self.inputs["associations"]},
                                   "tokenizer_path": self.tokenizer_path, "native_python": sys.executable}))
        resolver = load_evidence_resolver(path)
        self.assertIsInstance(resolver, ProcessEvidenceResolver)
        results = [SearchResult(score=1.0, rank=i + 1, chunk=chunk) for i, chunk in enumerate(self.chunks)]
        result = format_contexts(results, ContextFormatConfig(evidence_resolver=resolver, token_budget=4096,
                                 max_chars_per_context=0, max_total_chars=0))
        self.assertEqual(result.skipped, [])
        self.assertEqual(len(result.contexts), 2)
        for value in self.inputs["expected_values"]:
            self.assertIn(value, result.text)
        self.assertEqual(sum(len(ref["fact_ids"]) for ref in result.references), 6)
        self.assertLessEqual(result.token_count, 4096)

    def test_real_prose_parent_resolves_both_native_neighbors_in_process(self):
        import json
        from pathlib import Path
        import sys
        import tempfile
        from financial_report_rag.retrieval.evidence import load_evidence_resolver, ProcessEvidenceResolver
        record = self.inputs["record"]
        path = Path(tempfile.mkdtemp(prefix="financial_parent_readback_")) / "evidence_manifest.json"
        path.write_text(json.dumps({"documents": [record], "associations": {record["doc_id"]: self.inputs["associations"]},
                                   "tokenizer_path": self.tokenizer_path, "native_python": sys.executable}))
        resolver = load_evidence_resolver(path)
        self.assertIsInstance(resolver, ProcessEvidenceResolver)
        from docling_core.types.doc.document import DoclingDocument
        from financial_report_rag.parsing import native_tables as native
        doc = DoclingDocument.load_from_json(record["json_path"], allow_local_images=False)
        prose_ref = native.build_source_ref(doc, record, "#/texts/300")
        self.assertEqual(prose_ref["physical_pages"], [31])
        # The retrieval hit is constructed from an actual native p31 prose item.
        # Supply the same source field as the formal pipeline; the low-level
        # fact adapter intentionally leaves filesystem routing to its caller.
        neighbors = [{**chunk, "source": record["pdf_path"]} for chunk in self.chunks]
        plain = {"chunk_id": "real-prose-hit-routing-fixture", "doc_id": record["doc_id"],
                 "source": record["pdf_path"], "pages": prose_ref["physical_pages"],
                 "text": prose_ref["text"], "source_refs": [prose_ref], "chunk_type": "text"}
        parents = expand_results_to_parents([SearchResult(score=1.0, rank=1, chunk=plain)],
                    ParentDocumentStore([plain, *neighbors]), mode="page")
        self.assertEqual(len(parents[0].chunk["parent_evidence"]), 2)
        formatted = format_contexts(parents, ContextFormatConfig(max_contexts=3, evidence_resolver=resolver,
                    token_budget=4096, max_chars_per_context=0, max_total_chars=0), question_type="compare")
        self.assertEqual(formatted.skipped, [])
        self.assertEqual([c.chunk_id for c in formatted.contexts], [plain["chunk_id"], *[c["chunk_id"] for c in self.chunks]])
        self.assertEqual(formatted.contexts[0].text, plain["text"])
        self.assertEqual(sum(len(ref.get("fact_ids", [])) for ref in formatted.references), 6)
        for value in self.inputs["expected_values"]:
            self.assertIn(value, formatted.text)
        self.assertLessEqual(formatted.token_count, 4096)


if __name__ == "__main__":
    unittest.main()
