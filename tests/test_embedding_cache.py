"""Mock-only cache integrity tests; no real embedding model is loaded."""
from argparse import Namespace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

PATH = Path(__file__).resolve().parents[1] / "scripts/retrieval/build_faiss_index.py"
spec = importlib.util.spec_from_file_location("legacy_faiss_builder", PATH)
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class FakeEmbedder:
    inputs = []
    def __init__(self, config):
        self.config = config
    def encode_passages(self, texts):
        self.inputs.append(list(texts))
        return np.array([[1, 0] for _ in texts], dtype=np.float32)


class EmbeddingCacheTests(unittest.TestCase):
    def setUp(self):
        # Preserve individual test artifacts; no recursive cleanup is permitted.
        self.path = Path(tempfile.mkdtemp(prefix="financial-embedding-cache-"))
        self.config = builder.EmbeddingConfig(model_name="mock", backend="sentence-transformers")
        self.chunks = [{"chunk_id": "a", "text": "body", "embedding_text": "来源公司：示例\nbody"},
                       {"chunk_id": "b", "text": "second"}]
        FakeEmbedder.inputs = []

    def encode(self, chunks=None, config=None, force=False):
        with patch.object(builder, "FlagEmbeddingModel", FakeEmbedder):
            return builder.encode_or_load_vectors(chunks or self.chunks, self.path, config or self.config, force)

    def test_exact_inputs_and_reuse_without_model(self):
        self.encode()
        self.assertEqual(FakeEmbedder.inputs, [["来源公司：示例\nbody", "second"]])
        with patch.object(builder, "FlagEmbeddingModel", side_effect=AssertionError("Must reuse")):
            _, status = builder.encode_or_load_vectors(self.chunks, self.path, self.config, False)
        self.assertEqual(status, "reused")

    def test_same_row_count_changed_text_is_rejected(self):
        self.encode()
        changed = [{**self.chunks[0], "embedding_text": "changed"}, self.chunks[1]]
        with self.assertRaisesRegex(SystemExit, "exact input text"):
            self.encode(changed)

    def test_reordered_ids_are_rejected(self):
        self.encode()
        with self.assertRaisesRegex(SystemExit, "Ordered IDs"):
            self.encode(self.chunks[::-1])

    def test_full_configuration_change_is_rejected(self):
        self.encode()
        changed = builder.EmbeddingConfig(**{**vars(self.config), "query_instruction": "different"})
        with self.assertRaisesRegex(SystemExit, "configuration"):
            self.encode(config=changed)

    def test_vector_bytes_are_verified(self):
        self.encode()
        np.save(self.path / "embeddings.npy", np.array([[0, 1], [0, 1]], dtype=np.float32))
        with self.assertRaisesRegex(SystemExit, "bytes changed"):
            self.encode()

    def test_unidentified_legacy_matrix_fails_closed(self):
        np.save(self.path / "embeddings.npy", np.array([[1, 0], [1, 0]], dtype=np.float32))
        with self.assertRaisesRegex(SystemExit, "cannot be verified"):
            self.encode()

    def test_explicit_force_reencodes_and_updates_identity(self):
        self.encode()
        changed = [{**self.chunks[0], "embedding_text": "new exact text"}, self.chunks[1]]
        _, status = self.encode(changed, force=True)
        self.assertEqual(status, "encoded")
        self.assertEqual(FakeEmbedder.inputs[-1][0], "new exact text")
        self.assertEqual(json.loads((self.path / "embeddings.cache.json").read_text())["identity"],
                         builder.embedding_cache_identity(changed, self.config))

    def test_native_facts_rejected_before_any_model_or_cache(self):
        for indicator in ({"chunk_type": "table_fact"}, {"source_chunk_ref": {}}, {"facts": []}):
            with self.assertRaisesRegex(SystemExit, "--table-strategy native_facts"):
                self.encode([{**self.chunks[0], **indicator}])
        self.assertFalse((self.path / "embeddings.npy").exists())
        self.assertEqual(FakeEmbedder.inputs, [])

    def test_native_facts_without_text_not_silently_filtered(self):
        path = self.path / "native.jsonl"
        path.write_text(json.dumps({"chunk_id": "n", "chunk_type": "table_fact", "embedding_text": "fact"}) + "\n")
        with self.assertRaisesRegex(SystemExit, "native_facts"):
            builder.load_chunks(path, 0)

    def test_cache_failure_preserves_existing_metadata(self):
        self.encode()
        metadata = self.path / "chunks_meta.jsonl"
        metadata.write_text("existing metadata bytes\n")
        changed = [{**self.chunks[0], "embedding_text": "different"}, self.chunks[1]]
        chunks_path = self.path / "changed.jsonl"
        chunks_path.write_text("\n".join(json.dumps(c) for c in changed))
        args = Namespace(chunks=str(chunks_path), output_dir=str(self.path), limit=0,
                         model="mock", backend="sentence-transformers", batch_size=16,
                         max_length=512, no_normalize=False, use_fp16=False, force_embeddings=False)
        with patch.object(builder, "parse_args", return_value=args):
            with self.assertRaises(SystemExit):
                builder.main()
        self.assertEqual(metadata.read_text(), "existing metadata bytes\n")


if __name__ == "__main__":
    unittest.main()
