#!/usr/bin/env python3
"""Build a resumable local FAISS index using the Bailian cloud embedding API."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from financial_report_rag.ingestion.hybrid_index import build_cloud_vector_index
from financial_report_rag.retrieval.embeddings import CLOUD_BACKEND, CLOUD_MODEL, EmbeddingConfig
from financial_report_rag.retrieval.index_identity import default_bm25_index_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-index", type=Path, help="源纯 BM25 索引，默认自动发现 v3")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "data/processed/hybrid_auto_2023_2025_v3_bailian_v4_1024/index")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--batch-size", type=int, default=10)
    args = parser.parse_args()
    try:
        report = build_cloud_vector_index(
            args.source_index or default_bm25_index_dir(ROOT), args.output_dir,
            cache_dir=args.cache_dir, resume=args.resume, config=EmbeddingConfig(
                model_name=CLOUD_MODEL, backend=CLOUD_BACKEND, batch_size=args.batch_size, base_url=args.base_url),
        )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"建库失败：{exc}\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
