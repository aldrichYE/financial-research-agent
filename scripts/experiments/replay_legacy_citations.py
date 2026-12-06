"""Replay nine saved candidates through the application's citation path."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pymupdf
from streamlit.testing.v1 import AppTest

from demo.app import read_pdf_bytes, resolve_source_path
from financial_report_rag.generation.answer_service import answer_question
from financial_report_rag.retrieval.index_identity import read_index_identity
from financial_report_rag.retrieval.vector_store import SearchResult


# F01 audit row, archived development query, retrieval lane, expected physical pages.
SAMPLES = [
    (6741, "dev_04", "fused_before_compare", [10, 11]),
    (6742, "dev_01", "selected_child_results", [10, 11]),
    (6743, "dev_03", "bm25_candidates", [5, 6]),
    (6744, "dev_02", "selected_child_results", [5, 6]),
    (6745, "dev_09", "bm25_candidates", [31]),
    (6746, "dev_09", "bm25_candidates", [31]),
    (6748, "dev_06", "fused_before_compare", [40]),
    (6750, "dev_06", "fused_before_compare", [40]),
    (6753, "dev_07", "selected_child_results", [33]),
]


def check_old_refs(pdf, chunk):
    """Use the historical PyMuPDF block/line policy to check every printed quote and bbox."""
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    pages = {p: pdf[p - 1].get_text("dict", flags=flags)["blocks"] for p in chunk["context_pages"]}
    for ref in chunk["source_refs"]:
        block, line = ref["source_id"].split(":")[-2:]
        raw = pages[ref["page"]][int(block[1:])]["lines"][int(line[1:])]
        assert "".join(s["text"] for s in raw["spans"]) == ref["quote"], ref
        assert max(abs(a - b) for a, b in zip(raw["bbox"], ref["bbox"])) < 0.1, ref


def show_pdf_download(ref):
    from demo.app import render_pdf_downloads
    render_pdf_downloads([ref])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    identity = read_index_identity(args.index_dir)
    rows = [json.loads(line) for line in (args.index_dir / "chunks_meta.jsonl").read_text().splitlines()]
    archived = {q["question"]["id"]: q["mainline"]["record"]
                for q in json.loads(args.receipt.read_text())["results"]}
    for number, question_id, lane, expected_pages in SAMPLES:
        row = rows[number - 1]
        record = archived[question_id]
        assert record["index_identity"]["manifest_sha256"] == identity["manifest_sha256"]
        hit, = [h for h in record["retrieval_trace"][lane] if h["chunk"]["chunk_id"] == row["chunk_id"]]
        saved = hit["chunk"]
        assert all(saved[k] == row[k] for k in ("doc_id", "source_sha256", "text", "pages", "source_refs"))
        result = SearchResult(score=hit["score"], rank=hit["rank"], chunk=saved)
        # This fixes the candidate at the retrieval boundary; the formatter, resolver and PDF reader are real.
        routed = SimpleNamespace(results=[result], question_type="fact", strategy="saved-hit-replay")
        retriever = SimpleNamespace(index_dir=args.index_dir, metadata=rows, retrieve=lambda *a, **kw: routed)
        query = "上汽2024年经营活动产生的现金流量净额是多少？" if number == 6743 else "请查看该报告的披露原文。"
        reply, execution = answer_question(lambda: retriever, query, index_identity=identity,
                                          client_factory=None, dry_run=True)
        assert execution, reply
        ref, = execution["formatted"].references
        assert reply["scope"]["sources"] == [{k: ref[k] for k in ("ref_id", "source", "pages")}]
        assert ref["chunk_id"] == saved["chunk_id"] and ref["pages"] == expected_pages, ref
        pdf_path = resolve_source_path(ref["source"])
        pdf_bytes = read_pdf_bytes(str(pdf_path))
        assert hashlib.sha256(pdf_bytes).hexdigest() == saved["source_sha256"]
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
            if "facts" in row:
                facts = row["facts"]
                assert set(row["fact_ids"]) <= set(ref["fact_ids"])
                assert ref["native_evidence_ref"]["object_ref"] == row["source_chunk_ref"]["object_ref"]
                assert all(any(f["value_raw"] in pdf[p-1].get_text() for p in expected_pages) for f in facts)
                checked = f'{len(ref["fact_ids"])} 个回读事实'
            else:
                check_old_refs(pdf, saved)
                checked = f'{len(saved["source_refs"])} 个原文行与框'
                if number == 6743:
                    header = "".join(pdf[4].get_text().split())
                    body = "".join(pdf[5].get_text().split())
                    assert all(t in header for t in ("2024年", "币种：人民币", "单位：元"))
                    assert "经营活动产生的现金流量净额69,267,789,561.24" in body
                    ui = AppTest.from_function(show_pdf_download, args=(ref,)).run()
                    assert not ui.exception and not ui.warning
                    assert len(ui.get("download_button")) == 1
        print(f'L{number} {question_id} {lane} #{hit["rank"]} {ref["ref_id"]} {pdf_path.name}'
              f' {ref["pages"]} {checked} {ref["chunk_id"]}', flush=True)


if __name__ == "__main__":
    main()
