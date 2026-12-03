"""Rebuild the A baseline and bind N1a citations using explicit inputs."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess

import jsonschema

import baseline
from binding import bind_citations

HERE = Path(__file__).resolve().parent
SEAL = "cb95fa36028d116bae42604b8539ab4c5764223a4577e742c1f5309ea0f2ed64"
PAGES = "4fa2b50c23874e8c90ab614bc514ce6292d50397c10820113827407428956128"
INDEX = "f07d459f8449c48e1d49fab3cdd3a7646ce832246007a31f4c3ad8e0547cfc44"
BUILD = "9c2be674ea7da2f0e6f7abc3b1075a8c42c4c523d45cee1f15af1b81d9197ce9"
NATIVE = "e5c3a76ba4342aa626863752b924cce76d2922e19c875dfd32055d8d43c616ec"
CONFIG = "071db296c082aae2c3959d39cfa7bee8594d73a6cc64d6ed0dae02ab46ca2845"
SCHEMA = "a6de0aade6680aae9489aeb91f51f40405b04d1f5ee263e3c54a95afa902c69e"
PROMPT = "7a96808d74b72a93aa6f2f440d2a8cb0914b6d00c3f94b5a03bebba195e4f1e9"


def read(path):
    return json.loads(path.read_bytes())


def verify(path, digest):
    if baseline.sha(path) != digest:
        raise ValueError(f"Unexpected content for {path.name}")


def prepare(pdf, questions, output):
    output.mkdir(parents=True, exist_ok=False)
    baseline.build(pdf, output)
    verify(output / "pages.txt", PAGES)
    verify(output / "index.jsonl", INDEX)
    verify(output / "build.json", BUILD)
    baseline.prepare(questions, output, output / "packets", SEAL)


def native_reader(pdf, parsed):
    from financial_report_rag.contracts import DocumentVersion
    from financial_report_rag.evidence import EvidenceReader

    verify(parsed, NATIVE)
    version = DocumentVersion(doc_id="annual-report", pdf_sha256=baseline.CONFIG["pdf_sha256"], parse_sha256=NATIVE)
    reader = EvidenceReader({version: (pdf, parsed)})

    @lru_cache(maxsize=None)
    def get_texts(page):
        return reader.page_texts(version, visible_pages={page})

    return get_texts


def answer(args):
    verify(args.pdf, baseline.CONFIG["pdf_sha256"])
    # Read the original again before binding any quote to a physical page.
    pages = subprocess.check_output(["pdftotext", "-enc", "UTF-8", "-eol", "unix", str(args.pdf), "-"])
    if hashlib.sha256(pages).hexdigest() != PAGES:
        raise ValueError("PDF extraction differs from the frozen pages")
    packet_path = args.packet
    manifest = read(packet_path.parent / "manifest.json")
    if manifest["seal_sha256"] != SEAL or packet_path.name not in manifest["packets"]:
        raise ValueError("Packet absent from A manifest")
    digest = manifest["packets"][packet_path.name]
    verify(packet_path, digest)
    packet = read(packet_path)
    native = native_reader(args.pdf, args.native_json) if args.native_json else None
    if args.receipt:
        original = read(args.receipt)
        if (original.get("ok") is not True or original.get("id") != packet["id"]
                or original.get("packet_sha256") != digest
                or original.get("question") != packet["payload"]["question"]):
            raise ValueError("Model receipt does not match the selected packet")
        raw = original["model_output"]
        source = "receipt"
        stats = []
    else:
        from deepseek_model import DeepSeekModel
        verify(HERE / "deepseek_model.py", baseline.CONFIG["client_sha256"])
        verify(HERE / "prompt.txt", PROMPT)
        model = DeepSeekModel()
        raw = model.generate((HERE / "prompt.txt").read_text().rstrip("\n"), packet["payload"],
                             schema=baseline.SCHEMA, max_tokens=baseline.CONFIG["max_tokens"])
        source = "live"
        stats = model.stats

    jsonschema.validate(raw, baseline.SCHEMA)
    rebound, audit = bind_citations(raw, packet, pages.decode().split("\f")[:-1], native)
    wire, _ = baseline.compatibility(rebound, packet)
    return {"id": packet["id"], "mode": source, "packet_sha256": digest,
            "native_lookup": native is not None, "model_calls": stats,
            "model_output": raw, "answer": wire, "citation_audit": audit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepared = commands.add_parser("prepare", help="Build A and retrieve evidence for a JSON/JSONL question list")
    prepared.add_argument("--pdf", type=Path, required=True)
    prepared.add_argument("--questions", type=Path, required=True)
    prepared.add_argument("--out", type=Path, required=True, help="New directory")
    answers = commands.add_parser("answer", help="Bind the citations of one model response")
    answers.add_argument("--pdf", type=Path, required=True)
    answers.add_argument("--packet", type=Path, required=True)
    answers.add_argument("--native-json", type=Path, help="Optional original Docling parse for native pointers")
    mode = answers.add_mutually_exclusive_group(required=True)
    mode.add_argument("--receipt", type=Path, help="Existing per-question model receipt")
    mode.add_argument("--live", action="store_true", help="Call the official model once")
    args = parser.parse_args()
    verify(HERE / "config.json", CONFIG)
    verify(HERE / "schema.json", SCHEMA)
    if args.command == "prepare":
        prepare(args.pdf, args.questions, args.out)
    else:
        print(baseline.serialize(answer(args)), end="")


if __name__ == "__main__":
    main()
