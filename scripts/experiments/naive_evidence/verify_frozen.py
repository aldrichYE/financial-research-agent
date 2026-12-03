"""Compare the N1a digest from frozen predictions; never open a gold or grading file."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

import jsonschema

import baseline
from binding import bind_citations
from run import NATIVE, PAGES, SEAL, native_reader, verify

PREDICTIONS = "4774d4b5a8d200c70a6c79e8bd8e99456e8d640ced0d9eebde95bcbd99f807ca"
EXPECTED = "396187d02849fd62440aafe90c6cd0151163d03b8984492bbe3ce9cddae7d581"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def replay(archive, pdf, parsed):
    verify(pdf, baseline.CONFIG["pdf_sha256"])
    verify(parsed, NATIVE)
    page_bytes = subprocess.check_output(["pdftotext", "-enc", "UTF-8", "-eol", "unix", str(pdf), "-"])
    if digest(page_bytes) != PAGES:
        raise ValueError("Frozen PDF extraction differs")
    pages = page_bytes.decode().split("\f")[:-1]
    native = native_reader(pdf, parsed)
    count = 0
    result = hashlib.sha256()
    with ZipFile(archive) as source:
        predictions = source.read("naive-answers/answers.jsonl")
        if digest(predictions) != PREDICTIONS or digest(source.read("naive/seal.json")) != SEAL:
            raise ValueError("Unexpected frozen predictions or baseline")
        for line in predictions.splitlines():
            original = json.loads(line)
            group, uid = original["id"].split("/")
            if group != "BYD64":
                continue
            encoded = source.read("naive-prepared/" + original["packet"])
            if not original["ok"] or digest(encoded) != original["packet_sha256"]:
                raise ValueError("Frozen record/packet mismatch")
            packet = json.loads(encoded)
            if packet["id"] != original["id"] or packet["payload"]["question"] != original["question"]:
                raise ValueError("Frozen record/question mismatch")
            raw, audit = bind_citations(original["model_output"], packet, pages, native)
            jsonschema.validate(raw, baseline.SCHEMA)
            wire, _ = baseline.compatibility(raw, packet)
            text = "\n".join([*(item["text"] for item in wire["findings"]), *wire["gaps"]])
            citations = "\n".join(
                f"[PDF {c['evidence']['physical_page']}, {c['evidence']['chunk_id']}] {c['quote']}"
                for item in wire["findings"] for c in item["citations"]
            )
            record = dict(id=uid, question=original["question"], status=wire["status"], wire=wire,
                          rendered="\n".join(value for value in (text, citations) if value),
                          source_packet_sha256=original["packet_sha256"], audit=audit)
            result.update(baseline.serialize(record).encode())
            count += 1
    if count != 64 or result.hexdigest() != EXPECTED:
        raise ValueError(f"N1a replay mismatch for {count} receipts ({result.hexdigest()})")
    print(f"{count} N1a records reproduced; SHA-256 {EXPECTED}; model calls: 0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts-archive", required=True, type=Path)
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument("--native-json", required=True, type=Path)
    args = parser.parse_args()
    replay(args.receipts_archive, args.pdf, args.native_json)
