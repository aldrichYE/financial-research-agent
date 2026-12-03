"""Compare A/B/C evidence packets and reproduce their historical seals offline."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
sys.path.insert(0, str(HERE.parent / "naive_evidence"))

import baseline
from projection import project_parts, structural_chunks
from retrieval import build_arms

ARCHIVE = "5b8523940e4d5f6c073545687494d8af67ea391ed13f2e294c8b5a82d81e1a4d"
SEAL = "cb95fa36028d116bae42604b8539ab4c5764223a4577e742c1f5309ea0f2ed64"
PAGES = "4fa2b50c23874e8c90ab614bc514ce6292d50397c10820113827407428956128"
INDEX = "f07d459f8449c48e1d49fab3cdd3a7646ce832246007a31f4c3ad8e0547cfc44"
NATIVE = "e5c3a76ba4342aa626863752b924cce76d2922e19c875dfd32055d8d43c616ec"


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False)


def retrieval_arms(output, native, registration_bytes):
    if baseline.sha(output / "pages.txt") != PAGES or baseline.sha(output / "index.jsonl") != INDEX:
        raise ValueError("A input files do not match the frozen baseline")
    if sha256(registration_bytes).hexdigest() != "8af35e67a9b5114961db5eab81f69c2112367ef7cb4bdf4fab1e5dc60e933322":
        raise ValueError("Unexpected Docling bridge registration")
    registration = json.loads(registration_bytes)
    if (registration["pdf_sha256"] != baseline.CONFIG["pdf_sha256"]
            or registration["native_sha256"] != NATIVE
            or registration["outputs"]["chunks.jsonl"] != sha256(native).hexdigest()):
        raise ValueError("Unexpected Docling bridge source")
    rows = [json.loads(line) for line in native.splitlines()]
    if any(c["pdf_sha256"] != registration["pdf_sha256"] or c["native_sha256"] != NATIVE for c in rows):
        raise ValueError("Docling bridge row from a different source")
    pages = (output / "pages.txt").read_text().split("\f")[:-1]
    return build_arms(
        [json.loads(line) for line in (output / "index.jsonl").read_text().splitlines()],
        structural_chunks(pages, baseline.CONFIG, baseline.tokens), rows, baseline.tokens,
    )


def evaluate(arm, chunks, questions, directory):
    directory.mkdir()
    lookup = {record["chunk_id"]: record for record in chunks}
    if len(lookup) != len(chunks):
        raise ValueError("Duplicate chunk IDs")
    index = directory / "index.jsonl"
    with index.open("x", encoding="utf-8") as handle:
        for chunk in chunks:
            segments = chunk["segments"]
            text = "\n".join(segment["text"] for segment in segments)
            start = segments[0].get("start") or 0
            row = dict(chunk_id=chunk["chunk_id"], physical_page=segments[0]["page"],
                       start=start, end=start + len(text), text=text, tokens=chunk["tokens"])
            handle.write(baseline.serialize(row))
    write_json(directory / "segments.json", lookup)
    pin = baseline.sha(index)
    ranked = directory / "ranked"
    baseline.prepare(questions, directory, ranked, SEAL if arm == "A" else pin)
    packets = {}
    manifest = json.loads((ranked / "manifest.json").read_bytes())
    for name in manifest["packets"]:
        packet = json.loads((ranked / name).read_bytes())
        evidence = [part for row in packet["payload"]["evidence"]
                    for part in project_parts(lookup[row["chunk_id"]], row["text"])]
        if sum(len(row["text"]) for row in evidence) > packet["source_chars"] or packet["source_chars"] > 3000:
            raise ValueError("Projected context exceeds the character budget")
        if arm in ("A", "B") and evidence != packet["payload"]["evidence"]:
            raise ValueError("Projection of single-page input changed its text")
        packet["payload"]["evidence"] = evidence
        packets[packet["id"]] = packet
    write_json(directory / "packets.json", packets)
    return dict(index=pin, packets=baseline.sha(directory / "packets.json"),
                segments=baseline.sha(directory / "segments.json"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base-run", type=Path, required=True, help="Build directory from naive_evidence/run.py prepare")
    assets = cli.add_mutually_exclusive_group(required=True)
    assets.add_argument("--archive", type=Path, help="Reviewer archive, for --verify-frozen only")
    assets.add_argument("--docling-assets", type=Path, help="Public chunks.jsonl and receipt.json for --questions")
    cli.add_argument("--out", required=True, type=Path, help="New directory")
    inputs = cli.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--questions", type=Path, help="Your JSON/JSONL questions with unique IDs")
    inputs.add_argument("--verify-frozen", action="store_true", help="Reviewer replay using historical question inputs")
    args = cli.parse_args()
    if args.verify_frozen != (args.archive is not None):
        cli.error("--verify-frozen requires --archive; --questions requires --docling-assets")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    if args.docling_assets:
        run(args, args.questions, (args.docling_assets / "chunks.jsonl").read_bytes(),
            (args.docling_assets / "receipt.json").read_bytes())
        return
    if baseline.sha(args.archive) != ARCHIVE:
        raise ValueError("Unexpected N2 asset archive")
    with ZipFile(args.archive) as source:
        # Only the request inputs and packet hashes enter this replay.
        with NamedTemporaryFile(dir=args.out, suffix=".json", mode="wb") as file:
            file.write(source.read("independent/all-queries.json"))
            file.flush()
            seals = run(args, Path(file.name), source.read("sources/docling/chunks.jsonl"),
                        source.read("sources/docling/receipt.json"))
        reference = json.loads(source.read("independent/run/sealed-packets.json"))
        if seals != reference:
            raise ValueError("Rebuilt A/B/C indexes, segment maps or packets differ from the frozen run")
        receipts = json.loads(source.read("independent/run/sealed-answers.json"))
        if len(receipts) != 54:
            raise ValueError("Unexpected historical receipt count")
        for name, expected in receipts.items():
            body = source.read("independent/run/answers/" + name)
            response = json.loads(body)
            if (sha256(body).hexdigest() != expected or response["stats"]["model"] != "deepseek-flash"
                    or response["receipt"]["identity"]["http"] != 200):
                raise ValueError("Historical model receipt changed")
        print("82 x 3 packets, indexes and segment maps matched; 54 historical receipts verified; new model calls: 0")


def run(args, questions, native, registration):
    arms = retrieval_arms(args.base_run, native, registration)
    if [len(arm) for arm in arms.values()] != [540, 514, 2737]:
        raise ValueError("Unexpected A/B/C index sizes")
    seals = {name: evaluate(name, chunks, questions, args.out / name) for name, chunks in arms.items()}
    write_json(args.out / "sealed-packets.json", seals)
    return seals


if __name__ == "__main__":
    main()
