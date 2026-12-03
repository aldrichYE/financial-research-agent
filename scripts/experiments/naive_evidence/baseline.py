"""Frozen Poppler, jieba and BM25 experiment. Paths come from the caller."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess

import jieba
import rank_bm25

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
SCHEMA = json.loads((HERE / "schema.json").read_text())
TOKENIZER = jieba.Tokenizer()


def serialize(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_new(path, value):
    with path.open("x", encoding="utf-8") as handle:
        handle.write(value)


def tokens(text):
    return [term.strip().lower() for term in TOKENIZER.lcut_for_search(text, HMM=True) if term.strip()]


def versions():
    return {
        "python": platform.python_version(),
        "packages": {p: importlib.metadata.version(p) for p in ("jieba", "rank-bm25", "numpy", "jsonschema")},
        "jieba_dict_sha256": sha(Path(jieba.__file__).parent / "dict.txt"),
    }


def build(pdf, directory):
    if sha(pdf) != CONFIG["pdf_sha256"]:
        raise ValueError("PDF SHA-256 mismatch")
    executable = shutil.which("pdftotext")
    if not executable:
        raise ValueError("pdftotext unavailable")
    version = subprocess.run([executable, "-v"], capture_output=True, check=True).stderr.decode().splitlines()[0]
    read_bytes = subprocess.check_output([executable, "-enc", "UTF-8", "-eol", "unix", str(pdf), "-"])
    text = read_bytes.decode("utf-8")
    pages = text.split("\f")
    if pages.pop() != "" or len(pages) != CONFIG["physical_pages"]:
        raise ValueError("Unexpected PDF physical page count or separators")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "pages.txt").open("xb") as handle:
        handle.write(read_bytes)
    count = 0
    size = CONFIG["chunk_size"]
    step = size - CONFIG["chunk_overlap"]
    with (directory / "index.jsonl").open("x", encoding="utf-8") as index:
        for page_num, page in enumerate(pages, 1):
            for start in range(0, len(page), step):
                part = page[start:start + size]
                if part.strip():
                    row = {"chunk_id": f"p{page_num:03}-c{start:05}", "physical_page": page_num,
                           "start": start, "end": start + len(part), "text": part, "tokens": tokens(part)}
                    index.write(serialize(row))
                    count += 1
                if start + size >= len(page):
                    break
    build_info = {"pdf_sha256": sha(pdf), "physical_pages": len(pages), "chunks": count,
                  "pages_sha256": sha(directory / "pages.txt"), "index_sha256": sha(directory / "index.jsonl"),
                  "pdftotext": version, "runtime": versions()}
    write_new(directory / "build.json", serialize(build_info))
    print(serialize(build_info), end="")


def question_rows(path):
    text = path.read_text(encoding="utf-8")
    rows = json.loads(text) if text.lstrip().startswith("[") else [json.loads(line) for line in text.splitlines() if line.strip()]
    result = []
    seen = set()
    for item in rows:
        row_id = next((item[key] for key in ("id", "qid", "question_id") if key in item), None)
        question = item.get("question")
        if not isinstance(row_id, (str, int)) or isinstance(row_id, bool) or str(row_id) in seen or not isinstance(question, str) or not question.strip():
            raise ValueError("Each question requires a unique id and nonempty raw question")
        seen.add(str(row_id))
        result.append((row_id, question))
    if not result:
        raise ValueError("Empty question input")
    return result


def prepare(questions, index_dir, out, seal_sha256):
    rows = question_rows(questions)
    chunks = [json.loads(line) for line in (index_dir / "index.jsonl").read_text().splitlines()]
    index = rank_bm25.BM25Okapi([row["tokens"] for row in chunks], **CONFIG["bm25"])
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    for number, (row_id, question) in enumerate(rows, 1):
        scores = index.get_scores(tokens(question))
        ranked = sorted(range(len(chunks)), key=lambda i: -scores[i])[:CONFIG["top_k"]]
        trace = []
        evidence = []
        remaining = CONFIG["evidence_character_cap"]
        for rank, i in enumerate(ranked, 1):
            row = chunks[i]
            part = row["text"][:remaining]
            trace.append({"rank": rank, "score": float(scores[i]), "chunk_id": row["chunk_id"], "physical_page": row["physical_page"],
                          "start": row["start"], "end": row["end"], "sent_chars": len(part)})
            if part:
                evidence.append({"chunk_id": row["chunk_id"], "physical_page": row["physical_page"], "text": part})
                remaining -= len(part)
        packet = {"id": row_id, "ordinal": number, "trace": trace, "source_chars": CONFIG["evidence_character_cap"] - remaining,
                  "payload": {"question": question, "evidence": evidence}}
        name = f"{number:05}.json"
        write_new(out / name, serialize(packet))
        files[name] = sha(out / name)
    write_new(out / "manifest.json", serialize({"seal_sha256": seal_sha256, "questions_sha256": sha(questions), "packets": files}))
    print(f"Prepared {len(files)} questions; manifest SHA-256 {sha(out / 'manifest.json')}")


def compatibility(raw, packet):
    sources = {row["chunk_id"]: row for row in packet["payload"]["evidence"]}
    findings = []
    audit = []
    for finding in raw["findings"]:
        cites = []
        for cit in finding["citations"]:
            chunk = sources.get(cit["chunk_id"])
            matched_page = bool(chunk and chunk["physical_page"] == cit["physical_page"])
            matched_quote = bool(chunk and cit["quote"] in chunk["text"])
            # Preserve the claimed page, raw quote, and actual retrieved record separately. No credit assigned here.
            cites.append({"quote": cit["quote"], "evidence": {"physical_page": cit["physical_page"], "chunk_id": cit["chunk_id"],
                                                               "text": chunk["text"] if chunk else ""}})
            audit.append({"chunk_id": cit["chunk_id"], "chunk_exists": chunk is not None,
                          "page_matches": matched_page, "quote_exact": matched_quote})
        findings.append({"text": finding["text"], "citations": cites})
    return {"facts": None, "status": raw["status"], "findings": findings, "gaps": raw["gaps"]}, audit
