"""Check the supported local Python runtime and selected financial-report index."""

from __future__ import annotations

import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from financial_report_rag.retrieval.index_identity import default_index_dir, read_index_identity, snapshot_trace_fields


PYTHON_MINOR = (3, 12)
RUNTIME_REQUIREMENTS = ROOT / "requirements-runtime.txt"
CORE_DEPENDENCIES = (
    "faiss-cpu", "fastapi", "httpx", "jieba", "numpy", "openai", "pdfplumber",
    "pydantic", "pymupdf", "python-multipart", "qdrant-client", "rank-bm25",
    "starlette", "streamlit", "uvicorn",
)
PROVIDER_KEYS = ("DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY")


def dependency_versions():
    pins = {}
    for entry in RUNTIME_REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        if "==" in entry and not entry.lstrip().startswith("#"):
            name, _, version = entry.partition("==")
            pins[name.strip()] = version.split(";", 1)[0].strip()
    return pins


def credentials_status():
    return {name: bool(os.environ.get(name, "").strip()) for name in PROVIDER_KEYS}


def inspect_runtime(index_dir=None, kb_version=None):
    pins = dependency_versions()
    dependencies = {}
    for name in CORE_DEPENDENCIES:
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = None
        dependencies[name] = {"installed": installed, "required": pins[name],
                              "ok": installed == pins[name]}
    python_ok = sys.version_info[:2] == PYTHON_MINOR
    missing = [name for name, details in dependencies.items() if not details["ok"]]
    path = Path(index_dir) if index_dir is not None else default_index_dir(ROOT)
    path = path.expanduser().resolve()
    index = {"ok": False, "path": str(path), "kb_version_id": None}
    try:
        identity = read_index_identity(path, kb_version=kb_version)
    except (ValueError, OSError, KeyError, TypeError, ImportError, RuntimeError) as exc:
        index["error"] = f"{type(exc).__name__}: {exc}"
    else:
        snapshot = snapshot_trace_fields(identity)
        index.update(ok=True, index_path=identity["index_dir"], identity_id=identity["identity_id"],
                     kb_version_id=snapshot["kb_version_id"], vector_backend=snapshot["vector_backend"],
                     chunk_count=identity.get("chunk_count"))
    fix = []
    if not python_ok:
        fix.append("使用 Python 3.12 创建运行环境。")
    if missing:
        fix.append("python -m pip install -r requirements-runtime.txt")
    if not index["ok"]:
        fix.append("传入已有索引或知识库的 --index-dir。如需建库，运行 scripts/retrieval/build_bm25_corpus.py --help。")
    keys = credentials_status()
    ready = python_ok and not missing and index["ok"]
    commands = {}
    if ready:
        version_args = ["--kb-version", kb_version] if kb_version else []
        commands["cli"] = [sys.executable, "scripts/generation/generate_answers.py", "--index-dir",
                           str(path), *version_args, "--retrieval-mode", "bm25", "--dry-run", "--query", "<问句>",
                           "--output", "<新 JSONL 路径>"]
        # The service selects its own version for each request. Explicitly select
        # the immutable snapshot directory when a historical version was requested.
        served_path = index["index_path"] if kb_version else str(path)
        commands["api"] = [sys.executable, "scripts/service/run_api.py", "--host", "127.0.0.1",
                           "--index-dir", served_path]
        commands["streamlit"] = {"env": {"FINANCIAL_RAG_INDEX_DIR": served_path},
                                 "argv": [sys.executable, "-m", "streamlit", "run", "demo/app.py"]}
    return {"schema": "financial.runtime_preflight.v1", "ok": ready,
            "python": {"version": platform.python_version(), "supported": "3.12", "ok": python_ok},
            "dependencies": dependencies, "index": index, "credentials_present": keys,
            "cloud_ready": {"deepseek": keys["DEEPSEEK_API_KEY"], "bailian": keys["DASHSCOPE_API_KEY"]},
            "remediation": fix, "launch": commands}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path)
    parser.add_argument("--kb-version")
    parser.add_argument("--output", type=Path, help="另存 JSON 报告")
    args = parser.parse_args(argv)
    result = inspect_runtime(args.index_dir, args.kb_version)
    report = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
