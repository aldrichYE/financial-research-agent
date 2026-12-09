#!/usr/bin/env python3
"""Run the read-only financial RAG MCP server over stdio."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path)
    parser.add_argument("--retrieval-mode", choices=("bm25", "auto", "hybrid", "dense"), default="bm25")
    parser.add_argument("--graph-mode", choices=("off", "auto", "on"), default="off")
    parser.add_argument("--offline-only", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    sys.stdin.reconfigure(encoding="utf-8", errors="surrogateescape")
    sys.stdout.reconfigure(encoding="utf-8")
    protocol_out = sys.stdout

    with redirect_stdout(sys.stderr):
        from financial_report_rag.service.mcp_server import FinancialRagMCPServer

        with FinancialRagMCPServer(index_dir=args.index_dir, retrieval_mode=args.retrieval_mode,
                                   graph_mode=args.graph_mode, offline_only=args.offline_only) as server:
            if not args.self_check:
                server.serve_stdio(stdout=protocol_out)
                return 0
            readiness = server.self_check()
    print(json.dumps(readiness, ensure_ascii=False, separators=(",", ":")), file=protocol_out, flush=True)
    return 0 if readiness["ready"] else 1


if __name__ == "__main__":
    sys.exit(main())
