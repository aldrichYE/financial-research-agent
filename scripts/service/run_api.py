#!/usr/bin/env python3
"""Run the financial RAG HTTP/SSE service with one managed writer."""
import argparse
import ipaddress
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def is_loopback(host):
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--index-dir", type=Path)
    parser.add_argument("--session-db", type=Path)
    parser.add_argument("--memory-db", type=Path)
    parser.add_argument("--feedback-dir", type=Path)
    parser.add_argument("--ops-db", type=Path)
    parser.add_argument("--rate-limit-per-minute", type=int, default=120)
    args = parser.parse_args()
    token = os.getenv("FINANCIAL_RAG_API_TOKEN", "").strip()
    if not token and not is_loopback(args.host) and os.getenv("FINANCIAL_RAG_PUBLIC_DEMO_MODE") != "1":
        parser.error("非回环监听需要设置 FINANCIAL_RAG_API_TOKEN。")

    import uvicorn
    from financial_report_rag.service.api import create_app

    app = create_app(index_dir=args.index_dir, session_db=args.session_db, memory_db=args.memory_db,
                     feedback_dir=args.feedback_dir, api_token=token, rate_limit_per_minute=args.rate_limit_per_minute,
                     ops_db=args.ops_db, execution_mode="subprocess")
    uvicorn.run(app, host=args.host, port=args.port, proxy_headers=False, workers=1)


if __name__ == "__main__":
    main()
