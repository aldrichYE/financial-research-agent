"""Run offline financial analysis against a local, versioned fact store."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from financial_report_rag.analysis import AnalysisEngine, AnalysisRequest, render_markdown
from financial_report_rag.analysis.templates.profitability_cashflow import TEMPLATE_ID


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", required=True, type=Path)
    parser.add_argument("--kb-version")
    parser.add_argument("--template", default=TEMPLATE_ID)
    parser.add_argument("--company", required=True)
    parser.add_argument("--periods", nargs="+", help="年度以空格或逗号分隔")
    parser.add_argument("--scope", default="consolidated")
    parser.add_argument("--as-of-date")
    parser.add_argument("--execution-mode", default="calc_only")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path)
    args = parser.parse_args(argv)
    try:
        periods = tuple(int(y) for part in args.periods for y in part.split(",")) if args.periods else None
    except ValueError:
        parser.error("年度须为整数")
    request = AnalysisRequest(args.template, (args.company,), periods, args.scope, args.as_of_date,
                              args.kb_version, args.execution_mode)
    result = AnalysisEngine(args.index_dir).run(request)
    if args.output_md:
        args.output_md.write_text(render_markdown(result), encoding="utf-8")
    if args.output_json or not args.output_md:
        payload = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
        if args.output_json:
            args.output_json.write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
    return 1 if result.status == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
