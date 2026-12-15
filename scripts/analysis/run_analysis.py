"""Run snapshot-bound financial analysis against a local, versioned fact store."""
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
    parser.add_argument("--template", default=TEMPLATE_ID,
                        help="profitability_cashflow_quality（默认）、dupont_roe_analysis 或 peer_comparison")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--company")
    target.add_argument("--companies", nargs="+", help="多家公司以空格分隔，或使用 ALL_COVERED")
    target.add_argument("--query")
    parser.add_argument("--retrieval-mode", choices=("bm25", "auto", "dense", "hybrid"), default="bm25")
    parser.add_argument("--periods", nargs="+", help="年度以空格或逗号分隔")
    parser.add_argument("--scope", default="consolidated")
    parser.add_argument("--as-of-date")
    parser.add_argument("--execution-mode", choices=("calc_only", "calc_plus_evidence", "full_generation"),
                        default="calc_only")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path)
    args = parser.parse_args(argv)
    try:
        periods = tuple(int(y) for part in args.periods for y in part.split(",")) if args.periods else None
    except ValueError:
        parser.error("年度须为整数")
    engine = AnalysisEngine(args.index_dir)
    options = dict(as_of_date=args.as_of_date, kb_version=args.kb_version, execution_mode=args.execution_mode,
                   retrieval_mode=args.retrieval_mode)
    if args.query:
        if periods or args.scope != "consolidated" or args.template != TEMPLATE_ID:
            parser.error("--query 请在问句中指定年份和口径")
        result = engine.run_query(args.query, **options)
        if result is None:
            parser.error("未命中单公司盈利与现金流质量分析模板")
    else:
        result = engine.run(AnalysisRequest(args.template, args.companies or (args.company,), periods, args.scope, **options))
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
