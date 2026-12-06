"""Prepare, generate and score the fixed TAT-QA Dev-10 Step-wise diagnostic."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from financial_report_rag.tatqa_evaluation import DATA, experiment_dir, generate, prepare, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "generate", "score"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, default=DATA)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--paired", action="store_true",
                           help="Rebuild the repository's frozen paired Dev-10 selection")
    selection.add_argument("--paired-data", type=Path,
                        help="Prepare a paired run from this directory's selection.json and inputs.json")
    parser.add_argument("--gold-file", type=Path,
                        help="Check an external Gold file against pinned Dev labels during score only")
    args = parser.parse_args()
    if (args.paired or args.paired_data is not None) and args.stage != "prepare":
        parser.error("--paired and --paired-data are only for prepare")
    if args.gold_file is not None and args.stage != "score":
        parser.error("--gold-file is only for score")
    run = experiment_dir(args.run_dir)
    if args.stage == "prepare":
        prepare(run, args.dataset_dir, paired_data=args.paired_data, paired=args.paired)
    elif args.stage == "generate":
        generate(run)
    else:
        score(run, args.dataset_dir, gold_file=args.gold_file)


if __name__ == "__main__":
    main()
