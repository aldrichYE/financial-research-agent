"""Rebuild the historical four-report Phase 8 units, headers, and long-text fields."""
import argparse
from pathlib import Path

import annotate
import fields
import review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True, help="Directory containing the four normalized reports")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    names = ("byd_2025", "changan_2025", "saic_2025", "byd_2023")
    tables = {name: args.tables / f"{name}.jsonl" for name in names}
    for path in tables.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output.mkdir(parents=True, exist_ok=False)
    annotate.run(tables, args.output)
    fields.run(tables, args.output)
    review.run(tables, args.output)


if __name__ == "__main__":
    main()
