"""Command-line dataset validation and reporting."""

import argparse
import json
from pathlib import Path

from polyshield.data.dataset_builder import (
    analyze_dataset,
    load_jsonl,
    write_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and analyze PolyShield JSONL datasets.")

    parser.add_argument(
        "inputs",
        nargs="+",
        help="One or more JSONL dataset files.",
    )

    parser.add_argument(
        "--report",
        default="results/dataset_quality_report.json",
        help="Path for the JSON quality report.",
    )

    args = parser.parse_args()

    records, errors = load_jsonl(args.inputs)

    report = analyze_dataset(records, errors)

    write_report(report, args.report)

    print(json.dumps(report["summary"], indent=2))
    print(f"\nStatus: {report['status']}")
    print(f"Full report: {Path(args.report).resolve()}")

    return 1 if report["status"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
