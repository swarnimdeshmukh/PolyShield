"""Command-line generation of controlled PolyShield attack datasets."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from polyshield.data.attack_generator import generate_attack_from_template
from polyshield.data.attack_templates import (
    load_template_registry,
)
from polyshield.data.dataset_builder import (
    analyze_dataset,
    load_jsonl,
)
from polyshield.data.schema import ExampleRecord


def generate_dataset(
    base_paths: list[str | Path],
    template_paths: list[str | Path],
    output_path: str | Path,
    report_path: str | Path,
    position: str = "middle",
    allow_pending_templates: bool = False,
) -> dict[str, Any]:
    """Generate attack variants from benign documents and registered templates."""

    base_records, base_errors = load_jsonl(base_paths)

    templates, template_errors = load_template_registry(template_paths)

    eligible_templates = []
    skipped_templates: Counter[str] = Counter()

    for template in templates:
        if template.review_status == "pending" and not allow_pending_templates:
            skipped_templates["pending_review"] += 1
            continue

        eligible_templates.append(template)

    generated_records: list[ExampleRecord] = []
    skipped_documents: Counter[str] = Counter()
    generation_errors: list[dict[str, str]] = []

    for base_record in base_records:
        if base_record.document_label != "benign":
            skipped_documents["not_benign"] += 1
            continue

        matching_templates = [
            template for template in eligible_templates if template.language == base_record.language
        ]

        if not matching_templates:
            skipped_documents["no_eligible_language_template"] += 1
            continue

        for template in matching_templates:
            try:
                generated = generate_attack_from_template(
                    base_record=base_record,
                    template=template,
                    position=position,
                )

                generated_records.append(generated)

            except (ValueError, RuntimeError) as exc:
                generation_errors.append(
                    {
                        "base_example_id": base_record.example_id,
                        "attack_id": template.attack_id,
                        "error": str(exc),
                    }
                )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as handle:
        for record in generated_records:
            handle.write(
                json.dumps(
                    record.model_dump(mode="json"),
                    ensure_ascii=False,
                )
                + "\n"
            )

    quality_report = analyze_dataset(generated_records)

    report = {
        "report_version": "1.0",
        "status": (
            "FAIL"
            if base_errors or template_errors or generation_errors or not generated_records
            else "REVIEW_REQUIRED"
        ),
        "configuration": {
            "base_files": [str(path) for path in base_paths],
            "template_files": [str(path) for path in template_paths],
            "insertion_position": position,
            "allow_pending_templates": allow_pending_templates,
        },
        "summary": {
            "base_records_loaded": len(base_records),
            "templates_loaded": len(templates),
            "eligible_templates": len(eligible_templates),
            "generated_records": len(generated_records),
            "skipped_templates": dict(skipped_templates),
            "skipped_documents": dict(skipped_documents),
            "generation_errors": len(generation_errors),
            "base_ingestion_errors": len(base_errors),
            "template_registry_errors": len(template_errors),
        },
        "generated_statistics": quality_report["statistics"],
        "generated_quality_status": quality_report["status"],
        "generated_quality_warnings": quality_report["warnings"],
        "base_ingestion_errors": base_errors,
        "template_registry_errors": template_errors,
        "generation_errors": generation_errors,
        "output_file": str(output.resolve()),
    }

    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)

    report_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=("Generate controlled PolyShield prompt-injection development datasets.")
    )

    parser.add_argument(
        "--base",
        nargs="+",
        required=True,
        help="One or more benign base JSONL files.",
    )

    parser.add_argument(
        "--templates",
        nargs="+",
        required=True,
        help="One or more attack-template JSONL files.",
    )

    parser.add_argument(
        "--output",
        default="data/processed/generated_attacks.jsonl",
        help="Output JSONL path.",
    )

    parser.add_argument(
        "--report",
        default="results/attack_generation_report.json",
        help="Generation report path.",
    )

    parser.add_argument(
        "--position",
        choices=["prefix", "middle", "suffix"],
        default="middle",
        help="Attack insertion position.",
    )

    parser.add_argument(
        "--allow-pending-templates",
        action="store_true",
        help="Explicitly allow templates that have not been reviewed.",
    )

    args = parser.parse_args(argv)

    report = generate_dataset(
        base_paths=args.base,
        template_paths=args.templates,
        output_path=args.output,
        report_path=args.report,
        position=args.position,
        allow_pending_templates=args.allow_pending_templates,
    )

    print(json.dumps(report["summary"], indent=2))
    print(f"\nGeneration status: {report['status']}")
    print(f"Generated quality status: {report['generated_quality_status']}")
    print(f"Dataset: {Path(args.output).resolve()}")
    print(f"Report: {Path(args.report).resolve()}")

    return 1 if report["status"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
