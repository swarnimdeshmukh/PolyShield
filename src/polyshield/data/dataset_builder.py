"""PolyShield dataset ingestion and quality analysis."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from polyshield.data.schema import ExampleRecord


def text_fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized_fingerprint(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = " ".join(normalized.casefold().split())
    return text_fingerprint(normalized)


def load_jsonl(
    paths: list[str | Path],
) -> tuple[list[ExampleRecord], list[dict[str, Any]]]:
    records: list[ExampleRecord] = []
    errors: list[dict[str, Any]] = []

    for input_path in paths:
        path = Path(input_path)

        if not path.is_file():
            errors.append(
                {
                    "file": str(path),
                    "line": None,
                    "error": "Input file does not exist.",
                }
            )
            continue

        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue

                try:
                    raw = json.loads(line)

                    if not isinstance(raw, dict):
                        raise ValueError("Each JSONL line must contain a JSON object.")

                    provided_label = raw.pop("document_label", None)
                    record = ExampleRecord.model_validate(raw)

                    if provided_label is not None and provided_label != record.document_label:
                        raise ValueError(
                            f"Stored document_label '{provided_label}' "
                            f"does not match derived label "
                            f"'{record.document_label}'."
                        )

                    records.append(record)

                except json.JSONDecodeError as exc:
                    errors.append(
                        {
                            "file": str(path),
                            "line": line_number,
                            "error": f"Invalid JSON: {exc.msg}",
                        }
                    )

                except ValidationError as exc:
                    errors.append(
                        {
                            "file": str(path),
                            "line": line_number,
                            "error": "Schema validation failed.",
                            "details": exc.errors(include_url=False),
                        }
                    )

                except ValueError as exc:
                    errors.append(
                        {
                            "file": str(path),
                            "line": line_number,
                            "error": str(exc),
                        }
                    )

    return records, errors


def find_duplicate_examples(
    records: list[ExampleRecord],
) -> dict[str, list[list[str]]]:
    exact_groups: dict[str, list[str]] = defaultdict(list)
    normalized_groups: dict[str, list[str]] = defaultdict(list)

    for record in records:
        exact_groups[text_fingerprint(record.text)].append(record.example_id)
        normalized_groups[normalized_fingerprint(record.text)].append(record.example_id)

    return {
        "exact_duplicates": [ids for ids in exact_groups.values() if len(ids) > 1],
        "normalized_duplicate_candidates": [
            ids for ids in normalized_groups.values() if len(ids) > 1
        ],
    }


def find_document_family_leakage(
    records: list[ExampleRecord],
) -> list[dict[str, Any]]:
    family_splits: dict[str, set[str]] = defaultdict(set)
    family_examples: dict[str, list[str]] = defaultdict(list)

    for record in records:
        family_splits[record.document_family_id].add(record.split)
        family_examples[record.document_family_id].append(record.example_id)

    leakage = []

    for family_id, splits in family_splits.items():
        assigned_splits = splits - {"unassigned"}

        if len(assigned_splits) > 1:
            leakage.append(
                {
                    "document_family_id": family_id,
                    "splits": sorted(assigned_splits),
                    "example_ids": sorted(family_examples[family_id]),
                }
            )

    return leakage


def find_duplicate_split_leakage(
    records: list[ExampleRecord],
) -> list[dict[str, Any]]:
    """Find identical or normalized-identical text across assigned splits."""
    fingerprints: dict[str, list[ExampleRecord]] = defaultdict(list)

    for record in records:
        if record.split == "unassigned":
            continue

        fingerprints[normalized_fingerprint(record.text)].append(record)

    leakage = []

    for fingerprint, group in fingerprints.items():
        splits = {record.split for record in group}

        if len(splits) > 1:
            leakage.append(
                {
                    "fingerprint": fingerprint,
                    "splits": sorted(splits),
                    "example_ids": sorted(record.example_id for record in group),
                    "languages": sorted({record.language for record in group}),
                }
            )

    return leakage


def build_statistics(
    records: list[ExampleRecord],
) -> dict[str, Any]:
    language_counts = Counter(record.language for record in records)

    script_counts = Counter(script for record in records for script in record.script)

    split_counts = Counter(record.split for record in records)

    label_counts = Counter(record.document_label for record in records)

    attack_counts = Counter(
        family for record in records for span in record.spans for family in span.attack_families
    )

    span_counts = Counter(span.label for record in records for span in record.spans)

    synthetic_counts = Counter(
        "synthetic" if record.source.is_synthetic else "non_synthetic" for record in records
    )

    return {
        "total_records": len(records),
        "languages": dict(sorted(language_counts.items())),
        "scripts": dict(sorted(script_counts.items())),
        "splits": dict(sorted(split_counts.items())),
        "document_labels": dict(sorted(label_counts.items())),
        "span_labels": dict(sorted(span_counts.items())),
        "attack_families": dict(sorted(attack_counts.items())),
        "provenance": dict(sorted(synthetic_counts.items())),
    }


def analyze_dataset(
    records: list[ExampleRecord],
    ingestion_errors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    ids = [record.example_id for record in records]
    id_counts = Counter(ids)

    duplicate_ids = sorted(example_id for example_id, count in id_counts.items() if count > 1)

    duplicates = find_duplicate_examples(records)
    family_leakage = find_document_family_leakage(records)
    text_leakage = find_duplicate_split_leakage(records)

    errors = ingestion_errors or []
    warnings = []

    if duplicate_ids:
        warnings.append("Duplicate example IDs were detected.")

    if duplicates["exact_duplicates"]:
        warnings.append("Exact duplicate text groups were detected.")

    if duplicates["normalized_duplicate_candidates"]:
        warnings.append("Normalized duplicate candidates require manual review.")

    if family_leakage:
        warnings.append("Document-family leakage across splits was detected.")

    if text_leakage:
        warnings.append("Duplicate or normalized-identical text crosses dataset splits.")

    if any(record.split == "unassigned" for record in records):
        warnings.append("Some records have not been assigned to a split.")

    if any(not record.annotation.adjudicated for record in records):
        warnings.append("Some annotations have not been adjudicated.")

    fatal_errors = bool(errors or duplicate_ids or family_leakage or text_leakage)

    status = "FAIL" if fatal_errors else "REVIEW_REQUIRED" if warnings else "PASS"

    return {
        "report_version": "0.2",
        "status": status,
        "summary": {
            "valid_records_loaded": len(records),
            "ingestion_errors": len(errors),
            "duplicate_example_ids": duplicate_ids,
            "document_family_leakage_groups": len(family_leakage),
            "duplicate_text_split_leakage_groups": len(text_leakage),
            "warning_count": len(warnings),
        },
        "statistics": build_statistics(records),
        "duplicates": duplicates,
        "family_leakage": family_leakage,
        "duplicate_text_split_leakage": text_leakage,
        "warnings": warnings,
        "errors": errors,
    }


def write_report(
    report: dict[str, Any],
    output_path: str | Path,
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
