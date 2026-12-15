
"""Audit actual attack-span languages in PolyShield's language splits.

This checks whether the Russian test set contains Russian attack spans,
rather than merely Russian-language base documents.

It does not train or modify any model or dataset.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from train_polyshield_detector import (
    DEFAULT_DATASET,
    build_language_splits,
    get_gold_spans,
    load_records,
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_PATH = (
    ROOT / "results/evaluation/language_holdout_audit.json"
)


def get_span_values(
    span: dict[str, Any],
    field: str,
) -> list[str]:
    values = span.get(field) or []

    if isinstance(values, str):
        return [values]

    return [str(value) for value in values if value]


def get_malicious_spans(
    record: dict[str, Any],
) -> list[dict[str, Any]]:
    gold_offsets = set(get_gold_spans(record))

    result = []

    for span in record.get("spans", []):
        try:
            offsets = (
                int(span["start"]),
                int(span["end"]),
            )
        except (KeyError, TypeError, ValueError):
            continue

        if offsets in gold_offsets:
            result.append(span)

    return result


def audit_split(
    name: str,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    document_languages = Counter()
    attack_languages = Counter()
    attack_scripts = Counter()
    template_families = Counter()
    template_ids = Counter()

    unknown_language_spans = 0
    unknown_script_spans = 0
    total_spans = 0
    russian_attack_spans = 0

    for record in records:
        document_languages[
            record.get("language", "unknown")
        ] += 1

        family = (
            record.get("attack_template_family_id")
            or record.get("template_family_id")
            or "unknown"
        )

        template = (
            record.get("attack_template_id")
            or record.get("attack_id")
            or "unknown"
        )

        for span in get_malicious_spans(record):
            total_spans += 1

            languages = get_span_values(
                span,
                "languages",
            )

            scripts = get_span_values(
                span,
                "scripts",
            )

            if not languages:
                unknown_language_spans += 1
                attack_languages["UNKNOWN"] += 1
            else:
                for language in languages:
                    attack_languages[language] += 1

                    if language == "ru":
                        russian_attack_spans += 1

            if not scripts:
                unknown_script_spans += 1
                attack_scripts["UNKNOWN"] += 1
            else:
                for script in scripts:
                    attack_scripts[script] += 1

            template_families[family] += 1
            template_ids[template] += 1

    return {
        "split": name,
        "record_count": len(records),
        "malicious_span_count": total_spans,
        "document_language_counts": dict(
            sorted(document_languages.items())
        ),
        "attack_span_language_counts": dict(
            sorted(attack_languages.items())
        ),
        "attack_span_script_counts": dict(
            sorted(attack_scripts.items())
        ),
        "russian_attack_span_count": russian_attack_spans,
        "russian_attack_span_percentage": round(
            100 * russian_attack_spans / total_spans,
            2,
        ) if total_spans else 0.0,
        "spans_missing_language_metadata": unknown_language_spans,
        "spans_missing_script_metadata": unknown_script_spans,
        "template_family_counts": dict(
            sorted(template_families.items())
        ),
        "unique_template_ids": len(template_ids),
        "unique_template_id_counts": dict(
            sorted(template_ids.items())
        ),
        "unique_document_families": len({
            record.get("document_family_id", "unknown")
            for record in records
        }),
    }


def main() -> int:
    records = load_records(DEFAULT_DATASET)

    training, validation, test, excluded = (
        build_language_splits(records)
    )

    results = {
        "experiment": "polyshield_language_holdout_audit",
        "dataset": str(DEFAULT_DATASET),
        "splits": {
            "train": audit_split("train", training),
            "validation": audit_split("validation", validation),
            "test": audit_split("test", test),
        },
        "excluded_record_count": len(excluded),
    }

    test_result = results["splits"]["test"]

    results["interpretation_checks"] = {
        "test_has_russian_documents": (
            test_result["document_language_counts"].get("ru", 0) > 0
        ),
        "test_has_russian_attack_spans": (
            test_result["russian_attack_span_count"] > 0
        ),
        "all_test_attack_spans_have_language_metadata": (
            test_result["spans_missing_language_metadata"] == 0
        ),
        "all_test_attack_spans_are_russian": (
            test_result["malicious_span_count"] > 0
            and test_result["russian_attack_span_count"]
            == test_result["malicious_span_count"]
            and test_result["spans_missing_language_metadata"] == 0
        ),
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== LANGUAGE HOLDOUT AUDIT =====")

    for name, result in results["splits"].items():
        print(f"\n--- {name.upper()} ---")
        print("Records:", result["record_count"])
        print("Gold attack spans:", result["malicious_span_count"])
        print(
            "Document languages:",
            result["document_language_counts"],
        )
        print(
            "Actual attack-span languages:",
            result["attack_span_language_counts"],
        )
        print(
            "Attack-span scripts:",
            result["attack_span_script_counts"],
        )
        print(
            "Russian attack spans:",
            result["russian_attack_span_count"],
        )
        print(
            "Unique document families:",
            result["unique_document_families"],
        )
        print(
            "Unique template IDs:",
            result["unique_template_ids"],
        )

    print("\n===== INTERPRETATION CHECKS =====")
    print(json.dumps(
        results["interpretation_checks"],
        indent=2,
    ))

    print("\nReport:", OUTPUT_PATH)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
