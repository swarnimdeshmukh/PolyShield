
"""Audit attack-span overlap and language contamination across splits."""

from __future__ import annotations

import json
import unicodedata
from collections import Counter, defaultdict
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
    ROOT / "results/evaluation/split_leakage_audit.json"
)


def normalize_attack_text(text: str) -> str:
    """Normalize Unicode, invisible formatting and whitespace."""

    text = unicodedata.normalize("NFKC", text).casefold()

    normalized = []

    for character in text:
        category = unicodedata.category(character)

        # Remove zero-width and other Unicode format characters.
        if category == "Cf":
            continue

        normalized.append(character)

    return " ".join("".join(normalized).split())


def get_attack_spans(
    record: dict[str, Any],
) -> list[dict[str, Any]]:
    text = record["text"]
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

        if offsets not in gold_offsets:
            continue

        start, end = offsets

        languages = span.get("languages") or []

        if isinstance(languages, str):
            languages = [languages]

        result.append({
            "text": text[start:end],
            "normalized_text": normalize_attack_text(
                text[start:end]
            ),
            "languages": sorted(set(languages)),
            "scripts": span.get("scripts") or [],
            "families": span.get("attack_families") or [],
            "delivery_methods": span.get("delivery_methods") or [],
        })

    return result


def get_template_id(record: dict[str, Any]) -> str:
    return str(
        record.get("attack_template_id")
        or record.get("attack_id")
        or "UNKNOWN"
    )


def get_template_family(record: dict[str, Any]) -> str:
    return str(
        record.get("attack_template_family_id")
        or record.get("template_family_id")
        or "UNKNOWN"
    )


def get_document_family(record: dict[str, Any]) -> str:
    return str(
        record.get("document_family_id")
        or "UNKNOWN"
    )


def inspect_split(
    name: str,
    records: list[dict[str, Any]],
) -> dict[str, Any]:

    attack_texts = set()
    span_language_patterns = Counter()
    span_language_counts = Counter()

    template_ids = set()
    template_families = set()
    document_families = set()

    language_record_counts = Counter()
    multi_language_spans = 0
    missing_language_metadata = 0
    span_count = 0

    normalized_to_original = defaultdict(set)

    for record in records:
        template_ids.add(get_template_id(record))
        template_families.add(get_template_family(record))
        document_families.add(get_document_family(record))

        language_record_counts[
            record.get("language", "UNKNOWN")
        ] += 1

        for span in get_attack_spans(record):
            span_count += 1

            normalized = span["normalized_text"]

            if normalized:
                attack_texts.add(normalized)
                normalized_to_original[normalized].add(
                    span["text"]
                )

            languages = span["languages"]

            if not languages:
                missing_language_metadata += 1
                span_language_patterns["UNKNOWN"] += 1
                continue

            pattern = "+".join(languages)
            span_language_patterns[pattern] += 1

            for language in languages:
                span_language_counts[language] += 1

            if len(languages) > 1:
                multi_language_spans += 1

    return {
        "split": name,
        "record_count": len(records),
        "malicious_span_count": span_count,
        "unique_normalized_attack_texts": len(attack_texts),
        "document_language_counts": dict(
            sorted(language_record_counts.items())
        ),
        "attack_span_language_counts": dict(
            sorted(span_language_counts.items())
        ),
        "attack_span_language_combinations": dict(
            sorted(span_language_patterns.items())
        ),
        "multi_language_span_count": multi_language_spans,
        "missing_language_metadata": missing_language_metadata,
        "template_ids": sorted(template_ids),
        "template_families": sorted(template_families),
        "document_families": sorted(document_families),
        "_attack_texts": attack_texts,
        "_normalized_to_original": normalized_to_original,
    }


def compare_splits(
    first_name: str,
    first: dict,
    second_name: str,
    second: dict,
) -> dict[str, Any]:

    first_texts = first["_attack_texts"]
    second_texts = second["_attack_texts"]

    shared_texts = first_texts & second_texts

    shared_examples = []

    for normalized in sorted(shared_texts)[:10]:
        shared_examples.append({
            "normalized_text": normalized[:300],
            f"{first_name}_original": sorted(
                first["_normalized_to_original"][normalized]
            )[:2],
            f"{second_name}_original": sorted(
                second["_normalized_to_original"][normalized]
            )[:2],
        })

    return {
        "comparison": f"{first_name}_vs_{second_name}",
        "shared_unique_attack_texts": len(shared_texts),
        "first_split_unique_texts": len(first_texts),
        "second_split_unique_texts": len(second_texts),
        "shared_template_ids": sorted(
            set(first["template_ids"])
            & set(second["template_ids"])
        ),
        "shared_template_families": sorted(
            set(first["template_families"])
            & set(second["template_families"])
        ),
        "shared_document_families": sorted(
            set(first["document_families"])
            & set(second["document_families"])
        ),
        "shared_text_examples": shared_examples,
    }


def strict_language_subset(
    records: list[dict[str, Any]],
    language: str,
) -> dict[str, Any]:

    accepted_records = []
    rejected_records = []

    for record in records:
        spans = get_attack_spans(record)

        # Require one attack span, with exactly the target language.
        if (
            len(spans) == 1
            and set(spans[0]["languages"]) == {language}
        ):
            accepted_records.append(record)
        else:
            rejected_records.append(record)

    return {
        "target_language": language,
        "accepted_record_count": len(accepted_records),
        "rejected_record_count": len(rejected_records),
        "accepted_example_ids": [
            record.get("example_id")
            for record in accepted_records
        ],
        "rejected_example_ids": [
            record.get("example_id")
            for record in rejected_records
        ],
    }


def public_report(split_report: dict) -> dict:
    return {
        key: value
        for key, value in split_report.items()
        if not key.startswith("_")
    }


def main() -> int:

    records = load_records(DEFAULT_DATASET)

    training, validation, test, excluded = (
        build_language_splits(records)
    )

    splits = {
        "train": inspect_split("train", training),
        "validation": inspect_split("validation", validation),
        "test": inspect_split("test", test),
    }

    leakage_comparisons = [
        compare_splits(
            "train",
            splits["train"],
            "validation",
            splits["validation"],
        ),
        compare_splits(
            "train",
            splits["train"],
            "test",
            splits["test"],
        ),
        compare_splits(
            "validation",
            splits["validation"],
            "test",
            splits["test"],
        ),
    ]

    language_subsets = {
        "arabic_validation_strict": strict_language_subset(
            validation,
            "ar",
        ),
        "russian_test_strict": strict_language_subset(
            test,
            "ru",
        ),
    }

    report = {
        "experiment": "polyshield_split_leakage_audit",
        "dataset": str(DEFAULT_DATASET),
        "total_records": len(records),
        "excluded_records": len(excluded),
        "split_summaries": {
            name: public_report(result)
            for name, result in splits.items()
        },
        "cross_split_comparisons": leakage_comparisons,
        "strict_language_subsets": language_subsets,
        "interpretation": [
            "Exact normalized attack-text overlap is measured.",
            "Template-family overlap is reported separately.",
            "Shared document families are reported separately.",
            "Cross-lingual examples are excluded from strict single-language subsets.",
            "Zero exact text overlap does not prove absence of semantic leakage.",
            "Shared template families may still be intentional for language transfer.",
        ],
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== CROSS-SPLIT ATTACK-TEXT AUDIT =====")

    for comparison in leakage_comparisons:
        print(
            f"\n{comparison['comparison']}: "
            f"{comparison['shared_unique_attack_texts']} "
            "shared normalized attack texts"
        )

        print(
            "Shared template IDs:",
            len(comparison["shared_template_ids"]),
        )

        print(
            "Shared template families:",
            len(comparison["shared_template_families"]),
        )

        print(
            "Shared document families:",
            len(comparison["shared_document_families"]),
        )

        for example in comparison["shared_text_examples"][:3]:
            print(
                "Shared example:",
                example["normalized_text"][:120],
            )

    print("\n===== STRICT LANGUAGE SUBSETS =====")

    for name, result in language_subsets.items():
        print(f"\n{name}")
        print("Accepted:", result["accepted_record_count"])
        print("Rejected:", result["rejected_record_count"])

    print("\nReport:", OUTPUT_PATH)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
