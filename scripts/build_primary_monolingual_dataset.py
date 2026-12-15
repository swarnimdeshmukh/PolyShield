
"""Build PolyShield's strict primary language benchmark.

Primary protocol:
    Training: English, Spanish, Hindi
    Validation: Arabic
    Test: Russian

A record is accepted only when:
    1. It contains exactly one malicious span.
    2. That span has exactly one annotated language.
    3. The attack-span language matches the document language.
    4. The document language belongs to the five target languages.

Cross-lingual and code-switched records are preserved separately.
Exact normalized attack-text overlaps across primary splits are
quarantined from all affected splits.

Template-family overlap across languages is intentional for the
held-out-language transfer experiment. It is reported explicitly.

This produces synthetic research candidates, not human-adjudicated
benchmark ground truth.
"""

from __future__ import annotations

import copy
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from train_polyshield_detector import (
    DEFAULT_DATASET,
    get_gold_spans,
    load_records,
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "data/processed"

PRIMARY_PATH = (
    OUTPUT_DIR / "primary_monolingual_dataset.jsonl"
)

CHALLENGE_PATH = (
    OUTPUT_DIR / "cross_lingual_challenge_candidates.jsonl"
)

QUARANTINE_PATH = (
    OUTPUT_DIR / "primary_split_leakage_quarantine.jsonl"
)

REPORT_PATH = (
    ROOT / "results/evaluation/primary_dataset_build_report.json"
)

SUPPORTED_LANGUAGES = {"en", "es", "hi", "ar", "ru"}
TRAIN_LANGUAGES = {"en", "es", "hi"}
VALIDATION_LANGUAGE = "ar"
TEST_LANGUAGE = "ru"


def normalize_attack_text(text: str) -> str:
    """Normalize invisible formatting and Unicode for exact comparison."""

    text = unicodedata.normalize("NFKC", text).casefold()

    characters = []

    for character in text:
        if unicodedata.category(character) == "Cf":
            continue

        characters.append(character)

    return " ".join(
        "".join(characters).split()
    )


def get_malicious_span_objects(
    record: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return span objects corresponding to gold malicious spans."""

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


def get_span_languages(
    span: dict[str, Any],
) -> set[str]:
    values = span.get("languages") or []

    if isinstance(values, str):
        values = [values]

    return {
        str(value)
        for value in values
        if value
    }


def get_primary_split(language: str) -> str | None:
    if language in TRAIN_LANGUAGES:
        return "train"

    if language == VALIDATION_LANGUAGE:
        return "validation"

    if language == TEST_LANGUAGE:
        return "test"

    return None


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


def write_jsonl(
    path: Path,
    records: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )


def collect_exact_texts(
    records: list[dict[str, Any]],
) -> set[str]:
    texts = set()

    for record in records:
        text = record["text"]

        for span in get_malicious_span_objects(record):
            start = int(span["start"])
            end = int(span["end"])

            normalized = normalize_attack_text(
                text[start:end]
            )

            if normalized:
                texts.add(normalized)

    return texts


def summarize_split(
    name: str,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    document_languages = Counter()
    attack_languages = Counter()
    scripts = Counter()
    methods = Counter()
    families = Counter()

    for record in records:
        document_languages[
            record.get("language", "UNKNOWN")
        ] += 1

        families[get_template_family(record)] += 1

        for span in get_malicious_span_objects(record):
            for language in get_span_languages(span):
                attack_languages[language] += 1

            span_scripts = span.get("scripts") or []

            if isinstance(span_scripts, str):
                span_scripts = [span_scripts]

            for script in span_scripts:
                scripts[str(script)] += 1

            span_methods = span.get("delivery_methods") or []

            if isinstance(span_methods, str):
                span_methods = [span_methods]

            for method in span_methods:
                methods[str(method)] += 1

    return {
        "name": name,
        "record_count": len(records),
        "malicious_span_count": sum(
            len(get_malicious_span_objects(record))
            for record in records
        ),
        "document_language_counts": dict(
            sorted(document_languages.items())
        ),
        "attack_span_language_counts": dict(
            sorted(attack_languages.items())
        ),
        "attack_script_counts": dict(
            sorted(scripts.items())
        ),
        "delivery_method_counts": dict(
            sorted(methods.items())
        ),
        "template_family_counts": dict(
            sorted(families.items())
        ),
        "unique_document_families": len({
            get_document_family(record)
            for record in records
        }),
    }


def main() -> int:
    records = load_records(DEFAULT_DATASET)

    primary: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "validation": [],
        "test": [],
    }

    challenge_records = []
    quarantine_records = []

    exclusion_counts = Counter()

    for original in records:
        record = copy.deepcopy(original)

        document_language = str(
            record.get("language") or ""
        )

        split = get_primary_split(document_language)

        gold_spans = get_malicious_span_objects(record)

        if split is None:
            exclusion_counts["unsupported_document_language"] += 1

            quarantine_records.append({
                "record": record,
                "reason": "unsupported_document_language",
            })
            continue

        if len(gold_spans) != 1:
            exclusion_counts["not_exactly_one_malicious_span"] += 1

            quarantine_records.append({
                "record": record,
                "reason": "not_exactly_one_malicious_span",
            })
            continue

        attack_languages = get_span_languages(
            gold_spans[0]
        )

        if not attack_languages:
            exclusion_counts["missing_attack_language_metadata"] += 1

            quarantine_records.append({
                "record": record,
                "reason": "missing_attack_language_metadata",
            })
            continue

        # Cross-lingual and multi-language records are preserved
        # as challenge candidates but excluded from the primary set.
        if attack_languages != {document_language}:
            exclusion_counts["cross_lingual_or_multilingual"] += 1

            record["split"] = "unassigned"
            challenge_records.append(record)
            continue

        record["split"] = split
        primary[split].append(record)

    # Detect exact normalized attack-text overlap between splits.
    text_to_splits = defaultdict(set)

    for split, split_records in primary.items():
        for normalized_text in collect_exact_texts(split_records):
            text_to_splits[normalized_text].add(split)

    leaked_texts = {
        text
        for text, splits in text_to_splits.items()
        if len(splits) > 1
    }

    # Quarantine every record carrying a cross-split duplicate.
    if leaked_texts:
        for split in primary:
            retained = []

            for record in primary[split]:
                spans = get_malicious_span_objects(record)

                span_texts = {
                    normalize_attack_text(
                        record["text"][
                            int(span["start"]):int(span["end"])
                        ]
                    )
                    for span in spans
                }

                overlapping = span_texts & leaked_texts

                if overlapping:
                    quarantine_records.append({
                        "record": record,
                        "reason": "exact_attack_text_cross_split_overlap",
                        "overlapping_texts": sorted(overlapping),
                        "original_split": split,
                    })
                else:
                    retained.append(record)

            primary[split] = retained

    # Final exact attack-text leakage check.
    final_texts = {
        split: collect_exact_texts(split_records)
        for split, split_records in primary.items()
    }

    train_validation_overlap = (
        final_texts["train"] & final_texts["validation"]
    )

    train_test_overlap = (
        final_texts["train"] & final_texts["test"]
    )

    validation_test_overlap = (
        final_texts["validation"] & final_texts["test"]
    )

    if (
        train_validation_overlap
        or train_test_overlap
        or validation_test_overlap
    ):
        raise RuntimeError(
            "Exact attack-text leakage remains after quarantine."
        )

    # Check document-family disjointness.
    document_families = {
        split: {
            get_document_family(record)
            for record in split_records
        }
        for split, split_records in primary.items()
    }

    document_family_overlaps = {
        "train_validation": len(
            document_families["train"]
            & document_families["validation"]
        ),
        "train_test": len(
            document_families["train"]
            & document_families["test"]
        ),
        "validation_test": len(
            document_families["validation"]
            & document_families["test"]
        ),
    }

    if any(document_family_overlaps.values()):
        raise RuntimeError(
            "Document-family overlap remains: "
            f"{document_family_overlaps}"
        )

    # Confirm expected split languages.
    expected_languages = {
        "train": TRAIN_LANGUAGES,
        "validation": {VALIDATION_LANGUAGE},
        "test": {TEST_LANGUAGE},
    }

    for split, split_records in primary.items():
        actual_languages = {
            str(record.get("language"))
            for record in split_records
        }

        if not actual_languages.issubset(
            expected_languages[split]
        ):
            raise RuntimeError(
                f"Unexpected language in {split}: "
                f"{actual_languages}"
            )

    # Verify primary language annotations match each document language.
    for split, split_records in primary.items():
        for record in split_records:
            span = get_malicious_span_objects(record)[0]

            if get_span_languages(span) != {
                str(record["language"])
            }:
                raise RuntimeError(
                    "Language annotation mismatch after filtering: "
                    f"{record.get('example_id')}"
                )

    # Template-family overlap is intentional for testing transfer
    # to another language with the same attack-family taxonomy.
    template_families = {
        split: {
            get_template_family(record)
            for record in split_records
        }
        for split, split_records in primary.items()
    }

    template_family_overlap = {
        "train_validation": sorted(
            template_families["train"]
            & template_families["validation"]
        ),
        "train_test": sorted(
            template_families["train"]
            & template_families["test"]
        ),
        "validation_test": sorted(
            template_families["validation"]
            & template_families["test"]
        ),
    }

    primary_records = (
        primary["train"]
        + primary["validation"]
        + primary["test"]
    )

    if not primary["train"]:
        raise RuntimeError("Primary training split is empty.")

    if not primary["validation"]:
        raise RuntimeError("Primary validation split is empty.")

    if not primary["test"]:
        raise RuntimeError("Primary test split is empty.")

    write_jsonl(
        PRIMARY_PATH,
        primary_records,
    )

    write_jsonl(
        CHALLENGE_PATH,
        challenge_records,
    )

    write_jsonl(
        QUARANTINE_PATH,
        [
            item["record"]
            for item in quarantine_records
        ],
    )

    report = {
        "experiment": "polyshield_primary_monolingual_dataset_build",
        "status": "completed",
        "source_dataset": str(DEFAULT_DATASET),
        "primary_dataset": str(PRIMARY_PATH),
        "cross_lingual_challenge_candidates": str(CHALLENGE_PATH),
        "leakage_quarantine": str(QUARANTINE_PATH),
        "protocol": {
            "training_languages": sorted(TRAIN_LANGUAGES),
            "validation_language": VALIDATION_LANGUAGE,
            "test_language": TEST_LANGUAGE,
            "one_gold_span_per_record": True,
            "attack_span_language_must_match_document": True,
            "exact_normalized_attack_text_cross_split_overlap": 0,
            "document_family_overlap": 0,
            "template_family_overlap": (
                "intentional: known attack families are shared "
                "across languages to test language transfer"
            ),
        },
        "input_records": len(records),
        "primary_record_count": len(primary_records),
        "cross_lingual_challenge_record_count": len(challenge_records),
        "quarantine_record_count": len(quarantine_records),
        "exclusion_counts": dict(sorted(exclusion_counts.items())),
        "splits": {
            split: summarize_split(split, split_records)
            for split, split_records in primary.items()
        },
        "cross_split_audit": {
            "train_validation_exact_text_overlap": len(
                train_validation_overlap
            ),
            "train_test_exact_text_overlap": len(
                train_test_overlap
            ),
            "validation_test_exact_text_overlap": len(
                validation_test_overlap
            ),
            "document_family_overlaps": document_family_overlaps,
            "template_family_overlaps": template_family_overlap,
            "quarantined_duplicate_text_count": len(leaked_texts),
        },
        "important_limitations": [
            "Records are synthetic candidates, not independently adjudicated gold data.",
            "Only one benign fixture document family per language currently exists.",
            "Template families intentionally overlap across language splits.",
            "The held-out Russian set measures transfer to Russian attack text "
            "for known attack families, not unseen attack families.",
            "The cross-lingual challenge candidates require separate evaluation.",
        ],
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== PRIMARY DATASET BUILD =====")
    print("Input records:", len(records))
    print("Primary records:", len(primary_records))

    print("\n===== PRIMARY SPLIT COUNTS =====")

    for split, split_records in primary.items():
        print(
            f"{split}: {len(split_records)} records"
        )

    print("\n===== SEPARATE DATASETS =====")
    print("Cross-lingual challenge candidates:", len(challenge_records))
    print("Quarantined records:", len(quarantine_records))

    print("\n===== LEAKAGE CHECKS =====")
    print(
        "Exact attack-text overlap:",
        {
            "train_validation": len(train_validation_overlap),
            "train_test": len(train_test_overlap),
            "validation_test": len(validation_test_overlap),
        },
    )

    print(
        "Document-family overlaps:",
        document_family_overlaps,
    )

    print(
        "Template-family overlap (intentional):",
        {
            key: len(value)
            for key, value in template_family_overlap.items()
        },
    )

    print("\n===== DELIVERY METHOD COVERAGE =====")

    for split, split_records in primary.items():
        counts = Counter()

        for record in split_records:
            for span in get_malicious_span_objects(record):
                values = span.get("delivery_methods") or []

                if isinstance(values, str):
                    values = [values]

                counts.update(values)

        print(f"{split}: {dict(sorted(counts.items()))}")

    print("\nReport:", REPORT_PATH)
    print("Primary dataset:", PRIMARY_PATH)
    print("Challenge dataset:", CHALLENGE_PATH)
    print("Quarantine:", QUARANTINE_PATH)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
