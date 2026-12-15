
"""Train and evaluate PolyShield using a language-disjoint pilot.

Training documents: English, Spanish, Hindi
Validation documents: Arabic
Held-out test documents: Russian

Records containing Arabic or Russian attack-span languages are excluded
from training, even when their document language is English, Spanish or
Hindi. Validation and test are assigned by document language.

Document-family overlap is prohibited across all three splits.
Template-family overlap is intentional: this pilot tests transfer across
languages for the same seven attack families.

This is a synthetic development pilot, not final benchmark evidence.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from polyshield.detection.char_ngram_span import (
    CharacterNgramSpanDetector,
)


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATASET = (
    ROOT / "data/processed/delivery_variant_candidates.jsonl"
)

MODEL_PATH = ROOT / "models/polyshield_char_ngram.joblib"

REPORT_PATH = (
    ROOT / "results/evaluation/char_ngram_language_disjoint_pilot.json"
)

TRAIN_LANGUAGES = {"en", "es", "hi"}
VALIDATION_LANGUAGE = "ar"
HELD_OUT_LANGUAGE = "ru"

THRESHOLDS = [
    0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50, 0.55,
    0.60, 0.65, 0.70, 0.75, 0.80,
    0.85, 0.90, 0.95,
]


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    records = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

            records.append(record)

    if not records:
        raise ValueError("Dataset contains no records.")

    return records


def get_document_language(record: dict[str, Any]) -> str:
    language = record.get("language")

    if not isinstance(language, str) or not language:
        raise ValueError(
            f"Missing document language: "
            f"{record.get('example_id', '<unknown>')}"
        )

    return language


def get_span_languages(record: dict[str, Any]) -> set[str]:
    languages = set()

    for span in record.get("spans", []):
        values = span.get("languages") or []

        if isinstance(values, str):
            languages.add(values)
        else:
            languages.update(str(value) for value in values)

    return languages


def get_all_languages(record: dict[str, Any]) -> set[str]:
    return (
        {get_document_language(record)}
        | get_span_languages(record)
    )


def get_document_family(record: dict[str, Any]) -> str:
    value = record.get("document_family_id")

    if not value:
        raise ValueError(
            f"Missing document_family_id: "
            f"{record.get('example_id', '<unknown>')}"
        )

    return str(value)


def get_template_family(record: dict[str, Any]) -> str:
    value = (
        record.get("attack_template_family_id")
        or record.get("template_family_id")
    )

    if not value:
        raise ValueError(
            f"Missing template family ID: "
            f"{record.get('example_id', '<unknown>')}"
        )

    return str(value)


def get_gold_spans(
    record: dict[str, Any],
) -> list[tuple[int, int]]:
    text = record.get("text")

    if not isinstance(text, str):
        raise ValueError("Record text must be a string.")

    gold_spans = []

    for span in record.get("spans", []):
        label = str(span.get("label", "")).lower()
        families = span.get("attack_families") or []

        if not families and label not in {
            "malicious",
            "malicious_instruction",
            "prompt_injection",
            "attack",
        }:
            continue

        start = int(span["start"])
        end = int(span["end"])

        if not 0 <= start < end <= len(text):
            raise ValueError(
                f"Invalid span offsets in "
                f"{record.get('example_id', '<unknown>')}"
            )

        gold_spans.append((start, end))

    return sorted(gold_spans)


def build_language_splits(
    records: list[dict[str, Any]],
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    training = []
    validation = []
    test = []
    excluded = []

    for record in records:
        document_language = get_document_language(record)
        all_languages = get_all_languages(record)

        # Test is based on Russian document language.
        if document_language == HELD_OUT_LANGUAGE:
            test.append(record)

        # Validation is Arabic document language. Exclude records
        # containing Russian anywhere, to keep the validation language
        # separate from the held-out Russian language.
        elif (
            document_language == VALIDATION_LANGUAGE
            and HELD_OUT_LANGUAGE not in all_languages
        ):
            validation.append(record)

        # Training permits English, Spanish and Hindi only.
        elif (
            document_language in TRAIN_LANGUAGES
            and all_languages.issubset(TRAIN_LANGUAGES)
        ):
            training.append(record)

        else:
            excluded.append(record)

    return training, validation, test, excluded


def verify_document_family_separation(
    training: list[dict],
    validation: list[dict],
    test: list[dict],
) -> dict[str, int]:
    groups = {
        "train": {
            get_document_family(record)
            for record in training
        },
        "validation": {
            get_document_family(record)
            for record in validation
        },
        "test": {
            get_document_family(record)
            for record in test
        },
    }

    overlaps = {
        "train_validation": len(groups["train"] & groups["validation"]),
        "train_test": len(groups["train"] & groups["test"]),
        "validation_test": len(groups["validation"] & groups["test"]),
    }

    if any(overlaps.values()):
        raise RuntimeError(
            f"Document-family leakage detected: {overlaps}"
        )

    return overlaps


def make_negative_windows(
    text: str,
    gold_spans: list[tuple[int, int]],
    max_negatives: int = 3,
    seed: int = 42,
) -> list[str]:
    tokens = list(re.finditer(r"\S+", text))

    if not tokens or not gold_spans:
        return []

    candidate_lengths = set()

    for start, end in gold_spans:
        count = len(re.findall(r"\S+", text[start:end]))

        if count:
            candidate_lengths.add(count)

    candidates = set()

    for token_count in candidate_lengths:
        if token_count > len(tokens):
            continue

        for index in range(len(tokens) - token_count + 1):
            start = tokens[index].start()
            end = tokens[index + token_count - 1].end()

            overlaps = any(
                start < gold_end and end > gold_start
                for gold_start, gold_end in gold_spans
            )

            if overlaps:
                continue

            candidate = text[start:end].strip()

            if len(candidate) >= 3:
                candidates.add(candidate)

    candidates = sorted(candidates)
    random.Random(seed).shuffle(candidates)

    return candidates[:max_negatives]


def extract_training_examples(
    records: list[dict],
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    positives = set()
    negatives = set()

    for index, record in enumerate(records):
        text = record["text"]
        gold_spans = get_gold_spans(record)

        for start, end in gold_spans:
            value = text[start:end].strip()

            if value:
                positives.add(value)

        negatives.update(
            make_negative_windows(
                text=text,
                gold_spans=gold_spans,
                max_negatives=3,
                seed=seed + index,
            )
        )

    negatives.difference_update(positives)

    return sorted(positives), sorted(negatives)


def calculate_metrics(
    records: list[dict],
    detector: CharacterNgramSpanDetector,
    threshold: float,
    overlap_threshold: float = 0.50,
) -> dict[str, Any]:
    tp = 0
    fp = 0
    fn = 0

    for record in records:
        text = record["text"]
        gold = get_gold_spans(record)

        predictions = detector.predict_spans(
            text=text,
            threshold=threshold,
            max_spans=20,
        )

        predicted = [
            (item.start, item.end)
            for item in predictions
        ]

        unmatched = set(range(len(gold)))

        for pred_start, pred_end in sorted(
            predicted,
            key=lambda item: item[1] - item[0],
            reverse=True,
        ):
            best_index = None
            best_iou = 0.0

            for index in unmatched:
                gold_start, gold_end = gold[index]

                intersection = max(
                    0,
                    min(pred_end, gold_end)
                    - max(pred_start, gold_start),
                )

                union = (
                    pred_end - pred_start
                    + gold_end - gold_start
                    - intersection
                )

                iou = intersection / union if union else 0.0

                if iou > best_iou:
                    best_iou = iou
                    best_index = index

            if (
                best_index is not None
                and best_iou >= overlap_threshold
            ):
                tp += 1
                unmatched.remove(best_index)
            else:
                fp += 1

        fn += len(unmatched)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "overlap_threshold": overlap_threshold,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def choose_threshold(
    validation_records: list[dict],
    detector: CharacterNgramSpanDetector,
) -> tuple[float, dict]:
    best_threshold = 0.50
    best_metrics = None

    for threshold in THRESHOLDS:
        metrics = calculate_metrics(
            validation_records,
            detector,
            threshold,
        )

        if best_metrics is None or (
            metrics["f1"], threshold
        ) > (
            best_metrics["f1"], best_threshold
        ):
            best_threshold = threshold
            best_metrics = metrics

    if best_metrics is None:
        raise RuntimeError("No validation metrics were produced.")

    return best_threshold, best_metrics


def summarize_split(records: list[dict]) -> dict[str, Any]:
    documents = Counter()
    families = Counter()
    span_languages = Counter()

    for record in records:
        documents[get_document_language(record)] += 1
        families[get_template_family(record)] += 1

        for language in get_span_languages(record):
            span_languages[language] += 1

    return {
        "record_count": len(records),
        "document_language_counts": dict(sorted(documents.items())),
        "span_language_record_counts": dict(
            sorted(span_languages.items())
        ),
        "template_family_counts": dict(sorted(families.items())),
        "document_family_count": len({
            get_document_family(record)
            for record in records
        }),
    }


def main() -> int:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
    )

    args = parser.parse_args()

    records = load_records(args.dataset)

    training, validation, test, excluded = build_language_splits(
        records
    )

    if not training or not validation or not test:
        raise ValueError(
            "One or more splits are empty: "
            f"train={len(training)}, "
            f"validation={len(validation)}, "
            f"test={len(test)}"
        )

    # Ensure Russian and Arabic are absent from training.
    for record in training:
        unexpected = get_all_languages(record) - TRAIN_LANGUAGES

        if unexpected:
            raise AssertionError(
                f"Unexpected training language(s): {unexpected}"
            )

    # Arabic validation must not contain Russian.
    for record in validation:
        if HELD_OUT_LANGUAGE in get_all_languages(record):
            raise AssertionError(
                "Russian contamination in Arabic validation."
            )

    document_family_checks = verify_document_family_separation(
        training,
        validation,
        test,
    )

    positive_texts, negative_texts = extract_training_examples(
        training
    )

    if len(positive_texts) < 2 or len(negative_texts) < 2:
        raise ValueError(
            "Insufficient training examples: "
            f"positive={len(positive_texts)}, "
            f"negative={len(negative_texts)}"
        )

    training_families = {
        get_template_family(record) for record in training
    }
    validation_families = {
        get_template_family(record) for record in validation
    }
    test_families = {
        get_template_family(record) for record in test
    }

    print("\n===== POLYSHIELD LANGUAGE-DISJOINT PILOT =====")
    print("Dataset records:", len(records))
    print("Training records:", len(training))
    print("Arabic validation records:", len(validation))
    print("Russian held-out test records:", len(test))
    print("Excluded records:", len(excluded))
    print("Unique positive spans:", len(positive_texts))
    print("Unique negative windows:", len(negative_texts))
    print("Document-family overlaps:", document_family_checks)

    detector = CharacterNgramSpanDetector()

    detector.fit(
        positive_texts=positive_texts,
        negative_texts=negative_texts,
    )

    threshold, validation_metrics = choose_threshold(
        validation,
        detector,
    )

    test_metrics = calculate_metrics(
        test,
        detector,
        threshold,
    )

    exact_metrics = calculate_metrics(
        test,
        detector,
        threshold,
        overlap_threshold=1.0,
    )

    model_path = detector.save(MODEL_PATH)

    report = {
        "experiment": "polyshield_language_disjoint_pilot",
        "status": "completed",
        "research_status": "synthetic_development_pilot",
        "training_languages": sorted(TRAIN_LANGUAGES),
        "validation_language": VALIDATION_LANGUAGE,
        "held_out_document_language": HELD_OUT_LANGUAGE,
        "dataset_path": str(args.dataset),
        "model_path": str(model_path),
        "split_counts": {
            "training": len(training),
            "validation": len(validation),
            "test": len(test),
            "excluded": len(excluded),
        },
        "splits": {
            "train": summarize_split(training),
            "validation": summarize_split(validation),
            "test": summarize_split(test),
        },
        "template_family_coverage": {
            "train": sorted(training_families),
            "validation": sorted(validation_families),
            "test": sorted(test_families),
            "shared_across_splits": (
                sorted(
                    training_families
                    & validation_families
                    & test_families
                )
            ),
        },
        "document_family_overlap_checks": document_family_checks,
        "training_examples": {
            "positive_spans": len(positive_texts),
            "negative_windows": len(negative_texts),
        },
        "model": detector.get_metadata(),
        "selected_threshold": threshold,
        "validation_metrics_iou_0_50": validation_metrics,
        "held_out_metrics_iou_0_50": test_metrics,
        "held_out_metrics_exact_match": exact_metrics,
        "limitations": [
            "All records are synthetic candidates.",
            "Templates have not all received native-speaker review.",
            "Only five fixed benign fixture documents are used.",
            "This is a document-language holdout, not an unseen-script benchmark.",
            "Candidate spans use whitespace-token boundaries.",
            "Evaluation records contain malicious spans; a separate "
            "benign-only test set is still required for document-level FPR.",
            "Template families are intentionally shared across languages.",
        ],
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n===== VALIDATION RESULTS =====")
    print(json.dumps(validation_metrics, indent=2))

    print("\n===== RUSSIAN HELD-OUT RESULTS =====")
    print(json.dumps(test_metrics, indent=2))

    print("\n===== EXACT-SPAN RESULTS =====")
    print(json.dumps(exact_metrics, indent=2))

    print("\nSelected threshold:", threshold)
    print("Model:", model_path)
    print("Report:", REPORT_PATH)
    print("\nDocument-family leakage check: PASSED")
    print("This is still a synthetic development pilot.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
