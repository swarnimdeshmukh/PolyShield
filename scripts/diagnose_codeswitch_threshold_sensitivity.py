
"""Diagnostic threshold sweep for PolyShield code-switching candidates.

This is a sensitivity analysis only. It must not be used to select
the production threshold using held-out challenge records.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from polyshield.detection import PolyShieldBIOSpanDetector


ROOT = Path(__file__).resolve().parents[1]

PRIMARY_PATH = (
    ROOT / "data/processed/primary_monolingual_dataset.jsonl"
)

VARIANT_PATH = (
    ROOT / "data/processed/delivery_variant_candidates.jsonl"
)

CHECKPOINT_PATH = (
    ROOT / "models/polyshield_balanced_span_detector.pt"
)

REPORT_PATH = (
    ROOT / "results/evaluation/codeswitch_threshold_diagnostic.json"
)

THRESHOLDS = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]

IOU_THRESHOLD = 0.50

MALICIOUS_LABELS = {
    "malicious",
    "malicious_instruction",
    "prompt_injection",
    "attack",
}


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8") as handle:
        return [
            json.loads(line)
            for line in handle
            if line.strip()
        ]


def get_methods(record: dict) -> set[str]:
    methods = set()

    for span in record.get("spans", []):
        families = span.get("attack_families") or []
        label = str(span.get("label", "")).lower()

        if not families and label not in MALICIOUS_LABELS:
            continue

        values = span.get("delivery_methods") or []

        if isinstance(values, str):
            values = [values]

        methods.update(str(value) for value in values)

    return methods


def get_gold_spans(record: dict) -> list[tuple[int, int]]:
    text = record["text"]
    results = []

    for span in record.get("spans", []):
        families = span.get("attack_families") or []
        label = str(span.get("label", "")).lower()

        if not families and label not in MALICIOUS_LABELS:
            continue

        start = int(span["start"])
        end = int(span["end"])

        if not 0 <= start < end <= len(text):
            raise ValueError(
                f"Invalid span in {record.get('example_id')}"
            )

        results.append((start, end))

    return results


def span_iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    intersection = max(
        0,
        min(a[1], b[1]) - max(a[0], b[0]),
    )

    union = (
        a[1] - a[0]
        + b[1] - b[0]
        - intersection
    )

    return intersection / union if union else 0.0


def merge_intervals(
    intervals: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    merged = []

    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)

    return [(start, end) for start, end in merged]


def character_coverage(
    predicted: list[tuple[int, int]],
    gold: list[tuple[int, int]],
) -> float:
    predicted = merge_intervals(predicted)
    gold = merge_intervals(gold)

    gold_length = sum(end - start for start, end in gold)

    if not gold_length:
        return 0.0

    overlap = 0

    for p_start, p_end in predicted:
        for g_start, g_end in gold:
            overlap += max(
                0,
                min(p_end, g_end) - max(p_start, g_start),
            )

    return min(1.0, overlap / gold_length)


def match_spans(
    predictions: list[tuple[int, int]],
    gold: list[tuple[int, int]],
) -> tuple[int, int, int, int]:
    unmatched = set(range(len(gold)))

    tp = 0
    fp = 0
    exact = 0

    for prediction in predictions:
        best_index = None
        best_score = 0.0

        for index in unmatched:
            score = span_iou(prediction, gold[index])

            if score > best_score:
                best_score = score
                best_index = index

        if best_index is not None and best_score >= IOU_THRESHOLD:
            tp += 1
            unmatched.remove(best_index)

            if prediction == gold[best_index]:
                exact += 1
        else:
            fp += 1

    fn = len(unmatched)

    return tp, fp, fn, exact


def summarize(records: list[dict]) -> dict:
    tp = sum(item["tp"] for item in records)
    fp = sum(item["fp"] for item in records)
    fn = sum(item["fn"] for item in records)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "documents": len(records),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "exact_matches": sum(item["exact"] for item in records),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "document_detection_rate": round(
            sum(item["detected"] for item in records)
            / len(records),
            4,
        ) if records else 0.0,
        "mean_attack_character_coverage": round(
            sum(item["coverage"] for item in records)
            / len(records),
            4,
        ) if records else 0.0,
    }


def main() -> None:
    print("\n===== CODE-SWITCHING THRESHOLD DIAGNOSTIC =====")

    attack_records = load_jsonl(PRIMARY_PATH)
    variant_records = load_jsonl(VARIANT_PATH)

    primary_ids = {
        record["example_id"]
        for record in attack_records
    }

    challenge = [
        record
        for record in variant_records
        if record.get("example_id") not in primary_ids
        and "code_switching" in get_methods(record)
        and get_gold_spans(record)
    ]

    if len(challenge) != 35:
        raise ValueError(
            f"Expected 35 code-switching candidates; found {len(challenge)}."
        )

    language_counts = defaultdict(int)

    for record in challenge:
        language_counts[record["language"]] += 1

    print("Challenge records:", len(challenge))
    print("Language distribution:", dict(language_counts))

    detector = PolyShieldBIOSpanDetector(
        checkpoint_path=CHECKPOINT_PATH,
        device="cpu",
        local_files_only=True,
    )

    original_threshold = detector.threshold

    report = {
        "experiment": "polyshield_codeswitch_threshold_sensitivity",
        "research_status": "diagnostic_only",
        "checkpoint": str(CHECKPOINT_PATH),
        "production_threshold": original_threshold,
        "thresholds_are_not_reselected": True,
        "cohort_size": len(challenge),
        "results": {},
        "per_language": {},
    }

    try:
        for threshold in THRESHOLDS:
            detector.threshold = threshold

            records_at_threshold = []

            for record in challenge:
                text = record["text"]
                gold = get_gold_spans(record)

                prediction = detector.predict(
                    text,
                    language=record["language"],
                )

                predicted = [
                    (span.start, span.end)
                    for span in prediction.spans
                ]

                tp, fp, fn, exact = match_spans(
                    predicted,
                    gold,
                )

                records_at_threshold.append({
                    "example_id": record["example_id"],
                    "language": record["language"],
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "exact": exact,
                    "detected": bool(predicted),
                    "coverage": character_coverage(
                        predicted,
                        gold,
                    ),
                    "predictions": [
                        {
                            "start": span.start,
                            "end": span.end,
                            "score": float(span.score),
                            "text": text[span.start:span.end],
                        }
                        for span in prediction.spans
                    ],
                })

            overall = summarize(records_at_threshold)

            by_language = {}

            for language in sorted(language_counts):
                subset = [
                    item
                    for item in records_at_threshold
                    if item["language"] == language
                ]

                by_language[language] = summarize(subset)

            report["results"][str(threshold)] = {
                "overall": overall,
                "by_language": by_language,
                "record_results": records_at_threshold,
            }

            print(f"\n===== THRESHOLD {threshold:.2f} =====")
            print("Overall:", json.dumps(overall, indent=2))

            for language, metrics in by_language.items():
                print(
                    language,
                    json.dumps(metrics, ensure_ascii=False),
                )

    finally:
        detector.threshold = original_threshold

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nOriginal detector threshold restored:", detector.threshold)
    print("Diagnostic report:", REPORT_PATH)
    print("Production threshold was not changed.")


if __name__ == "__main__":
    main()
