
"""Diagnose whether PolyShield ranks the correct attack span first."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from polyshield.detection.char_ngram_span import (
    CharacterNgramSpanDetector,
)
from train_polyshield_detector import (
    DEFAULT_DATASET,
    MODEL_PATH,
    REPORT_PATH,
    build_language_splits,
    get_gold_spans,
    load_records,
)


OUTPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "results/evaluation/char_ngram_ru_top1_diagnostic.json"
)


def span_iou(
    first: tuple[int, int],
    second: tuple[int, int],
) -> float:
    intersection = max(
        0,
        min(first[1], second[1]) - max(first[0], second[0]),
    )

    union = (
        first[1] - first[0]
        + second[1] - second[0]
        - intersection
    )

    return intersection / union if union else 0.0


def evaluate(
    records: list[dict[str, Any]],
    detector: CharacterNgramSpanDetector,
    threshold: float,
) -> dict[str, Any]:
    tp = 0
    fp = 0
    fn = 0
    hit_50 = 0
    hit_exact = 0
    prediction_scores = []
    matched_ious = []
    records_without_prediction = 0

    gold_count = 0
    gold_counts_per_record = []

    for record in records:
        gold = get_gold_spans(record)
        gold_count += len(gold)
        gold_counts_per_record.append(len(gold))

        predictions = detector.predict_spans(
            record["text"],
            threshold=threshold,
            max_spans=1,
        )

        if not predictions:
            fn += len(gold)
            records_without_prediction += 1
            continue

        prediction = predictions[0]
        predicted_span = (prediction.start, prediction.end)
        prediction_scores.append(prediction.score)

        best_iou = max(
            (span_iou(predicted_span, target) for target in gold),
            default=0.0,
        )

        matched_ious.append(best_iou)

        if best_iou >= 0.50:
            tp += 1
            hit_50 += 1

            if best_iou == 1.0:
                hit_exact += 1

            fn += max(0, len(gold) - 1)
        else:
            fp += 1
            fn += len(gold)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / gold_count if gold_count else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "threshold": threshold,
        "max_predictions_per_record": 1,
        "records": len(records),
        "gold_spans": gold_count,
        "records_with_exactly_one_gold_span": sum(
            count == 1 for count in gold_counts_per_record
        ),
        "records_with_no_prediction": records_without_prediction,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "top1_iou_at_least_0_50": round(
            hit_50 / len(records) if records else 0.0,
            4,
        ),
        "top1_exact_matches": hit_exact,
        "mean_top1_iou": round(
            sum(matched_ious) / len(matched_ious)
            if matched_ious else 0.0,
            4,
        ),
        "mean_prediction_score": round(
            sum(prediction_scores) / len(prediction_scores)
            if prediction_scores else 0.0,
            4,
        ),
    }


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    if not REPORT_PATH.is_file():
        raise FileNotFoundError(
            f"Training report not found: {REPORT_PATH}"
        )

    records = load_records(DEFAULT_DATASET)
    _, _, test_records, _ = build_language_splits(records)

    training_report = json.loads(
        REPORT_PATH.read_text(encoding="utf-8")
    )

    threshold = float(training_report["selected_threshold"])

    detector = CharacterNgramSpanDetector.load(MODEL_PATH)

    thresholded = evaluate(
        test_records,
        detector,
        threshold,
    )

    ranking_only = evaluate(
        test_records,
        detector,
        0.0,
    )

    report = {
        "experiment": "polyshield_russian_top1_diagnostic",
        "status": "completed",
        "research_status": "synthetic_development_diagnostic",
        "held_out_language": "ru",
        "threshold_from_arabic_validation": threshold,
        "thresholded_top1": thresholded,
        "unthresholded_top1_ranking": ranking_only,
        "interpretation": {
            "purpose": (
                "Separate span ranking quality from multi-window "
                "false-positive accumulation."
            ),
            "warning": (
                "Top-1 evaluation is diagnostic because these generated "
                "records contain one injected span each. It is not a "
                "replacement for multi-span evaluation."
            ),
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n===== RUSSIAN TOP-1 DIAGNOSTIC =====")
    print("\nThresholded top-1:")
    print(json.dumps(thresholded, indent=2))

    print("\nUnthresholded top-1 ranking:")
    print(json.dumps(ranking_only, indent=2))

    print("\nReport:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
