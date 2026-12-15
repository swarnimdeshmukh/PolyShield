
"""Compare membership-based and BIO-aware decoding.

Uses the already-trained multilingual PolyShield head.
Tunes thresholds on Arabic validation only.
Evaluates Russian once using the selected thresholds.

No model retraining occurs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModel, AutoTokenizer

from polyshield.detection.char_ngram_span import (
    CharacterNgramSpanDetector,
)

from train_multilingual_span_head import (
    BIOClassificationHead,
    ENCODER_ID,
    MAX_LENGTH,
    MODEL_PATH,
    build_language_splits,
    decode_spans,
    encode_records,
    get_device,
    get_gold_spans,
    load_records,
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_PATH = (
    ROOT
    / "results/evaluation/polyshield_bio_decoder_comparison.json"
)

THRESHOLDS = [
    round(value / 100, 2)
    for value in range(20, 96, 5)
]


def decode_bio(
    record: dict[str, Any],
    probabilities: list[list[float]],
    threshold: float,
) -> list[tuple[int, int]]:
    """Decode O/B/I predictions into character-offset spans."""

    offsets = record["offsets"]
    text = record["text"]

    tags = []

    for scores in probabilities:
        predicted_class = max(
            range(3),
            key=lambda index: scores[index],
        )

        attack_probability = scores[1] + scores[2]

        if attack_probability < threshold or predicted_class == 0:
            tags.append(0)
        else:
            tags.append(predicted_class)

    spans = []
    current_start = None
    current_end = None

    def close_span():
        nonlocal current_start, current_end

        if (
            current_start is not None
            and current_end is not None
            and current_end > current_start
        ):
            start = current_start
            end = current_end

            while start < end and text[start].isspace():
                start += 1

            while end > start and text[end - 1].isspace():
                end -= 1

            if end > start:
                spans.append((start, end))

        current_start = None
        current_end = None

    for index, tag in enumerate(tags):
        start, end = offsets[index]

        # An I following O is repaired to B.
        if tag == 2 and current_start is None:
            tag = 1

        if tag == 0:
            close_span()

        elif tag == 1:
            close_span()
            current_start = start
            current_end = end

        elif tag == 2:
            if current_start is None:
                current_start = start

            current_end = end

    close_span()

    return spans


def calculate_metrics(
    records: list[dict[str, Any]],
    predictions: list[list[tuple[int, int]]],
    threshold: float,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    tp = 0
    fp = 0
    fn = 0
    exact_matches = 0

    for record, predicted_spans in zip(records, predictions):
        gold_spans = record["gold_spans"]
        unmatched = set(range(len(gold_spans)))

        for predicted in sorted(
            predicted_spans,
            key=lambda span: span[1] - span[0],
            reverse=True,
        ):
            best_index = None
            best_iou = 0.0

            for index in unmatched:
                gold = gold_spans[index]

                intersection = max(
                    0,
                    min(predicted[1], gold[1])
                    - max(predicted[0], gold[0]),
                )

                union = (
                    predicted[1] - predicted[0]
                    + gold[1] - gold[0]
                    - intersection
                )

                iou = intersection / union if union else 0.0

                if iou > best_iou:
                    best_iou = iou
                    best_index = index

            if (
                best_index is not None
                and best_iou >= iou_threshold
            ):
                tp += 1
                unmatched.remove(best_index)

                if best_iou == 1.0:
                    exact_matches += 1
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
        "threshold": threshold,
        "iou_threshold": iou_threshold,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "exact_matches": exact_matches,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def get_probabilities(
    records: list[dict[str, Any]],
    head: BIOClassificationHead,
    device: torch.device,
) -> list[list[list[float]]]:
    results = []

    head.eval()

    for record in records:
        features = record["features"].to(device)

        with torch.inference_mode():
            logits = head(features)
            probabilities = torch.softmax(
                logits,
                dim=-1,
            )

        results.append(probabilities.cpu().tolist())

    return results


def decode_all(
    records: list[dict[str, Any]],
    probability_records: list[list[list[float]]],
    threshold: float,
    decoder: str,
) -> list[list[tuple[int, int]]]:
    results = []

    for record, probabilities in zip(
        records,
        probability_records,
    ):
        if decoder == "membership":
            attack_scores = [
                scores[1] + scores[2]
                for scores in probabilities
            ]

            spans = decode_spans(
                record=record,
                probabilities=attack_scores,
                threshold=threshold,
            )

        elif decoder == "bio":
            spans = decode_bio(
                record,
                probabilities,
                threshold,
            )

        else:
            raise ValueError(f"Unknown decoder: {decoder}")

        results.append(spans)

    return results


def select_threshold(
    records: list[dict[str, Any]],
    probabilities: list[list[list[float]]],
    decoder: str,
) -> tuple[float, dict]:
    best_threshold = 0.50
    best_metrics = None

    for threshold in THRESHOLDS:
        predictions = decode_all(
            records,
            probabilities,
            threshold,
            decoder,
        )

        metrics = calculate_metrics(
            records,
            predictions,
            threshold,
        )

        candidate_key = (
            metrics["f1"],
            metrics["precision"],
            threshold,
        )

        if best_metrics is None or candidate_key > (
            best_metrics["f1"],
            best_metrics["precision"],
            best_threshold,
        ):
            best_threshold = threshold
            best_metrics = metrics

    if best_metrics is None:
        raise RuntimeError("Threshold selection failed.")

    return best_threshold, best_metrics


def evaluate_decoder(
    validation_records,
    validation_probabilities,
    test_records,
    test_probabilities,
    decoder: str,
):
    threshold, validation_metrics = select_threshold(
        validation_records,
        validation_probabilities,
        decoder,
    )

    test_predictions = decode_all(
        test_records,
        test_probabilities,
        threshold,
        decoder,
    )

    test_metrics = calculate_metrics(
        test_records,
        test_predictions,
        threshold,
        iou_threshold=0.50,
    )

    exact_metrics = calculate_metrics(
        test_records,
        test_predictions,
        threshold,
        iou_threshold=1.0,
    )

    return {
        "selected_threshold": threshold,
        "validation_iou_0_50": validation_metrics,
        "russian_test_iou_0_50": test_metrics,
        "russian_test_exact_match": exact_metrics,
    }


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    device = get_device()

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        ENCODER_ID,
        use_fast=True,
        local_files_only=True,
    )

    encoder = AutoModel.from_pretrained(
        ENCODER_ID,
        local_files_only=True,
    )

    encoder.requires_grad_(False)
    encoder.eval()
    encoder.to(device)

    records = load_records(
        ROOT / "data/processed/delivery_variant_candidates.jsonl"
    )

    _, validation, test, _ = build_language_splits(records)

    validation_encoded = encode_records(
        validation,
        tokenizer,
        encoder,
        device,
        "Arabic validation",
    )

    test_encoded = encode_records(
        test,
        tokenizer,
        encoder,
        device,
        "Russian held-out test",
    )

    del encoder

    if device.type == "mps":
        torch.mps.empty_cache()

    head = BIOClassificationHead(
        hidden_size=checkpoint["hidden_size"]
    )

    head.load_state_dict(
        checkpoint["head_state_dict"]
    )

    head.to(device)
    head.eval()

    validation_probabilities = get_probabilities(
        validation_encoded,
        head,
        device,
    )

    test_probabilities = get_probabilities(
        test_encoded,
        head,
        device,
    )

    membership_results = evaluate_decoder(
        validation_encoded,
        validation_probabilities,
        test_encoded,
        test_probabilities,
        "membership",
    )

    bio_results = evaluate_decoder(
        validation_encoded,
        validation_probabilities,
        test_encoded,
        test_probabilities,
        "bio",
    )

    report = {
        "experiment": "polyshield_bio_decoder_comparison",
        "status": "completed",
        "research_status": "synthetic_development_pilot",
        "validation_language": "ar",
        "held_out_language": "ru",
        "membership_decoder": membership_results,
        "bio_aware_decoder": bio_results,
        "interpretation": (
            "Both thresholds are selected on Arabic validation only. "
            "Russian is evaluated using those selected thresholds."
        ),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n===== EXISTING MEMBERSHIP DECODER =====")
    print(json.dumps(membership_results, indent=2))

    print("\n===== BIO-AWARE DECODER =====")
    print(json.dumps(bio_results, indent=2))

    print("\nReport:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
