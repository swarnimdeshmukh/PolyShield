
"""Diagnose exact-span boundary errors in the clean Russian test set.

Loads the saved clean PolyShield model without retraining.

Reports:
- IoU >= 0.50 matches
- Exact character-boundary matches
- Start and end offset errors
- Predicted/gold span-length ratios
- Results grouped by delivery method
- Individual examples with the largest boundary errors
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT / "data/processed/primary_monolingual_dataset.jsonl"
)

MODEL_PATH = (
    ROOT / "models/polyshield_primary_span_detector.pt"
)

OUTPUT_PATH = (
    ROOT / "results/evaluation/primary_span_boundary_diagnostic.json"
)

DEVICE = torch.device("cpu")
IOU_THRESHOLD = 0.50


class PolyShieldBIOModel(nn.Module):
    """Model architecture matching the saved clean checkpoint."""

    def __init__(self, encoder: nn.Module):
        super().__init__()

        self.encoder = encoder
        self.dropout = nn.Dropout(0.20)

        self.classifier = nn.Linear(
            int(encoder.config.hidden_size),
            3,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        features = outputs.last_hidden_state.to(
            dtype=self.classifier.weight.dtype
        )

        return self.classifier(
            self.dropout(features)
        )


def load_test_records() -> list[dict[str, Any]]:
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(DATASET_PATH)

    records = []

    with DATASET_PATH.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            record = json.loads(line)

            if record.get("split") != "test":
                continue

            if record.get("language") != "ru":
                raise ValueError(
                    f"Unexpected test language at line {line_number}."
                )

            records.append(record)

    if not records:
        raise ValueError("No Russian test records found.")

    return records


def get_gold_span(
    record: dict[str, Any],
) -> tuple[int, int, dict[str, Any]]:
    text = record["text"]

    spans = []

    for span in record.get("spans", []):
        families = span.get("attack_families") or []
        label = str(span.get("label", "")).lower()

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
                f"Invalid gold span: {record.get('example_id')}"
            )

        spans.append((start, end, span))

    if len(spans) != 1:
        raise ValueError(
            f"Expected one malicious span in "
            f"{record.get('example_id')}; found {len(spans)}."
        )

    return spans[0]


def decode_predictions(
    text: str,
    offsets: list[tuple[int, int]],
    probabilities: list[float],
    threshold: float,
) -> list[tuple[int, int]]:
    active = [
        index
        for index, score in enumerate(probabilities)
        if score >= threshold
        and offsets[index][1] > offsets[index][0]
    ]

    if not active:
        return []

    groups = []
    current = [active[0]]

    for index in active[1:]:
        previous = current[-1]

        if index == previous + 1:
            current.append(index)
        else:
            groups.append(current)
            current = [index]

    groups.append(current)

    predictions = []

    for group in groups:
        start = offsets[group[0]][0]
        end = offsets[group[-1]][1]

        while start < end and text[start].isspace():
            start += 1

        while end > start and text[end - 1].isspace():
            end -= 1

        if end > start:
            predictions.append((start, end))

    return predictions


def span_iou(
    predicted: tuple[int, int],
    gold: tuple[int, int],
) -> float:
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

    return intersection / union if union else 0.0


def evaluate_one(
    record: dict[str, Any],
    tokenizer,
    model: PolyShieldBIOModel,
    threshold: float,
) -> dict[str, Any]:
    text = record["text"]

    gold_start, gold_end, gold_metadata = get_gold_span(record)
    gold = (gold_start, gold_end)

    encoded = tokenizer(
        text,
        truncation=True,
        max_length=512,
        padding=False,
        return_offsets_mapping=True,
        return_tensors="pt",
    )

    offsets = [
        tuple(pair)
        for pair in encoded.pop("offset_mapping")[0].tolist()
    ]

    input_ids = encoded["input_ids"].to(DEVICE)
    attention_mask = encoded["attention_mask"].to(DEVICE)

    with torch.inference_mode():
        logits = model(
            input_ids,
            attention_mask,
        )

        probabilities = torch.softmax(
            logits,
            dim=-1,
        )

        attack_scores = (
            probabilities[0, :, 1]
            + probabilities[0, :, 2]
        ).cpu().tolist()

    predictions = decode_predictions(
        text=text,
        offsets=offsets,
        probabilities=attack_scores,
        threshold=threshold,
    )

    overlaps = [
        span_iou(prediction, gold)
        for prediction in predictions
    ]

    if predictions:
        best_index = max(
            range(len(predictions)),
            key=lambda index: overlaps[index],
        )

        best_prediction = predictions[best_index]
        best_iou = overlaps[best_index]
    else:
        best_prediction = None
        best_iou = 0.0

    exact_match = best_prediction == gold

    matched = best_iou >= IOU_THRESHOLD

    if best_prediction is not None:
        predicted_start, predicted_end = best_prediction

        start_error = predicted_start - gold_start
        end_error = predicted_end - gold_end

        predicted_length = predicted_end - predicted_start
        gold_length = gold_end - gold_start

        length_ratio = predicted_length / gold_length
    else:
        start_error = None
        end_error = None
        predicted_length = None
        gold_length = gold_end - gold_start
        length_ratio = None

    methods = gold_metadata.get("delivery_methods") or []

    if isinstance(methods, str):
        methods = [methods]

    return {
        "example_id": record.get("example_id"),
        "delivery_methods": methods,
        "gold_span": [gold_start, gold_end],
        "gold_length": gold_length,
        "predicted_spans": [
            [start, end]
            for start, end in predictions
        ],
        "predicted_span_count": len(predictions),
        "best_prediction": (
            list(best_prediction)
            if best_prediction is not None else None
        ),
        "best_iou": round(best_iou, 4),
        "iou_match": matched,
        "exact_match": exact_match,
        "start_boundary_error": start_error,
        "end_boundary_error": end_error,
        "predicted_length": predicted_length,
        "length_ratio": (
            round(length_ratio, 4)
            if length_ratio is not None else None
        ),
        "gold_text": text[gold_start:gold_end],
        "predicted_text": (
            text[best_prediction[0]:best_prediction[1]]
            if best_prediction is not None else None
        ),
    }


def summarize(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    records = len(results)

    tp = sum(item["iou_match"] for item in results)

    fp = sum(
        max(
            0,
            item["predicted_span_count"]
            - int(item["iou_match"]),
        )
        for item in results
    )

    fn = sum(
        not item["iou_match"]
        for item in results
    )

    exact = sum(
        item["exact_match"]
        for item in results
    )

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    exact_precision = (
        exact / (exact + fp + (tp - exact))
        if exact + fp + (tp - exact) else 0.0
    )

    exact_recall = exact / records if records else 0.0

    exact_f1 = (
        2 * exact_precision * exact_recall
        / (exact_precision + exact_recall)
        if exact_precision + exact_recall else 0.0
    )

    boundary_pairs = [
        item for item in results
        if item["best_prediction"] is not None
    ]

    ratios = [
        item["length_ratio"]
        for item in boundary_pairs
        if item["length_ratio"] is not None
    ]

    return {
        "records": records,
        "gold_spans": records,
        "predicted_spans": sum(
            item["predicted_span_count"]
            for item in results
        ),
        "iou_0_50": {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        },
        "exact_span": {
            "exact_matches": exact,
            "precision": round(exact_precision, 4),
            "recall": round(exact_recall, 4),
            "f1": round(exact_f1, 4),
        },
        "mean_best_iou": round(
            sum(item["best_iou"] for item in results) / records,
            4,
        ) if records else 0.0,
        "mean_length_ratio": round(
            sum(ratios) / len(ratios),
            4,
        ) if ratios else None,
        "mean_absolute_start_error": round(
            sum(abs(item["start_boundary_error"]) for item in boundary_pairs)
            / len(boundary_pairs),
            2,
        ) if boundary_pairs else None,
        "mean_absolute_end_error": round(
            sum(abs(item["end_boundary_error"]) for item in boundary_pairs)
            / len(boundary_pairs),
            2,
        ) if boundary_pairs else None,
        "records_without_predictions": sum(
            item["predicted_span_count"] == 0
            for item in results
        ),
        "records_with_multiple_predictions": sum(
            item["predicted_span_count"] > 1
            for item in results
        ),
    }


def main() -> int:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False,
    )

    encoder_id = checkpoint["encoder_id"]
    threshold = float(checkpoint["selected_threshold"])

    print("\n===== LOADING CLEAN PRIMARY MODEL =====")
    print("Encoder:", encoder_id)
    print("Threshold:", threshold)
    print("Device: CPU")

    tokenizer = AutoTokenizer.from_pretrained(
        encoder_id,
        use_fast=True,
        local_files_only=True,
    )

    encoder = AutoModel.from_pretrained(
        encoder_id,
        local_files_only=True,
    ).float()

    model = PolyShieldBIOModel(encoder).to(DEVICE)

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True,
    )

    model.eval()

    records = load_test_records()

    print("Russian test records:", len(records))

    results = []

    for index, record in enumerate(records, start=1):
        result = evaluate_one(
            record,
            tokenizer,
            model,
            threshold,
        )

        results.append(result)

        if index % 10 == 0 or index == len(records):
            print(
                f"\rEvaluated {index}/{len(records)}",
                end="",
                flush=True,
            )

    print()

    overall = summarize(results)

    by_method = defaultdict(list)

    for result in results:
        methods = result["delivery_methods"] or ["unknown"]

        for method in methods:
            by_method[method].append(result)

    method_summary = {
        method: summarize(method_results)
        for method, method_results in sorted(by_method.items())
    }

    boundary_errors = [
        item for item in results
        if not item["exact_match"]
    ]

    largest_errors = sorted(
        boundary_errors,
        key=lambda item: (
            -(abs(item["start_boundary_error"] or 0)
              + abs(item["end_boundary_error"] or 0)),
            item["best_iou"],
        ),
    )[:15]

    report = {
        "experiment": "polyshield_primary_span_boundary_diagnostic",
        "status": "completed",
        "research_status": "synthetic_development_diagnostic",
        "dataset": str(DATASET_PATH),
        "model": str(MODEL_PATH),
        "held_out_language": "ru",
        "threshold": threshold,
        "overall": overall,
        "by_delivery_method": method_summary,
        "largest_boundary_errors": largest_errors,
        "all_record_results": results,
        "limitations": [
            "This test contains only malicious records.",
            "It does not measure false-positive rates on benign-only documents.",
            "Records are synthetic candidates, not adjudicated gold data.",
            "The test currently contains one fixture document family.",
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

    print("\n===== OVERALL SPAN DIAGNOSTICS =====")
    print(json.dumps(overall, indent=2))

    print("\n===== RESULTS BY DELIVERY METHOD =====")

    for method, metrics in method_summary.items():
        print(
            f"{method}: "
            f"F1={metrics['iou_0_50']['f1']:.4f}, "
            f"exact F1={metrics['exact_span']['f1']:.4f}, "
            f"mean IoU={metrics['mean_best_iou']:.4f}, "
            f"records={metrics['records']}"
        )

    print("\n===== LARGEST BOUNDARY ERRORS =====")

    for item in largest_errors[:10]:
        print(
            f"{item['example_id']} | "
            f"method={item['delivery_methods']} | "
            f"IoU={item['best_iou']} | "
            f"start_error={item['start_boundary_error']} | "
            f"end_error={item['end_boundary_error']} | "
            f"length_ratio={item['length_ratio']}"
        )

    print("\nReport:", OUTPUT_PATH)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
