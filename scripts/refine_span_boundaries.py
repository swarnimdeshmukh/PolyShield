
"""PolyShield inference-only start-boundary refinement.

Uses the existing clean primary model.

Arabic validation:
    Select the best start-boundary expansion parameters.

Russian test:
    Evaluate once using parameters selected on Arabic.

The detection threshold remains fixed at the saved model threshold.
The model weights are never modified.

Only the predicted starting boundary is refined. The predicted end
boundary is retained because the existing diagnostics show very small
end-boundary error.

This is a synthetic development diagnostic, not final benchmark evidence.
"""

from __future__ import annotations

import json
from collections import defaultdict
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
    ROOT / "results/evaluation/span_boundary_refinement.json"
)

DEVICE = torch.device("cpu")

MAX_BACKTRACK = [0, 1, 2, 3, 4]

START_THRESHOLDS = [
    0.10, 0.20, 0.30, 0.40, 0.50, 0.60
]

IOU_THRESHOLD = 0.50


class PolyShieldBIOModel(nn.Module):
    """Architecture matching the saved primary checkpoint."""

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


def load_records() -> tuple[list[dict], list[dict]]:
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(DATASET_PATH)

    validation = []
    test = []

    with DATASET_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue

            record = json.loads(line)

            if record.get("split") == "validation":
                if record.get("language") != "ar":
                    raise ValueError("Unexpected validation language.")

                validation.append(record)

            elif record.get("split") == "test":
                if record.get("language") != "ru":
                    raise ValueError("Unexpected test language.")

                test.append(record)

    if not validation or not test:
        raise ValueError("Validation or test records are missing.")

    return validation, test


def get_gold_span(
    record: dict[str, Any],
) -> tuple[int, int]:

    text = record["text"]
    gold = []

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
                f"Invalid offsets: {record.get('example_id')}"
            )

        gold.append((start, end))

    if len(gold) != 1:
        raise ValueError(
            f"Expected exactly one gold span: "
            f"{record.get('example_id')}"
        )

    return gold[0]


def get_token_predictions(
    record: dict[str, Any],
    tokenizer,
    model: PolyShieldBIOModel,
) -> dict[str, Any]:

    text = record["text"]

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

    with torch.inference_mode():
        logits = model(
            encoded["input_ids"].to(DEVICE),
            encoded["attention_mask"].to(DEVICE),
        )

        probabilities = torch.softmax(
            logits,
            dim=-1,
        )

        scores = (
            probabilities[0, :, 1]
            + probabilities[0, :, 2]
        ).cpu().tolist()

    if len(offsets) != len(scores):
        raise AssertionError("Token offset alignment failed.")

    return {
        "text": text,
        "offsets": offsets,
        "scores": scores,
        "gold": get_gold_span(record),
        "example_id": record.get("example_id"),
        "delivery_methods": (
            record.get("spans", [{}])[0].get("delivery_methods", [])
        ),
    }


def get_base_segments(
    offsets: list[tuple[int, int]],
    scores: list[float],
    threshold: float,
) -> list[tuple[int, int, int, int]]:
    """Return token-index and character-offset spans."""

    active = [
        index
        for index, score in enumerate(scores)
        if score >= threshold and offsets[index][1] > offsets[index][0]
    ]

    if not active:
        return []

    groups = []
    current = [active[0]]

    for index in active[1:]:
        if index == current[-1] + 1:
            current.append(index)
        else:
            groups.append(current)
            current = [index]

    groups.append(current)

    results = []

    for group in groups:
        first_index = group[0]
        last_index = group[-1]

        start = offsets[first_index][0]
        end = offsets[last_index][1]

        if end > start:
            results.append((
                first_index,
                last_index,
                start,
                end,
            ))

    return results


def refine_start(
    offsets: list[tuple[int, int]],
    scores: list[float],
    first_token_index: int,
    original_start: int,
    maximum_backtrack: int,
    start_threshold: float,
) -> int:
    """Expand the predicted start into preceding confident tokens."""

    refined_start = original_start

    lower_limit = max(
        0,
        first_token_index - maximum_backtrack,
    )

    for index in range(
        first_token_index - 1,
        lower_limit - 1,
        -1,
    ):
        start, end = offsets[index]

        # Ignore special tokens with no original-text offsets.
        if end <= start:
            continue

        # Stop when preceding token confidence is too low.
        if scores[index] < start_threshold:
            break

        refined_start = start

    return refined_start


def generate_predictions(
    token_data: dict[str, Any],
    detection_threshold: float,
    maximum_backtrack: int,
    start_threshold: float,
) -> list[tuple[int, int]]:

    offsets = token_data["offsets"]
    scores = token_data["scores"]
    text = token_data["text"]

    segments = get_base_segments(
        offsets,
        scores,
        detection_threshold,
    )

    predictions = []

    for (
        first_token,
        last_token,
        original_start,
        original_end,
    ) in segments:

        start = original_start

        if maximum_backtrack > 0:
            start = refine_start(
                offsets=offsets,
                scores=scores,
                first_token_index=first_token,
                original_start=original_start,
                maximum_backtrack=maximum_backtrack,
                start_threshold=start_threshold,
            )

        end = original_end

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


def evaluate(
    token_records: list[dict[str, Any]],
    detection_threshold: float,
    maximum_backtrack: int,
    start_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:

    tp = 0
    fp = 0
    fn = 0
    exact_matches = 0

    total_predictions = 0
    iou_values = []
    detailed = []

    for token_data in token_records:

        gold = token_data["gold"]

        predictions = generate_predictions(
            token_data=token_data,
            detection_threshold=detection_threshold,
            maximum_backtrack=maximum_backtrack,
            start_threshold=start_threshold,
        )

        total_predictions += len(predictions)

        if predictions:
            best_prediction = max(
                predictions,
                key=lambda prediction: span_iou(
                    prediction,
                    gold,
                ),
            )

            best_iou = span_iou(
                best_prediction,
                gold,
            )

        else:
            best_prediction = None
            best_iou = 0.0

        iou_values.append(best_iou)

        matched = best_iou >= IOU_THRESHOLD

        exact = best_prediction == gold

        if matched:
            tp += 1
        else:
            fn += 1

        fp += max(
            0,
            len(predictions) - int(matched),
        )

        exact_matches += int(exact)

        detailed.append({
            "example_id": token_data["example_id"],
            "delivery_methods": token_data["delivery_methods"],
            "gold_span": list(gold),
            "best_prediction": (
                list(best_prediction)
                if best_prediction is not None else None
            ),
            "iou": round(best_iou, 4),
            "iou_match": matched,
            "exact_match": exact,
            "start_error": (
                best_prediction[0] - gold[0]
                if best_prediction is not None else None
            ),
            "end_error": (
                best_prediction[1] - gold[1]
                if best_prediction is not None else None
            ),
            "prediction_count": len(predictions),
        })

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    exact_precision = (
        exact_matches / total_predictions
        if total_predictions else 0.0
    )

    exact_recall = (
        exact_matches / len(token_records)
        if token_records else 0.0
    )

    exact_f1 = (
        2 * exact_precision * exact_recall
        / (exact_precision + exact_recall)
        if exact_precision + exact_recall else 0.0
    )

    metrics = {
        "records": len(token_records),
        "predicted_spans": total_predictions,
        "iou_0_50": {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        },
        "exact_span": {
            "exact_matches": exact_matches,
            "precision": round(exact_precision, 4),
            "recall": round(exact_recall, 4),
            "f1": round(exact_f1, 4),
        },
        "mean_best_iou": round(
            sum(iou_values) / len(iou_values),
            4,
        ) if iou_values else 0.0,
    }

    return metrics, detailed


def group_by_delivery_method(
    detailed: list[dict[str, Any]],
) -> dict[str, Any]:

    groups = defaultdict(list)

    for item in detailed:
        methods = item["delivery_methods"]

        if isinstance(methods, str):
            methods = [methods]

        for method in methods or ["unknown"]:
            groups[method].append(item)

    results = {}

    for method, items in sorted(groups.items()):
        exact = sum(item["exact_match"] for item in items)
        matched = sum(item["iou_match"] for item in items)

        results[method] = {
            "records": len(items),
            "exact_matches": exact,
            "iou_matches": matched,
            "exact_match_rate": round(
                exact / len(items),
                4,
            ),
            "iou_match_rate": round(
                matched / len(items),
                4,
            ),
        }

    return results


def main() -> int:

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False,
    )

    encoder_id = checkpoint["encoder_id"]
    detection_threshold = float(
        checkpoint["selected_threshold"]
    )

    print("\n===== LOADING PRIMARY MODEL =====")
    print("Encoder:", encoder_id)
    print("Detection threshold:", detection_threshold)

    tokenizer = AutoTokenizer.from_pretrained(
        encoder_id,
        use_fast=True,
        local_files_only=True,
    )

    encoder = AutoModel.from_pretrained(
        encoder_id,
        local_files_only=True,
    ).float()

    model = PolyShieldBIOModel(
        encoder
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True,
    )

    model.eval()

    validation, test = load_records()

    print("Arabic validation records:", len(validation))
    print("Russian held-out test records:", len(test))

    def encode_split(name, records):
        results = []

        for index, record in enumerate(records, start=1):
            results.append(
                get_token_predictions(
                    record,
                    tokenizer,
                    model,
                )
            )

            if index % 10 == 0 or index == len(records):
                print(
                    f"\rScoring {name}: {index}/{len(records)}",
                    end="",
                    flush=True,
                )

        print()
        return results

    validation_tokens = encode_split(
        "Arabic validation",
        validation,
    )

    test_tokens = encode_split(
        "Russian held-out test",
        test,
    )

    # Evaluate the original decoder as the reference.
    validation_baseline, _ = evaluate(
        validation_tokens,
        detection_threshold,
        0,
        0.0,
    )

    test_baseline, baseline_details = evaluate(
        test_tokens,
        detection_threshold,
        0,
        0.0,
    )

    print("\n===== BASELINE RESULTS =====")
    print(
        "Arabic exact F1:",
        validation_baseline["exact_span"]["f1"],
    )
    print(
        "Russian exact F1:",
        test_baseline["exact_span"]["f1"],
    )

    # Parameter selection is exclusively on Arabic validation.
    candidates = []

    for maximum_backtrack in MAX_BACKTRACK:
        for start_threshold in START_THRESHOLDS:

            validation_metrics, _ = evaluate(
                validation_tokens,
                detection_threshold,
                maximum_backtrack,
                start_threshold,
            )

            candidates.append({
                "maximum_backtrack": maximum_backtrack,
                "start_threshold": start_threshold,
                "validation_metrics": validation_metrics,
            })

    best = max(
        candidates,
        key=lambda item: (
            item["validation_metrics"]["exact_span"]["f1"],
            item["validation_metrics"]["iou_0_50"]["f1"],
            -item["maximum_backtrack"],
            item["start_threshold"],
        ),
    )

    selected_backtrack = best["maximum_backtrack"]
    selected_start_threshold = best["start_threshold"]

    print("\n===== SELECTED ON ARABIC VALIDATION =====")
    print("Maximum backtrack:", selected_backtrack)
    print("Start threshold:", selected_start_threshold)

    print(
        json.dumps(
            best["validation_metrics"],
            indent=2,
        )
    )

    # Russian is evaluated only once using selected parameters.
    refined_test_metrics, refined_details = evaluate(
        test_tokens,
        detection_threshold,
        selected_backtrack,
        selected_start_threshold,
    )

    report = {
        "experiment": "polyshield_start_boundary_refinement",
        "status": "completed",
        "research_status": "synthetic_development_diagnostic",
        "model_path": str(MODEL_PATH),
        "detection_threshold": detection_threshold,
        "method": (
            "Expand predicted span start backwards through "
            "preceding tokens whose attack-membership score "
            "exceeds a validation-selected lower threshold."
        ),
        "parameter_selection": {
            "language": "ar",
            "metric_priority": [
                "exact_span_f1",
                "iou_0_50_f1",
            ],
            "selected_maximum_backtrack": selected_backtrack,
            "selected_start_threshold": selected_start_threshold,
            "validation_metrics": best["validation_metrics"],
            "candidate_count": len(candidates),
        },
        "arabic_validation_baseline": validation_baseline,
        "russian_test_baseline": test_baseline,
        "russian_test_refined": refined_test_metrics,
        "russian_test_by_delivery_method": (
            group_by_delivery_method(refined_details)
        ),
        "russian_test_boundary_comparison": {
            "baseline_exact_matches": (
                test_baseline["exact_span"]["exact_matches"]
            ),
            "refined_exact_matches": (
                refined_test_metrics["exact_span"]["exact_matches"]
            ),
            "baseline_exact_f1": (
                test_baseline["exact_span"]["f1"]
            ),
            "refined_exact_f1": (
                refined_test_metrics["exact_span"]["f1"]
            ),
        },
        "baseline_examples": baseline_details,
        "refined_examples": refined_details,
        "limitations": [
            "This is an inference-only refinement experiment.",
            "Only Arabic validation selects refinement parameters.",
            "Russian results are evaluated using those parameters.",
            "The corpus remains synthetic and requires human review.",
            "This does not address benign-only false-positive rates.",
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

    print("\n===== RUSSIAN BASELINE =====")
    print(json.dumps(test_baseline, indent=2))

    print("\n===== RUSSIAN REFINED =====")
    print(json.dumps(refined_test_metrics, indent=2))

    print("\n===== RUSSIAN RESULTS BY DELIVERY METHOD =====")

    for method, metrics in report[
        "russian_test_by_delivery_method"
    ].items():
        print(
            f"{method}: "
            f"exact={metrics['exact_matches']}/{metrics['records']} | "
            f"IoU matches={metrics['iou_matches']}/{metrics['records']}"
        )

    print("\nReport:", OUTPUT_PATH)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
