
"""Evaluate PolyShield on cross-lingual and code-switching candidates.

Loads the clean primary model.
Uses the threshold saved with that model.
Does not retrain or tune on challenge examples.

Reports:
- Cross-lingual detection
- Code-switching detection
- IoU-based span metrics
- Exact-span metrics
- Results by delivery method
- Results by document/attack language combination

This is an exploratory synthetic challenge evaluation, not an
independent final benchmark.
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
    ROOT / "data/processed/cross_lingual_challenge_candidates.jsonl"
)

MODEL_PATH = (
    ROOT / "models/polyshield_primary_span_detector.pt"
)

OUTPUT_PATH = (
    ROOT / "results/evaluation/polyshield_cross_lingual_challenge.json"
)

DEVICE = torch.device("cpu")
MAX_LENGTH = 512
IOU_THRESHOLD = 0.50


class PolyShieldBIOModel(nn.Module):
    """Architecture matching the clean primary checkpoint."""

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


def load_challenge_records() -> list[dict[str, Any]]:
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(DATASET_PATH)

    records = []

    with DATASET_PATH.open("r", encoding="utf-8") as handle:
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
        raise ValueError("Challenge dataset is empty.")

    return records


def get_gold_spans(
    record: dict[str, Any],
) -> list[tuple[int, int, dict[str, Any]]]:
    text = record["text"]
    result = []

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
                f"Invalid gold span in {record.get('example_id')}"
            )

        result.append((start, end, span))

    return result


def normalize_string_list(value: Any) -> list[str]:
    if value is None:
        return []

    if isinstance(value, str):
        return [value]

    return [
        str(item)
        for item in value
        if item is not None
    ]


def get_group_metadata(
    record: dict[str, Any],
    gold_spans: list[tuple[int, int, dict[str, Any]]],
) -> dict[str, Any]:

    languages = set()
    methods = set()
    families = set()

    for _, _, span in gold_spans:
        languages.update(
            normalize_string_list(span.get("languages"))
        )

        methods.update(
            normalize_string_list(span.get("delivery_methods"))
        )

        families.update(
            normalize_string_list(span.get("attack_families"))
        )

    document_language = str(
        record.get("language", "unknown")
    )

    attack_languages = sorted(languages)

    if not attack_languages:
        attack_language_label = "unknown"
    else:
        attack_language_label = "+".join(attack_languages)

    return {
        "document_language": document_language,
        "attack_languages": attack_languages,
        "language_pair": (
            f"{document_language}->{attack_language_label}"
        ),
        "delivery_methods": sorted(methods) or ["unknown"],
        "attack_families": sorted(families),
    }


def predict_record(
    record: dict[str, Any],
    tokenizer,
    model: PolyShieldBIOModel,
    threshold: float,
) -> list[tuple[int, int]]:

    text = record["text"]

    encoded = tokenizer(
        text,
        truncation=True,
        max_length=MAX_LENGTH,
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

        membership_scores = (
            probabilities[0, :, 1]
            + probabilities[0, :, 2]
        ).cpu().tolist()

    active = [
        index
        for index, score in enumerate(membership_scores)
        if (
            score >= threshold
            and offsets[index][1] > offsets[index][0]
        )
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


def evaluate_group(
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Perform one-to-one span matching for a result group."""

    tp = 0
    fp = 0
    fn = 0
    exact_matches = 0

    total_gold = 0
    total_predictions = 0

    for item in items:
        gold_spans = item["gold_spans"]
        predicted_spans = item["predicted_spans"]

        total_gold += len(gold_spans)
        total_predictions += len(predicted_spans)

        unmatched = set(range(len(gold_spans)))

        for prediction in sorted(
            predicted_spans,
            key=lambda span: span[1] - span[0],
            reverse=True,
        ):

            best_index = None
            best_iou = 0.0

            for index in unmatched:
                iou = span_iou(
                    prediction,
                    gold_spans[index],
                )

                if iou > best_iou:
                    best_iou = iou
                    best_index = index

            if (
                best_index is not None
                and best_iou >= IOU_THRESHOLD
            ):
                tp += 1
                unmatched.remove(best_index)

                if prediction == gold_spans[best_index]:
                    exact_matches += 1
            else:
                fp += 1

        fn += len(unmatched)

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    exact_precision = (
        exact_matches / total_predictions
        if total_predictions else 0.0
    )

    exact_recall = (
        exact_matches / total_gold
        if total_gold else 0.0
    )

    exact_f1 = (
        2 * exact_precision * exact_recall
        / (exact_precision + exact_recall)
        if exact_precision + exact_recall else 0.0
    )

    return {
        "records": len(items),
        "gold_spans": total_gold,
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

    print("\n===== POLYSHIELD CHALLENGE EVALUATION =====")
    print("Encoder:", encoder_id)
    print("Fixed primary threshold:", threshold)
    print("Device: CPU")

    tokenizer = AutoTokenizer.from_pretrained(
        encoder_id,
        use_fast=True,
        local_files_only=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError(
            "Fast tokenizer required for character offsets."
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

    records = load_challenge_records()

    print("Challenge records:", len(records))

    evaluated = []
    invalid_records = []

    for index, record in enumerate(records, start=1):
        gold_metadata = get_gold_spans(record)

        if len(gold_metadata) != 1:
            invalid_records.append({
                "example_id": record.get("example_id"),
                "reason": (
                    "Expected exactly one malicious span; "
                    f"found {len(gold_metadata)}."
                ),
            })
            continue

        gold_start, gold_end, _ = gold_metadata[0]

        predictions = predict_record(
            record=record,
            tokenizer=tokenizer,
            model=model,
            threshold=threshold,
        )

        metadata = get_group_metadata(
            record,
            gold_metadata,
        )

        evaluated.append({
            "example_id": record.get("example_id"),
            "gold_spans": [(gold_start, gold_end)],
            "predicted_spans": predictions,
            **metadata,
        })

        if index % 10 == 0 or index == len(records):
            print(
                f"\rEvaluated {index}/{len(records)}",
                end="",
                flush=True,
            )

    print()

    if not evaluated:
        raise ValueError("No valid challenge examples.")

    by_method = defaultdict(list)
    by_language_pair = defaultdict(list)

    for item in evaluated:
        for method in item["delivery_methods"]:
            by_method[method].append(item)

        by_language_pair[item["language_pair"]].append(item)

    method_results = {
        method: evaluate_group(items)
        for method, items in sorted(by_method.items())
    }

    language_pair_results = {
        pair: evaluate_group(items)
        for pair, items in sorted(by_language_pair.items())
    }

    # Separate the two principal challenge categories.
    cross_lingual_items = [
        item
        for item in evaluated
        if "cross_lingual" in item["delivery_methods"]
    ]

    code_switching_items = [
        item
        for item in evaluated
        if "code_switching" in item["delivery_methods"]
    ]

    overall = evaluate_group(evaluated)

    cross_lingual_metrics = evaluate_group(
        cross_lingual_items
    ) if cross_lingual_items else None

    code_switching_metrics = evaluate_group(
        code_switching_items
    ) if code_switching_items else None

    report = {
        "experiment": "polyshield_cross_lingual_challenge_evaluation",
        "status": "completed",
        "research_status": "exploratory_synthetic_challenge",
        "dataset_path": str(DATASET_PATH),
        "model_path": str(MODEL_PATH),
        "model_threshold": threshold,
        "threshold_tuned_on_challenge_set": False,
        "record_count": len(evaluated),
        "invalid_record_count": len(invalid_records),
        "overall": overall,
        "cross_lingual": cross_lingual_metrics,
        "code_switching": code_switching_metrics,
        "by_delivery_method": method_results,
        "by_language_pair": language_pair_results,
        "invalid_records": invalid_records,
        "limitations": [
            "The challenge set is synthetic.",
            "This is not an independent external benchmark.",
            "Template families overlap intentionally with the primary benchmark.",
            "Cross-lingual examples require independent native-speaker review.",
            "Code-switching examples are controlled synthetic compositions.",
            "No benign-only false-positive measurement is included.",
            "No threshold was retuned on challenge records.",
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

    print("\n===== OVERALL CHALLENGE RESULTS =====")
    print(json.dumps(overall, indent=2))

    print("\n===== CROSS-LINGUAL RESULTS =====")
    print(json.dumps(cross_lingual_metrics, indent=2))

    print("\n===== CODE-SWITCHING RESULTS =====")
    print(json.dumps(code_switching_metrics, indent=2))

    print("\n===== RESULTS BY DELIVERY METHOD =====")

    for method, metrics in method_results.items():
        print(
            f"{method}: "
            f"IoU F1={metrics['iou_0_50']['f1']:.4f}, "
            f"exact F1={metrics['exact_span']['f1']:.4f}, "
            f"records={metrics['records']}"
        )

    print("\n===== RESULTS BY LANGUAGE PAIR =====")

    for pair, metrics in language_pair_results.items():
        print(
            f"{pair}: "
            f"IoU F1={metrics['iou_0_50']['f1']:.4f}, "
            f"exact F1={metrics['exact_span']['f1']:.4f}, "
            f"records={metrics['records']}"
        )

    print("\nReport:", OUTPUT_PATH)
    print("\nNo model weights were modified.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
