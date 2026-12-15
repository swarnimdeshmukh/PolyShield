
"""Train PolyShield's multilingual BIO span-classification head.

Architecture:
    Frozen multilingual mDeBERTa encoder
        -> contextual token representations
        -> PolyShield-trained BIO classification head
        -> original-text character spans

Task-specific training:
    English + Spanish + Hindi

Validation:
    Arabic

Held-out task-specific evaluation:
    Russian

The encoder is a general multilingual NLI model, not a prompt-injection
detector. Only the BIO detection head is trained for PolyShield.

This is an initial synthetic development experiment, not final
benchmark evidence.
"""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModel, AutoTokenizer

from train_polyshield_detector import (
    DEFAULT_DATASET,
    build_language_splits,
    get_gold_spans,
    load_records,
)


ROOT = Path(__file__).resolve().parents[1]

ENCODER_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

MODEL_PATH = ROOT / "models/polyshield_multilingual_span_head.pt"

REPORT_PATH = (
    ROOT
    / "results/evaluation/polyshield_multilingual_span_ru_holdout.json"
)

MAX_LENGTH = 512
ENCODING_BATCH_SIZE = 4
TRAINING_EPOCHS = 15
TOKEN_BATCH_SIZE = 512
LEARNING_RATE = 0.001
PATIENCE = 5

IGNORE_INDEX = -100

THRESHOLDS = [
    round(value / 100, 2)
    for value in range(15, 91, 5)
]


class BIOClassificationHead(nn.Module):
    """PolyShield's trainable token-level classification head.

    Labels:
        0 = O: outside an attack span
        1 = B: beginning of an attack span
        2 = I: inside an attack span
    """

    def __init__(
        self,
        hidden_size: int,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, 3)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(features))


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def encode_records(
    records: list[dict[str, Any]],
    tokenizer,
    encoder,
    device: torch.device,
    split_name: str,
) -> list[dict[str, Any]]:
    """Extract frozen contextual features and align BIO labels."""

    encoded_records = []

    for batch_start in range(
        0,
        len(records),
        ENCODING_BATCH_SIZE,
    ):
        batch_records = records[
            batch_start:batch_start + ENCODING_BATCH_SIZE
        ]

        texts = [
            record["text"]
            for record in batch_records
        ]

        tokenized = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_offsets_mapping=True,
            return_tensors="pt",
        )

        offsets_batch = tokenized.pop(
            "offset_mapping"
        ).tolist()

        model_inputs = {
            key: tokenized[key].to(device)
            for key in ("input_ids", "attention_mask")
        }

        with torch.inference_mode():
            outputs = encoder(**model_inputs)

        hidden_states = (
            outputs.last_hidden_state
            .detach()
            .to("cpu", dtype=torch.float32)
        )

        attention_masks = (
            model_inputs["attention_mask"]
            .detach()
            .cpu()
            .tolist()
        )

        for index, record in enumerate(batch_records):
            text = record["text"]
            gold_spans = get_gold_spans(record)

            offsets = offsets_batch[index]
            attention = attention_masks[index]

            valid_positions = [
                position
                for position, (start, end) in enumerate(offsets)
                if attention[position] == 1 and end > start
            ]

            valid_offsets = [
                tuple(offsets[position])
                for position in valid_positions
            ]

            if not valid_offsets:
                raise ValueError(
                    f"No valid tokens for {record.get('example_id')}"
                )

            labels = [0] * len(valid_offsets)

            for gold_start, gold_end in gold_spans:
                hit_indices = [
                    token_index
                    for token_index, (start, end) in enumerate(
                        valid_offsets
                    )
                    if start < gold_end and end > gold_start
                ]

                if not hit_indices:
                    raise ValueError(
                        "A gold span was not covered by tokenizer "
                        f"for {record.get('example_id')}: "
                        f"{gold_start}:{gold_end}"
                    )

                first_start = min(
                    valid_offsets[i][0]
                    for i in hit_indices
                )

                last_end = max(
                    valid_offsets[i][1]
                    for i in hit_indices
                )

                if first_start > gold_start or last_end < gold_end:
                    raise ValueError(
                        "Gold span was truncated or incompletely "
                        f"tokenized: {record.get('example_id')}"
                    )

                for position, token_index in enumerate(hit_indices):
                    labels[token_index] = (
                        1 if position == 0 else 2
                    )

            features = hidden_states[index, valid_positions]

            if features.shape[0] != len(labels):
                raise AssertionError("Feature/label alignment failed.")

            encoded_records.append({
                "example_id": record.get("example_id"),
                "text": text,
                "features": features.contiguous(),
                "offsets": valid_offsets,
                "labels": labels,
                "gold_spans": gold_spans,
            })

        completed = min(
            batch_start + ENCODING_BATCH_SIZE,
            len(records),
        )

        print(
            f"\rEncoding {split_name}: "
            f"{completed}/{len(records)}",
            end="",
            flush=True,
        )

    print()
    return encoded_records


def flatten_training_data(
    encoded_records: list[dict[str, Any]],
) -> tuple[torch.Tensor, torch.Tensor]:
    feature_parts = []
    label_parts = []

    for record in encoded_records:
        feature_parts.append(record["features"])

        label_parts.append(
            torch.tensor(
                record["labels"],
                dtype=torch.long,
            )
        )

    return (
        torch.cat(feature_parts, dim=0),
        torch.cat(label_parts, dim=0),
    )


def decode_spans(
    record: dict[str, Any],
    probabilities: list[float],
    threshold: float,
) -> list[tuple[int, int]]:
    """Convert token scores to original-text spans."""

    offsets = record["offsets"]
    text = record["text"]

    active = [
        index
        for index, score in enumerate(probabilities)
        if score >= threshold
    ]

    if not active:
        return []

    groups = []
    current = [active[0]]

    for index in active[1:]:
        previous = current[-1]

        previous_end = offsets[previous][1]
        current_start = offsets[index][0]

        token_sequence_is_contiguous = index == previous + 1

        gap_is_whitespace = (
            previous_end <= current_start
            and text[previous_end:current_start].isspace()
        )

        no_gap = previous_end >= current_start

        if (
            token_sequence_is_contiguous
            and (gap_is_whitespace or no_gap)
        ):
            current.append(index)
        else:
            groups.append(current)
            current = [index]

    groups.append(current)

    predicted_spans = []

    for group in groups:
        start = offsets[group[0]][0]
        end = offsets[group[-1]][1]

        while start < end and text[start].isspace():
            start += 1

        while end > start and text[end - 1].isspace():
            end -= 1

        if end > start:
            predicted_spans.append((start, end))

    return predicted_spans


def predict_record(
    record: dict[str, Any],
    head: BIOClassificationHead,
    device: torch.device,
    threshold: float,
) -> list[tuple[int, int]]:
    features = record["features"].to(device)

    with torch.inference_mode():
        logits = head(features)
        probabilities = torch.softmax(logits, dim=-1)

        # B and I probabilities jointly represent attack membership.
        attack_scores = (
            probabilities[:, 1] + probabilities[:, 2]
        )

    return decode_spans(
        record=record,
        probabilities=attack_scores.cpu().tolist(),
        threshold=threshold,
    )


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
    records: list[dict[str, Any]],
    head: BIOClassificationHead,
    device: torch.device,
    threshold: float,
    overlap_threshold: float = 0.50,
) -> dict[str, Any]:
    tp = 0
    fp = 0
    fn = 0

    exact_matches = 0

    for record in records:
        predicted = predict_record(
            record,
            head,
            device,
            threshold,
        )

        gold = record["gold_spans"]
        unmatched = set(range(len(gold)))

        for predicted_span in sorted(
            predicted,
            key=lambda span: span[1] - span[0],
            reverse=True,
        ):
            best_index = None
            best_iou = 0.0

            for index in unmatched:
                iou = span_iou(
                    predicted_span,
                    gold[index],
                )

                if iou > best_iou:
                    best_iou = iou
                    best_index = index

            if (
                best_index is not None
                and best_iou >= overlap_threshold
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
        "overlap_threshold": overlap_threshold,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "exact_matches": exact_matches,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def choose_threshold(
    validation_records: list[dict[str, Any]],
    head: BIOClassificationHead,
    device: torch.device,
) -> tuple[float, dict[str, Any]]:
    best_threshold = 0.50
    best_metrics = None

    for threshold in THRESHOLDS:
        metrics = evaluate(
            validation_records,
            head,
            device,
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
        raise RuntimeError("Could not select validation threshold.")

    return best_threshold, best_metrics


def train_head(
    training_records: list[dict[str, Any]],
    validation_records: list[dict[str, Any]],
    hidden_size: int,
    device: torch.device,
) -> tuple[BIOClassificationHead, float, dict[str, Any]]:
    x_train, y_train = flatten_training_data(
        training_records
    )

    if len(torch.unique(y_train)) != 3:
        raise ValueError(
            "Training data must contain O, B and I token labels."
        )

    x_train = x_train.to(device)
    y_train = y_train.to(device)

    counts = torch.bincount(
        y_train,
        minlength=3,
    ).float()

    class_weights = (
        len(y_train) / (3.0 * counts.clamp_min(1))
    ).clamp(min=0.5, max=10.0)

    head = BIOClassificationHead(
        hidden_size=hidden_size
    ).to(device)

    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001,
    )

    best_state = None
    best_threshold = 0.50
    best_metrics = None
    best_f1 = -1.0
    epochs_without_improvement = 0

    print("\n===== TRAINING BIO CLASSIFICATION HEAD =====")
    print("Training tokens:", len(y_train))
    print("Class counts:", counts.cpu().tolist())
    print("Device:", device)

    for epoch in range(1, TRAINING_EPOCHS + 1):
        head.train()

        permutation = torch.randperm(
            len(y_train),
            device=device,
        )

        total_loss = 0.0
        batches = 0

        for start in range(0, len(permutation), TOKEN_BATCH_SIZE):
            indices = permutation[
                start:start + TOKEN_BATCH_SIZE
            ]

            batch_features = x_train[indices]
            batch_labels = y_train[indices]

            optimizer.zero_grad(set_to_none=True)

            logits = head(batch_features)

            loss = F.cross_entropy(
                logits,
                batch_labels,
                weight=class_weights,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                head.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            total_loss += float(loss.detach().cpu())
            batches += 1

        head.eval()

        threshold, validation_metrics = choose_threshold(
            validation_records,
            head,
            device,
        )

        mean_loss = total_loss / max(1, batches)

        print(
            f"Epoch {epoch:02d}/{TRAINING_EPOCHS} | "
            f"loss={mean_loss:.4f} | "
            f"validation F1={validation_metrics['f1']:.4f} | "
            f"threshold={threshold:.2f}"
        )

        if validation_metrics["f1"] > best_f1:
            best_f1 = validation_metrics["f1"]
            best_threshold = threshold
            best_metrics = validation_metrics

            best_state = copy.deepcopy({
                key: value.detach().cpu().clone()
                for key, value in head.state_dict().items()
            })

            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping: validation F1 did not improve.")
            break

    if best_state is None or best_metrics is None:
        raise RuntimeError("Training did not produce a valid model.")

    head.load_state_dict(best_state)
    head.to(device)
    head.eval()

    return head, best_threshold, best_metrics


def main() -> int:
    random.seed(42)
    torch.manual_seed(42)

    device = get_device()

    print("\n===== POLYSHIELD MULTILINGUAL SPAN MODEL =====")
    print("Encoder:", ENCODER_ID)
    print("Device:", device)
    print("Loading local multilingual encoder...")

    tokenizer = AutoTokenizer.from_pretrained(
        ENCODER_ID,
        use_fast=True,
        local_files_only=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError(
            "A fast tokenizer is required for character offsets."
        )

    encoder = AutoModel.from_pretrained(
        ENCODER_ID,
        local_files_only=True,
    )

    encoder.requires_grad_(False)
    encoder.eval()
    encoder.to(device)

    hidden_size = int(encoder.config.hidden_size)

    records = load_records(DEFAULT_DATASET)

    training, validation, test, excluded = (
        build_language_splits(records)
    )

    if not training or not validation or not test:
        raise ValueError("At least one language split is empty.")

    # Extract contextual representations independently for each split.
    train_encoded = encode_records(
        training,
        tokenizer,
        encoder,
        device,
        "training",
    )

    validation_encoded = encode_records(
        validation,
        tokenizer,
        encoder,
        device,
        "validation",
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

    head, selected_threshold, validation_metrics = train_head(
        training_records=train_encoded,
        validation_records=validation_encoded,
        hidden_size=hidden_size,
        device=device,
    )

    heldout_metrics = evaluate(
        test_encoded,
        head,
        device,
        selected_threshold,
        overlap_threshold=0.50,
    )

    exact_metrics = evaluate(
        test_encoded,
        head,
        device,
        selected_threshold,
        overlap_threshold=1.00,
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "architecture": "frozen_multilingual_encoder_bio_head",
        "encoder_id": ENCODER_ID,
        "hidden_size": hidden_size,
        "max_length": MAX_LENGTH,
        "labels": {
            "0": "O",
            "1": "B",
            "2": "I",
        },
        "selected_threshold": selected_threshold,
        "head_state_dict": {
            key: value.detach().cpu()
            for key, value in head.state_dict().items()
        },
    }

    torch.save(checkpoint, MODEL_PATH)

    report = {
        "experiment": "polyshield_multilingual_bio_span_pilot",
        "status": "completed",
        "research_status": "synthetic_development_pilot",
        "architecture": {
            "encoder": ENCODER_ID,
            "encoder_frozen": True,
            "task_specific_head": "PolyShield BIO token classifier",
            "task_specific_head_trained_in_house": True,
            "pretrained_prompt_injection_detector": False,
            "external_inference_api": False,
            "hidden_size": hidden_size,
            "max_length": MAX_LENGTH,
        },
        "language_protocol": {
            "training_languages": ["en", "es", "hi"],
            "validation_language": "ar",
            "held_out_task_specific_language": "ru",
            "interpretation": (
                "Russian is withheld from PolyShield attack-labelled "
                "training data. The multilingual encoder has prior "
                "language exposure, so this is not a claim of an "
                "unseen-language pretrained representation."
            ),
        },
        "dataset_counts": {
            "all_records": len(records),
            "training_records": len(training),
            "validation_records": len(validation),
            "held_out_test_records": len(test),
            "excluded_records": len(excluded),
        },
        "training": {
            "epochs_maximum": TRAINING_EPOCHS,
            "early_stopping_patience": PATIENCE,
            "positive_token_labels": int(
                sum(
                    label in (1, 2)
                    for record in train_encoded
                    for label in record["labels"]
                )
            ),
            "negative_token_labels": int(
                sum(
                    label == 0
                    for record in train_encoded
                    for label in record["labels"]
                )
            ),
        },
        "selected_threshold": selected_threshold,
        "validation_metrics_iou_0_50": validation_metrics,
        "held_out_russian_metrics_iou_0_50": heldout_metrics,
        "held_out_russian_metrics_exact_match": exact_metrics,
        "model_path": str(MODEL_PATH),
        "limitations": [
            "All current attack records are synthetic candidates.",
            "Templates have not all received native-speaker review.",
            "The same small set of benign fixture documents is reused.",
            "Russian is held out from task-specific attack supervision, "
            "but the encoder has multilingual Russian exposure.",
            "The current dataset does not yet include a sufficient "
            "independent benign-only evaluation corpus.",
            "This is a pilot, not a final benchmark result.",
        ],
    }

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n===== ARABIC VALIDATION RESULTS =====")
    print(json.dumps(validation_metrics, indent=2))

    print("\n===== RUSSIAN HELD-OUT RESULTS =====")
    print(json.dumps(heldout_metrics, indent=2))

    print("\n===== RUSSIAN EXACT-SPAN RESULTS =====")
    print(json.dumps(exact_metrics, indent=2))

    print("\nSelected threshold:", selected_threshold)
    print("Model saved:", MODEL_PATH)
    print("Report saved:", REPORT_PATH)

    print(
        "\nInterpretation: synthetic pilot only; "
        "Russian was withheld from task-specific training."
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
