
"""PolyShield end-to-end multilingual span-detector fine-tuning.

Training: English, Spanish, Hindi
Validation: Arabic
Held-out task-specific evaluation: Russian

Architecture:
    General multilingual mDeBERTa encoder
        -> fine-tuned representations
        -> PolyShield-trained BIO classification head
        -> character-offset malicious spans

The encoder is NOT a pretrained prompt-injection detector.
PolyShield trains its own task-specific detection head.

Execution: CPU float32 to avoid observed macOS MPS and dtype failures.

This is a synthetic development experiment, not final benchmark evidence.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModel, AutoTokenizer

from train_multilingual_span_head import (
    ENCODER_ID,
    MAX_LENGTH,
    MODEL_PATH as INITIAL_HEAD_PATH,
    build_language_splits,
    decode_spans,
    get_gold_spans,
    load_records,
)


ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT / "data/processed/delivery_variant_candidates.jsonl"
)

OUTPUT_MODEL = (
    ROOT / "models/polyshield_multilingual_span_finetuned.pt"
)

OUTPUT_REPORT = (
    ROOT
    / "results/evaluation/polyshield_multilingual_span_finetuned.json"
)

DEVICE = torch.device("cpu")

MAX_EPOCHS = 8
PATIENCE = 3
BATCH_SIZE = 4

ENCODER_LR = 1e-5
HEAD_LR = 3e-4

WEIGHT_DECAY = 0.01
GRADIENT_CLIP = 1.0

IGNORE_INDEX = -100

THRESHOLDS = [
    round(value / 100, 2)
    for value in range(20, 96, 5)
]


class FineTunedSpanModel(nn.Module):
    """Multilingual encoder with a PolyShield BIO classification head."""

    def __init__(
        self,
        encoder: nn.Module,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()

        self.encoder = encoder

        hidden_size = int(
            encoder.config.hidden_size
        )

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(
            hidden_size,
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

        # Explicitly match encoder output dtype to classifier dtype.
        # This also preserves gradient flow through the conversion.
        features = outputs.last_hidden_state.to(
            dtype=self.classifier.weight.dtype
        )

        features = self.dropout(features)

        return self.classifier(features)


def initialize_random_seeds() -> None:
    random.seed(42)
    torch.manual_seed(42)

    torch.set_num_threads(6)


def load_initial_head(
    model: FineTunedSpanModel,
) -> bool:
    """Load the previously trained PolyShield BIO head."""

    if not INITIAL_HEAD_PATH.is_file():
        print(
            "Previous BIO checkpoint not found. "
            "Using a newly initialized classification head."
        )
        return False

    checkpoint = torch.load(
        INITIAL_HEAD_PATH,
        map_location="cpu",
        weights_only=False,
    )

    initial_state = checkpoint.get(
        "head_state_dict",
        {},
    )

    classifier_weight = initial_state.get(
        "classifier.weight"
    )

    classifier_bias = initial_state.get(
        "classifier.bias"
    )

    if (
        classifier_weight is None
        or classifier_bias is None
    ):
        print(
            "Previous checkpoint has no compatible classifier. "
            "Using a newly initialized head."
        )
        return False

    if (
        classifier_weight.shape != model.classifier.weight.shape
        or classifier_bias.shape != model.classifier.bias.shape
    ):
        print(
            "Previous classifier dimensions are incompatible. "
            "Using a newly initialized head."
        )
        return False

    model.classifier.load_state_dict({
        "weight": classifier_weight.float(),
        "bias": classifier_bias.float(),
    })

    print(
        "Successfully initialized from the existing "
        "PolyShield BIO classification head."
    )

    return True


def prepare_examples(
    records: list[dict[str, Any]],
    tokenizer,
    split_name: str,
) -> list[dict[str, Any]]:
    """Tokenize records and align gold spans with BIO labels."""

    examples = []

    for index, record in enumerate(records):
        text = record["text"]

        gold_spans = get_gold_spans(record)

        encoded = tokenizer(
            text,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
            return_offsets_mapping=True,
        )

        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]

        offsets = [
            tuple(pair)
            for pair in encoded["offset_mapping"]
        ]

        # BIO: O=0, B=1, I=2.
        # Special tokens receive IGNORE_INDEX.
        labels = [
            IGNORE_INDEX if end <= start else 0
            for start, end in offsets
        ]

        for gold_start, gold_end in gold_spans:

            hit_indices = [
                token_index
                for token_index, (start, end) in enumerate(offsets)
                if (
                    end > start
                    and start < gold_end
                    and end > gold_start
                )
            ]

            if not hit_indices:
                raise ValueError(
                    "Gold span missing after tokenization: "
                    f"{record.get('example_id')}"
                )

            first_start = min(
                offsets[token_index][0]
                for token_index in hit_indices
            )

            last_end = max(
                offsets[token_index][1]
                for token_index in hit_indices
            )

            if (
                first_start > gold_start
                or last_end < gold_end
            ):
                raise ValueError(
                    "Gold span was truncated or incompletely aligned: "
                    f"{record.get('example_id')}"
                )

            for position, token_index in enumerate(hit_indices):
                labels[token_index] = (
                    1 if position == 0 else 2
                )

        if not (
            len(input_ids)
            == len(attention_mask)
            == len(offsets)
            == len(labels)
        ):
            raise AssertionError(
                "Token, offset and label lengths do not match."
            )

        examples.append({
            "example_id": record.get("example_id"),
            "text": text,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "offsets": offsets,
            "labels": labels,
            "gold_spans": gold_spans,
        })

        if (index + 1) % 50 == 0 or index + 1 == len(records):
            print(
                f"\rPreparing {split_name}: "
                f"{index + 1}/{len(records)}",
                end="",
                flush=True,
            )

    print()

    return examples


def collate_examples(
    examples: list[dict[str, Any]],
    pad_token_id: int,
) -> dict[str, torch.Tensor]:

    max_length = max(
        len(example["input_ids"])
        for example in examples
    )

    batch_size = len(examples)

    input_ids = torch.full(
        (batch_size, max_length),
        pad_token_id,
        dtype=torch.long,
    )

    attention_mask = torch.zeros(
        (batch_size, max_length),
        dtype=torch.long,
    )

    labels = torch.full(
        (batch_size, max_length),
        IGNORE_INDEX,
        dtype=torch.long,
    )

    for index, example in enumerate(examples):
        length = len(example["input_ids"])

        input_ids[index, :length] = torch.tensor(
            example["input_ids"],
            dtype=torch.long,
        )

        attention_mask[index, :length] = torch.tensor(
            example["attention_mask"],
            dtype=torch.long,
        )

        labels[index, :length] = torch.tensor(
            example["labels"],
            dtype=torch.long,
        )

    return {
        "input_ids": input_ids.to(DEVICE),
        "attention_mask": attention_mask.to(DEVICE),
        "labels": labels.to(DEVICE),
    }


def calculate_class_weights(
    examples: list[dict[str, Any]],
) -> torch.Tensor:

    counts = torch.zeros(
        3,
        dtype=torch.float32,
    )

    for example in examples:
        for label in example["labels"]:
            if label != IGNORE_INDEX:
                counts[label] += 1

    if torch.any(counts == 0):
        raise ValueError(
            f"Missing BIO class: {counts.tolist()}"
        )

    weights = torch.sqrt(
        counts.sum() / (3.0 * counts)
    )

    weights = weights.clamp(
        min=0.5,
        max=5.0,
    )

    print("Training BIO token counts:", counts.tolist())
    print("Training class weights:", weights.tolist())

    return weights.to(DEVICE)


def batch_inference(
    examples: list[dict[str, Any]],
    model: FineTunedSpanModel,
    pad_token_id: int,
) -> list[list[float]]:
    """Generate attack-membership scores for each token."""

    model.eval()

    all_scores = []

    with torch.inference_mode():

        for batch_start in range(
            0,
            len(examples),
            BATCH_SIZE,
        ):

            batch_examples = examples[
                batch_start:batch_start + BATCH_SIZE
            ]

            batch = collate_examples(
                batch_examples,
                pad_token_id,
            )

            logits = model(
                batch["input_ids"],
                batch["attention_mask"],
            )

            probabilities = torch.softmax(
                logits,
                dim=-1,
            )

            scores = (
                probabilities[..., 1]
                + probabilities[..., 2]
            )

            scores = scores.cpu().tolist()

            for index, example in enumerate(batch_examples):

                length = len(example["input_ids"])

                record_scores = scores[index][:length]

                # Special tokens have no original-text offsets.
                for token_index, (start, end) in enumerate(
                    example["offsets"]
                ):
                    if end <= start:
                        record_scores[token_index] = 0.0

                all_scores.append(record_scores)

    return all_scores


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


def calculate_metrics(
    examples: list[dict[str, Any]],
    scores: list[list[float]],
    threshold: float,
    overlap_threshold: float = 0.50,
) -> dict[str, Any]:

    tp = 0
    fp = 0
    fn = 0
    exact_matches = 0

    for example, record_scores in zip(examples, scores):

        predicted = decode_spans(
            record=example,
            probabilities=record_scores,
            threshold=threshold,
        )

        gold = example["gold_spans"]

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

    precision = (
        tp / (tp + fp)
        if tp + fp
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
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


def select_threshold(
    examples: list[dict[str, Any]],
    scores: list[list[float]],
) -> tuple[float, dict[str, Any]]:

    best_threshold = 0.50
    best_metrics = None

    for threshold in THRESHOLDS:

        metrics = calculate_metrics(
            examples,
            scores,
            threshold,
        )

        candidate = (
            metrics["f1"],
            metrics["precision"],
            threshold,
        )

        if best_metrics is None or candidate > (
            best_metrics["f1"],
            best_metrics["precision"],
            best_threshold,
        ):

            best_threshold = threshold
            best_metrics = metrics

    if best_metrics is None:
        raise RuntimeError(
            "Could not select validation threshold."
        )

    return best_threshold, best_metrics


def train(
    model: FineTunedSpanModel,
    training_examples: list[dict[str, Any]],
    validation_examples: list[dict[str, Any]],
    tokenizer,
) -> tuple[
    FineTunedSpanModel,
    float,
    dict[str, Any],
]:

    optimizer = torch.optim.AdamW(
        [
            {
                "params": model.encoder.parameters(),
                "lr": ENCODER_LR,
            },
            {
                "params": model.classifier.parameters(),
                "lr": HEAD_LR,
            },
        ],
        weight_decay=WEIGHT_DECAY,
    )

    class_weights = calculate_class_weights(
        training_examples
    )

    best_state = None
    best_threshold = 0.50
    best_metrics = None
    best_f1 = -1.0

    epochs_without_improvement = 0

    print("\n===== END-TO-END FINE-TUNING =====")
    print("Device:", DEVICE)
    print("Maximum epochs:", MAX_EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Encoder learning rate:", ENCODER_LR)
    print("Head learning rate:", HEAD_LR)

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        indices = list(
            range(len(training_examples))
        )

        random.shuffle(indices)

        total_loss = 0.0
        batches = 0

        for start in range(
            0,
            len(indices),
            BATCH_SIZE,
        ):

            batch_indices = indices[
                start:start + BATCH_SIZE
            ]

            batch_examples = [
                training_examples[index]
                for index in batch_indices
            ]

            batch = collate_examples(
                batch_examples,
                tokenizer.pad_token_id,
            )

            optimizer.zero_grad(set_to_none=True)

            logits = model(
                batch["input_ids"],
                batch["attention_mask"],
            )

            loss = F.cross_entropy(
                logits.reshape(-1, 3),
                batch["labels"].reshape(-1),
                weight=class_weights,
                ignore_index=IGNORE_INDEX,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=GRADIENT_CLIP,
            )

            optimizer.step()

            total_loss += float(
                loss.detach().cpu()
            )

            batches += 1

        mean_loss = total_loss / max(1, batches)

        validation_scores = batch_inference(
            validation_examples,
            model,
            tokenizer.pad_token_id,
        )

        threshold, validation_metrics = select_threshold(
            validation_examples,
            validation_scores,
        )

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"loss={mean_loss:.4f} | "
            f"Arabic F1={validation_metrics['f1']:.4f} | "
            f"precision={validation_metrics['precision']:.4f} | "
            f"recall={validation_metrics['recall']:.4f} | "
            f"threshold={threshold:.2f}",
            flush=True,
        )

        if validation_metrics["f1"] > best_f1:

            best_f1 = validation_metrics["f1"]

            best_threshold = threshold
            best_metrics = validation_metrics

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping triggered.")
            break

    if best_state is None or best_metrics is None:
        raise RuntimeError(
            "Training did not produce a valid checkpoint."
        )

    model.load_state_dict(best_state)

    model.to(DEVICE)
    model.eval()

    return model, best_threshold, best_metrics


def main() -> int:

    initialize_random_seeds()

    print("\n===== POLYSHIELD END-TO-END FINE-TUNING =====")
    print("Encoder:", ENCODER_ID)
    print("Device:", DEVICE)
    print("Precision: float32")
    print("MPS disabled.")

    if not DATASET_PATH.is_file():
        raise FileNotFoundError(DATASET_PATH)

    tokenizer = AutoTokenizer.from_pretrained(
        ENCODER_ID,
        use_fast=True,
        local_files_only=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError(
            "Fast tokenizer required for character offsets."
        )

    encoder = AutoModel.from_pretrained(
        ENCODER_ID,
        local_files_only=True,
    )

    # CRITICAL FIX:
    # Some cached encoder weights load in float16. Convert the complete
    # encoder to float32 before constructing the training model.
    encoder = encoder.float()

    encoder.requires_grad_(True)

    # Ensure classifier and encoder use the same floating-point dtype.
    model = FineTunedSpanModel(
        encoder=encoder
    ).to(device=DEVICE, dtype=torch.float32)

    encoder_dtype = next(
        model.encoder.parameters()
    ).dtype

    classifier_dtype = model.classifier.weight.dtype

    print("Encoder dtype:", encoder_dtype)
    print("Classifier dtype:", classifier_dtype)

    if encoder_dtype != torch.float32:
        raise RuntimeError(
            f"Encoder must be float32, got {encoder_dtype}"
        )

    if classifier_dtype != torch.float32:
        raise RuntimeError(
            f"Classifier must be float32, got {classifier_dtype}"
        )

    initialized_from_existing_head = load_initial_head(
        model
    )

    records = load_records(DATASET_PATH)

    training, validation, test, excluded = (
        build_language_splits(records)
    )

    if not training or not validation or not test:
        raise ValueError(
            "At least one language split is empty."
        )

    training_examples = prepare_examples(
        training,
        tokenizer,
        "training",
    )

    validation_examples = prepare_examples(
        validation,
        tokenizer,
        "Arabic validation",
    )

    test_examples = prepare_examples(
        test,
        tokenizer,
        "Russian held-out test",
    )

    print("\n===== DATASET SUMMARY =====")
    print("Training records:", len(training_examples))
    print("Arabic validation:", len(validation_examples))
    print("Russian held-out test:", len(test_examples))
    print("Excluded records:", len(excluded))

    print(
        "Initialized from existing PolyShield head:",
        initialized_from_existing_head,
    )

    model, selected_threshold, validation_metrics = train(
        model=model,
        training_examples=training_examples,
        validation_examples=validation_examples,
        tokenizer=tokenizer,
    )

    # Russian evaluation occurs only after model selection.
    russian_scores = batch_inference(
        test_examples,
        model,
        tokenizer.pad_token_id,
    )

    heldout_metrics = calculate_metrics(
        test_examples,
        russian_scores,
        selected_threshold,
        overlap_threshold=0.50,
    )

    exact_metrics = calculate_metrics(
        test_examples,
        russian_scores,
        selected_threshold,
        overlap_threshold=1.00,
    )

    OUTPUT_MODEL.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_REPORT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "architecture": (
            "end_to_end_multilingual_bio_span_model"
        ),
        "encoder_id": ENCODER_ID,
        "hidden_size": int(
            model.encoder.config.hidden_size
        ),
        "max_length": MAX_LENGTH,
        "dtype": "float32",
        "device_used": "cpu",
        "labels": {
            "0": "O",
            "1": "B",
            "2": "I",
        },
        "selected_threshold": selected_threshold,
        "initialized_from_existing_polyshield_head": (
            initialized_from_existing_head
        ),
        "state_dict": {
            key: value.detach().cpu().float()
            for key, value in model.state_dict().items()
        },
    }

    torch.save(
        checkpoint,
        OUTPUT_MODEL,
    )

    report = {
        "experiment": (
            "polyshield_end_to_end_multilingual_span_finetuning"
        ),
        "status": "completed",
        "research_status": "synthetic_development_pilot",
        "architecture": {
            "encoder": ENCODER_ID,
            "encoder_fine_tuned": True,
            "encoder_dtype": "float32",
            "task_specific_head": "PolyShield BIO classifier",
            "initialized_from_existing_polyshield_head": (
                initialized_from_existing_head
            ),
            "pretrained_prompt_injection_detector": False,
            "external_inference_api": False,
            "decoder": "membership_sum_B_I",
        },
        "execution": {
            "device": "cpu",
            "mps_used": False,
            "dtype": "float32",
            "cpu_threads": torch.get_num_threads(),
        },
        "language_protocol": {
            "training": ["en", "es", "hi"],
            "validation": "ar",
            "held_out_task_specific_test": "ru",
        },
        "training_configuration": {
            "maximum_epochs": MAX_EPOCHS,
            "early_stopping_patience": PATIENCE,
            "batch_size": BATCH_SIZE,
            "encoder_learning_rate": ENCODER_LR,
            "head_learning_rate": HEAD_LR,
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip": GRADIENT_CLIP,
        },
        "dataset_counts": {
            "all_records": len(records),
            "training": len(training),
            "validation": len(validation),
            "held_out_test": len(test),
            "excluded": len(excluded),
        },
        "selected_threshold": selected_threshold,
        "validation_metrics_iou_0_50": validation_metrics,
        "russian_heldout_metrics_iou_0_50": heldout_metrics,
        "russian_heldout_metrics_exact_match": exact_metrics,
        "model_path": str(OUTPUT_MODEL),
        "limitations": [
            "All attack records are synthetic candidates.",
            "Templates have not all received native-speaker review.",
            "The corpus reuses a small set of benign fixture documents.",
            "Russian is withheld from task-specific attack training, "
            "but the encoder has prior multilingual Russian exposure.",
            "A separate benign-only evaluation corpus is still required.",
            "This is a development pilot, not final benchmark evidence.",
        ],
    }

    OUTPUT_REPORT.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== ARABIC VALIDATION RESULTS =====")
    print(
        json.dumps(
            validation_metrics,
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\n===== RUSSIAN HELD-OUT RESULTS =====")
    print(
        json.dumps(
            heldout_metrics,
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\n===== RUSSIAN EXACT-SPAN RESULTS =====")
    print(
        json.dumps(
            exact_metrics,
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\nSelected threshold:", selected_threshold)
    print("Device: CPU")
    print("Dtype: float32")
    print("Model saved:", OUTPUT_MODEL)
    print("Report saved:", OUTPUT_REPORT)

    print(
        "\nThis is a synthetic development pilot, "
        "not a final benchmark result."
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
