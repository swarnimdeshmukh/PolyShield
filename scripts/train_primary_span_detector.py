
"""Train PolyShield on the cleaned primary monolingual dataset.

Training: English, Spanish, Hindi
Validation: Arabic
Held-out test: Russian

Uses:
    General multilingual mDeBERTa encoder
    Fresh PolyShield BIO classification head
    End-to-end fine-tuning
    CPU float32 execution

Important:
    Does NOT initialize from earlier task-trained PolyShield heads.
    Uses only the cleaned primary dataset.
    Selects thresholds using Arabic validation only.
    Evaluates Russian only after model selection.

This is a synthetic development experiment, not final benchmark evidence.
"""

from __future__ import annotations

import copy
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT / "data/processed/primary_monolingual_dataset.jsonl"
)

OUTPUT_MODEL = (
    ROOT / "models/polyshield_primary_span_detector.pt"
)

OUTPUT_REPORT = (
    ROOT / "results/evaluation/polyshield_primary_span_detector.json"
)

ENCODER_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

DEVICE = torch.device("cpu")

MAX_LENGTH = 512
BATCH_SIZE = 4
MAX_EPOCHS = 8
PATIENCE = 3

ENCODER_LR = 1e-5
HEAD_LR = 3e-4
WEIGHT_DECAY = 0.01
GRADIENT_CLIP = 1.0

IGNORE_INDEX = -100

TRAIN_LANGUAGES = {"en", "es", "hi"}
VALIDATION_LANGUAGE = "ar"
TEST_LANGUAGE = "ru"

THRESHOLDS = [
    round(value / 100, 2)
    for value in range(20, 96, 5)
]


class PolyShieldBIOModel(nn.Module):
    """Multilingual encoder with a freshly initialized BIO head."""

    def __init__(
        self,
        encoder: nn.Module,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()

        self.encoder = encoder

        self.dropout = nn.Dropout(dropout)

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

        features = self.dropout(features)

        return self.classifier(features)


def initialize_reproducibility() -> None:
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(6)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Clean primary dataset not found: {path}"
        )

    records = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {exc}"
                ) from exc

    if not records:
        raise ValueError("Primary dataset is empty.")

    return records


def get_gold_spans(
    record: dict[str, Any],
) -> list[tuple[int, int]]:
    """Extract and validate malicious span offsets."""

    text = record.get("text")

    if not isinstance(text, str):
        raise ValueError("Document text must be a string.")

    spans = []

    for span in record.get("spans", []):
        label = str(span.get("label", "")).lower()

        attack_families = span.get("attack_families") or []

        is_malicious = bool(attack_families) or label in {
            "malicious",
            "malicious_instruction",
            "prompt_injection",
            "attack",
        }

        if not is_malicious:
            continue

        start = int(span["start"])
        end = int(span["end"])

        if not 0 <= start < end <= len(text):
            raise ValueError(
                f"Invalid span in {record.get('example_id')}"
            )

        spans.append((start, end))

    return sorted(spans)


def normalize_attack_text(text: str) -> str:
    """Normalize exact attack strings for cross-split auditing."""

    text = unicodedata.normalize("NFKC", text).casefold()

    characters = []

    for character in text:
        if unicodedata.category(character) == "Cf":
            continue

        characters.append(character)

    return " ".join("".join(characters).split())


def get_document_family(record: dict[str, Any]) -> str:
    value = record.get("document_family_id")

    if not value:
        raise ValueError(
            f"Missing document family: {record.get('example_id')}"
        )

    return str(value)


def validate_and_split(
    records: list[dict[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Strictly validate the already-created primary splits."""

    training = []
    validation = []
    test = []

    seen_ids = set()

    split_languages = {
        "train": set(),
        "validation": set(),
        "test": set(),
    }

    split_families = {
        "train": set(),
        "validation": set(),
        "test": set(),
    }

    split_attack_texts = {
        "train": set(),
        "validation": set(),
        "test": set(),
    }

    for record in records:
        example_id = record.get("example_id")

        if not example_id:
            raise ValueError("Record has no example_id.")

        if example_id in seen_ids:
            raise ValueError(
                f"Duplicate example ID: {example_id}"
            )

        seen_ids.add(example_id)

        split = record.get("split")
        language = record.get("language")

        gold_spans = get_gold_spans(record)

        if len(gold_spans) != 1:
            raise ValueError(
                f"{example_id} must contain exactly one "
                f"malicious span; found {len(gold_spans)}."
            )

        malicious_span = None

        for span in record.get("spans", []):
            if (
                int(span["start"]),
                int(span["end"]),
            ) == gold_spans[0]:
                malicious_span = span
                break

        if malicious_span is None:
            raise ValueError(
                f"Could not locate gold span metadata: {example_id}"
            )

        attack_languages = malicious_span.get("languages") or []

        if isinstance(attack_languages, str):
            attack_languages = [attack_languages]

        if set(attack_languages) != {language}:
            raise ValueError(
                f"Attack/document language mismatch: {example_id}"
            )

        if split == "train":
            if language not in TRAIN_LANGUAGES:
                raise ValueError(
                    f"Unexpected training language: {language}"
                )

            training.append(record)

        elif split == "validation":
            if language != VALIDATION_LANGUAGE:
                raise ValueError(
                    f"Unexpected validation language: {language}"
                )

            validation.append(record)

        elif split == "test":
            if language != TEST_LANGUAGE:
                raise ValueError(
                    f"Unexpected test language: {language}"
                )

            test.append(record)

        else:
            raise ValueError(
                f"Invalid primary split: {split}"
            )

        split_languages[split].add(language)
        split_families[split].add(
            get_document_family(record)
        )

        text = record["text"]
        start, end = gold_spans[0]

        split_attack_texts[split].add(
            normalize_attack_text(text[start:end])
        )

    if not training or not validation or not test:
        raise ValueError("One or more primary splits are empty.")

    expected_languages = {
        "train": TRAIN_LANGUAGES,
        "validation": {VALIDATION_LANGUAGE},
        "test": {TEST_LANGUAGE},
    }

    for split, expected in expected_languages.items():
        if split_languages[split] != expected:
            raise ValueError(
                f"{split} language coverage mismatch: "
                f"{split_languages[split]} != {expected}"
            )

    family_overlaps = {
        "train_validation": len(
            split_families["train"]
            & split_families["validation"]
        ),
        "train_test": len(
            split_families["train"]
            & split_families["test"]
        ),
        "validation_test": len(
            split_families["validation"]
            & split_families["test"]
        ),
    }

    if any(family_overlaps.values()):
        raise ValueError(
            f"Document-family leakage detected: {family_overlaps}"
        )

    text_overlaps = {
        "train_validation": len(
            split_attack_texts["train"]
            & split_attack_texts["validation"]
        ),
        "train_test": len(
            split_attack_texts["train"]
            & split_attack_texts["test"]
        ),
        "validation_test": len(
            split_attack_texts["validation"]
            & split_attack_texts["test"]
        ),
    }

    if any(text_overlaps.values()):
        raise ValueError(
            f"Exact attack-text leakage detected: {text_overlaps}"
        )

    report = {
        "record_count": len(records),
        "unique_example_ids": len(seen_ids),
        "language_counts": {
            split: dict(Counter(
                record["language"] for record in split_records
            ))
            for split, split_records in (
                ("train", training),
                ("validation", validation),
                ("test", test),
            )
        },
        "document_family_overlaps": family_overlaps,
        "exact_attack_text_overlaps": text_overlaps,
        "train_document_families": len(
            split_families["train"]
        ),
        "validation_document_families": len(
            split_families["validation"]
        ),
        "test_document_families": len(
            split_families["test"]
        ),
        "template_family_overlap_is_intentional": True,
    }

    return training, validation, test, report


def prepare_examples(
    records: list[dict[str, Any]],
    tokenizer,
    split_name: str,
) -> list[dict[str, Any]]:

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
                    f"Gold span lost during tokenization: "
                    f"{record.get('example_id')}"
                )

            first_start = min(
                offsets[i][0] for i in hit_indices
            )

            last_end = max(
                offsets[i][1] for i in hit_indices
            )

            if first_start > gold_start or last_end < gold_end:
                raise ValueError(
                    f"Incomplete token coverage: "
                    f"{record.get('example_id')}"
                )

            for position, token_index in enumerate(hit_indices):
                labels[token_index] = (
                    1 if position == 0 else 2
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

    size = len(examples)

    input_ids = torch.full(
        (size, max_length),
        pad_token_id,
        dtype=torch.long,
    )

    attention_mask = torch.zeros(
        (size, max_length),
        dtype=torch.long,
    )

    labels = torch.full(
        (size, max_length),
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
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def decode_membership_spans(
    example: dict[str, Any],
    scores: list[float],
    threshold: float,
) -> list[tuple[int, int]]:
    """Decode contiguous B+I membership predictions."""

    offsets = example["offsets"]
    text = example["text"]

    active = [
        index
        for index, score in enumerate(scores)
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

    results = []

    for group in groups:
        start = offsets[group[0]][0]
        end = offsets[group[-1]][1]

        while start < end and text[start].isspace():
            start += 1

        while end > start and text[end - 1].isspace():
            end -= 1

        if end > start:
            results.append((start, end))

    return results


def batch_predict(
    examples: list[dict[str, Any]],
    model: PolyShieldBIOModel,
    pad_token_id: int,
) -> list[list[float]]:

    model.eval()
    predictions = []

    with torch.inference_mode():
        for start in range(0, len(examples), BATCH_SIZE):
            batch_examples = examples[start:start + BATCH_SIZE]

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
            ).tolist()

            for index, example in enumerate(batch_examples):
                length = len(example["input_ids"])

                values = scores[index][:length]

                for token_index, (left, right) in enumerate(
                    example["offsets"]
                ):
                    if right <= left:
                        values[token_index] = 0.0

                predictions.append(values)

    return predictions


def span_iou(
    first: tuple[int, int],
    second: tuple[int, int],
) -> float:

    intersection = max(
        0,
        min(first[1], second[1])
        - max(first[0], second[0]),
    )

    union = (
        first[1] - first[0]
        + second[1] - second[0]
        - intersection
    )

    return intersection / union if union else 0.0


def evaluate(
    examples: list[dict[str, Any]],
    scores: list[list[float]],
    threshold: float,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:

    tp = 0
    fp = 0
    fn = 0
    exact_matches = 0

    for example, record_scores in zip(examples, scores):
        predicted = decode_membership_spans(
            example,
            record_scores,
            threshold,
        )

        gold = example["gold_spans"]
        unmatched = set(range(len(gold)))

        for prediction in sorted(
            predicted,
            key=lambda item: item[1] - item[0],
            reverse=True,
        ):
            best_index = None
            best_iou = 0.0

            for index in unmatched:
                iou = span_iou(prediction, gold[index])

                if iou > best_iou:
                    best_iou = iou
                    best_index = index

            if best_index is not None and best_iou >= iou_threshold:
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


def select_threshold(
    examples: list[dict[str, Any]],
    scores: list[list[float]],
) -> tuple[float, dict[str, Any]]:

    best_threshold = 0.50
    best_metrics = None

    for threshold in THRESHOLDS:
        metrics = evaluate(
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
        raise RuntimeError("Validation threshold selection failed.")

    return best_threshold, best_metrics


def train_model(
    model: PolyShieldBIOModel,
    training_examples: list[dict[str, Any]],
    validation_examples: list[dict[str, Any]],
    tokenizer,
) -> tuple[PolyShieldBIOModel, float, dict[str, Any]]:

    counts = torch.zeros(3, dtype=torch.float32)

    for example in training_examples:
        for label in example["labels"]:
            if label != IGNORE_INDEX:
                counts[label] += 1

    if torch.any(counts == 0):
        raise ValueError(
            f"Missing BIO training label: {counts.tolist()}"
        )

    class_weights = torch.sqrt(
        counts.sum() / (3.0 * counts)
    ).clamp(0.5, 5.0)

    class_weights = class_weights.float()

    print("\nBIO label counts:", counts.tolist())
    print("BIO class weights:", class_weights.tolist())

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

    best_state = None
    best_metrics = None
    best_threshold = 0.50
    best_f1 = -1.0
    patience_used = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()

        indices = list(range(len(training_examples)))
        random.shuffle(indices)

        total_loss = 0.0
        batch_count = 0

        for start in range(0, len(indices), BATCH_SIZE):
            selected = indices[start:start + BATCH_SIZE]

            batch_examples = [
                training_examples[index]
                for index in selected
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
                GRADIENT_CLIP,
            )

            optimizer.step()

            total_loss += float(loss.detach())
            batch_count += 1

        validation_scores = batch_predict(
            validation_examples,
            model,
            tokenizer.pad_token_id,
        )

        threshold, validation_metrics = select_threshold(
            validation_examples,
            validation_scores,
        )

        mean_loss = total_loss / max(1, batch_count)

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"loss={mean_loss:.4f} | "
            f"Arabic validation F1={validation_metrics['f1']:.4f} | "
            f"precision={validation_metrics['precision']:.4f} | "
            f"recall={validation_metrics['recall']:.4f} | "
            f"threshold={threshold:.2f}",
            flush=True,
        )

        if validation_metrics["f1"] > best_f1:
            best_f1 = validation_metrics["f1"]
            best_metrics = validation_metrics
            best_threshold = threshold

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            patience_used = 0

        else:
            patience_used += 1

        if patience_used >= PATIENCE:
            print("Early stopping triggered.")
            break

    if best_state is None or best_metrics is None:
        raise RuntimeError("Training failed to produce a checkpoint.")

    model.load_state_dict(best_state)
    model.to(DEVICE)
    model.eval()

    return model, best_threshold, best_metrics


def main() -> int:
    initialize_reproducibility()

    print("\n===== POLYSHIELD CLEAN PRIMARY TRAINING =====")
    print("Dataset:", DATASET_PATH)
    print("Encoder:", ENCODER_ID)
    print("Device: CPU")
    print("Dtype: float32")
    print("Classification head: freshly initialized")

    records = load_jsonl(DATASET_PATH)

    training, validation, test, audit = validate_and_split(
        records
    )

    print("\n===== CLEAN DATASET CHECK =====")
    print(json.dumps(audit, indent=2))

    print("\nTraining records:", len(training))
    print("Arabic validation records:", len(validation))
    print("Russian test records:", len(test))

    tokenizer = AutoTokenizer.from_pretrained(
        ENCODER_ID,
        use_fast=True,
        local_files_only=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError("Fast tokenizer required.")

    encoder = AutoModel.from_pretrained(
        ENCODER_ID,
        local_files_only=True,
    ).float()

    encoder.requires_grad_(True)

    # This is a fresh head. No previous task-trained classifier is loaded.
    model = PolyShieldBIOModel(encoder).to(
        device=DEVICE,
        dtype=torch.float32,
    )

    if next(model.encoder.parameters()).dtype != torch.float32:
        raise RuntimeError("Encoder dtype is not float32.")

    if model.classifier.weight.dtype != torch.float32:
        raise RuntimeError("Classifier dtype is not float32.")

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

    model, threshold, validation_metrics = train_model(
        model,
        training_examples,
        validation_examples,
        tokenizer,
    )

    # Evaluate Russian only after training and validation selection.
    russian_scores = batch_predict(
        test_examples,
        model,
        tokenizer.pad_token_id,
    )

    russian_metrics = evaluate(
        test_examples,
        russian_scores,
        threshold,
        iou_threshold=0.50,
    )

    russian_exact_metrics = evaluate(
        test_examples,
        russian_scores,
        threshold,
        iou_threshold=1.0,
    )

    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "architecture": "polyshield_clean_primary_bio_span_detector",
        "encoder_id": ENCODER_ID,
        "hidden_size": int(model.encoder.config.hidden_size),
        "max_length": MAX_LENGTH,
        "labels": {
            "0": "O",
            "1": "B",
            "2": "I",
        },
        "device": "cpu",
        "dtype": "float32",
        "classification_head_initialization": "fresh_random",
        "selected_threshold": threshold,
        "state_dict": {
            key: value.detach().cpu().float()
            for key, value in model.state_dict().items()
        },
    }

    torch.save(checkpoint, OUTPUT_MODEL)

    report = {
        "experiment": "polyshield_clean_primary_monolingual_evaluation",
        "status": "completed",
        "research_status": "synthetic_development_pilot",
        "dataset": str(DATASET_PATH),
        "dataset_audit": audit,
        "architecture": {
            "encoder": ENCODER_ID,
            "encoder_fine_tuned": True,
            "task_specific_head": "PolyShield BIO head",
            "head_initialization": "fresh_random",
            "pretrained_prompt_injection_detector": False,
            "external_inference_api": False,
            "decoder": "contiguous_BI_membership",
        },
        "language_protocol": {
            "training": sorted(TRAIN_LANGUAGES),
            "validation": VALIDATION_LANGUAGE,
            "held_out_test": TEST_LANGUAGE,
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
            "training": len(training),
            "validation": len(validation),
            "test": len(test),
        },
        "selected_threshold": threshold,
        "validation_metrics_iou_0_50": validation_metrics,
        "russian_test_metrics_iou_0_50": russian_metrics,
        "russian_test_metrics_exact_match": russian_exact_metrics,
        "model_path": str(OUTPUT_MODEL),
        "limitations": [
            "All records are synthetic candidates.",
            "The dataset has only three training document families, "
            "one validation family and one test family.",
            "Template families are shared intentionally across language splits.",
            "This tests transfer to Russian for known attack families, "
            "not generalization to unseen attack families.",
            "A separate benign-only evaluation corpus is still required.",
            "Native-speaker review and adjudication remain outstanding.",
        ],
    }

    OUTPUT_REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n===== ARABIC VALIDATION =====")
    print(json.dumps(validation_metrics, indent=2))

    print("\n===== RUSSIAN HELD-OUT TEST =====")
    print(json.dumps(russian_metrics, indent=2))

    print("\n===== RUSSIAN EXACT-SPAN TEST =====")
    print(json.dumps(russian_exact_metrics, indent=2))

    print("\nSelected threshold:", threshold)
    print("Model saved:", OUTPUT_MODEL)
    print("Report saved:", OUTPUT_REPORT)

    print(
        "\nIMPORTANT: This is a clean synthetic pilot, "
        "not final benchmark evidence."
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
