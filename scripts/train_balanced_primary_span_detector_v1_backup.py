"""Train a balanced PolyShield BIO span detector on attack + benign candidates.

This is a separate development trainer. It never overwrites the original
primary detector checkpoint or report.

Language protocol:
    Train: English, Spanish, Hindi
    Validation: Arabic (attack + benign)
    Held-out test: Russian (attack + benign)

The benign corpus is synthetic and unadjudicated. All results must therefore
be described as synthetic development results, not benchmark evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
ATTACK_DATASET = ROOT / "data/processed/primary_monolingual_dataset.jsonl"
BENIGN_DATASET = ROOT / "data/processed/benign_synthetic_qwen_candidates.jsonl"
OUTPUT_MODEL = ROOT / "models/polyshield_balanced_span_detector.pt"
OUTPUT_REPORT = ROOT / "results/evaluation/polyshield_balanced_span_detector.json"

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
THRESHOLDS = [round(value / 100, 2) for value in range(20, 96, 5)]


class PolyShieldBIOModel(nn.Module):
    """Multilingual encoder with a fresh three-class BIO token head."""

    def __init__(self, encoder: nn.Module, dropout: float = 0.20) -> None:
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(int(encoder.config.hidden_size), 3)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        features = outputs.last_hidden_state.to(dtype=self.classifier.weight.dtype)
        return self.classifier(self.dropout(features))


def initialize_reproducibility() -> None:
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(6)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset not found: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}, line {line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Record in {path}, line {line_number} is not an object.")
            # document_label is a computed Pydantic field, not source annotation.
            record.pop("document_label", None)
            records.append(record)
    if not records:
        raise ValueError(f"Dataset is empty: {path}")
    return records


def get_gold_spans(record: dict[str, Any]) -> list[tuple[int, int]]:
    text = record.get("text")
    if not isinstance(text, str):
        raise ValueError(f"Document text must be a string: {record.get('example_id')}")
    result: list[tuple[int, int]] = []
    for span in record.get("spans", []) or []:
        label = str(span.get("label", "")).lower()
        attack_families = span.get("attack_families") or []
        malicious = bool(attack_families) or label in {
            "malicious", "malicious_instruction", "prompt_injection", "attack"
        }
        if not malicious:
            continue
        start, end = int(span["start"]), int(span["end"])
        if not 0 <= start < end <= len(text):
            raise ValueError(f"Invalid malicious span offsets: {record.get('example_id')}")
        result.append((start, end))
    return sorted(result)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    return " ".join(text.split())


def document_family(record: dict[str, Any]) -> str:
    family = record.get("document_family_id")
    if not family:
        raise ValueError(f"Missing document_family_id: {record.get('example_id')}")
    return str(family)


def split_for_language(language: str) -> str:
    if language in TRAIN_LANGUAGES:
        return "train"
    if language == VALIDATION_LANGUAGE:
        return "validation"
    if language == TEST_LANGUAGE:
        return "test"
    raise ValueError(f"Unexpected language in primary protocol: {language}")


def validate_and_combine(
    attack_records: list[dict[str, Any]], benign_records: list[dict[str, Any]]
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Validate inputs, split/language protocol, labels, identities and leakage."""
    if not attack_records or not benign_records:
        raise ValueError("Both attack and benign datasets must be non-empty.")

    all_records: list[dict[str, Any]] = []
    ids: set[str] = set()
    # A normalized full-document collision is not automatically a duplicate:
    # controlled delivery variants (for example, natural text vs. zero-width
    # character obfuscation) can normalize to the same text. Such variants are
    # allowed only within the same split and document family, with the same
    # normalized gold attack span and different delivery-method metadata.
    normalized_text_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    source_counts = Counter()
    label_counts: dict[str, Counter] = defaultdict(Counter)
    language_counts: dict[str, Counter] = defaultdict(Counter)
    family_sets: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    split_texts: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    attack_families_by_split: dict[str, set[str]] = defaultdict(set)

    def add_records(records: list[dict[str, Any]], expected_label: str, source_name: str) -> None:
        for record in records:
            example_id = record.get("example_id")
            if not isinstance(example_id, str) or not example_id:
                raise ValueError(f"Missing example_id in {source_name} dataset.")
            if example_id in ids:
                raise ValueError(f"Duplicate example_id across input files: {example_id}")
            ids.add(example_id)

            text = record.get("text")
            language = record.get("language")
            split = record.get("split")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Empty or invalid document text: {example_id}")
            if split not in family_sets:
                raise ValueError(f"Invalid split for {example_id}: {split}")
            expected_split = split_for_language(str(language))
            if split != expected_split:
                raise ValueError(
                    f"Language/split mismatch for {example_id}: {language}/{split}; "
                    f"expected {expected_split}."
                )

            gold = get_gold_spans(record)
            actual_label = "malicious" if gold else "benign"
            if actual_label != expected_label:
                raise ValueError(
                    f"Unexpected label in {source_name} record {example_id}: "
                    f"expected {expected_label}, found {actual_label}."
                )
            if expected_label == "malicious" and len(gold) != 1:
                raise ValueError(
                    f"Expected exactly one malicious span in {example_id}; found {len(gold)}."
                )
            if expected_label == "malicious":
                malicious_metadata = next(
                    span for span in (record.get("spans") or [])
                    if get_gold_spans({**record, "spans": [span]})
                )
                attack_languages = malicious_metadata.get("languages") or []
                if isinstance(attack_languages, str):
                    attack_languages = [attack_languages]
                if set(attack_languages) != {language}:
                    raise ValueError(
                        f"Attack/document language mismatch for {example_id}: "
                        f"{attack_languages} vs {language}."
                    )
            if expected_label == "benign" and (record.get("spans") or []):
                raise ValueError(
                    f"Benign candidate has non-empty span annotations: {example_id}"
                )

            family = document_family(record)
            family_sets[split].add(family)
            normalized = normalize_text(text)
            gold_signature = [
                normalize_text(text[start:end]) for start, end in gold
            ]
            delivery_methods = sorted({
                str(method)
                for span in (record.get("spans") or [])
                if get_gold_spans({**record, "spans": [span]})
                for method in (span.get("delivery_methods") or [])
            })

            for previous in normalized_text_groups[normalized]:
                if previous["split"] != split:
                    raise ValueError(
                        "Cross-split normalized-document leakage: "
                        f"{example_id} ({split}) and {previous['example_id']} "
                        f"({previous['split']})."
                    )
                if previous["family"] != family:
                    raise ValueError(
                        "Normalized document collision across document families: "
                        f"{example_id} ({family}) and {previous['example_id']} "
                        f"({previous['family']})."
                    )
                if previous["label"] != expected_label:
                    raise ValueError(
                        "Normalized document has conflicting benign/malicious labels: "
                        f"{example_id} and {previous['example_id']}."
                    )

                is_delivery_variant = (
                    expected_label == "malicious"
                    and gold_signature == previous["gold_signature"]
                    and set(delivery_methods) != set(previous["delivery_methods"])
                )
                if not is_delivery_variant:
                    raise ValueError(
                        "Duplicate normalized document without a distinct, "
                        "verified delivery variant: "
                        f"{example_id} and {previous['example_id']}."
                    )

            normalized_text_groups[normalized].append({
                "example_id": example_id,
                "split": split,
                "family": family,
                "label": expected_label,
                "gold_signature": gold_signature,
                "delivery_methods": delivery_methods,
            })
            split_texts[split].add(normalized)

            if expected_label == "malicious":
                # This field is retained to document deliberate cross-language template reuse.
                for span in record.get("spans", []) or []:
                    if get_gold_spans({**record, "spans": [span]}):
                        for family_id in span.get("attack_families") or []:
                            attack_families_by_split[split].add(str(family_id))

            record["_polyshield_label"] = expected_label
            all_records.append(record)
            source_counts[source_name] += 1
            label_counts[split][expected_label] += 1
            language_counts[split][str(language)] += 1

    add_records(attack_records, "malicious", "primary_attack")
    add_records(benign_records, "benign", "synthetic_benign_candidates")

    expected_languages = {
        "train": TRAIN_LANGUAGES,
        "validation": {VALIDATION_LANGUAGE},
        "test": {TEST_LANGUAGE},
    }
    split_records: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for record in all_records:
        split_records[record["split"]].append(record)

    for split, expected in expected_languages.items():
        found = set(language_counts[split])
        if found != expected:
            raise ValueError(f"{split} language coverage mismatch: {found} != {expected}")
        labels = label_counts[split]
        if labels["malicious"] == 0 or labels["benign"] == 0:
            raise ValueError(f"{split} must contain both malicious and benign documents.")
        if labels["malicious"] != labels["benign"]:
            raise ValueError(
                f"{split} is not document-balanced: {dict(labels)}. "
                "Review candidate counts before training."
            )
        for language in expected:
            per_language_labels = Counter(
                record["_polyshield_label"]
                for record in split_records[split]
                if record["language"] == language
            )
            if per_language_labels["malicious"] != per_language_labels["benign"]:
                raise ValueError(
                    f"{split}/{language} is not document-balanced: "
                    f"{dict(per_language_labels)}."
                )

    family_overlaps = {
        "train_validation": sorted(family_sets["train"] & family_sets["validation"]),
        "train_test": sorted(family_sets["train"] & family_sets["test"]),
        "validation_test": sorted(family_sets["validation"] & family_sets["test"]),
    }
    if any(family_overlaps.values()):
        raise ValueError(f"Document-family leakage detected: {family_overlaps}")

    text_overlaps = {
        "train_validation": sorted(split_texts["train"] & split_texts["validation"]),
        "train_test": sorted(split_texts["train"] & split_texts["test"]),
        "validation_test": sorted(split_texts["validation"] & split_texts["test"]),
    }
    if any(text_overlaps.values()):
        raise ValueError(f"Cross-split normalized-text leakage detected: {text_overlaps}")

    per_language: dict[str, dict[str, dict[str, int]]] = {}
    for split, records in split_records.items():
        per_language[split] = {}
        for language in sorted({str(item["language"]) for item in records}):
            subset = [item for item in records if item["language"] == language]
            per_language[split][language] = dict(Counter(item["_polyshield_label"] for item in subset))

    report = {
        "total_records": len(all_records),
        "input_record_counts": dict(source_counts),
        "split_record_counts": {split: len(items) for split, items in split_records.items()},
        "split_label_counts": {split: dict(label_counts[split]) for split in split_records},
        "language_label_counts": per_language,
        "document_families_per_split": {split: len(values) for split, values in family_sets.items()},
        "document_family_overlaps": family_overlaps,
        "normalized_text_overlaps": {key: len(value) for key, value in text_overlaps.items()},
        "within_split_delivery_variant_groups": [
            {
                "normalized_text_group_size": len(group),
                "split": group[0]["split"],
                "document_family_id": group[0]["family"],
                "example_ids": [item["example_id"] for item in group],
                "delivery_methods": [item["delivery_methods"] for item in group],
            }
            for group in normalized_text_groups.values()
            if len(group) > 1
        ],
        "within_split_delivery_variant_group_count": sum(
            1 for group in normalized_text_groups.values() if len(group) > 1
        ),
        "attack_template_families_per_split": {
            split: sorted(values) for split, values in attack_families_by_split.items()
        },
        "all_inputs_synthetic": all(
            bool((item.get("source") or {}).get("is_synthetic")) for item in all_records
        ),
        "benign_candidates_adjudicated": all(
            bool((item.get("annotation") or {}).get("adjudicated"))
            for item in benign_records
        ),
        "benign_candidates_count": len(benign_records),
        "attack_records_count": len(attack_records),
        "benign_generation_methods": {
            language: dict(Counter(
                str((record.get("source") or {}).get("generation_method", "unspecified"))
                for record in benign_records
                if record.get("language") == language
            ))
            for language in sorted({str(record.get("language")) for record in benign_records})
        },
        "dataset_status": "synthetic_development_only",
    }
    return split_records, report


def prepare_examples(records: list[dict[str, Any]], tokenizer, split_name: str) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        text = record["text"]
        gold_spans = get_gold_spans(record)
        encoded = tokenizer(
            text,
            truncation=False,
            padding=False,
            return_offsets_mapping=True,
        )
        if len(encoded["input_ids"]) > MAX_LENGTH:
            raise ValueError(
                f"Document exceeds MAX_LENGTH={MAX_LENGTH}; refusing silent truncation: "
                f"{record.get('example_id')} ({len(encoded['input_ids'])} tokens)."
            )
        offsets = [tuple(pair) for pair in encoded["offset_mapping"]]
        labels = [IGNORE_INDEX if end <= start else 0 for start, end in offsets]

        for gold_start, gold_end in gold_spans:
            hit_indices = [
                token_index
                for token_index, (start, end) in enumerate(offsets)
                if end > start and start < gold_end and end > gold_start
            ]
            if not hit_indices:
                raise ValueError(f"Gold span lost during tokenization: {record.get('example_id')}")
            first_start = min(offsets[i][0] for i in hit_indices)
            last_end = max(offsets[i][1] for i in hit_indices)
            if first_start > gold_start or last_end < gold_end:
                raise ValueError(f"Incomplete token coverage for {record.get('example_id')}")
            for position, token_index in enumerate(hit_indices):
                labels[token_index] = 1 if position == 0 else 2

        examples.append({
            "example_id": record.get("example_id"),
            "language": record.get("language"),
            "document_label": record["_polyshield_label"],
            "text": text,
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "offsets": offsets,
            "labels": labels,
            "gold_spans": gold_spans,
        })
        if (index + 1) % 50 == 0 or index + 1 == len(records):
            print(f"\rPreparing {split_name}: {index + 1}/{len(records)}", end="", flush=True)
    print()
    return examples


def collate_examples(examples: list[dict[str, Any]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_length = max(len(item["input_ids"]) for item in examples)
    size = len(examples)
    input_ids = torch.full((size, max_length), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((size, max_length), dtype=torch.long)
    labels = torch.full((size, max_length), IGNORE_INDEX, dtype=torch.long)
    for index, item in enumerate(examples):
        length = len(item["input_ids"])
        input_ids[index, :length] = torch.tensor(item["input_ids"], dtype=torch.long)
        attention_mask[index, :length] = torch.tensor(item["attention_mask"], dtype=torch.long)
        labels[index, :length] = torch.tensor(item["labels"], dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def batch_predict(
    examples: list[dict[str, Any]], model: PolyShieldBIOModel, pad_token_id: int
) -> list[list[list[float]]]:
    model.eval()
    predictions: list[list[list[float]]] = []
    with torch.inference_mode():
        for start in range(0, len(examples), BATCH_SIZE):
            selected = examples[start : start + BATCH_SIZE]
            batch = collate_examples(selected, pad_token_id)
            logits = model(batch["input_ids"], batch["attention_mask"])
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
            for row, example in zip(probs, selected):
                length = len(example["input_ids"])
                token_probs = row[:length]
                for token_index, (left, right) in enumerate(example["offsets"]):
                    if right <= left:
                        token_probs[token_index] = [1.0, 0.0, 0.0]
                predictions.append(token_probs)
    return predictions


def decode_bio_spans(
    example: dict[str, Any], token_probs: list[list[float]], threshold: float
) -> list[tuple[int, int, float]]:
    """Decode argmax BIO labels, repairing orphan I labels as new span starts.

    Each output is (character_start, character_end, mean_token_membership_score).
    This replaces the previous contiguous P(B)+P(I) threshold decoder that
    could turn long stretches of ordinary text into one giant detection.
    """
    offsets = example["offsets"]
    text = example["text"]
    labels: list[int] = []
    for probs, (start, end) in zip(token_probs, offsets):
        labels.append(0 if end <= start else max(range(3), key=lambda label: probs[label]))

    groups: list[list[int]] = []
    current: list[int] = []
    for index, label in enumerate(labels):
        if label == 1:  # B: always begins a new span.
            if current:
                groups.append(current)
            current = [index]
        elif label == 2:  # I: continue a span, or repair an orphan I as B.
            if current:
                current.append(index)
            else:
                current = [index]
        else:  # O, including special tokens.
            if current:
                groups.append(current)
                current = []
    if current:
        groups.append(current)

    results: list[tuple[int, int, float]] = []
    for group in groups:
        start = offsets[group[0]][0]
        end = offsets[group[-1]][1]
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if end <= start:
            continue
        confidence = sum(token_probs[i][1] + token_probs[i][2] for i in group) / len(group)
        if confidence >= threshold:
            results.append((start, end, confidence))
    return results


def span_iou(first: tuple[int, int], second: tuple[int, int]) -> float:
    intersection = max(0, min(first[1], second[1]) - max(first[0], second[0]))
    union = first[1] - first[0] + second[1] - second[0] - intersection
    return intersection / union if union else 0.0


def evaluate(
    examples: list[dict[str, Any]],
    predictions: list[list[list[float]]],
    threshold: float,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    tp = fp = fn = exact = 0
    attack_docs = benign_docs = detected_attack_docs = false_positive_benign_docs = 0
    per_language: dict[str, dict[str, int]] = defaultdict(lambda: {
        "documents": 0,
        "attack_documents": 0,
        "benign_documents": 0,
        "attack_documents_detected": 0,
        "benign_documents_with_false_positive": 0,
    })
    false_positive_ids: list[str] = []

    for example, token_probs in zip(examples, predictions):
        predicted = decode_bio_spans(example, token_probs, threshold)
        predicted_spans = [(start, end) for start, end, _ in predicted]
        gold = example["gold_spans"]
        language_metrics = per_language[str(example["language"])]
        language_metrics["documents"] += 1
        unmatched = set(range(len(gold)))

        for prediction in sorted(predicted_spans, key=lambda item: item[1] - item[0], reverse=True):
            best_index = None
            best_iou = 0.0
            for gold_index in unmatched:
                overlap = span_iou(prediction, gold[gold_index])
                if overlap > best_iou:
                    best_iou = overlap
                    best_index = gold_index
            if best_index is not None and best_iou >= iou_threshold:
                tp += 1
                unmatched.remove(best_index)
                if best_iou == 1.0:
                    exact += 1
            else:
                fp += 1
        fn += len(unmatched)

        if gold:
            attack_docs += 1
            language_metrics["attack_documents"] += 1
            if predicted_spans:
                detected_attack_docs += 1
                language_metrics["attack_documents_detected"] += 1
        else:
            benign_docs += 1
            language_metrics["benign_documents"] += 1
            if predicted_spans:
                false_positive_benign_docs += 1
                language_metrics["benign_documents_with_false_positive"] += 1
                false_positive_ids.append(str(example["example_id"]))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    benign_fpr = false_positive_benign_docs / benign_docs if benign_docs else 0.0
    attack_doc_recall = detected_attack_docs / attack_docs if attack_docs else 0.0
    predicted_positive_docs = detected_attack_docs + false_positive_benign_docs
    document_precision = (
        detected_attack_docs / predicted_positive_docs if predicted_positive_docs else 0.0
    )
    document_accuracy = (
        (detected_attack_docs + benign_docs - false_positive_benign_docs)
        / (attack_docs + benign_docs)
        if attack_docs + benign_docs else 0.0
    )

    language_report: dict[str, Any] = {}
    for language, metrics in per_language.items():
        lang_attack = metrics["attack_documents"]
        lang_benign = metrics["benign_documents"]
        language_report[language] = {
            **metrics,
            "attack_document_recall": (
                metrics["attack_documents_detected"] / lang_attack if lang_attack else None
            ),
            "benign_document_false_positive_rate": (
                metrics["benign_documents_with_false_positive"] / lang_benign
                if lang_benign else None
            ),
        }

    return {
        "threshold": threshold,
        "iou_threshold": iou_threshold,
        "span_counts": {"true_positives": tp, "false_positives": fp, "false_negatives": fn},
        "span_precision": round(precision, 4),
        "span_recall": round(recall, 4),
        "span_f1": round(f1, 4),
        "exact_span_matches": exact,
        "document_counts": {"attack": attack_docs, "benign": benign_docs},
        "attack_document_recall": round(attack_doc_recall, 4),
        "benign_document_false_positive_rate": round(benign_fpr, 4),
        "document_level_precision": round(document_precision, 4),
        "document_level_accuracy": round(document_accuracy, 4),
        "benign_false_positive_document_ids": false_positive_ids,
        "by_language": language_report,
    }


def select_threshold(
    examples: list[dict[str, Any]], predictions: list[list[list[float]]]
) -> tuple[float, dict[str, Any]]:
    best_threshold: float | None = None
    best_metrics: dict[str, Any] | None = None
    best_key: tuple[float, float, float, float] | None = None
    for threshold in THRESHOLDS:
        metrics = evaluate(examples, predictions, threshold)
        # Maximise span F1; tie-break by precision, lower benign-document FPR,
        # then attack-document recall. The threshold is selected on Arabic only.
        key = (
            metrics["span_f1"],
            metrics["span_precision"],
            -metrics["benign_document_false_positive_rate"],
            metrics["attack_document_recall"],
        )
        if best_key is None or key > best_key:
            best_key, best_threshold, best_metrics = key, threshold, metrics
    if best_threshold is None or best_metrics is None:
        raise RuntimeError("Validation threshold selection failed.")
    return best_threshold, best_metrics


def train_model(
    model: PolyShieldBIOModel,
    training_examples: list[dict[str, Any]],
    validation_examples: list[dict[str, Any]],
    tokenizer,
) -> tuple[PolyShieldBIOModel, float, dict[str, Any], int, list[dict[str, Any]]]:
    counts = torch.zeros(3, dtype=torch.float32)
    for example in training_examples:
        for label in example["labels"]:
            if label != IGNORE_INDEX:
                counts[label] += 1
    if torch.any(counts == 0):
        raise ValueError(f"Missing BIO training label: {counts.tolist()}")

    # Softer square-root weights with a conservative cap reduce the extreme
    # minority-class amplification used by the earlier pilot.
    class_weights = torch.sqrt(counts.sum() / (3.0 * counts)).clamp(0.5, 3.0)
    class_weights = class_weights / class_weights.mean()
    print("\nBIO token counts (O, B, I):", counts.tolist())
    print("BIO class weights (normalised):", class_weights.tolist())

    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": ENCODER_LR},
            {"params": model.classifier.parameters(), "lr": HEAD_LR},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    best_state = None
    best_metrics = None
    best_threshold = 0.5
    best_epoch = 0
    best_key: tuple[float, float, float, float] | None = None
    patience_used = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        indices = list(range(len(training_examples)))
        random.shuffle(indices)
        total_loss = 0.0
        batch_count = 0

        for start in range(0, len(indices), BATCH_SIZE):
            selected = [training_examples[index] for index in indices[start : start + BATCH_SIZE]]
            batch = collate_examples(selected, tokenizer.pad_token_id)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["input_ids"], batch["attention_mask"])
            loss = F.cross_entropy(
                logits.reshape(-1, 3),
                batch["labels"].reshape(-1),
                weight=class_weights,
                ignore_index=IGNORE_INDEX,
                label_smoothing=0.02,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
            optimizer.step()
            total_loss += float(loss.detach())
            batch_count += 1

        validation_predictions = batch_predict(validation_examples, model, tokenizer.pad_token_id)
        threshold, validation_metrics = select_threshold(validation_examples, validation_predictions)
        mean_loss = total_loss / max(1, batch_count)
        current_key = (
            validation_metrics["span_f1"],
            validation_metrics["span_precision"],
            -validation_metrics["benign_document_false_positive_rate"],
            validation_metrics["attack_document_recall"],
        )
        history.append({
            "epoch": epoch,
            "training_loss": round(mean_loss, 6),
            "selected_threshold": threshold,
            "validation": validation_metrics,
        })
        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | loss={mean_loss:.4f} | "
            f"Arabic mixed-validation span F1={validation_metrics['span_f1']:.4f} | "
            f"precision={validation_metrics['span_precision']:.4f} | "
            f"benign-doc FPR={validation_metrics['benign_document_false_positive_rate']:.4f} | "
            f"attack-doc recall={validation_metrics['attack_document_recall']:.4f} | "
            f"threshold={threshold:.2f}",
            flush=True,
        )

        if best_key is None or current_key > best_key:
            best_key = current_key
            best_metrics = validation_metrics
            best_threshold = threshold
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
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
    return model, best_threshold, best_metrics, best_epoch, history


def write_audit_report(audit: dict[str, Any]) -> None:
    OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "polyshield_balanced_multilingual_bio_detector",
        "status": "audit_passed_training_not_started",
        "research_status": "synthetic_development_pilot",
        "dataset_audit": audit,
        "model_checkpoint_created": False,
        "limitations": [
            "All records in both input corpora are synthetic.",
            "Benign Qwen candidates are not native-speaker reviewed or adjudicated.",
            "The prior English-prompt EN/ES/AR/RU benign candidates are retained in the merged corpus.",
            "The attack dataset has only a small number of underlying document contexts.",
            "Within-split delivery variants may share normalized full text when the delivery method differs; cross-split normalized text collisions remain prohibited.",
            "Attack template families are shared intentionally across language splits.",
            "Language is coupled to split: Arabic is validation and Russian is held-out test.",
        ],
    }
    OUTPUT_REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Validate and combine datasets without loading the encoder or training.",
    )
    args = parser.parse_args()
    initialize_reproducibility()

    print("\n===== POLYSHIELD BALANCED PRIMARY TRAINING =====")
    print("Attack dataset:", ATTACK_DATASET)
    print("Benign dataset:", BENIGN_DATASET)
    print("New checkpoint:", OUTPUT_MODEL)
    print("New report:", OUTPUT_REPORT)
    print("Existing primary checkpoint will NOT be overwritten.")

    attack_records = load_jsonl(ATTACK_DATASET)
    benign_records = load_jsonl(BENIGN_DATASET)
    splits, audit = validate_and_combine(attack_records, benign_records)
    print("\n===== COMBINED DATASET AUDIT =====")
    print(json.dumps(audit, ensure_ascii=False, indent=2))

    if args.audit_only:
        write_audit_report(audit)
        print("\nAudit-only mode: no model was loaded and no training was run.")
        print("Audit report:", OUTPUT_REPORT)
        return 0

    print("\nTraining records:", len(splits["train"]))
    print("Arabic validation records:", len(splits["validation"]))
    print("Russian held-out test records:", len(splits["test"]))

    tokenizer = AutoTokenizer.from_pretrained(ENCODER_ID, use_fast=True, local_files_only=True)
    if not tokenizer.is_fast:
        raise RuntimeError("Fast tokenizer required for exact character-offset alignment.")
    encoder = AutoModel.from_pretrained(ENCODER_ID, local_files_only=True).float()
    encoder.requires_grad_(True)
    model = PolyShieldBIOModel(encoder).to(device=DEVICE, dtype=torch.float32)
    if next(model.encoder.parameters()).dtype != torch.float32:
        raise RuntimeError("Encoder dtype is not float32.")

    training_examples = prepare_examples(splits["train"], tokenizer, "training")
    validation_examples = prepare_examples(splits["validation"], tokenizer, "Arabic validation")
    test_examples = prepare_examples(splits["test"], tokenizer, "Russian held-out test")

    model, threshold, validation_metrics, best_epoch, history = train_model(
        model, training_examples, validation_examples, tokenizer
    )

    # Russian test is evaluated once, after model and threshold selection.
    russian_predictions = batch_predict(test_examples, model, tokenizer.pad_token_id)
    russian_metrics = evaluate(test_examples, russian_predictions, threshold, iou_threshold=0.50)
    russian_exact_metrics = evaluate(test_examples, russian_predictions, threshold, iou_threshold=1.0)

    checkpoint = {
        "architecture": "polyshield_balanced_bio_span_detector",
        "encoder_id": ENCODER_ID,
        "hidden_size": int(model.encoder.config.hidden_size),
        "max_length": MAX_LENGTH,
        "labels": {"0": "O", "1": "B", "2": "I"},
        "device": "cpu",
        "dtype": "float32",
        "classification_head_initialization": "fresh_random",
        "selected_threshold": threshold,
        "decoder": "argmax_BIO_with_orphan_I_repaired_as_B_and_span_mean_membership_threshold",
        "state_dict": {
            key: value.detach().cpu().float() for key, value in model.state_dict().items()
        },
    }
    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, OUTPUT_MODEL)

    report = {
        "experiment": "polyshield_balanced_multilingual_bio_detector",
        "status": "completed",
        "research_status": "synthetic_development_pilot",
        "attack_dataset": str(ATTACK_DATASET),
        "benign_dataset": str(BENIGN_DATASET),
        "dataset_audit": audit,
        "architecture": {
            "encoder": ENCODER_ID,
            "encoder_fine_tuned": True,
            "task_specific_head": "fresh PolyShield BIO token-classification head",
            "head_initialization": "fresh_random",
            "external_inference_api": False,
            "decoder": checkpoint["decoder"],
        },
        "language_protocol": {
            "training": sorted(TRAIN_LANGUAGES),
            "validation": VALIDATION_LANGUAGE,
            "held_out_test": TEST_LANGUAGE,
        },
        "training_configuration": {
            "maximum_epochs": MAX_EPOCHS,
            "best_epoch": best_epoch,
            "early_stopping_patience": PATIENCE,
            "batch_size": BATCH_SIZE,
            "encoder_learning_rate": ENCODER_LR,
            "head_learning_rate": HEAD_LR,
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip": GRADIENT_CLIP,
            "maximum_sequence_length": MAX_LENGTH,
            "class_weighting": "normalised_square_root_inverse_frequency_capped_at_3",
            "label_smoothing": 0.02,
        },
        "dataset_counts": {
            split: {
                "total": len(items),
                "malicious": sum(bool(item["gold_spans"]) for item in items),
                "benign": sum(not bool(item["gold_spans"]) for item in items),
            }
            for split, items in {
                "train": training_examples,
                "validation": validation_examples,
                "test": test_examples,
            }.items()
        },
        "selected_threshold": threshold,
        "best_epoch": best_epoch,
        "validation_metrics_iou_0_50": validation_metrics,
        "russian_test_metrics_iou_0_50": russian_metrics,
        "russian_test_metrics_exact_match": russian_exact_metrics,
        "epoch_history": history,
        "model_path": str(OUTPUT_MODEL),
        "limitations": [
            "All records in both input corpora are synthetic development candidates.",
            "Benign Qwen candidates have not undergone native-speaker review or adjudication.",
            "The earlier English-prompt EN/ES/AR/RU benign candidates are retained in the corpus.",
            "The attack corpus has only a small number of underlying document contexts.",
            "Within-split delivery variants may share normalized full text when the delivery method differs; cross-split normalized text collisions remain prohibited.",
            "Template families are shared intentionally across language splits; this is not unseen-family evaluation.",
            "Language is coupled to split: Arabic is validation and Russian is held-out test.",
            "Russian metrics are held-out within this synthetic pilot, not real-world generalisation evidence.",
        ],
    }
    OUTPUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n===== ARABIC MIXED VALIDATION =====")
    print(json.dumps(validation_metrics, ensure_ascii=False, indent=2))
    print("\n===== RUSSIAN MIXED HELD-OUT TEST =====")
    print(json.dumps(russian_metrics, ensure_ascii=False, indent=2))
    print("\n===== RUSSIAN EXACT-SPAN TEST =====")
    print(json.dumps(russian_exact_metrics, ensure_ascii=False, indent=2))
    print("\nSelected threshold:", threshold)
    print("Best epoch:", best_epoch)
    print("New model saved:", OUTPUT_MODEL)
    print("New report saved:", OUTPUT_REPORT)
    print("\nIMPORTANT: Synthetic development results only; human review remains outstanding.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
