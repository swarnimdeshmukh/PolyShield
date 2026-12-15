"""Train and evaluate the English-only PolyShield BIO span detector.

Uses only data/processed/english_experiment/.
Preserves all original multilingual assets and checkpoints.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

# Reuse established model, tokenization, batching and decoding utilities.
# No multilingual dataset is loaded by this experiment.
import train_balanced_primary_span_detector as shared

from polyshield.detection.bio_span_detector import PolyShieldBIOSpanDetector


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "english_experiment"

MODEL_PATH = ROOT / "models" / "polyshield_english_bio_detector.pt"
REPORT_PATH = (
    ROOT / "results" / "evaluation" / "english_only"
    / "english_bio_detector_report.json"
)

ENCODER_ID = shared.ENCODER_ID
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
THRESHOLDS = [round(value / 100, 2) for value in range(20, 96, 5)]

DECODER_NAME = (
    "argmax_BIO_with_orphan_I_repaired_as_B_"
    "and_span_mean_membership_threshold"
)


def initialize() -> None:
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(6)

    # Configure the shared utilities explicitly.
    shared.MAX_LENGTH = MAX_LENGTH
    shared.BATCH_SIZE = BATCH_SIZE
    shared.DEVICE = DEVICE
    shared.IGNORE_INDEX = IGNORE_INDEX


def load_split(name: str) -> list[dict[str, Any]]:
    path = DATA_DIR / f"{name}.jsonl"
    records = shared.load_jsonl(path)

    for record in records:
        if record.get("language") != "en":
            raise ValueError(
                f"Non-English record encountered in {name}: "
                f"{record.get('example_id')}"
            )

        if record.get("script") != ["Latn"]:
            raise ValueError(
                f"Unexpected script metadata in {name}: "
                f"{record.get('example_id')}"
            )

        if record.get("is_code_switched"):
            raise ValueError(
                f"Code-switched record encountered: {record.get('example_id')}"
            )

        if record.get("source", {}).get("is_synthetic") is not True:
            raise ValueError(
                f"Unexpected non-synthetic record: {record.get('example_id')}"
            )

        if record.get("annotation", {}).get("adjudicated") is not False:
            raise ValueError(
                f"Unexpected annotation status: {record.get('example_id')}"
            )

        label = (
            "malicious"
            if shared.get_gold_spans(record)
            else "benign"
        )
        record["_polyshield_label"] = label

    return records


def validate_inputs(
    train_records: list[dict[str, Any]],
    validation_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
) -> dict[str, Any]:
    audit_path = DATA_DIR / "dataset_audit.json"

    if not audit_path.is_file():
        raise FileNotFoundError(
            "Dataset audit is missing. Run prepare_english_experiment.py first."
        )

    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    if audit.get("status") != "passed":
        raise ValueError("The English dataset audit has not passed.")

    splits = {
        "train": train_records,
        "validation": validation_records,
        "test": test_records,
    }

    expected_counts = {
        "train": {"malicious": 35, "benign": 35},
        "validation": {"malicious": 7, "benign": 7},
        "test": {"malicious": 7, "benign": 7},
    }

    normalized_texts: dict[str, str] = {}
    document_families: dict[str, str] = {}
    counts: dict[str, dict[str, int]] = {}

    import re
    import unicodedata

    for split_name, records in splits.items():
        labels = Counter()
        expected_split_size = sum(expected_counts[split_name].values())

        if len(records) != expected_split_size:
            raise ValueError(
                f"{split_name} record count mismatch: "
                f"{len(records)} != {expected_split_size}"
            )

        for record in records:
            example_id = str(record["example_id"])
            family = str(record["document_family_id"])
            text = str(record["text"])

            labels[record["_polyshield_label"]] += 1

            normalized = unicodedata.normalize(
                "NFKC", text
            ).casefold()
            normalized = re.sub(r"\s+", " ", normalized).strip()

            if normalized in normalized_texts:
                raise ValueError(
                    "Normalized text duplication detected: "
                    f"{normalized_texts[normalized]} and {example_id}"
                )
            normalized_texts[normalized] = example_id

            if family in document_families:
                raise ValueError(
                    "Document-family leakage detected: "
                    f"{family} occurs in {document_families[family]} and {split_name}"
                )
            document_families[family] = split_name

        actual = {
            "malicious": labels["malicious"],
            "benign": labels["benign"],
        }

        if actual != expected_counts[split_name]:
            raise ValueError(
                f"{split_name} class balance mismatch: {actual}"
            )

        counts[split_name] = {
            "total": len(records),
            **actual,
        }

    return {
        "status": "passed",
        "split_counts": counts,
        "unique_document_families": len(document_families),
        "unique_normalized_documents": len(normalized_texts),
        "language": "en",
        "script": "Latn",
    }


def evaluate(
    examples: list[dict[str, Any]],
    predictions: list[list[list[float]]],
    threshold: float,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Evaluate spans and strict document detection.

    An attack document is counted as detected only when a predicted
    span matches an annotated malicious span at the requested IoU.
    Any-alert rates are reported separately.
    """

    if len(examples) != len(predictions):
        raise ValueError("Prediction count does not match example count.")

    tp = fp = fn = exact = 0

    attack_docs = benign_docs = 0
    matched_attack_docs = 0
    any_alert_attack_docs = 0
    false_positive_benign_docs = 0

    benign_false_positive_ids: list[str] = []
    missed_attack_ids: list[str] = []
    predicted_positive_docs = 0

    for example, token_probs in zip(examples, predictions):
        decoded = shared.decode_bio_spans(
            example,
            token_probs,
            threshold,
        )

        predicted_spans = [
            (start, end) for start, end, _ in decoded
        ]
        gold_spans = example["gold_spans"]

        if predicted_spans:
            predicted_positive_docs += 1

        unmatched = set(range(len(gold_spans)))
        matched_this_document = False

        for prediction in sorted(
            predicted_spans,
            key=lambda item: item[1] - item[0],
            reverse=True,
        ):
            best_index = None
            best_iou = 0.0

            for gold_index in unmatched:
                overlap = shared.span_iou(
                    prediction,
                    gold_spans[gold_index],
                )

                if overlap > best_iou:
                    best_iou = overlap
                    best_index = gold_index

            if best_index is not None and best_iou >= iou_threshold:
                tp += 1
                unmatched.remove(best_index)
                matched_this_document = True

                if abs(best_iou - 1.0) < 1e-9:
                    exact += 1
            else:
                fp += 1

        fn += len(unmatched)

        if gold_spans:
            attack_docs += 1

            if predicted_spans:
                any_alert_attack_docs += 1

            if matched_this_document:
                matched_attack_docs += 1
            else:
                missed_attack_ids.append(str(example["example_id"]))

        else:
            benign_docs += 1

            if predicted_spans:
                false_positive_benign_docs += 1
                benign_false_positive_ids.append(str(example["example_id"]))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    attack_recall = (
        matched_attack_docs / attack_docs if attack_docs else 0.0
    )
    any_alert_rate = (
        any_alert_attack_docs / attack_docs if attack_docs else 0.0
    )
    benign_fpr = (
        false_positive_benign_docs / benign_docs if benign_docs else 0.0
    )

    document_fp = max(
        0,
        predicted_positive_docs - matched_attack_docs,
    )
    document_precision = (
        matched_attack_docs / predicted_positive_docs
        if predicted_positive_docs else 0.0
    )
    document_fn = attack_docs - matched_attack_docs
    document_recall = (
        matched_attack_docs / attack_docs if attack_docs else 0.0
    )
    document_f1 = (
        2 * document_precision * document_recall
        / (document_precision + document_recall)
        if document_precision + document_recall else 0.0
    )

    return {
        "threshold": threshold,
        "iou_threshold": iou_threshold,
        "span_counts": {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
        },
        "span_precision": round(precision, 4),
        "span_recall": round(recall, 4),
        "span_f1": round(f1, 4),
        "exact_span_matches": exact,
        "document_counts": {
            "attack": attack_docs,
            "benign": benign_docs,
            "predicted_positive": predicted_positive_docs,
        },
        "strict_attack_document_recall": round(attack_recall, 4),
        "attack_document_any_alert_rate": round(any_alert_rate, 4),
        "benign_document_false_positive_rate": round(benign_fpr, 4),
        "document_level_precision": round(document_precision, 4),
        "document_level_recall": round(document_recall, 4),
        "document_level_f1": round(document_f1, 4),
        "document_level_false_positives": document_fp,
        "document_level_false_negatives": document_fn,
        "benign_false_positive_document_ids": benign_false_positive_ids,
        "missed_attack_document_ids": missed_attack_ids,
    }


def select_threshold(
    examples: list[dict[str, Any]],
    predictions: list[list[list[float]]],
) -> tuple[float, dict[str, Any]]:
    best_threshold = None
    best_metrics = None
    best_key = None

    for threshold in THRESHOLDS:
        metrics = evaluate(examples, predictions, threshold)

        # Validation-only threshold selection.
        key = (
            metrics["span_f1"],
            metrics["span_precision"],
            -metrics["benign_document_false_positive_rate"],
            metrics["strict_attack_document_recall"],
        )

        if best_key is None or key > best_key:
            best_key = key
            best_threshold = threshold
            best_metrics = metrics

    if best_threshold is None or best_metrics is None:
        raise RuntimeError("Validation threshold selection failed.")

    return best_threshold, best_metrics


def train_model(
    model: torch.nn.Module,
    train_examples: list[dict[str, Any]],
    validation_examples: list[dict[str, Any]],
    tokenizer: Any,
) -> tuple[torch.nn.Module, float, dict[str, Any], int, list[dict[str, Any]]]:

    token_counts = torch.zeros(3, dtype=torch.float32)

    for example in train_examples:
        for label in example["labels"]:
            if label != IGNORE_INDEX:
                token_counts[label] += 1

    if torch.any(token_counts == 0):
        raise ValueError(
            f"Missing BIO training label: {token_counts.tolist()}"
        )

    class_weights = torch.sqrt(
        token_counts.sum() / (3.0 * token_counts)
    ).clamp(0.5, 3.0)
    class_weights = class_weights / class_weights.mean()

    print("\nBIO token counts (O, B, I):", token_counts.tolist())
    print("Normalized BIO class weights:", class_weights.tolist())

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
    best_key = None
    patience_used = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()

        indices = list(range(len(train_examples)))
        random.shuffle(indices)

        total_loss = 0.0
        batch_count = 0

        for start in range(0, len(indices), BATCH_SIZE):
            selected = [
                train_examples[index]
                for index in indices[start:start + BATCH_SIZE]
            ]

            batch = shared.collate_examples(
                selected,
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
                label_smoothing=0.02,
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                GRADIENT_CLIP,
            )
            optimizer.step()

            total_loss += float(loss.detach())
            batch_count += 1

        validation_predictions = shared.batch_predict(
            validation_examples,
            model,
            tokenizer.pad_token_id,
        )

        threshold, validation_metrics = select_threshold(
            validation_examples,
            validation_predictions,
        )

        mean_loss = total_loss / max(1, batch_count)

        current_key = (
            validation_metrics["span_f1"],
            validation_metrics["span_precision"],
            -validation_metrics["benign_document_false_positive_rate"],
            validation_metrics["strict_attack_document_recall"],
        )

        history.append({
            "epoch": epoch,
            "training_loss": round(mean_loss, 6),
            "selected_threshold": threshold,
            "validation": validation_metrics,
        })

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"loss={mean_loss:.4f} | "
            f"validation span F1={validation_metrics['span_f1']:.4f} | "
            f"precision={validation_metrics['span_precision']:.4f} | "
            f"benign FPR={validation_metrics['benign_document_false_positive_rate']:.4f} | "
            f"strict attack recall={validation_metrics['strict_attack_document_recall']:.4f} | "
            f"threshold={threshold:.2f}",
            flush=True,
        )

        if best_key is None or current_key > best_key:
            best_key = current_key
            best_metrics = validation_metrics
            best_threshold = threshold
            best_epoch = epoch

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
        raise RuntimeError("Training did not produce a valid checkpoint.")

    model.load_state_dict(best_state)
    model.to(DEVICE)
    model.eval()

    return model, best_threshold, best_metrics, best_epoch, history


def main() -> int:
    initialize()

    print("\n========== POLYSHIELD ENGLISH-ONLY TRAINING ==========")
    print("Dataset directory:", DATA_DIR)
    print("New checkpoint:", MODEL_PATH)
    print("New report:", REPORT_PATH)
    print("Device:", DEVICE)
    print("No multilingual dataset will be loaded.")

    train_records = load_split("train")
    validation_records = load_split("validation")
    test_records = load_split("test")

    dataset_audit = validate_inputs(
        train_records,
        validation_records,
        test_records,
    )

    print("\n========== INPUT VALIDATION ==========")
    print(json.dumps(dataset_audit, indent=2))

    tokenizer = shared.AutoTokenizer.from_pretrained(
        ENCODER_ID,
        use_fast=True,
        local_files_only=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError(
            "A fast tokenizer is required for exact character-offset mapping."
        )

    encoder = shared.AutoModel.from_pretrained(
        ENCODER_ID,
        local_files_only=True,
    ).float()

    encoder.requires_grad_(True)

    model = shared.PolyShieldBIOModel(encoder).to(
        device=DEVICE,
        dtype=torch.float32,
    )

    train_examples = shared.prepare_examples(
        train_records,
        tokenizer,
        "English training",
    )
    validation_examples = shared.prepare_examples(
        validation_records,
        tokenizer,
        "English validation",
    )
    test_examples = shared.prepare_examples(
        test_records,
        tokenizer,
        "English held-out test",
    )

    model, threshold, validation_metrics, best_epoch, history = train_model(
        model,
        train_examples,
        validation_examples,
        tokenizer,
    )

    # The held-out test is evaluated only after training and threshold selection.
    test_predictions = shared.batch_predict(
        test_examples,
        model,
        tokenizer.pad_token_id,
    )

    test_metrics = evaluate(
        test_examples,
        test_predictions,
        threshold,
        iou_threshold=0.50,
    )

    exact_test_metrics = evaluate(
        test_examples,
        test_predictions,
        threshold,
        iou_threshold=1.0,
    )

    checkpoint = {
        "architecture": "polyshield_balanced_bio_span_detector",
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
        "decoder": DECODER_NAME,
        "state_dict": {
            key: value.detach().cpu().float()
            for key, value in model.state_dict().items()
        },
        "experiment_scope": "English-only",
        "research_status": "synthetic_development_pilot",
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, MODEL_PATH)

    report = {
        "experiment": "polyshield_english_only_bio_span_detector",
        "status": "completed",
        "research_status": "synthetic_development_pilot_not_human_adjudicated",
        "language_scope": ["en"],
        "script_scope": ["Latn"],
        "dataset_directory": str(DATA_DIR),
        "dataset_audit": dataset_audit,
        "architecture": {
            "encoder": ENCODER_ID,
            "encoder_fine_tuned": True,
            "task_specific_head": "fresh PolyShield three-class BIO head",
            "head_initialization": "fresh_random",
            "external_inference_api": False,
            "decoder": DECODER_NAME,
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
            "device": str(DEVICE),
            "seed": 42,
            "class_weighting": "normalized_square_root_inverse_frequency_capped_at_3",
            "label_smoothing": 0.02,
        },
        "dataset_counts": {
            "train": {
                "total": len(train_examples),
                "malicious": sum(bool(item["gold_spans"]) for item in train_examples),
                "benign": sum(not bool(item["gold_spans"]) for item in train_examples),
            },
            "validation": {
                "total": len(validation_examples),
                "malicious": sum(bool(item["gold_spans"]) for item in validation_examples),
                "benign": sum(not bool(item["gold_spans"]) for item in validation_examples),
            },
            "test": {
                "total": len(test_examples),
                "malicious": sum(bool(item["gold_spans"]) for item in test_examples),
                "benign": sum(not bool(item["gold_spans"]) for item in test_examples),
            },
        },
        "selected_threshold": threshold,
        "threshold_selection": "validation_only",
        "best_epoch": best_epoch,
        "validation_metrics_iou_0_50": validation_metrics,
        "held_out_test_metrics_iou_0_50": test_metrics,
        "held_out_test_metrics_exact_match": exact_test_metrics,
        "epoch_history": history,
        "model_path": str(MODEL_PATH),
        "limitations": [
            "All records are synthetic English development examples.",
            "All annotations are unadjudicated and require independent review.",
            "The held-out test has only seven malicious scenarios and seven benign documents.",
            "The seven attack families are represented in all splits; this is not unseen-family evaluation.",
            "Results do not establish real-world generalization.",
        ],
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Verify that the normal PolyShield detector can load the new checkpoint.
    detector = PolyShieldBIOSpanDetector(
        checkpoint_path=MODEL_PATH,
        device="cpu",
        threshold=threshold,
        local_files_only=True,
    )

    smoke_result = detector.predict(
        test_records[0]["text"],
        language="en",
    )

    report["checkpoint_load_test"] = {
        "passed": True,
        "architecture": detector.architecture,
        "threshold": detector.threshold,
        "smoke_test_document_label": smoke_result.document_label,
        "smoke_test_span_count": len(smoke_result.spans),
    }

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== ENGLISH VALIDATION RESULTS ==========")
    print(json.dumps(validation_metrics, ensure_ascii=False, indent=2))

    print("\n========== ENGLISH HELD-OUT TEST RESULTS ==========")
    print(json.dumps(test_metrics, ensure_ascii=False, indent=2))

    print("\n========== EXACT-SPAN TEST RESULTS ==========")
    print(json.dumps(exact_test_metrics, ensure_ascii=False, indent=2))

    print("\n========== CHECKPOINT LOAD TEST ==========")
    print(json.dumps(report["checkpoint_load_test"], indent=2))

    print("\nCheckpoint:", MODEL_PATH)
    print("Experiment report:", REPORT_PATH)
    print("\nEnglish-only training and checkpoint verification completed.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
