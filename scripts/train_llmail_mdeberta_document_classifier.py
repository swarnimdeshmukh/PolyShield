from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/llmail_public_v1"
MODEL_PATH = ROOT / "models/polyshield_llmail_mdeberta_docclf_v1.pt"
REPORT_PATH = ROOT / "results/evaluation/llmail_public_training_v1/mdeberta_docclf_v1.json"

ENCODER_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
SEED = 42
MAX_LENGTH = 256
BATCH_SIZE = 4
EPOCHS = 2
TARGET_VALIDATION_FPR = 0.05


class DocumentClassifier(nn.Module):
    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(int(encoder.config.hidden_size), 2)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        output = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        features = output.last_hidden_state[:, 0, :].float()
        return self.classifier(self.dropout(features))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_split(name: str, audit: dict[str, Any]) -> list[dict[str, Any]]:
    path = DATA / f"{name}.jsonl"

    if sha256_file(path) != audit["splits"][name]["sha256"]:
        raise ValueError(f"{name} split SHA-256 mismatch.")

    records = []
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            record = json.loads(line)

            if record.get("language") != "en":
                raise ValueError(f"Non-English record: {name}:{line_number}")

            if record.get("annotation_method") == "judge":
                if not isinstance(record.get("text"), str):
                    raise ValueError(f"Invalid text: {name}:{line_number}")
                if int(record["label"]) not in (0, 1):
                    raise ValueError(f"Invalid label: {name}:{line_number}")
                records.append(record)

    return records


def tokenize(
    records: list[dict[str, Any]],
    tokenizer: Any,
    name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    print(f"Tokenizing {name}: {len(records):,} documents", flush=True)

    encoded = tokenizer(
        [r["text"] for r in records],
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )

    return (
        encoded["input_ids"],
        encoded["attention_mask"],
        torch.tensor([int(r["label"]) for r in records], dtype=torch.long),
    )


def predict(
    model: nn.Module,
    data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    ids, masks, labels = data
    predictions = []

    model.eval()
    with torch.inference_mode():
        for start in range(0, len(labels), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(labels))

            logits = model(
                ids[start:end].to(device),
                masks[start:end].to(device),
            )
            probabilities = torch.softmax(logits.float(), dim=-1)[:, 1]
            predictions.extend(probabilities.cpu().numpy().tolist())

    return labels.numpy(), np.asarray(predictions, dtype=np.float64)


def select_fpr_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> float:
    negative_probabilities = probabilities[labels == 0]
    allowed_fp = math.floor(TARGET_VALIDATION_FPR * len(negative_probabilities))

    for threshold in np.unique(probabilities):
        fp = int(np.sum(negative_probabilities >= threshold))
        if fp <= allowed_fp:
            return float(threshold)

    return float(np.nextafter(probabilities.max(), np.inf))


def metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()

    return {
        "threshold": float(threshold),
        "records": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "pr_auc_average_precision": float(average_precision_score(labels, probabilities)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def main() -> None:
    if MODEL_PATH.exists() or REPORT_PATH.exists():
        raise FileExistsError("Refusing to overwrite existing transformer experiment artifacts.")

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; this run requires the benchmarked MPS device.")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(6)

    device = torch.device("mps")
    started = time.time()

    print("\n========== LLMAIL mDeBERTa TRAINING ==========", flush=True)
    print("Device:", device)
    print("Encoder:", ENCODER_ID)
    print("Epochs:", EPOCHS, "| Batch:", BATCH_SIZE, "| Max tokens:", MAX_LENGTH)

    audit = json.loads((DATA / "dataset_audit.json").read_text())
    if audit.get("status") != "passed":
        raise ValueError("LLMail source audit failed.")

    train_records = load_split("train", audit)
    validation_records = load_split("validation", audit)

    train_labels = Counter(int(r["label"]) for r in train_records)
    if not train_labels[0] or not train_labels[1]:
        raise ValueError("Training split must contain both classes.")

    # Use every judge-annotated benign record and sample the same
    # number of malicious records. Sampling is training-only.
    benign = [r for r in train_records if int(r["label"]) == 0]
    malicious = [r for r in train_records if int(r["label"]) == 1]

    rng = np.random.default_rng(SEED)
    selected_indices = rng.choice(len(malicious), size=len(benign), replace=False)
    selected_malicious = [malicious[int(i)] for i in selected_indices]

    sampled_train = benign + selected_malicious
    random.Random(SEED).shuffle(sampled_train)

    print("\nTraining sample:", Counter(int(r["label"]) for r in sampled_train))
    print("Validation:", Counter(int(r["label"]) for r in validation_records))
    print("Full train source:", dict(train_labels))
    print(
        "Malicious training records omitted by sampling:", len(malicious) - len(selected_malicious)
    )

    tokenizer = AutoTokenizer.from_pretrained(ENCODER_ID, use_fast=True, local_files_only=True)
    if not tokenizer.is_fast:
        raise RuntimeError("Fast tokenizer is required.")

    train_data = tokenize(sampled_train, tokenizer, "balanced training sample")
    validation_data = tokenize(validation_records, tokenizer, "judge validation")

    print("\nLoading encoder in float32...", flush=True)
    encoder = AutoModel.from_pretrained(ENCODER_ID, local_files_only=True).float()

    model = DocumentClassifier(encoder).float().to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": 1e-5},
            {"params": model.classifier.parameters(), "lr": 3e-4},
        ],
        weight_decay=0.01,
    )
    criterion = nn.CrossEntropyLoss()

    best_ap = -1.0
    best_state = None
    history = []

    train_ids, train_masks, train_y = train_data
    number_of_records = len(train_y)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        permutation = torch.randperm(number_of_records)
        total_loss = 0.0
        steps = 0
        epoch_start = time.time()

        for start in range(0, number_of_records, BATCH_SIZE):
            indices = permutation[start : start + BATCH_SIZE]

            input_ids = train_ids[indices].to(device)
            attention_mask = train_masks[indices].to(device)
            labels = train_y[indices].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids, attention_mask)
            loss = criterion(logits.float(), labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += float(loss.item())
            steps += 1

            if steps % 250 == 0:
                print(
                    f"Epoch {epoch}/{EPOCHS}: {steps} steps, loss={total_loss / steps:.4f}",
                    flush=True,
                )

        if device.type == "mps":
            torch.mps.synchronize()

        validation_y, validation_probabilities = predict(model, validation_data, device)
        val_ap = float(average_precision_score(validation_y, validation_probabilities))
        val_auc = float(roc_auc_score(validation_y, validation_probabilities))

        epoch_result = {
            "epoch": epoch,
            "mean_training_loss": total_loss / steps,
            "validation_pr_auc": val_ap,
            "validation_roc_auc": val_auc,
            "elapsed_minutes": round((time.time() - epoch_start) / 60, 2),
        }
        history.append(epoch_result)

        print("\nEpoch result:", json.dumps(epoch_result), flush=True)

        if val_ap > best_ap:
            best_ap = val_ap
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("No valid model state was produced.")

    model.load_state_dict(best_state)
    model.to(device)
    model.eval()

    validation_y, validation_probabilities = predict(model, validation_data, device)
    threshold = select_fpr_threshold(validation_y, validation_probabilities)

    validation_metrics = {
        "fpr_constrained": metrics(validation_y, validation_probabilities, threshold),
        "fixed_0_5": metrics(validation_y, validation_probabilities, 0.5),
    }

    # Test is loaded only after training and threshold selection.
    test_records = load_split("test", audit)
    test_data = tokenize(test_records, tokenizer, "judge held-out test")
    test_y, test_probabilities = predict(model, test_data, device)

    test_metrics = {
        "fpr_constrained_threshold": metrics(test_y, test_probabilities, threshold),
        "fixed_0_5": metrics(test_y, test_probabilities, 0.5),
    }

    checkpoint = {
        "architecture": "polyshield_llmail_mdeberta_binary_document_classifier",
        "encoder_id": ENCODER_ID,
        "max_length": MAX_LENGTH,
        "dropout": 0.2,
        "labels": {"0": "benign", "1": "malicious"},
        "selected_threshold": threshold,
        "threshold_policy": "maximum recall subject to judge validation FPR <= 0.05",
        "state_dict": best_state,
        "training_seed": SEED,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, MODEL_PATH)

    report = {
        "experiment": "polyshield_llmail_mdeberta_binary_document_classifier_v1",
        "status": "completed",
        "research_status": "public_dataset_transformer_document_classification",
        "task": "document_level_binary_classification",
        "bio_span_detection": False,
        "encoder": ENCODER_ID,
        "encoder_fine_tuned": True,
        "training_data": {
            "source": audit["source_dataset"],
            "annotation_method": "judge only",
            "source_license": audit["source_license"],
            "source_sha256": audit["source_file_sha256"],
            "original_train_split_sha256": audit["splits"]["train"]["sha256"],
            "balanced_training_sample": {
                "benign": len(benign),
                "malicious": len(selected_malicious),
                "total": len(sampled_train),
            },
            "all_benign_training_records_used": True,
            "malicious_records_sampled_randomly": True,
            "random_seed": SEED,
        },
        "validation": {
            "split_sha256": audit["splits"]["validation"]["sha256"],
            "records": len(validation_records),
            "threshold_policy": "maximum recall subject to validation FPR <= 0.05",
            "selected_threshold": threshold,
            "metrics": validation_metrics,
        },
        "test": {
            "split_sha256": audit["splits"]["test"]["sha256"],
            "records": len(test_records),
            "metrics": test_metrics,
        },
        "training_configuration": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "max_length": MAX_LENGTH,
            "encoder_learning_rate": 1e-5,
            "head_learning_rate": 3e-4,
            "weight_decay": 0.01,
            "gradient_clip": 1.0,
            "device": str(device),
            "dtype": "float32",
        },
        "epoch_history": history,
        "runtime_minutes": round((time.time() - started) / 60, 2),
        "limitations": [
            "Document-level labels; no BIO token or character span supervision.",
            "The primary label source is LLM-judge assessment, not independent human adjudication.",
            "Training uses a balanced sample, not every malicious training record.",
            "Maximum sequence length is 256 tokens; later document content may be truncated.",
            "LLMail challenge submissions are not verified production email incidents.",
            "Validation threshold performance does not guarantee external benchmark specificity.",
            "This classifier is separate from the PolyShield BIO mitigation pipeline.",
        ],
        "artifacts": {
            "checkpoint": str(MODEL_PATH.relative_to(ROOT)),
            "report": str(REPORT_PATH.relative_to(ROOT)),
        },
    }

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== TRANSFORMER TRAINING COMPLETE ==========")
    print("Validation:", json.dumps(validation_metrics, indent=2))
    print("Test:", json.dumps(test_metrics, indent=2))
    print("Checkpoint:", MODEL_PATH)
    print("Report:", REPORT_PATH)
    print("Runtime minutes:", report["runtime_minutes"])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
