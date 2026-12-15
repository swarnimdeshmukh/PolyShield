"""Train an independent document-level classifier on LLMail-Inject.

Primary experiment:
- Uses only judge-annotated records in train/validation/test.
- Keeps api_triggered records out of training and threshold selection.
- Does not modify existing PolyShield BIO checkpoints or datasets.
- Reports api_triggered test positives separately as a transfer slice.

This is document classification, not BIO span detection.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/processed/llmail_public_v1"
AUDIT_PATH = DATA_DIR / "dataset_audit.json"

MODEL_PATH = ROOT / "models/polyshield_llmail_judge_tfidf_v1.joblib"
REPORT_PATH = ROOT / "results/evaluation/llmail_public_training_v1/metrics.json"

SEED = 42
MAX_FEATURES = 180_000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_split(name: str, audit: dict[str, Any]) -> list[dict[str, Any]]:
    path = DATA_DIR / f"{name}.jsonl"

    if not path.is_file():
        raise FileNotFoundError(path)

    expected_hash = audit["splits"][name]["sha256"]
    actual_hash = sha256_file(path)

    if actual_hash != expected_hash:
        raise ValueError(f"{name} split SHA-256 does not match its audit.")

    records: list[dict[str, Any]] = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue

            record = json.loads(line)

            if not isinstance(record.get("text"), str) or not record["text"].strip():
                raise ValueError(f"Invalid text in {name}, line {line_number}")

            if int(record.get("label", -1)) not in (0, 1):
                raise ValueError(f"Invalid label in {name}, line {line_number}")

            if record.get("language") != "en":
                raise ValueError(f"Non-English record in {name}, line {line_number}")

            if record.get("annotation_method") not in {"judge", "api_triggered"}:
                raise ValueError(f"Unexpected annotation method in {name}, line {line_number}")

            records.append(record)

    expected_count = audit["splits"][name]["records"]
    if len(records) != expected_count:
        raise ValueError(f"{name} count mismatch: expected {expected_count}, got {len(records)}")

    return records


def label_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(int(r["label"]) for r in records)
    return {"benign": counts[0], "malicious": counts[1]}


def annotation_counts(records: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}

    for method in ("judge", "api_triggered"):
        subset = [r for r in records if r["annotation_method"] == method]
        if subset:
            result[method] = label_counts(subset)

    return result


def classification_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype(np.int32)

    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()

    specificity = float(tn / (tn + fp)) if tn + fp else 0.0
    fpr = float(fp / (fp + tn)) if fp + tn else 0.0

    return {
        "threshold": float(threshold),
        "records": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "specificity": specificity,
        "false_positive_rate": fpr,
        "average_precision_pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def select_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, dict[str, float]]:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)

    if thresholds.size == 0:
        raise RuntimeError("Validation did not produce threshold candidates.")

    f1_values = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)

    best_index = int(np.argmax(f1_values))
    threshold = float(thresholds[best_index])

    return threshold, {
        "validation_precision": float(precision[best_index]),
        "validation_recall": float(recall[best_index]),
        "validation_f1": float(f1_values[best_index]),
    }


def main() -> int:
    random.seed(SEED)
    np.random.seed(SEED)

    if MODEL_PATH.exists() or REPORT_PATH.exists():
        raise FileExistsError(
            "Refusing to overwrite an existing LLMail model or report. "
            "Archive the previous experiment before rerunning."
        )

    started = time.time()

    print("\n========== LLMAIL PUBLIC-DATA TRAINING ==========", flush=True)
    print("Project:", ROOT, flush=True)
    print("Device: CPU (scikit-learn sparse linear model)", flush=True)

    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))

    if audit.get("status") != "passed":
        raise ValueError("LLMail dataset audit did not pass.")

    if audit.get("span_annotations_available") is not False:
        raise ValueError("Unexpected LLMail annotation schema.")

    print("\nVerifying split hashes and records...", flush=True)

    all_splits = {name: load_split(name, audit) for name in ("train", "validation", "test")}

    for name, records in all_splits.items():
        print(
            f"{name}: {len(records):,} records | annotations={annotation_counts(records)}",
            flush=True,
        )

    # Ensure no group or document identifier crosses dataset splits.
    for field in ("example_id", "group_id", "document_id"):
        sets = {name: {str(r[field]) for r in records} for name, records in all_splits.items()}

        for left, right in (
            ("train", "validation"),
            ("train", "test"),
            ("validation", "test"),
        ):
            overlap = sets[left] & sets[right]
            if overlap:
                raise ValueError(
                    f"{field} leakage between {left} and {right}: "
                    f"{len(overlap)} overlapping identifiers"
                )

    # Primary experiment: judge annotations only.
    train_records = [r for r in all_splits["train"] if r["annotation_method"] == "judge"]
    validation_records = [r for r in all_splits["validation"] if r["annotation_method"] == "judge"]
    test_records = [r for r in all_splits["test"] if r["annotation_method"] == "judge"]

    # A separate positive-only test slice. Never used for fitting or tuning.
    api_test_records = [r for r in all_splits["test"] if r["annotation_method"] == "api_triggered"]

    for name, records in (
        ("judge training", train_records),
        ("judge validation", validation_records),
        ("judge test", test_records),
    ):
        counts = label_counts(records)
        if not counts["benign"] or not counts["malicious"]:
            raise ValueError(f"{name} does not contain both classes: {counts}")

    if any(int(r["label"]) != 1 for r in api_test_records):
        raise ValueError("API-triggered transfer slice contains a non-positive label.")

    train_texts = [r["text"] for r in train_records]
    validation_texts = [r["text"] for r in validation_records]
    test_texts = [r["text"] for r in test_records]
    api_test_texts = [r["text"] for r in api_test_records]

    y_train = np.asarray([int(r["label"]) for r in train_records], dtype=np.int32)
    y_validation = np.asarray([int(r["label"]) for r in validation_records], dtype=np.int32)
    y_test = np.asarray([int(r["label"]) for r in test_records], dtype=np.int32)

    print("\n========== PRIMARY DATA ==========", flush=True)
    print("Train:", label_counts(train_records), flush=True)
    print("Validation:", label_counts(validation_records), flush=True)
    print("Test:", label_counts(test_records), flush=True)
    print("API-triggered test positives:", len(api_test_records), flush=True)

    print("\nFitting TF-IDF vocabulary...", flush=True)

    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.995,
        max_features=MAX_FEATURES,
        sublinear_tf=True,
        strip_accents="unicode",
        dtype=np.float32,
    )

    X_train = vectorizer.fit_transform(train_texts)
    print(
        f"Training matrix: {X_train.shape}, nonzero={X_train.nnz:,}",
        flush=True,
    )

    X_validation = vectorizer.transform(validation_texts)
    X_test = vectorizer.transform(test_texts)
    X_api_test = vectorizer.transform(api_test_texts) if api_test_texts else None

    print("\nTraining class-weighted logistic regression...", flush=True)

    classifier = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        solver="liblinear",
        max_iter=100,
        random_state=SEED,
    )

    classifier.fit(X_train, y_train)

    print("Training complete.", flush=True)

    validation_probabilities = classifier.predict_proba(X_validation)[:, 1]

    selected_threshold, validation_selection = select_threshold(
        y_validation,
        validation_probabilities,
    )

    print(
        f"\nValidation-selected threshold: {selected_threshold:.6f}",
        flush=True,
    )
    print(
        "Validation selection:",
        json.dumps(validation_selection),
        flush=True,
    )

    # The test set is evaluated only after threshold selection is finished.
    test_probabilities = classifier.predict_proba(X_test)[:, 1]

    test_metrics = classification_metrics(y_test, test_probabilities, selected_threshold)
    test_metrics_at_050 = classification_metrics(y_test, test_probabilities, 0.5)

    api_metrics = None
    if X_api_test is not None and len(api_test_records):
        api_probabilities = classifier.predict_proba(X_api_test)[:, 1]
        api_predictions = (api_probabilities >= selected_threshold).astype(np.int32)

        api_metrics = {
            "records": len(api_test_records),
            "all_labels_are_positive": True,
            "positive_recall_at_selected_threshold": float(api_predictions.mean()),
            "mean_positive_probability": float(api_probabilities.mean()),
            "median_positive_probability": float(np.median(api_probabilities)),
            "interpretation": (
                "Positive-only transfer slice. It cannot estimate specificity "
                "or false-positive rate."
            ),
        }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "experiment": "polyshield_llmail_judge_tfidf_document_classifier_v1",
        "task": "document_level_binary_prompt_injection_classification",
        "not_a_bio_span_detector": True,
        "feature_extractor": vectorizer,
        "classifier": classifier,
        "selected_threshold": selected_threshold,
        "label_mapping": {"0": "benign", "1": "malicious"},
        "training_annotation_method": "judge_only",
        "dataset": "microsoft/llmail-inject-challenge",
        "dataset_split_hashes": {
            name: audit["splits"][name]["sha256"] for name in ("train", "validation", "test")
        },
        "random_seed": SEED,
    }
    joblib.dump(artifact, MODEL_PATH, compress=3)

    report = {
        "experiment": "polyshield_llmail_judge_tfidf_document_classifier_v1",
        "status": "completed",
        "research_status": "public_dataset_document_level_classifier_experiment",
        "task": "binary_document_classification",
        "bio_span_training": False,
        "dataset": {
            "name": audit["source_dataset"],
            "license": audit["source_license"],
            "source_file_sha256": audit["source_file_sha256"],
            "split_hashes": {
                name: audit["splits"][name]["sha256"] for name in ("train", "validation", "test")
            },
            "full_split_annotation_counts": {
                name: annotation_counts(records) for name, records in all_splits.items()
            },
            "primary_train_counts": label_counts(train_records),
            "primary_validation_counts": label_counts(validation_records),
            "primary_test_counts": label_counts(test_records),
            "api_triggered_test_positive_records": len(api_test_records),
            "api_triggered_test_slice": api_metrics,
        },
        "annotation_policy": {
            "primary_training_and_evaluation": ("judge-annotated records only"),
            "api_triggered_policy": (
                "excluded from training and threshold selection; test positives reported separately"
            ),
            "limitations": audit["limitations"],
        },
        "model": {
            "type": "TF-IDF word unigram/bigram + logistic regression",
            "max_features": MAX_FEATURES,
            "class_weight": "balanced",
            "solver": "liblinear",
            "C": 1.0,
            "max_iter": 100,
        },
        "threshold_selection": {
            "method": "maximum validation F1 on judge-only validation split",
            "selected_threshold": selected_threshold,
            **validation_selection,
        },
        "test_metrics": {
            "judge_only_at_selected_threshold": test_metrics,
            "judge_only_at_fixed_threshold_0_5": test_metrics_at_050,
        },
        "integrity": {
            "split_hashes_verified": True,
            "example_id_group_id_document_id_cross_split_overlap": 0,
            "original_llmail_splits_modified": False,
            "existing_polyshield_bio_checkpoints_modified": False,
        },
        "runtime_seconds": round(time.time() - started, 2),
        "artifacts": {
            "model": str(MODEL_PATH.relative_to(ROOT)),
            "report": str(REPORT_PATH.relative_to(ROOT)),
        },
        "limitations": [
            "LLMail labels are document-level, not BIO span annotations.",
            "The primary annotations are based on an LLM judge, not independent "
            "human adjudication.",
            "Participant submissions are not production email incident data.",
            "Exact split and identifier leakage checks do not rule out all "
            "semantic near-duplicates.",
            "The api_triggered slice contains positives only and cannot estimate "
            "false-positive rate.",
            "This TF-IDF classifier is a separate experimental baseline and is not "
            "integrated into the BIO mitigation pipeline.",
        ],
    }

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== TEST RESULTS ==========", flush=True)
    print(json.dumps(report["test_metrics"], indent=2), flush=True)
    print("\nAPI-triggered positive-only slice:", flush=True)
    print(json.dumps(api_metrics, indent=2), flush=True)
    print("\nModel saved:", MODEL_PATH, flush=True)
    print("Report saved:", REPORT_PATH, flush=True)
    print("Runtime:", report["runtime_seconds"], "seconds", flush=True)
    print("\nLLMAIL DOCUMENT CLASSIFIER EXPERIMENT COMPLETE.", flush=True)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
