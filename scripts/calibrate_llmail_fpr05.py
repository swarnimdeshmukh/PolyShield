from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/llmail_public_v1"
SOURCE_MODEL = ROOT / "models/polyshield_llmail_judge_tfidf_v1.joblib"

OUTPUT_MODEL = ROOT / "models/polyshield_llmail_judge_tfidf_v1_fpr05.joblib"
OUTPUT_REPORT = (
    ROOT / "results/evaluation/llmail_public_training_v1/fpr05_threshold_calibration.json"
)

TARGET_FPR = 0.05


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_judge_validation(audit: dict) -> list[dict]:
    path = DATA / "validation.jsonl"

    if sha256_file(path) != audit["splits"]["validation"]["sha256"]:
        raise ValueError("Validation split SHA-256 mismatch.")

    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["annotation_method"] == "judge":
                records.append(r)

    return records


def metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = (p >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    return {
        "threshold": float(threshold),
        "records": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "false_positive_rate": float(fp / (tn + fp)) if tn + fp else 0.0,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def main() -> None:
    if OUTPUT_MODEL.exists() or OUTPUT_REPORT.exists():
        raise FileExistsError(
            "FPR-5% calibration artifacts already exist. Refusing to overwrite them."
        )

    audit = json.loads((DATA / "dataset_audit.json").read_text())
    if audit.get("status") != "passed":
        raise ValueError("Dataset audit did not pass.")

    artifact = joblib.load(SOURCE_MODEL)
    vectorizer = artifact["feature_extractor"]
    classifier = artifact["classifier"]

    records = load_judge_validation(audit)
    texts = [r["text"] for r in records]
    y = np.asarray([int(r["label"]) for r in records], dtype=np.int32)

    X = vectorizer.transform(texts)
    positive_index = list(classifier.classes_).index(1)
    probabilities = classifier.predict_proba(X)[:, positive_index]

    negative_probabilities = probabilities[y == 0]
    allowed_false_positives = math.floor(TARGET_FPR * len(negative_probabilities))

    candidates = np.sort(np.unique(probabilities))
    selected_threshold = None

    for candidate in candidates:
        fp = int(np.sum(negative_probabilities >= candidate))
        if fp <= allowed_false_positives:
            selected_threshold = float(candidate)
            break

    if selected_threshold is None:
        selected_threshold = float(np.nextafter(probabilities.max(), np.inf))

    old_threshold = float(artifact["selected_threshold"])

    selected_metrics = metrics(y, probabilities, selected_threshold)
    previous_metrics = metrics(y, probabilities, old_threshold)
    default_metrics = metrics(y, probabilities, 0.5)

    if selected_metrics["false_positive_rate"] > TARGET_FPR:
        raise RuntimeError("Selected validation threshold exceeds FPR target.")

    calibrated_artifact = dict(artifact)
    calibrated_artifact["selected_threshold"] = selected_threshold
    calibrated_artifact["threshold_calibration"] = {
        "method": "maximum recall subject to validation FPR <= 0.05",
        "target_validation_fpr": TARGET_FPR,
        "validation_split": "judge-annotated records only",
        "validation_split_sha256": audit["splits"]["validation"]["sha256"],
    }

    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(calibrated_artifact, OUTPUT_MODEL, compress=3)

    report = {
        "experiment": "polyshield_llmail_fpr05_threshold_calibration_v1",
        "status": "completed",
        "calibration_data": "LLMail judge-only validation split",
        "validation_records": len(records),
        "validation_class_counts": {
            "benign": int((y == 0).sum()),
            "malicious": int((y == 1).sum()),
        },
        "source_model": str(SOURCE_MODEL.relative_to(ROOT)),
        "calibrated_model": str(OUTPUT_MODEL.relative_to(ROOT)),
        "target_validation_fpr": TARGET_FPR,
        "allowed_validation_false_positives": allowed_false_positives,
        "previous_f1_threshold_validation_metrics": previous_metrics,
        "fixed_0_5_threshold_validation_metrics": default_metrics,
        "selected_fpr_constrained_validation_metrics": selected_metrics,
        "integrity": {
            "validation_hash_verified": True,
            "test_split_read": False,
            "external_sets_read": False,
            "source_model_modified": False,
            "external_threshold_tuning": False,
        },
        "limitations": [
            "The FPR constraint applies to the LLMail judge validation distribution.",
            "It does not guarantee the same FPR on external datasets.",
            "LLMail provides document-level labels, not BIO span annotations.",
        ],
    }

    OUTPUT_REPORT.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n========== FPR-CONSTRAINED CALIBRATION ==========")
    print("Previous validation threshold:")
    print(json.dumps(previous_metrics, indent=2))
    print("\nFixed 0.5 validation threshold:")
    print(json.dumps(default_metrics, indent=2))
    print("\nSelected threshold:")
    print(json.dumps(selected_metrics, indent=2))
    print("\nCalibrated model:", OUTPUT_MODEL)
    print("Calibration report:", OUTPUT_REPORT)


if __name__ == "__main__":
    main()
