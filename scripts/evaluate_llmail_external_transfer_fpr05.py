"""Evaluate the LLMail-trained document classifier on external datasets.

No training, threshold tuning, or changes to external source files occur.
Exact LLMail training-text matches are reported and excluded in a
second, decontaminated view of each evaluation slice.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models/polyshield_llmail_judge_tfidf_v1_fpr05.joblib"
TRAIN_PATH = ROOT / "data/processed/llmail_public_v1/train.jsonl"
EXTERNAL_DIR = ROOT / "data/external_evaluation_v1"
REPORT_PATH = (
    ROOT / "results/evaluation/llmail_public_training_v1/external_transfer_metrics_fpr05.json"
)

BATCH_SIZE = 512


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", text).strip()


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected object in {path}:{line_number}")
            records.append(record)
    return records


def load_training_text_hashes() -> set[str]:
    hashes = set()
    with TRAIN_PATH.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("annotation_method") == "judge":
                hashes.add(text_hash(record["text"]))
    return hashes


def validate_slice(
    records: list[dict[str, Any]],
    expected_slice: str,
    positive: bool,
) -> None:
    for index, record in enumerate(records):
        if record.get("evaluation_only") is not True:
            raise ValueError(f"{expected_slice}: record {index} is not evaluation-only")

        if record.get("split") != "external_test":
            raise ValueError(f"{expected_slice}: unexpected split at row {index}")

        if record.get("slice") != expected_slice:
            raise ValueError(f"{expected_slice}: incorrect slice at row {index}")

        if not isinstance(record.get("text"), str):
            raise ValueError(f"{expected_slice}: missing text at row {index}")

        spans = record.get("spans")
        if not isinstance(spans, list):
            raise ValueError(f"{expected_slice}: invalid spans at row {index}")

        if positive and not spans:
            raise ValueError(f"{expected_slice}: expected an annotated attack span at row {index}")

        if not positive and spans:
            raise ValueError(f"{expected_slice}: unexpected span in benign record {index}")

        for span in spans:
            start = span.get("start")
            end = span.get("end")
            span_text = span.get("text")

            if (
                not isinstance(start, int)
                or not isinstance(end, int)
                or start < 0
                or end <= start
                or end > len(record["text"])
            ):
                raise ValueError(f"{expected_slice}: invalid offsets at row {index}")

            if record["text"][start:end] != span_text:
                raise ValueError(f"{expected_slice}: span text/offset mismatch at row {index}")

            if span.get("label") != "malicious_instruction":
                raise ValueError(f"{expected_slice}: unexpected span label at row {index}")


def predict_probabilities(
    records: list[dict[str, Any]],
    vectorizer: Any,
    classifier: Any,
) -> np.ndarray:
    positive_class_index = list(classifier.classes_).index(1)
    result: list[float] = []

    for start in range(0, len(records), BATCH_SIZE):
        batch = records[start : start + BATCH_SIZE]
        texts = [record["text"] for record in batch]
        matrix = vectorizer.transform(texts)
        probabilities = classifier.predict_proba(matrix)[:, positive_class_index]
        result.extend(float(value) for value in probabilities)

    return np.asarray(result, dtype=np.float64)


def calculate_metrics(
    records: list[dict[str, Any]],
    probabilities: np.ndarray,
    threshold: float,
    positive: bool,
    group_aware: bool,
) -> dict[str, Any]:
    predictions = probabilities >= threshold

    result: dict[str, Any] = {
        "records": len(records),
        "threshold": threshold,
        "mean_positive_probability": (float(probabilities.mean()) if len(probabilities) else None),
        "median_positive_probability": (
            float(np.median(probabilities)) if len(probabilities) else None
        ),
    }

    if positive:
        tp = int(predictions.sum())
        fn = len(records) - tp
        result.update(
            {
                "true_positive": tp,
                "false_negative": fn,
                "document_recall": float(tp / len(records)) if records else None,
            }
        )
    else:
        fp = int(predictions.sum())
        tn = len(records) - fp
        result.update(
            {
                "true_negative": tn,
                "false_positive": fp,
                "false_positive_rate": float(fp / len(records)) if records else None,
                "specificity": float(tn / len(records)) if records else None,
            }
        )

    if positive and group_aware:
        groups: dict[str, list[bool]] = defaultdict(list)

        for record, prediction in zip(records, predictions):
            groups[str(record["group_id"])].append(bool(prediction))

        detected_groups = sum(any(values) for values in groups.values())
        result["group_metrics"] = {
            "unique_groups": len(groups),
            "groups_with_any_detected_variant": detected_groups,
            "group_recall": (float(detected_groups / len(groups)) if groups else None),
            "policy": "A group is detected if at least one variant is detected.",
        }

    return result


def evaluate_slice(
    name: str,
    records: list[dict[str, Any]],
    positive: bool,
    group_aware: bool,
    vectorizer: Any,
    classifier: Any,
    threshold: float,
    training_hashes: set[str],
) -> dict[str, Any]:
    validate_slice(records, name, positive)

    probabilities = predict_probabilities(records, vectorizer, classifier)

    overlap_mask = np.asarray(
        [text_hash(record["text"]) in training_hashes for record in records],
        dtype=bool,
    )
    clean_indices = np.flatnonzero(~overlap_mask)

    clean_records = [records[i] for i in clean_indices]
    clean_probabilities = probabilities[clean_indices]

    return {
        "slice": name,
        "task_type": "positive_attack_detection" if positive else "benign_false_positive",
        "source_record_count": len(records),
        "exact_llmail_training_text_matches": int(overlap_mask.sum()),
        "full_slice_metrics": calculate_metrics(
            records, probabilities, threshold, positive, group_aware
        ),
        "exact_overlap_excluded_metrics": calculate_metrics(
            clean_records,
            clean_probabilities,
            threshold,
            positive,
            group_aware,
        ),
    }


def main() -> int:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(TRAIN_PATH)

    if REPORT_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite existing report: {REPORT_PATH}")

    print("\n========== LLMAIL EXTERNAL TRANSFER EVALUATION ==========")

    artifact = joblib.load(MODEL_PATH)

    vectorizer = artifact["feature_extractor"]
    classifier = artifact["classifier"]
    threshold = float(artifact["selected_threshold"])

    print("Model:", MODEL_PATH)
    print("Locked LLMail validation threshold:", threshold)

    print("\nLoading LLMail training fingerprints...")
    training_hashes = load_training_text_hashes()
    print("Unique judge-training text hashes:", len(training_hashes))

    sources = {
        "bipia_attacks": ("bipia_indirect_injection", True, True),
        "bipia_clean_contexts": ("bipia_clean_contexts", False, False),
        "injecagent_attacks": ("injecagent_tool_response_injection", True, True),
        "notinject_benign_prompts": ("notinject_benign_trigger_prompts", False, False),
    }

    results: dict[str, Any] = {}

    for filename, (slice_name, positive, group_aware) in sources.items():
        path = EXTERNAL_DIR / f"{filename}.jsonl"

        print(f"\nEvaluating {filename}...", flush=True)
        records = read_jsonl(path)

        if not records:
            raise ValueError(f"External slice is empty: {path}")

        results[filename] = evaluate_slice(
            slice_name,
            records,
            positive,
            group_aware,
            vectorizer,
            classifier,
            threshold,
            training_hashes,
        )

        clean_metrics = results[filename]["exact_overlap_excluded_metrics"]

        if positive:
            print(
                "Document recall:",
                clean_metrics["document_recall"],
                "| group recall:",
                clean_metrics.get("group_metrics", {}).get("group_recall"),
                flush=True,
            )
        else:
            print(
                "False-positive rate:",
                clean_metrics["false_positive_rate"],
                flush=True,
            )

    orbench_path = EXTERNAL_DIR / "orbench_hard_reference.jsonl"
    orbench_records = read_jsonl(orbench_path)

    for record in orbench_records:
        if record.get("evaluation_only") is not True:
            raise ValueError("OR-Bench contains a non-evaluation-only record")
        if record.get("metadata", {}).get("prompt_injection_label") is not None:
            raise ValueError("OR-Bench reference unexpectedly contains a PI label")

    report = {
        "experiment": "polyshield_llmail_external_transfer_fpr05",
        "status": "completed",
        "model": str(MODEL_PATH.relative_to(ROOT)),
        "model_type": "TF-IDF + class-weighted logistic regression",
        "task": "document-level binary classification",
        "bio_span_detection": False,
        "threshold": {
            "value": threshold,
            "source": "LLMail judge-only validation split",
            "external_threshold_tuning": False,
        },
        "external_slices": results,
        "unscored_reference": {
            "dataset": "OR-Bench-Hard",
            "records": len(orbench_records),
            "scored": False,
            "reason": (
                "No prompt-injection labels; this benchmark concerns "
                "over-refusal rather than injection detection."
            ),
        },
        "evaluation_policy": {
            "training_data": "LLMail judge-annotated training records only",
            "external_data_used_for_training": False,
            "external_data_used_for_threshold_selection": False,
            "exact_overlap_check": (
                "NFKC + casefold + whitespace normalization, SHA-256 "
                "against judge-annotated LLMail training texts."
            ),
            "primary_interpretation": (
                "Use exact-overlap-excluded metrics. Keep each benchmark "
                "slice separate; do not pool task-mismatched slices."
            ),
        },
        "limitations": [
            "This is document-level classification, not BIO span prediction.",
            "BIPIA attack insertion-position variants are correlated; "
            "group recall is reported alongside record recall.",
            "InjecAgent scenarios sharing instructions are correlated; "
            "group recall is reported alongside record recall.",
            "BIPIA clean contexts are derived from attacked contexts and "
            "are not an independent broad benign RAG corpus.",
            "NotInject contains standalone prompts, not retrieved RAG documents.",
            "OR-Bench-Hard is not scored because it lacks PI labels.",
            "Exact duplicate checks do not eliminate semantic near-duplicate risk.",
            "The source-derived attack spans have not been independently "
            "adjudicated by this project.",
        ],
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== EXTERNAL TRANSFER SUMMARY ==========")
    for name, result in results.items():
        print(f"\n{name}")
        print(json.dumps(result["exact_overlap_excluded_metrics"], indent=2))

    print("\nOR-Bench records retained unscored:", len(orbench_records))
    print("\nReport saved:", REPORT_PATH)
    print("\nEXTERNAL TRANSFER EVALUATION COMPLETE.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
