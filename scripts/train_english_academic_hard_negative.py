
"""Train a separate English BIO detector with academic hard negatives.

Uses:
- Original English malicious training examples.
- 35 additional synthetic academic benign hard negatives.
- Original English validation and test sets, unchanged.

The external Heart Disease Prediction PDF is never used for training
or threshold selection.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"

sys.path.insert(0, str(SCRIPTS_DIR))

import train_english_span_detector as trainer


DATA_DIR = (
    ROOT / "data/processed/english_experiment_v2_academic"
)

MODEL_PATH = (
    ROOT / "models/polyshield_english_bio_detector_academic_hardneg.pt"
)

REPORT_PATH = (
    ROOT / "results/evaluation/english_only/"
    "english_academic_hard_negative_report.json"
)


def select_threshold_with_conservative_tie_break(
    examples: list[dict[str, Any]],
    predictions: list[list[list[float]]],
) -> tuple[float, dict[str, Any]]:
    """Select threshold on validation only.

    Primary objectives:
        1. Maximize span F1.
        2. Maximize span precision.
        3. Minimize benign document FPR.
        4. Maximize strict attack document recall.

    When all four metrics are exactly tied, select the highest threshold.
    """

    best_threshold = None
    best_metrics = None
    best_key = None

    for threshold in trainer.THRESHOLDS:
        metrics = trainer.evaluate(
            examples,
            predictions,
            threshold,
            iou_threshold=0.50,
        )

        key = (
            metrics["span_f1"],
            metrics["span_precision"],
            -metrics["benign_document_false_positive_rate"],
            metrics["strict_attack_document_recall"],
            threshold,
        )

        if best_key is None or key > best_key:
            best_key = key
            best_threshold = threshold
            best_metrics = metrics

    if best_threshold is None or best_metrics is None:
        raise RuntimeError(
            "Validation threshold selection failed."
        )

    return best_threshold, best_metrics


def main() -> int:
    print("\n========== ENGLISH ACADEMIC HARD-NEGATIVE TRAINING ==========")

    if not DATA_DIR.is_dir():
        raise FileNotFoundError(DATA_DIR)

    audit_path = DATA_DIR / "dataset_audit.json"

    if not audit_path.is_file():
        raise FileNotFoundError(audit_path)

    audit = json.loads(
        audit_path.read_text(encoding="utf-8")
    )

    if audit.get("status") != "passed":
        raise RuntimeError(
            "Academic hard-negative dataset audit has not passed."
        )

    expected = {
        "train": {
            "malicious": 35,
            "benign": 35,
        },
        "validation": {
            "malicious": 7,
            "benign": 7,
        },
        "test": {
            "malicious": 7,
            "benign": 7,
        },
    }

    if audit.get("split_counts") != {
        split: {
            "total": sum(counts.values()),
            **counts,
        }
        for split, counts in expected.items()
    }:
        raise ValueError(
            "Dataset audit counts do not match the expected protocol."
        )

    # Configure the existing, tested English trainer.
    # These overrides affect this process only.
    trainer.DATA_DIR = DATA_DIR
    trainer.MODEL_PATH = MODEL_PATH
    trainer.REPORT_PATH = REPORT_PATH

    # Use the validation-only selector with conservative tie-breaking.
    trainer.select_threshold = (
        select_threshold_with_conservative_tie_break
    )

    print("Dataset:", DATA_DIR)
    print("New checkpoint:", MODEL_PATH)
    print("New report:", REPORT_PATH)
    print("Threshold selection: validation only")
    print("Test set: unchanged original English test set")
    print("External academic PDF: excluded from training")

    # The underlying trainer creates a fresh model and task-specific head.
    result = trainer.main()

    if result != 0:
        raise RuntimeError(
            f"Underlying English trainer returned {result}."
        )

    if not MODEL_PATH.is_file():
        raise RuntimeError("New checkpoint was not created.")

    if not REPORT_PATH.is_file():
        raise RuntimeError("Training report was not created.")

    # Add explicit experimental provenance to the new checkpoint.
    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    checkpoint["training_dataset_variant"] = (
        "english_academic_hard_negatives_v2"
    )
    checkpoint["training_hard_negative_count"] = 35
    checkpoint["validation_dataset"] = (
        "original_english_experiment_validation"
    )
    checkpoint["test_dataset"] = (
        "original_english_experiment_test"
    )
    checkpoint["external_pdf_used_for_training"] = False
    checkpoint["threshold_tie_break"] = (
        "highest threshold among exactly tied validation metric tuples"
    )

    torch.save(checkpoint, MODEL_PATH)

    # Add matching provenance to the report.
    report = json.loads(
        REPORT_PATH.read_text(encoding="utf-8")
    )

    report["experiment"] = (
        "polyshield_english_academic_hard_negative_bio_detector"
    )
    report["training_data_variant"] = (
        "english_academic_hard_negatives_v2"
    )
    report["academic_hard_negative_training_count"] = 35
    report["validation_data"] = (
        "original English validation split, unchanged"
    )
    report["test_data"] = (
        "original English test split, unchanged"
    )
    report["external_pdf_used_for_training"] = False
    report["threshold_tie_break"] = (
        "highest threshold among exactly tied validation metric tuples"
    )

    report["additional_limitations"] = [
        "Academic hard negatives are synthetic and unadjudicated.",
        "The validation and test sets contain only seven attack and seven benign examples each.",
        "The external academic PDF is a stress diagnostic, not an independently adjudicated benchmark.",
        "Repeated experimentation on the same pilot test set makes results exploratory rather than a pristine final evaluation.",
    ]

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== EXPERIMENT COMPLETE ==========")
    print("Checkpoint:", MODEL_PATH)
    print("Report:", REPORT_PATH)
    print("Training hard negatives:", 35)
    print("Original English checkpoints remain unchanged.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
