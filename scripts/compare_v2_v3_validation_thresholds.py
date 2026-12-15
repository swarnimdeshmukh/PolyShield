
"""Validation-only threshold comparison for PolyShield V2 and V3.

Does not retrain models, modify checkpoints, or access the test split.
Evaluates both checkpoints on the same English validation examples.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import train_english_span_detector as trainer


CHECKPOINTS = {
    "V2_academic_hardneg": (
        ROOT / "models/polyshield_english_bio_detector_academic_hardneg.pt"
    ),
    "V3_attack_recall": (
        ROOT / "models/polyshield_english_bio_detector_attack_recall_v3.pt"
    ),
}

THRESHOLDS = [
    round(value / 100, 2)
    for value in range(20, 96, 5)
]

REPORT_PATH = (
    ROOT
    / "results/evaluation/english_only/"
    / "v2_v3_validation_threshold_comparison.json"
)

EXPECTED_ARCHITECTURE = "polyshield_balanced_bio_span_detector"


def metric_key(metrics: dict[str, Any]) -> tuple[float, ...]:
    """Use the established validation selection objectives."""
    return (
        float(metrics["span_f1"]),
        float(metrics["span_precision"]),
        -float(metrics["benign_document_false_positive_rate"]),
        float(metrics["strict_attack_document_recall"]),
    )


def load_detector(
    checkpoint_path: Path,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load one checkpoint without changing its saved contents."""

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint.get("architecture") != EXPECTED_ARCHITECTURE:
        raise ValueError(
            f"Unexpected architecture in {checkpoint_path.name}"
        )

    encoder_id = checkpoint.get("encoder_id")

    if encoder_id != trainer.ENCODER_ID:
        raise ValueError(
            f"Unexpected encoder in {checkpoint_path.name}: {encoder_id}"
        )

    print(f"\nLoading encoder for {checkpoint_path.name}...", flush=True)

    encoder = trainer.shared.AutoModel.from_pretrained(
        encoder_id,
        local_files_only=True,
    ).float()

    model = trainer.shared.PolyShieldBIOModel(
        encoder
    ).to(
        device="cpu",
        dtype=torch.float32,
    )

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True,
    )

    model.eval()

    return model, checkpoint


def evaluate_checkpoint(
    name: str,
    checkpoint_path: Path,
    examples: list[Any],
    tokenizer: Any,
) -> dict[str, Any]:
    """Evaluate every threshold against the shared validation predictions."""

    print("\n" + "=" * 65)
    print(f"CHECKPOINT: {name}")
    print("=" * 65)

    model, checkpoint = load_detector(checkpoint_path)

    predictions = trainer.shared.batch_predict(
        examples,
        model,
        tokenizer.pad_token_id,
    )

    del model

    curve = []

    print(
        f"\n{'Threshold':>10} "
        f"{'Precision':>11} "
        f"{'Recall':>10} "
        f"{'F1':>10} "
        f"{'Benign FPR':>12} "
        f"{'Attack Recall':>14}"
    )

    print("-" * 75)

    for threshold in THRESHOLDS:
        metrics = trainer.evaluate(
            examples,
            predictions,
            threshold,
            iou_threshold=0.50,
        )

        entry = {
            "threshold": threshold,
            "metrics": metrics,
        }
        curve.append(entry)

        print(
            f"{threshold:>10.2f} "
            f"{metrics['span_precision']:>11.4f} "
            f"{metrics['span_recall']:>10.4f} "
            f"{metrics['span_f1']:>10.4f} "
            f"{metrics['benign_document_false_positive_rate']:>12.4f} "
            f"{metrics['strict_attack_document_recall']:>14.4f}",
            flush=True,
        )

    # Maximize F1, then precision, minimize benign FPR,
    # then maximize strict attack-document recall.
    # Highest threshold breaks exact ties.
    best = max(
        curve,
        key=lambda item: (
            *metric_key(item["metrics"]),
            item["threshold"],
        ),
    )

    result = {
        "checkpoint_name": name,
        "checkpoint_path": str(checkpoint_path),
        "original_threshold": checkpoint.get("selected_threshold"),
        "architecture": checkpoint.get("architecture"),
        "encoder_id": checkpoint.get("encoder_id"),
        "training_dataset_variant": checkpoint.get(
            "training_dataset_variant"
        ),
        "validation_dataset": checkpoint.get(
            "validation_dataset",
            checkpoint.get("validation_test_source"),
        ),
        "best_validation_threshold": best["threshold"],
        "best_validation_metrics": best["metrics"],
        "threshold_curve": curve,
    }

    print("\nSelected validation threshold:", best["threshold"])
    print(
        "Selected validation metrics:",
        json.dumps(best["metrics"], indent=2),
    )

    return result


def main() -> int:
    trainer.initialize()
    torch.set_num_threads(6)

    print("\nPOLYSHIELD V2 vs V3 VALIDATION CALIBRATION")
    print("Dataset: original English validation split only")
    print("Test split: NOT loaded")
    print("External evaluation datasets: NOT loaded")
    print("Training: NOT performed")
    print("Original checkpoints: NOT modified")

    validation_records = trainer.load_split("validation")

    print(
        f"\nValidation examples loaded: {len(validation_records)}",
        flush=True,
    )

    tokenizer = trainer.shared.AutoTokenizer.from_pretrained(
        trainer.ENCODER_ID,
        use_fast=True,
        local_files_only=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError("A fast tokenizer is required.")

    examples = trainer.shared.prepare_examples(
        validation_records,
        tokenizer,
        "Shared English validation comparison",
    )

    results = {}

    for name, checkpoint_path in CHECKPOINTS.items():
        results[name] = evaluate_checkpoint(
            name,
            checkpoint_path,
            examples,
            tokenizer,
        )

    comparison = {
        "experiment": "polyshield_v2_v3_validation_threshold_comparison",
        "status": "completed",
        "data_split": "English validation only",
        "validation_record_count": len(validation_records),
        "thresholds_tested": THRESHOLDS,
        "test_data_used": False,
        "external_evaluation_data_used": False,
        "training_performed": False,
        "original_checkpoints_modified": False,
        "selection_method": (
            "Maximize span F1, then precision, minimize benign document "
            "FPR, then maximize strict attack document recall; "
            "highest threshold breaks exact ties."
        ),
        "results": results,
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(
            comparison,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("FINAL V2 vs V3 VALIDATION COMPARISON")
    print("=" * 65)

    for name, result in results.items():
        metrics = result["best_validation_metrics"]

        print(
            f"\n{name}: "
            f"threshold={result['best_validation_threshold']:.2f}, "
            f"F1={metrics['span_f1']:.4f}, "
            f"precision={metrics['span_precision']:.4f}, "
            f"recall={metrics['span_recall']:.4f}, "
            f"benign FPR="
            f"{metrics['benign_document_false_positive_rate']:.4f}"
        )

    print("\nReport saved:", REPORT_PATH)
    print("Original checkpoints remain unchanged.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
