"""Finalize the completed PolyShield BIPIA BIO fine-tuning experiment.

Evaluation only:
- Does not train or modify either checkpoint.
- Reuses the original experiment's data and evaluation functions.
- Selects thresholds on validation data only.
- Evaluates the held-out internal test split.
"""

import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

import train_bipia_bio_finetuned as experiment


ROOT = Path(__file__).resolve().parents[1]
V4_PATH = ROOT / "models/polyshield_english_bio_detector_diverse_v4.pt"
V2_PATH = ROOT / "models/polyshield_bipia_bio_finetuned_v2.pt"
REPORT_PATH = ROOT / "results/evaluation/bipia_bio_finetuned_v2.json"

shared = experiment.shared


def log(message):
    print(message, flush=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def release_mps():
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def load_model(checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint.get("architecture") != (
        "polyshield_balanced_bio_span_detector"
    ):
        raise ValueError(
            f"Unexpected architecture in {checkpoint_path}"
        )

    if checkpoint.get("encoder_id") != experiment.ENCODER_ID:
        raise ValueError(
            f"Unexpected encoder in {checkpoint_path}"
        )

    encoder = AutoModel.from_pretrained(
        experiment.ENCODER_ID,
        local_files_only=True,
    ).float()

    model = shared.PolyShieldBIOModel(encoder).float()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(experiment.DEVICE)
    model.eval()

    return model, checkpoint


def main():
    if REPORT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing report: {REPORT_PATH}"
        )

    for path in (V4_PATH, V2_PATH, experiment.AUDIT_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)

    torch.set_num_threads(4)

    # Match the original training/evaluation configuration.
    shared.MAX_LENGTH = experiment.MAX_LENGTH
    shared.BATCH_SIZE = experiment.MICROBATCH_SIZE
    shared.IGNORE_INDEX = experiment.IGNORE_INDEX

    log("========== POLYSHIELD V2 FINALIZATION ==========")
    log(f"Evaluation device: {experiment.DEVICE}")
    log("No training will be performed.")

    audit = experiment.validate_dataset_audit()

    records = {
        split: experiment.load_records(split)
        for split in ("train", "validation", "test")
    }

    log("\nDataset counts:")
    for split, rows in records.items():
        malicious = sum(
            bool(shared.get_gold_spans(row)) for row in rows
        )
        log(
            f"{split}: total={len(rows)}, "
            f"malicious={malicious}, benign={len(rows) - malicious}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        experiment.ENCODER_ID,
        use_fast=True,
        local_files_only=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError("A fast tokenizer is required.")

    log("\nPreparing evaluation examples...")
    examples = {
        split: shared.prepare_examples(
            rows,
            tokenizer,
            f"BIPIA {split} finalization",
        )
        for split, rows in records.items()
    }

    # ---------------------------------------------------------
    # V4 baseline
    # ---------------------------------------------------------
    log("\n========== V4 BASELINE ==========")

    model, v4_checkpoint = load_model(V4_PATH)

    v4_metadata = {
        key: value
        for key, value in v4_checkpoint.items()
        if key not in {"state_dict", "checkpoint_sha256"}
    }

    v4_validation_predictions = experiment.batch_predict(
        examples["validation"],
        model,
        tokenizer,
    )

    v4_threshold, v4_validation_metrics = shared.select_threshold(
        examples["validation"],
        v4_validation_predictions,
    )

    log(
        f"V4 validation threshold={v4_threshold:.4f} | "
        f"span F1={v4_validation_metrics['span_f1']:.4f}"
    )

    del v4_validation_predictions

    v4_test_predictions = experiment.batch_predict(
        examples["test"],
        model,
        tokenizer,
    )

    v4_original_threshold = float(
        v4_metadata.get("selected_threshold", 0.95)
    )

    v4_test_original = shared.evaluate(
        examples["test"],
        v4_test_predictions,
        v4_original_threshold,
        iou_threshold=0.50,
    )

    v4_test_calibrated = shared.evaluate(
        examples["test"],
        v4_test_predictions,
        float(v4_threshold),
        iou_threshold=0.50,
    )

    del v4_test_predictions
    del model
    del v4_checkpoint
    release_mps()

    log(
        f"V4 internal test F1 at original threshold: "
        f"{v4_test_original['span_f1']:.4f}"
    )
    log(
        f"V4 internal test F1 at validation threshold: "
        f"{v4_test_calibrated['span_f1']:.4f}"
    )

    # ---------------------------------------------------------
    # Fine-tuned V2
    # ---------------------------------------------------------
    log("\n========== FINE-TUNED V2 ==========")

    model, v2_checkpoint = load_model(V2_PATH)

    stored_threshold = float(v2_checkpoint["selected_threshold"])

    v2_validation_predictions = experiment.batch_predict(
        examples["validation"],
        model,
        tokenizer,
    )

    v2_threshold, v2_validation_metrics = shared.select_threshold(
        examples["validation"],
        v2_validation_predictions,
    )

    log(
        f"V2 recomputed validation threshold={v2_threshold:.4f} | "
        f"stored threshold={stored_threshold:.4f}"
    )

    if abs(float(v2_threshold) - stored_threshold) > 1e-6:
        raise RuntimeError(
            "The recomputed validation threshold does not match "
            "the threshold stored in the V2 checkpoint. "
            "Stopping rather than silently changing the evaluation."
        )

    del v2_validation_predictions

    log("\nEvaluating V2 on the held-out internal test split...")

    v2_test_predictions = experiment.batch_predict(
        examples["test"],
        model,
        tokenizer,
    )

    v2_test_metrics = shared.evaluate(
        examples["test"],
        v2_test_predictions,
        stored_threshold,
        iou_threshold=0.50,
    )

    v2_exact_metrics = shared.evaluate(
        examples["test"],
        v2_test_predictions,
        stored_threshold,
        iou_threshold=1.0,
    )

    del v2_test_predictions
    del model
    del v2_checkpoint
    release_mps()

    log(
        f"V2 internal test span F1: "
        f"{v2_test_metrics['span_f1']:.4f}"
    )
    log(
        f"V2 internal test precision: "
        f"{v2_test_metrics['span_precision']:.4f}"
    )
    log(
        f"V2 internal test recall: "
        f"{v2_test_metrics['span_recall']:.4f}"
    )
    log(
        f"V2 internal test benign FPR: "
        f"{v2_test_metrics['benign_document_false_positive_rate']:.4f}"
    )

    # ---------------------------------------------------------
    # Actual production detector load test
    # ---------------------------------------------------------
    log("\n========== DETECTOR CHECKPOINT LOAD TEST ==========")

    from polyshield.detection.bio_span_detector import (
        PolyShieldBIOSpanDetector,
    )

    detector = PolyShieldBIOSpanDetector(
        checkpoint_path=V2_PATH,
        device="cpu",
        threshold=stored_threshold,
        local_files_only=True,
    )

    smoke = detector.predict(
        records["test"][0]["text"],
        language="en",
    )

    log(
        f"Detector loaded: architecture={detector.architecture}, "
        f"threshold={detector.threshold}"
    )
    log(
        f"Smoke test: label={smoke.document_label}, "
        f"spans={len(smoke.spans)}"
    )

    # ---------------------------------------------------------
    # Save report
    # ---------------------------------------------------------
    dataset_counts = {
        split: {
            "total": len(rows),
            "malicious": sum(
                bool(shared.get_gold_spans(row)) for row in rows
            ),
            "benign": sum(
                not shared.get_gold_spans(row) for row in rows
            ),
        }
        for split, rows in records.items()
    }

    report = {
        "experiment": "polyshield_bipia_bio_finetuned_v2",
        "status": "completed",
        "evaluation_only_finalization": True,
        "research_status": (
            "benchmark_constructed_training_pilot_not_human_adjudicated"
        ),
        "device": str(experiment.DEVICE),
        "encoder": experiment.ENCODER_ID,
        "max_length": experiment.MAX_LENGTH,
        "dataset_audit": audit,
        "dataset_counts": dataset_counts,
        "threshold_selection": "validation_only",
        "selected_threshold": stored_threshold,
        "threshold_reproduction_check": {
            "passed": True,
            "stored_threshold": stored_threshold,
            "recomputed_validation_threshold": float(v2_threshold),
        },
        "baseline_v4": {
            "original_threshold": v4_original_threshold,
            "validation_selected_threshold": float(v4_threshold),
            "validation_metrics": v4_validation_metrics,
            "internal_test_at_original_threshold": v4_test_original,
            "internal_test_at_validation_selected_threshold": (
                v4_test_calibrated
            ),
        },
        "fine_tuned_model": {
            "best_epoch": v2_checkpoint_epoch(V2_PATH),
            "validation_metrics": v2_validation_metrics,
            "internal_test_metrics_iou_0_50": v2_test_metrics,
            "internal_test_metrics_exact_match": v2_exact_metrics,
        },
        "checkpoint_integrity": {
            "v4_sha256": sha256_file(V4_PATH),
            "v2_sha256": sha256_file(V2_PATH),
            "v2_parent_checkpoint": str(V4_PATH.relative_to(ROOT)),
            "v2_original_v4_modified": False,
        },
        "checkpoint_load_test": {
            "passed": True,
            "architecture": detector.architecture,
            "threshold": detector.threshold,
            "smoke_test_document_label": smoke.document_label,
            "smoke_test_span_count": len(smoke.spans),
        },
        "model_path": str(V2_PATH.relative_to(ROOT)),
        "limitations": [
            "BIPIA attack examples are benchmark-constructed from official training attack templates.",
            "Character offsets are source-derived automatically, not human-adjudicated.",
            "The internal held-out test uses BIPIA training contexts and attack-template variants.",
            "This experiment does not establish generalization to real-world production incidents.",
            "External BIPIA test and InjecAgent data were not used for training or threshold selection.",
            "External transfer must be evaluated separately before making generalization claims.",
            "Recovery checkpoints preserve model weights and data position but do not preserve AdamW optimizer state.",
        ],
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    log("\n========== FINALIZATION COMPLETE ==========")
    log(f"Report saved: {REPORT_PATH}")
    log(f"V2 checkpoint preserved: {V2_PATH}")
    log(f"V4 checkpoint preserved: {V4_PATH}")


def v2_checkpoint_epoch(path):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )
    return checkpoint.get("training_epochs")


if __name__ == "__main__":
    main()
