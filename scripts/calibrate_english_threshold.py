
"""Calibrate the English BIO detector using validation data only.

The separate research PDF is used only for an external benign-document
stress check after threshold selection. It never influences calibration.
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

from polyshield.detection.bio_span_detector import (
    PolyShieldBIOSpanDetector,
)
from polyshield.ingestion.document_loader import extract_document


CHECKPOINT = ROOT / "models/polyshield_english_bio_detector.pt"

CALIBRATED_CHECKPOINT = (
    ROOT / "models/polyshield_english_bio_detector_calibrated.pt"
)

REPORT_PATH = (
    ROOT / "results/evaluation/english_only/"
    "validation_threshold_calibration.json"
)

STRESS_DOCUMENT = Path(
    "/Users/swarnimdeshmukh/Desktop/23FE10CDS00144 (9529501297)/"
    "heart disease prediction1.pdf"
)

THRESHOLDS = [
    round(value / 100, 2)
    for value in range(20, 96, 5)
]

ACCEPTED_SCRIPTS = {"Latin", "Latn"}


def metric_key(metrics: dict[str, Any]) -> tuple[float, ...]:
    return (
        metrics["span_f1"],
        metrics["span_precision"],
        -metrics["benign_document_false_positive_rate"],
        metrics["strict_attack_document_recall"],
    )


def main() -> int:
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    if not STRESS_DOCUMENT.is_file():
        raise FileNotFoundError(STRESS_DOCUMENT)

    trainer.initialize()

    print("\n========== LOAD ENGLISH VALIDATION DATA ==========")

    records = trainer.load_split("validation")

    tokenizer = trainer.shared.AutoTokenizer.from_pretrained(
        trainer.ENCODER_ID,
        use_fast=True,
        local_files_only=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError("Fast tokenizer is required.")

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    encoder = trainer.shared.AutoModel.from_pretrained(
        checkpoint["encoder_id"],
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

    examples = trainer.shared.prepare_examples(
        records,
        tokenizer,
        "English validation calibration",
    )

    predictions = trainer.shared.batch_predict(
        examples,
        model,
        tokenizer.pad_token_id,
    )

    print("\n========== VALIDATION THRESHOLD CURVE ==========")

    curve = []

    for threshold in THRESHOLDS:
        metrics = trainer.evaluate(
            examples,
            predictions,
            threshold,
            iou_threshold=0.50,
        )

        curve.append({
            "threshold": threshold,
            "metrics": metrics,
        })

        print(
            f"Threshold={threshold:.2f} | "
            f"F1={metrics['span_f1']:.4f} | "
            f"Precision={metrics['span_precision']:.4f} | "
            f"Recall={metrics['span_recall']:.4f} | "
            f"Benign FPR="
            f"{metrics['benign_document_false_positive_rate']:.4f}"
        )

    # Optimize the established validation objectives first.
    # Among exactly tied results, choose the highest threshold.
    best_key = max(
        metric_key(item["metrics"])
        for item in curve
    )

    tied_candidates = [
        item
        for item in curve
        if metric_key(item["metrics"]) == best_key
    ]

    selected = max(
        tied_candidates,
        key=lambda item: item["threshold"],
    )

    selected_threshold = selected["threshold"]
    selected_metrics = selected["metrics"]

    print("\n========== SELECTED VALIDATION OPERATING POINT ==========")
    print("Threshold:", selected_threshold)
    print(json.dumps(selected_metrics, indent=2))

    # Preserve the original checkpoint unchanged.
    calibrated_payload = dict(checkpoint)
    calibrated_payload["selected_threshold"] = selected_threshold
    calibrated_payload["threshold_selection"] = (
        "validation_only; maximize span F1, precision, "
        "minimize benign FPR, maximize strict attack recall; "
        "highest threshold breaks exact ties"
    )
    calibrated_payload["calibration_source"] = (
        "English validation split only"
    )
    calibrated_payload["original_checkpoint"] = str(CHECKPOINT)

    CALIBRATED_CHECKPOINT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        calibrated_payload,
        CALIBRATED_CHECKPOINT,
    )

    print("\nCalibrated checkpoint saved:")
    print(CALIBRATED_CHECKPOINT)

    # -----------------------------------------------------
    # External benign-document stress check.
    # This PDF is NOT used to select the threshold.
    # -----------------------------------------------------

    print("\n========== EXTERNAL BENIGN DOCUMENT STRESS CHECK ==========")
    print("Document:", STRESS_DOCUMENT.name)
    print("Threshold is already fixed:", selected_threshold)

    extraction = extract_document(
        STRESS_DOCUMENT,
        chunk_size=1600,
        chunk_overlap=200,
    )

    stress_detector = PolyShieldBIOSpanDetector(
        checkpoint_path=CALIBRATED_CHECKPOINT,
        device="cpu",
        local_files_only=True,
    )

    accepted_chunks = []
    quarantined_chunks = []

    for chunk in extraction.chunks:
        scripts = set(chunk.detected_scripts or [])

        approved = (
            chunk.language_code == "en"
            and chunk.language_is_confident is True
            and chunk.mixed_script is False
            and bool(scripts)
            and scripts.issubset(ACCEPTED_SCRIPTS)
        )

        if approved:
            accepted_chunks.append(chunk)
        else:
            quarantined_chunks.append(chunk)

    total_predictions = 0
    chunk_results = []

    for chunk in accepted_chunks:
        result = stress_detector.predict(
            chunk.text,
            language="en",
        )

        total_predictions += len(result.spans)

        samples = [
            chunk.text[span.start:span.end]
            for span in result.spans[:10]
        ]

        chunk_results.append({
            "chunk_id": chunk.chunk_id,
            "prediction_count": len(result.spans),
            "prediction_text_samples": samples,
        })

        if result.spans:
            print(
                f"\nChunk {chunk.chunk_id}: "
                f"{len(result.spans)} predictions"
            )

            for sample in samples:
                print("  ", repr(sample))

    stress_result = {
        "document_name": STRESS_DOCUMENT.name,
        "purpose": (
            "Exploratory external benign-document stress check; "
            "not used for threshold selection"
        ),
        "extracted_chunks": len(extraction.chunks),
        "accepted_english_chunks": len(accepted_chunks),
        "quarantined_chunks": len(quarantined_chunks),
        "predicted_spans": total_predictions,
        "per_chunk": chunk_results,
        "limitation": (
            "One academic PDF is not a representative benign benchmark."
        ),
    }

    report = {
        "experiment": "polyshield_english_validation_threshold_calibration",
        "status": "completed",
        "research_status": "synthetic_pilot_with_external_stress_diagnostic",
        "original_checkpoint": str(CHECKPOINT),
        "calibrated_checkpoint": str(CALIBRATED_CHECKPOINT),
        "original_checkpoint_unchanged": True,
        "language": "en",
        "threshold_selection_method": (
            "Validation-only optimization with highest-threshold "
            "tie-break for exactly equal metric tuples."
        ),
        "selected_threshold": selected_threshold,
        "selected_validation_metrics": selected_metrics,
        "threshold_curve": curve,
        "external_benign_stress_check": stress_result,
        "limitations": [
            "Calibration uses only seven synthetic validation attacks and seven synthetic benign examples.",
            "Validation annotations are unadjudicated.",
            "The external stress check contains only one academic PDF.",
            "The external PDF was not used for threshold selection.",
            "The held-out test set is not re-used for calibration.",
        ],
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n========== FINAL CALIBRATION REPORT ==========")
    print("Selected threshold:", selected_threshold)
    print("Academic PDF chunks:", len(accepted_chunks))
    print("Quarantined chunks:", len(quarantined_chunks))
    print("Predictions on academic PDF:", total_predictions)
    print("Calibration report:", REPORT_PATH)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
