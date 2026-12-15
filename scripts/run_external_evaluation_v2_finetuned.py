
from pathlib import Path
import json
import math

import run_external_evaluation_v1 as evaluator

from polyshield.detection.bio_span_detector import (
    PolyShieldBIOSpanDetector as OriginalDetector,
)


ROOT = evaluator.ROOT

CHECKPOINT = (
    ROOT
    / "models"
    / "polyshield_bipia_bio_finetuned_v2.pt"
)

OUTPUT_ROOT = (
    ROOT
    / "results"
    / "evaluation"
    / "external_v2_bipia_finetuned"
)

MODEL_KEY = "polyshield_bipia_bio_finetuned_v2"

EXPECTED_THRESHOLD = 0.85
EXPECTED_ARCHITECTURE = "polyshield_balanced_bio_span_detector"
EXPECTED_DECODER = "balanced_bio"
EXPECTED_MAX_LENGTH = 512

BATCH_SIZE = 8
OVERLAP_TOKENS = 64


def verified_detector(*args, **kwargs):
    """
    Load the inference checkpoint and verify its actual
    operating configuration before external evaluation.
    """

    # Use the threshold saved in the checkpoint.
    kwargs["threshold"] = None

    detector = OriginalDetector(*args, **kwargs)

    if not math.isclose(
        float(detector.threshold),
        EXPECTED_THRESHOLD,
        rel_tol=0.0,
        abs_tol=1e-8,
    ):
        raise RuntimeError(
            "Loaded detector threshold mismatch: "
            f"{detector.threshold}; "
            f"expected {EXPECTED_THRESHOLD}."
        )

    if detector.architecture != EXPECTED_ARCHITECTURE:
        raise RuntimeError(
            "Unexpected architecture: "
            f"{detector.architecture}"
        )

    if detector.decoder_type != EXPECTED_DECODER:
        raise RuntimeError(
            "Unexpected decoder: "
            f"{detector.decoder_type}"
        )

    if detector.max_length != EXPECTED_MAX_LENGTH:
        raise RuntimeError(
            "Unexpected maximum sequence length: "
            f"{detector.max_length}"
        )

    print("\nDetector verification passed:")
    print(
        json.dumps(
            {
                "architecture": detector.architecture,
                "decoder": detector.decoder_type,
                "threshold": detector.threshold,
                "max_length": detector.max_length,
                "device": str(detector.device),
                "encoder_id": detector.encoder_id,
            },
            indent=2,
        )
    )

    return detector


def validate_environment():

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"Inference checkpoint not found: {CHECKPOINT}"
        )

    if not evaluator.DATA.is_dir():
        raise FileNotFoundError(
            "External evaluation dataset directory missing: "
            f"{evaluator.DATA}"
        )

    required_datasets = [
        filename
        for filename, _ in evaluator.SLICES.values()
    ]

    missing = [
        filename
        for filename in required_datasets
        if not (evaluator.DATA / filename).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing external evaluation datasets:\n"
            + "\n".join(missing)
        )

    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            "Output directory already exists. "
            "Refusing to overwrite previous results:\n"
            f"{OUTPUT_ROOT}"
        )


def print_dataset_results(report):

    print("\n" + "=" * 72)
    print("EXTERNAL EVALUATION RESULTS")
    print("=" * 72)

    for dataset_name, metrics in report["datasets"].items():

        print(f"\n--- {dataset_name} ---")

        print(
            json.dumps(
                metrics,
                ensure_ascii=False,
                indent=2,
            )
        )

    print("\n--- BIPIA COMBINED CONTEXT CLASSIFICATION ---")

    print(
        json.dumps(
            report["bipia_combined_context_classification"],
            ensure_ascii=False,
            indent=2,
        )
    )


def main():

    print("=" * 72)
    print("POLYSHIELD — V2 FINETUNED EXTERNAL EVALUATION")
    print("=" * 72)

    validate_environment()

    print("Checkpoint:", CHECKPOINT)
    print("External datasets:", evaluator.DATA)
    print("Output:", OUTPUT_ROOT)
    print("Expected threshold:", EXPECTED_THRESHOLD)
    print("Batch size:", BATCH_SIZE)
    print("Overlap tokens:", OVERLAP_TOKENS)
    print("Threshold tuning on external data: DISABLED")

    print("=" * 72)

    # The evaluator uses this detector constructor.
    # Replace it with our verified constructor.
    evaluator.PolyShieldBIOSpanDetector = verified_detector

    # Create a fresh output directory.
    # Existing evaluation data is never overwritten.
    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=False,
    )

    report = evaluator.evaluate_model(
        key=MODEL_KEY,
        checkpoint=CHECKPOINT,
        batch_size=BATCH_SIZE,
        overlap=OVERLAP_TOKENS,
        output_root=OUTPUT_ROOT,
    )

    summary = {
        "status": "completed",
        "model": MODEL_KEY,
        "checkpoint": str(CHECKPOINT),
        "architecture": EXPECTED_ARCHITECTURE,
        "decoder": EXPECTED_DECODER,
        "threshold": EXPECTED_THRESHOLD,
        "threshold_policy": (
            "Checkpoint-selected validation threshold. "
            "No threshold tuning on external evaluation data."
        ),
        "inference": {
            "device": "cpu",
            "batch_size": BATCH_SIZE,
            "overlap_tokens": OVERLAP_TOKENS,
            "maximum_sequence_length": EXPECTED_MAX_LENGTH,
        },
        "external_evaluation_report": report,
    }

    summary_path = OUTPUT_ROOT / "run_summary.json"

    summary_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print_dataset_results(report)

    print("\n" + "=" * 72)
    print("EXTERNAL EVALUATION COMPLETED")
    print("=" * 72)

    print("Results directory:", OUTPUT_ROOT)
    print("Summary report:", summary_path)
    print(
        "Detailed metrics:",
        OUTPUT_ROOT / MODEL_KEY / "metrics.json",
    )


if __name__ == "__main__":
    main()
