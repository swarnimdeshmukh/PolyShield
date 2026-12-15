"""Evaluate the primary English BIO detector on external evaluation v1.

Inference only. Uses the frozen threshold selected in the training report.
Preserves all existing V2/V3 evaluation results.
"""

import json
from pathlib import Path

import run_external_evaluation_v1 as evaluator
from polyshield.detection.bio_span_detector import (
    PolyShieldBIOSpanDetector as OriginalDetector,
)


ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT = ROOT / "models/polyshield_english_bio_detector.pt"

TRAINING_REPORT = (
    ROOT / "results/evaluation/english_only/"
    "english_bio_detector_report.json"
)

DATA = ROOT / "data/external_evaluation_v1"

OUTPUT = ROOT / "results/evaluation/external_v1_primary"

BATCH_SIZE = 8
OVERLAP_TOKENS = 64


def main():
    # Never replace an existing experiment.
    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} already exists. "
            "Existing results have been preserved."
        )

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    if not TRAINING_REPORT.is_file():
        raise FileNotFoundError(TRAINING_REPORT)

    if not (DATA / "dataset_audit.json").is_file():
        raise FileNotFoundError(DATA / "dataset_audit.json")

    training = json.loads(
        TRAINING_REPORT.read_text(encoding="utf-8")
    )

    audit = json.loads(
        (DATA / "dataset_audit.json").read_text(encoding="utf-8")
    )

    if audit.get("status") != "passed":
        raise ValueError("External dataset audit did not pass.")

    if audit.get("evaluation_only") is not True:
        raise ValueError(
            "External dataset is not marked evaluation_only."
        )

    threshold = float(training["selected_threshold"])

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Invalid selected threshold: {threshold}")

    for name, (filename, _) in evaluator.SLICES.items():
        path = DATA / filename
        if not path.is_file():
            raise FileNotFoundError(path)

    print("========== PRIMARY EXTERNAL EVALUATION ==========")
    print("Checkpoint:", CHECKPOINT)
    print("Training report:", TRAINING_REPORT)
    print("Frozen selected threshold:", threshold)
    print("External dataset audit: PASSED")
    print("Output:", OUTPUT)

    # Lock this run to the threshold selected by the training report.
    def threshold_locked_detector(*args, **kwargs):
        kwargs["threshold"] = threshold

        detector = OriginalDetector(*args, **kwargs)

        if abs(detector.threshold - threshold) > 1e-12:
            raise RuntimeError(
                "Operating threshold does not match training report."
            )

        return detector

    evaluator.PolyShieldBIOSpanDetector = threshold_locked_detector

    OUTPUT.mkdir(parents=True, exist_ok=False)

    report = evaluator.evaluate_model(
        key="primary_bio_detector",
        checkpoint=CHECKPOINT,
        batch_size=BATCH_SIZE,
        overlap=OVERLAP_TOKENS,
        output_root=OUTPUT,
    )

    metadata = report["checkpoint_metadata"]

    if abs(
        float(metadata["operating_threshold"]) - threshold
    ) > 1e-12:
        raise RuntimeError("Saved evaluation threshold mismatch.")

    summary = {
        "experiment": "polyshield_primary_external_evaluation_v1",
        "evaluation_only": True,
        "training_threshold": threshold,
        "threshold_source": (
            "english_bio_detector_report.json:selected_threshold"
        ),
        "checkpoint": str(CHECKPOINT),
        "training_report": str(TRAINING_REPORT),
        "external_dataset_audit": audit,
        "inference_config": {
            "device": "cpu",
            "batch_size": BATCH_SIZE,
            "overlap_tokens": OVERLAP_TOKENS,
            "threshold_override": threshold,
            "threshold_policy": (
                "Frozen training-selected threshold; "
                "no external-test threshold tuning."
            ),
        },
        "model_report": report,
        "limitations": [
            "External benchmark annotations have not been "
            "independently adjudicated.",
            "Benchmark slices have different scopes and must "
            "remain separate.",
            "ORBench is an unscored reference, not a "
            "prompt-injection ground-truth dataset.",
        ],
    }

    summary_path = OUTPUT / "primary_external_summary.json"

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== PRIMARY EVALUATION COMPLETE ==========")
    print("Operating threshold:", threshold)
    print("Saved results:", OUTPUT)
    print("Summary:", summary_path)
    print("Existing V2/V3 reports were not modified.")


if __name__ == "__main__":
    main()
