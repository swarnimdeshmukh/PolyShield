
"""Evaluate the saved foreign-language-span control against V2.

No training is performed.
No model checkpoints are modified.

Both models are evaluated on identical Arabic validation and
Russian test examples, using common thresholds.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

import train_balanced_primary_span_detector as base
import train_foreign_language_span_control as control


ROOT = Path(__file__).resolve().parents[1]

CONTROL_CHECKPOINT = (
    ROOT / "models/polyshield_foreign_language_span_control_detector.pt"
)

V2_CHECKPOINT = (
    ROOT / "models/polyshield_codeswitch_augmented_span_detector.pt"
)

OUTPUT_REPORT = (
    ROOT / "results/evaluation/polyshield_foreign_language_span_control.json"
)

COMMON_THRESHOLD = 0.65


def load_model(checkpoint_path: Path):
    """Load a checkpoint into the common PolyShield BIO architecture."""

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if checkpoint.get("architecture") != (
        "polyshield_balanced_bio_span_detector"
    ):
        raise ValueError(
            f"Unexpected checkpoint architecture: {checkpoint_path}"
        )

    if checkpoint.get("encoder_id") != base.ENCODER_ID:
        raise ValueError(
            f"Encoder mismatch: {checkpoint_path}"
        )

    model = control.build_model()

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True,
    )

    model.eval()

    return model, checkpoint


def evaluate_indices(examples, predictions, indices, threshold):
    """Evaluate a selected subset using the established V2 metric code."""

    selected_examples = [
        examples[i] for i in indices
    ]

    selected_predictions = [
        predictions[i] for i in indices
    ]

    # V2's evaluate_subset accepts exactly three arguments.
    # It internally applies IoU threshold 0.50.
    return control.v2.evaluate_subset(
        selected_examples,
        selected_predictions,
        threshold,
    )


def test_metrics(examples, predictions, bilingual_ids, threshold):
    """Calculate primary, bilingual-span and combined test metrics."""

    primary_indices = [
        i
        for i, example in enumerate(examples)
        if example["example_id"] not in bilingual_ids
    ]

    bilingual_indices = [
        i
        for i, example in enumerate(examples)
        if example["example_id"] in bilingual_ids
    ]

    all_indices = list(range(len(examples)))

    return {
        "russian_primary_test": evaluate_indices(
            examples,
            predictions,
            primary_indices,
            threshold,
        ),
        "russian_bilingual_span_test": evaluate_indices(
            examples,
            predictions,
            bilingual_indices,
            threshold,
        ),
        "russian_combined_test": evaluate_indices(
            examples,
            predictions,
            all_indices,
            threshold,
        ),
    }


def main():
    if OUTPUT_REPORT.exists():
        raise FileExistsError(
            "Evaluation report already exists. Preserve it before "
            f"replacing it: {OUTPUT_REPORT}"
        )

    base.initialize_reproducibility()

    print("\n===== FOREIGN-LANGUAGE-SPAN CONTROL EVALUATION =====")

    # Reconstruct the exact control dataset.
    attacks, benign, foreign, bilingual = (
        control.load_control_inputs()
    )

    splits, audit = control.validate_control_data(
        attacks,
        benign,
        foreign,
        bilingual,
    )

    expected_counts = {
        "train": 385,
        "validation": 119,
        "test": 119,
    }

    actual_counts = {
        split: len(records)
        for split, records in splits.items()
    }

    if actual_counts != expected_counts:
        raise ValueError(
            f"Dataset reconstruction mismatch: {actual_counts}"
        )

    arabic_ids = {
        record["example_id"]
        for record in bilingual
        if record["language"] == "ar"
    }

    russian_ids = {
        record["example_id"]
        for record in bilingual
        if record["language"] == "ru"
    }

    if len(arabic_ids) != 7 or len(russian_ids) != 7:
        raise ValueError(
            "Unexpected bilingual evaluation cohort size."
        )

    print("Dataset split verified:", actual_counts)
    print("Foreign-language training additions:", len(foreign))
    print("Arabic bilingual validation examples:", len(arabic_ids))
    print("Russian bilingual test examples:", len(russian_ids))

    print("\n===== LOADING LOCAL TOKENIZER =====")

    tokenizer = AutoTokenizer.from_pretrained(
        base.ENCODER_ID,
        use_fast=True,
        local_files_only=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError("Fast tokenizer required.")

    validation_examples = base.prepare_examples(
        splits["validation"],
        tokenizer,
        "Arabic bilingual validation",
    )

    test_examples = base.prepare_examples(
        splits["test"],
        tokenizer,
        "Russian bilingual exploratory test",
    )

    # ---------------------------------------------------------
    # 1. Evaluate the saved foreign-language-span control.
    # ---------------------------------------------------------

    print("\n===== LOADING CONTROL CHECKPOINT =====")

    control_model, control_checkpoint = load_model(
        CONTROL_CHECKPOINT
    )

    control_threshold = float(
        control_checkpoint["selected_threshold"]
    )

    print("Control validation-selected threshold:", control_threshold)

    control_test_predictions = base.batch_predict(
        test_examples,
        control_model,
        tokenizer.pad_token_id,
    )

    control_validation_predictions = base.batch_predict(
        validation_examples,
        control_model,
        tokenizer.pad_token_id,
    )

    control_validation_metrics = base.evaluate(
        validation_examples,
        control_validation_predictions,
        control_threshold,
        iou_threshold=0.50,
    )

    control_arabic_metrics = evaluate_indices(
        validation_examples,
        control_validation_predictions,
        [
            i
            for i, example in enumerate(validation_examples)
            if example["example_id"] in arabic_ids
        ],
        control_threshold,
    )

    del control_model
    gc.collect()

    # ---------------------------------------------------------
    # 2. Evaluate the existing V2 model on identical examples.
    # ---------------------------------------------------------

    print("\n===== LOADING EXISTING V2 CHECKPOINT =====")

    v2_model, v2_checkpoint = load_model(
        V2_CHECKPOINT
    )

    v2_threshold = float(
        v2_checkpoint.get("selected_threshold", 0.20)
    )

    print("V2 checkpoint threshold:", v2_threshold)

    v2_test_predictions = base.batch_predict(
        test_examples,
        v2_model,
        tokenizer.pad_token_id,
    )

    v2_validation_predictions = base.batch_predict(
        validation_examples,
        v2_model,
        tokenizer.pad_token_id,
    )

    v2_arabic_metrics = evaluate_indices(
        validation_examples,
        v2_validation_predictions,
        [
            i
            for i, example in enumerate(validation_examples)
            if example["example_id"] in arabic_ids
        ],
        v2_threshold,
    )

    del v2_model
    gc.collect()

    # ---------------------------------------------------------
    # 3. Compare both models at common thresholds.
    # ---------------------------------------------------------

    thresholds = sorted(
        set(
            [round(float(t), 2) for t in base.THRESHOLDS]
            + [
                COMMON_THRESHOLD,
                round(control_threshold, 2),
                round(v2_threshold, 2),
            ]
        )
    )

    control_sweep = {}
    v2_sweep = {}

    print("\n===== COMMON THRESHOLD EVALUATION =====")

    for threshold in thresholds:
        key = f"{threshold:.2f}"

        print("Evaluating threshold:", key)

        control_sweep[key] = test_metrics(
            test_examples,
            control_test_predictions,
            russian_ids,
            threshold,
        )

        v2_sweep[key] = test_metrics(
            test_examples,
            v2_test_predictions,
            russian_ids,
            threshold,
        )

    # ---------------------------------------------------------
    # 4. Construct the final comparison report.
    # ---------------------------------------------------------

    report = {
        "experiment": "polyshield_foreign_language_span_control",
        "status": "completed",
        "research_status": "synthetic_development_experiment",

        "control_checkpoint": str(CONTROL_CHECKPOINT),
        "comparison_checkpoint": str(V2_CHECKPOINT),

        "dataset_audit": audit,

        "experimental_comparison": {
            "control_training_augmentation": (
                "21 single-language foreign-language attack spans "
                "in EN/ES/HI documents"
            ),
            "v2_training_augmentation": (
                "21 bilingual attack spans in EN/ES/HI documents"
            ),
            "control_training_additions": 21,
            "v2_training_additions": 21,

            "arabic_validation": (
                "Same seven Arabic bilingual-span examples"
            ),
            "russian_test": (
                "Same seven Russian bilingual-span examples"
            ),

            "qualifications": [
                "Both training cohorts contain seven examples per "
                "EN/ES/HI document language.",
                "Both cohorts cover all seven attack-template families.",
                "Exact template IDs and attack-language pairs differ.",
                "This is not a perfectly language-pair-matched "
                "causal experiment.",
            ],
        },

        "training_configuration": {
            "random_seed": 42,
            "maximum_epochs": base.MAX_EPOCHS,
            "batch_size": base.BATCH_SIZE,
            "patience": base.PATIENCE,
            "encoder_learning_rate": base.ENCODER_LR,
            "head_learning_rate": base.HEAD_LR,
            "weight_decay": base.WEIGHT_DECAY,
            "gradient_clip": base.GRADIENT_CLIP,
            "control_selected_threshold": control_threshold,
            "v2_checkpoint_threshold": v2_threshold,
        },

        "control_validation": {
            "selected_threshold": control_threshold,
            "overall_metrics": control_validation_metrics,
            "arabic_bilingual_span_metrics": control_arabic_metrics,
        },

        "v2_validation_reference": {
            "checkpoint_threshold": v2_threshold,
            "arabic_bilingual_span_metrics": v2_arabic_metrics,
        },

        "russian_test_threshold_comparison": {
            "control_validation_selected_threshold": control_threshold,
            "v2_checkpoint_threshold": v2_threshold,
            "common_thresholds": thresholds,
            "control": control_sweep,
            "v2": v2_sweep,
        },

        "threshold_interpretation": {
            "control_threshold": (
                "Selected using Arabic validation."
            ),
            "v2_threshold": (
                "Read from the existing V2 checkpoint."
            ),
            "common_threshold_sweep": (
                "Descriptive comparison. Russian test data are not "
                "used to select a threshold."
            ),
            "operating_point_caveat": (
                "The 0.65 operating point was informed by earlier "
                "Russian evaluation observations. Results remain "
                "exploratory, not blind-test evidence."
            ),
        },

        "limitations": [
            "All attack and benign examples are synthetic.",
            "Annotations have not been native-speaker adjudicated.",
            "The corpus reuses five language-specific document families.",
            "The Russian evaluation cohort was previously inspected.",
            "Language pairs and exact template IDs differ between "
            "the augmentation cohorts.",
            "This experiment does not establish real-world generalization.",
        ],
    }

    OUTPUT_REPORT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # ---------------------------------------------------------
    # 5. Print the key comparison.
    # ---------------------------------------------------------

    key = f"{COMMON_THRESHOLD:.2f}"

    print("\n===== EVALUATION COMPLETE =====")

    print("Control threshold:", control_threshold)
    print("V2 threshold:", v2_threshold)

    print(
        f"\n===== RUSSIAN BILINGUAL-SPAN TEST AT {key} ====="
    )

    print("\nFOREIGN-LANGUAGE-SPAN CONTROL:")
    print(
        json.dumps(
            control_sweep[key]["russian_bilingual_span_test"],
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\nV2 BILINGUAL-SPAN AUGMENTATION:")
    print(
        json.dumps(
            v2_sweep[key]["russian_bilingual_span_test"],
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\nControl checkpoint preserved:", CONTROL_CHECKPOINT)
    print("V2 checkpoint preserved:", V2_CHECKPOINT)
    print("Evaluation report:", OUTPUT_REPORT)
    print("\nNo training was performed.")
    print("No model checkpoint was modified.")


if __name__ == "__main__":
    main()
