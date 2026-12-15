
"""Train and evaluate the paired foreign-language-only control.

Comparison:
    V2: 21 bilingual attack-span training additions.
    Control: 21 paired foreign-language-only counterfactual additions.

The control records preserve the same parent document context,
document family, template and attack family as their corresponding
bilingual source records.

The same Arabic validation and Russian exploratory test examples
are used for both models.

Existing checkpoints are never overwritten.
"""

from __future__ import annotations

import argparse
import gc
import json
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

import train_balanced_primary_span_detector as base
import train_codeswitch_augmented_detector as v2
import train_foreign_language_span_control as foreign_control


ROOT = Path(__file__).resolve().parents[1]

COUNTERFACTUAL_PATH = (
    ROOT
    / "data/processed/paired_foreign_only_counterfactual_candidates.jsonl"
)

BUILD_REPORT_PATH = (
    ROOT
    / "results/evaluation/paired_foreign_only_counterfactual_build_report.json"
)

OUTPUT_MODEL = (
    ROOT
    / "models/polyshield_paired_foreign_only_control_detector.pt"
)

OUTPUT_REPORT = (
    ROOT
    / "results/evaluation/polyshield_paired_foreign_only_control.json"
)

AUDIT_REPORT = (
    ROOT
    / "results/evaluation/polyshield_paired_foreign_only_control_audit.json"
)

V2_CHECKPOINT = (
    ROOT / "models/polyshield_codeswitch_augmented_span_detector.pt"
)

COMMON_THRESHOLD = 0.65

EXPECTED_COUNTS = {
    "train": 385,
    "validation": 119,
    "test": 119,
}


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)

    records = []

    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected JSON object at {path}:{line_number}"
                )

            records.append(record)

    return records


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_counterfactuals() -> list[dict]:
    """Load the verified 21-record counterfactual dataset."""

    if not BUILD_REPORT_PATH.is_file():
        raise FileNotFoundError(BUILD_REPORT_PATH)

    build_report = json.loads(
        BUILD_REPORT_PATH.read_text(encoding="utf-8")
    )

    if build_report.get("status") != "completed":
        raise ValueError("Counterfactual build report is incomplete.")

    if build_report.get("candidate_count") != 21:
        raise ValueError("Expected 21 verified counterfactual records.")

    if not build_report.get("prefix_and_suffix_preserved"):
        raise ValueError("Counterfactual prefix/suffix audit did not pass.")

    if not build_report.get("all_attack_spans_single_language"):
        raise ValueError("Counterfactual single-language audit did not pass.")

    records = read_jsonl(COUNTERFACTUAL_PATH)

    if len(records) != 21:
        raise ValueError(
            f"Expected 21 counterfactual records, found {len(records)}."
        )

    ids = [record.get("example_id") for record in records]

    if len(set(ids)) != 21:
        raise ValueError("Counterfactual IDs are not unique.")

    language_counts = Counter(
        str(record.get("language"))
        for record in records
    )

    if language_counts != Counter({"en": 7, "es": 7, "hi": 7}):
        raise ValueError(
            f"Unexpected document-language counts: {dict(language_counts)}"
        )

    for record in records:
        if record.get("split") != "unassigned":
            raise ValueError(
                f"Expected unassigned candidate: {record['example_id']}"
            )

        document_language = str(record.get("language"))

        span_languages = foreign_control.get_span_languages(record)

        if len(span_languages) != 1:
            raise ValueError(
                f"Expected one attack-span language: "
                f"{record['example_id']}"
            )

        if document_language in span_languages:
            raise ValueError(
                f"Attack span is not foreign-language-only: "
                f"{record['example_id']}"
            )

        if "cross_lingual" not in v2.delivery_methods(record):
            raise ValueError(
                f"Missing cross-lingual delivery annotation: "
                f"{record['example_id']}"
            )

        # Remove computed metadata as done by the base JSONL loader.
        record.pop("document_label", None)
        record.pop("_polyshield_label", None)

        # Assign the derived example to training only.
        record["split"] = "train"

    return records


def load_inputs():
    """Load primary data, paired control additions and shared evaluation."""

    attacks, benign, bilingual_candidates = v2.load_inputs()

    counterfactuals = load_counterfactuals()

    bilingual_evaluation = [
        record
        for record in bilingual_candidates
        if record.get("language") in {"ar", "ru"}
    ]

    arabic = [
        record
        for record in bilingual_evaluation
        if record.get("language") == "ar"
    ]

    russian = [
        record
        for record in bilingual_evaluation
        if record.get("language") == "ru"
    ]

    if len(arabic) != 7 or len(russian) != 7:
        raise ValueError(
            "Expected seven Arabic validation and seven Russian test "
            "bilingual examples."
        )

    return (
        attacks,
        benign,
        counterfactuals,
        bilingual_evaluation,
        bilingual_candidates,
    )


def validate_paired_data(
    attacks,
    benign,
    counterfactuals,
    bilingual_evaluation,
):
    """Reuse the foreign-span-aware validator for this paired cohort."""

    splits, audit = foreign_control.validate_control_data(
        attacks,
        benign,
        counterfactuals,
        bilingual_evaluation,
    )

    actual_counts = {
        split: len(records)
        for split, records in splits.items()
    }

    if actual_counts != EXPECTED_COUNTS:
        raise ValueError(
            f"Unexpected split sizes: {actual_counts}; "
            f"expected {EXPECTED_COUNTS}"
        )

    training_counterfactual_ids = {
        record["example_id"]
        for record in counterfactuals
    }

    validation_bilingual_ids = {
        record["example_id"]
        for record in bilingual_evaluation
        if record["language"] == "ar"
    }

    test_bilingual_ids = {
        record["example_id"]
        for record in bilingual_evaluation
        if record["language"] == "ru"
    }

    if (
        len(training_counterfactual_ids) != 21
        or len(validation_bilingual_ids) != 7
        or len(test_bilingual_ids) != 7
    ):
        raise ValueError("Unexpected paired experiment cohort sizes.")

    audit["paired_counterfactual_protocol"] = {
        "training_counterfactual_count": 21,
        "training_counterfactual_languages": dict(
            Counter(r["language"] for r in counterfactuals)
        ),
        "training_counterfactual_span_languages": dict(
            Counter(
                foreign_control.get_span_languages(r)[0]
                for r in counterfactuals
            )
        ),
        "arabic_bilingual_validation_count": 7,
        "russian_bilingual_test_count": 7,
        "training_counterfactual_ids": sorted(
            training_counterfactual_ids
        ),
        "validation_bilingual_ids": sorted(
            validation_bilingual_ids
        ),
        "test_bilingual_ids": sorted(
            test_bilingual_ids
        ),
    }

    return splits, audit


def build_model():
    encoder = AutoModel.from_pretrained(
        base.ENCODER_ID,
        local_files_only=True,
    ).float()

    return base.PolyShieldBIOModel(encoder).to(
        device=base.DEVICE,
        dtype=torch.float32,
    )


def load_v2_model():
    if not V2_CHECKPOINT.is_file():
        raise FileNotFoundError(V2_CHECKPOINT)

    checkpoint = torch.load(
        V2_CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    if checkpoint.get("architecture") != (
        "polyshield_balanced_bio_span_detector"
    ):
        raise ValueError("Unexpected V2 checkpoint architecture.")

    if checkpoint.get("encoder_id") != base.ENCODER_ID:
        raise ValueError("V2 encoder ID mismatch.")

    model = build_model()

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True,
    )

    model.eval()

    return model, checkpoint


def evaluate_indices(examples, predictions, indices, threshold):
    """Compute span metrics with the established 0.50 IoU criterion."""

    selected_examples = [
        examples[i] for i in indices
    ]

    selected_predictions = [
        predictions[i] for i in indices
    ]

    return base.evaluate(
        selected_examples,
        selected_predictions,
        threshold,
        iou_threshold=0.50,
    )


def evaluate_test_cohorts(
    examples,
    predictions,
    russian_bilingual_ids,
    threshold,
):
    primary_indices = [
        i
        for i, example in enumerate(examples)
        if example["example_id"] not in russian_bilingual_ids
    ]

    bilingual_indices = [
        i
        for i, example in enumerate(examples)
        if example["example_id"] in russian_bilingual_ids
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


def main() -> int:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Validate data without training.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly allow replacing this experiment's outputs.",
    )

    args = parser.parse_args()

    if not args.audit_only and not args.overwrite:
        existing = [
            path
            for path in (OUTPUT_MODEL, OUTPUT_REPORT)
            if path.exists()
        ]

        if existing:
            raise FileExistsError(
                "Paired control output already exists. Use --overwrite "
                "only if deliberately repeating this experiment."
            )

    # Same reproducibility setup used by V1 and V2.
    base.initialize_reproducibility()

    print("\n===== PAIRED FOREIGN-ONLY CONTROL =====")

    (
        attacks,
        benign,
        counterfactuals,
        bilingual_evaluation,
        _,
    ) = load_inputs()

    splits, audit = validate_paired_data(
        attacks,
        benign,
        counterfactuals,
        bilingual_evaluation,
    )

    print("\n===== PAIRED DATASET AUDIT =====")
    print(json.dumps(audit, ensure_ascii=False, indent=2))

    print("\nTraining records:", len(splits["train"]))
    print("Arabic validation records:", len(splits["validation"]))
    print("Russian test records:", len(splits["test"]))

    if args.audit_only:
        write_json(
            AUDIT_REPORT,
            {
                "status": "audit_passed_training_not_started",
                "dataset_audit": audit,
                "checkpoint_created": False,
                "limitations": [
                    "All source examples and counterfactuals are synthetic.",
                    "Counterfactuals are derived from existing examples.",
                    "Annotations are not native-speaker adjudicated.",
                    "The Russian evaluation cases were previously inspected.",
                    "The 0.65 operating point was informed by previous "
                    "Russian observations.",
                    "This experiment is exploratory and does not "
                    "establish real-world multilingual generalization.",
                ],
            },
        )

        print("\nAudit passed. Training was NOT started.")
        print("Audit report:", AUDIT_REPORT)

        return 0

    # ---------------------------------------------------------
    # Prepare tokenizer and examples.
    # ---------------------------------------------------------

    print("\n===== LOADING LOCAL TOKENIZER =====")

    tokenizer = AutoTokenizer.from_pretrained(
        base.ENCODER_ID,
        use_fast=True,
        local_files_only=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError("Fast tokenizer required.")

    train_examples = base.prepare_examples(
        splits["train"],
        tokenizer,
        "paired foreign-only control training",
    )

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

    russian_bilingual_ids = {
        record["example_id"]
        for record in bilingual_evaluation
        if record["language"] == "ru"
    }

    arabic_bilingual_ids = {
        record["example_id"]
        for record in bilingual_evaluation
        if record["language"] == "ar"
    }

    # ---------------------------------------------------------
    # Train matched control.
    # ---------------------------------------------------------

    print("\n===== TRAINING PAIRED FOREIGN-ONLY CONTROL =====")
    print("Random seed:", 42)
    print("Batch size:", base.BATCH_SIZE)
    print("Maximum epochs:", base.MAX_EPOCHS)
    print("Patience:", base.PATIENCE)
    print("Encoder LR:", base.ENCODER_LR)
    print("Head LR:", base.HEAD_LR)
    print("Weight decay:", base.WEIGHT_DECAY)
    print("Gradient clip:", base.GRADIENT_CLIP)

    model = build_model()

    (
        model,
        selected_threshold,
        validation_metrics,
        best_epoch,
        history,
    ) = base.train_model(
        model,
        train_examples,
        validation_examples,
        tokenizer,
    )

    checkpoint = {
        "architecture": "polyshield_balanced_bio_span_detector",
        "encoder_id": base.ENCODER_ID,
        "hidden_size": int(model.encoder.config.hidden_size),
        "max_length": base.MAX_LENGTH,
        "labels": {
            "0": "O",
            "1": "B",
            "2": "I",
        },
        "device": "cpu",
        "dtype": "float32",
        "random_seed": 42,
        "training_protocol": "paired_foreign_only_counterfactual_control",
        "selected_threshold": float(selected_threshold),
        "decoder": (
            "argmax_BIO_with_orphan_I_repaired_as_B_and_"
            "span_mean_membership_threshold"
        ),
        "state_dict": {
            key: value.detach().cpu().float()
            for key, value in model.state_dict().items()
        },
    }

    OUTPUT_MODEL.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(checkpoint, OUTPUT_MODEL)

    print("\nPaired control checkpoint saved:", OUTPUT_MODEL)

    # Generate predictions for the new model.
    model.eval()

    control_test_predictions = base.batch_predict(
        test_examples,
        model,
        tokenizer.pad_token_id,
    )

    control_validation_predictions = base.batch_predict(
        validation_examples,
        model,
        tokenizer.pad_token_id,
    )

    control_arabic_metrics = evaluate_indices(
        validation_examples,
        control_validation_predictions,
        [
            i
            for i, example in enumerate(validation_examples)
            if example["example_id"] in arabic_bilingual_ids
        ],
        selected_threshold,
    )

    del model
    gc.collect()

    # ---------------------------------------------------------
    # Load existing V2 checkpoint and evaluate identical records.
    # ---------------------------------------------------------

    print("\n===== LOADING EXISTING V2 CHECKPOINT =====")

    v2_model, v2_checkpoint = load_v2_model()

    v2_threshold = float(
        v2_checkpoint.get("selected_threshold", 0.20)
    )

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
            if example["example_id"] in arabic_bilingual_ids
        ],
        v2_threshold,
    )

    del v2_model
    gc.collect()

    # ---------------------------------------------------------
    # Common-threshold evaluation.
    # ---------------------------------------------------------

    thresholds = sorted(
        set(
            [round(float(t), 2) for t in base.THRESHOLDS]
            + [
                COMMON_THRESHOLD,
                round(float(selected_threshold), 2),
                round(float(v2_threshold), 2),
            ]
        )
    )

    control_sweep = {}
    v2_sweep = {}

    print("\n===== COMMON THRESHOLD SWEEP =====")

    for threshold in thresholds:
        key = f"{threshold:.2f}"

        print("Evaluating:", key)

        control_sweep[key] = evaluate_test_cohorts(
            test_examples,
            control_test_predictions,
            russian_bilingual_ids,
            threshold,
        )

        v2_sweep[key] = evaluate_test_cohorts(
            test_examples,
            v2_test_predictions,
            russian_bilingual_ids,
            threshold,
        )

    # ---------------------------------------------------------
    # Final report.
    # ---------------------------------------------------------

    report = {
        "experiment": "polyshield_paired_foreign_only_control",
        "status": "completed",
        "research_status": "synthetic_development_experiment",

        "control_checkpoint": str(OUTPUT_MODEL),
        "comparison_checkpoint": str(V2_CHECKPOINT),

        "dataset_audit": audit,

        "counterfactual_design": {
            "source_examples": 21,
            "derived_examples": 21,
            "prefix_preservation": True,
            "suffix_preservation": True,
            "document_family_preservation": True,
            "attack_template_preservation": True,
            "attack_family_preservation": True,
            "only_second_language_instruction_retained": True,
            "offsets_recalculated": True,
            "counterfactuals_are_independently_authored": False,
        },

        "comparison_design": {
            "v2_training_additions": 21,
            "control_training_additions": 21,
            "v2_addition_type": "bilingual_attack_spans",
            "control_addition_type": "single_foreign_language_attack_spans",
            "training_record_count_both_models": 385,
            "training_malicious_count_both_models": 203,
            "training_benign_count_both_models": 182,
            "validation_examples_shared": 119,
            "test_examples_shared": 119,
            "russian_bilingual_test_examples": 7,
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
            "best_epoch": best_epoch,
            "selected_validation_threshold": float(selected_threshold),
        },

        "control_validation": {
            "selected_threshold": float(selected_threshold),
            "overall_metrics": validation_metrics,
            "arabic_bilingual_span_metrics": control_arabic_metrics,
        },

        "v2_validation_reference": {
            "checkpoint_threshold": v2_threshold,
            "arabic_bilingual_span_metrics": v2_arabic_metrics,
        },

        "russian_test_comparison": {
            "control_validation_selected_threshold": float(
                selected_threshold
            ),
            "v2_checkpoint_threshold": v2_threshold,
            "common_thresholds": thresholds,
            "control": control_sweep,
            "v2": v2_sweep,
        },

        "threshold_interpretation": {
            "control_threshold": (
                "Selected using Arabic validation only."
            ),
            "v2_threshold": (
                "Read from the existing V2 checkpoint."
            ),
            "common_threshold_sweep": (
                "Descriptive comparison at identical thresholds. "
                "Russian test data are not used for threshold selection."
            ),
            "0.65_caveat": (
                "The 0.65 operating point was informed by earlier "
                "Russian evaluation observations. Its metrics remain "
                "exploratory, not blind-test evidence."
            ),
        },

        "limitations": [
            "All source examples and derived counterfactuals are synthetic.",
            "Annotations have not been native-speaker adjudicated.",
            "The counterfactuals are transformations, not independently "
            "authored attack examples.",
            "The language pairs are EN-ES, ES-HI and HI-AR.",
            "The Russian evaluation cohort was previously inspected.",
            "The corpus reuses a small number of underlying "
            "document families.",
            "This experiment does not establish real-world "
            "multilingual generalization.",
        ],

        "epoch_history": history,
    }

    write_json(OUTPUT_REPORT, report)

    key = f"{COMMON_THRESHOLD:.2f}"

    print("\n===== PAIRED CONTROL COMPLETE =====")

    print("Control validation-selected threshold:", selected_threshold)
    print("V2 checkpoint threshold:", v2_threshold)

    print("\n===== RUSSIAN BILINGUAL TEST AT 0.65 =====")

    print("\nPAIRED FOREIGN-ONLY CONTROL:")
    print(json.dumps(
        control_sweep[key]["russian_bilingual_span_test"],
        ensure_ascii=False,
        indent=2,
    ))

    print("\nV2 BILINGUAL AUGMENTATION:")
    print(json.dumps(
        v2_sweep[key]["russian_bilingual_span_test"],
        ensure_ascii=False,
        indent=2,
    ))

    print("\nCheckpoint:", OUTPUT_MODEL)
    print("Report:", OUTPUT_REPORT)
    print("Existing V1, V2, no-augmentation, and previous control checkpoints preserved.")

    print("\nResults are exploratory synthetic development evidence.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
