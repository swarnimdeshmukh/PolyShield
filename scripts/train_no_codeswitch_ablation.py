
"""Controlled PolyShield ablation: train without code-switch augmentation.

Keeps the original primary attack records, benign records, Arabic
code-switch validation records, and Russian code-switch test records.

Removes only the 21 EN/ES/HI code-switch records from training.

The existing V1 and V2 checkpoints are never overwritten.
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

import train_balanced_primary_span_detector as base
import train_codeswitch_augmented_detector as v2


ROOT = Path(__file__).resolve().parents[1]

V2_CHECKPOINT = (
    ROOT / "models/polyshield_codeswitch_augmented_span_detector.pt"
)

OUTPUT_MODEL = (
    ROOT / "models/polyshield_no_codeswitch_ablation_span_detector.pt"
)

OUTPUT_REPORT = (
    ROOT / "results/evaluation/polyshield_no_codeswitch_ablation.json"
)

COMMON_THRESHOLDS = (0.20, 0.65)

TRAIN_LANGUAGES = {"en", "es", "hi"}
VALIDATION_LANGUAGE = "ar"
TEST_LANGUAGE = "ru"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def build_model(tokenizer):
    if not tokenizer.is_fast:
        raise RuntimeError("A fast tokenizer is required.")

    encoder = AutoModel.from_pretrained(
        base.ENCODER_ID,
        local_files_only=True,
    ).float()

    model = base.PolyShieldBIOModel(encoder).to(
        device=base.DEVICE,
        dtype=torch.float32,
    )

    return model


def evaluate_subset(examples, predictions, indices, threshold):
    selected_examples = [examples[i] for i in indices]
    selected_predictions = [predictions[i] for i in indices]

    return v2.evaluate_subset(
        selected_examples,
        selected_predictions,
        threshold,
    )


def test_metrics(examples, predictions, codeswitch_ids, threshold):
    primary_indices = [
        i
        for i, example in enumerate(examples)
        if example["example_id"] not in codeswitch_ids
    ]

    codeswitch_indices = [
        i
        for i, example in enumerate(examples)
        if example["example_id"] in codeswitch_ids
    ]

    return {
        "russian_primary_test": evaluate_subset(
            examples,
            predictions,
            primary_indices,
            threshold,
        ),
        "russian_code_switch_test": evaluate_subset(
            examples,
            predictions,
            codeswitch_indices,
            threshold,
        ),
        "russian_combined_test": evaluate_subset(
            examples,
            predictions,
            list(range(len(examples))),
            threshold,
        ),
    }


def validation_code_switch_metrics(
    examples,
    predictions,
    codeswitch_ids,
    threshold,
):
    indices = [
        i
        for i, example in enumerate(examples)
        if example["example_id"] in codeswitch_ids
    ]

    return evaluate_subset(
        examples,
        predictions,
        indices,
        threshold,
    )


def load_v2_model(tokenizer):
    if not V2_CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"Existing V2 checkpoint not found: {V2_CHECKPOINT}"
        )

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
        raise ValueError("V2 encoder does not match the current base encoder.")

    model = build_model(tokenizer)

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True,
    )

    model.eval()

    return model, checkpoint


def main() -> int:
    arguments = set(sys.argv[1:])

    unknown = arguments - {"--audit-only", "--overwrite"}
    if unknown:
        raise ValueError(f"Unknown arguments: {sorted(unknown)}")

    audit_only = "--audit-only" in arguments
    overwrite = "--overwrite" in arguments

    if not overwrite:
        existing = [
            path for path in (OUTPUT_MODEL, OUTPUT_REPORT)
            if path.exists()
        ]
        if existing and not audit_only:
            raise FileExistsError(
                "Ablation output already exists. Use --overwrite "
                "only when deliberately replacing this ablation."
            )

    base.initialize_reproducibility()

    print("\n===== POLYSHIELD NO-CODE-SWITCH ABLATION =====")

    attacks, benign, all_candidates = v2.load_inputs()

    training_candidates = [
        record
        for record in all_candidates
        if record.get("language") in TRAIN_LANGUAGES
    ]

    evaluation_candidates = [
        record
        for record in all_candidates
        if record.get("language") in {
            VALIDATION_LANGUAGE,
            TEST_LANGUAGE,
        }
    ]

    if len(training_candidates) != 21:
        raise ValueError(
            f"Expected 21 excluded training candidates, "
            f"found {len(training_candidates)}."
        )

    if len(evaluation_candidates) != 14:
        raise ValueError(
            f"Expected 14 retained validation/test candidates, "
            f"found {len(evaluation_candidates)}."
        )

    if any(
        record.get("language") in TRAIN_LANGUAGES
        for record in evaluation_candidates
    ):
        raise ValueError("Training-language candidates entered evaluation.")

    splits, audit = v2.validate_data(
        attacks,
        benign,
        evaluation_candidates,
    )

    train_ids = {
        record["example_id"]
        for record in splits["train"]
    }

    excluded_ids = {
        record["example_id"]
        for record in training_candidates
    }

    if train_ids & excluded_ids:
        raise ValueError("Code-switch training leakage detected.")

    validation_cs_ids = {
        record["example_id"]
        for record in evaluation_candidates
        if record.get("language") == VALIDATION_LANGUAGE
    }

    test_cs_ids = {
        record["example_id"]
        for record in evaluation_candidates
        if record.get("language") == TEST_LANGUAGE
    }

    if len(validation_cs_ids) != 7 or len(test_cs_ids) != 7:
        raise ValueError("Unexpected validation/test code-switch counts.")

    if any(
        record.get("language") in TRAIN_LANGUAGES
        and record["example_id"] in train_ids
        for record in training_candidates
    ):
        raise ValueError("At least one excluded record entered training.")

    audit["ablation_protocol"] = {
        "training_code_switch_count": 0,
        "excluded_training_candidates": len(training_candidates),
        "excluded_training_languages": sorted(TRAIN_LANGUAGES),
        "arabic_validation_code_switch_count": len(validation_cs_ids),
        "russian_test_code_switch_count": len(test_cs_ids),
        "original_primary_attack_records_removed": 0,
        "benign_records_removed": 0,
        "training_code_switch_ids": sorted(excluded_ids),
        "validation_code_switch_ids": sorted(validation_cs_ids),
        "test_code_switch_ids": sorted(test_cs_ids),
    }

    print("\n===== ABLATION DATA AUDIT =====")
    print(json.dumps(audit, ensure_ascii=False, indent=2))

    print("\nTraining records:", len(splits["train"]))
    print("Validation records:", len(splits["validation"]))
    print("Test records:", len(splits["test"]))

    if audit_only:
        report = {
            "experiment": "polyshield_no_codeswitch_ablation",
            "status": "audit_passed_training_not_started",
            "research_status": "synthetic_development_experiment",
            "dataset_audit": audit,
            "checkpoint_created": False,
            "limitations": [
                "All data are synthetic.",
                "Benign records are not native-speaker adjudicated.",
                "Russian code-switch examples were previously inspected.",
                "The Russian test partition is not an untouched blind test.",
                "The 0.65 operating threshold was informed by earlier "
                "Russian evaluation observations.",
                "This ablation does not establish real-world "
                "multilingual generalization.",
            ],
        }

        if OUTPUT_REPORT.exists() and not overwrite:
            raise FileExistsError(
                f"Report already exists: {OUTPUT_REPORT}"
            )

        write_json(OUTPUT_REPORT, report)

        print("\nAudit passed. Training was NOT started.")
        print("Audit report:", OUTPUT_REPORT)
        return 0

    print("\n===== LOADING LOCAL MODEL =====")

    tokenizer = AutoTokenizer.from_pretrained(
        base.ENCODER_ID,
        use_fast=True,
        local_files_only=True,
    )

    model = build_model(tokenizer)

    train_examples = base.prepare_examples(
        splits["train"],
        tokenizer,
        "no-code-switch ablation training",
    )

    validation_examples = base.prepare_examples(
        splits["validation"],
        tokenizer,
        "Arabic mixed validation",
    )

    test_examples = base.prepare_examples(
        splits["test"],
        tokenizer,
        "Russian mixed test",
    )

    print("\n===== TRAINING ABLATION MODEL =====")
    print("Seed: 42")
    print("Batch size:", base.BATCH_SIZE)
    print("Maximum epochs:", base.MAX_EPOCHS)
    print("Patience:", base.PATIENCE)
    print("Encoder learning rate:", base.ENCODER_LR)
    print("Head learning rate:", base.HEAD_LR)
    print("Weight decay:", base.WEIGHT_DECAY)

    model, selected_threshold, validation_metrics, best_epoch, history = (
        base.train_model(
            model,
            train_examples,
            validation_examples,
            tokenizer,
        )
    )

    print("\nSelected validation threshold:", selected_threshold)
    print("Best epoch:", best_epoch)

    # Save the new ablation checkpoint without touching V1 or V2.
    checkpoint = {
        "architecture": "polyshield_balanced_bio_span_detector",
        "encoder_id": base.ENCODER_ID,
        "hidden_size": int(model.encoder.config.hidden_size),
        "max_length": base.MAX_LENGTH,
        "labels": {"0": "O", "1": "B", "2": "I"},
        "device": "cpu",
        "dtype": "float32",
        "random_seed": 42,
        "training_protocol": "no_code_switch_training_augmentation",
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

    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, OUTPUT_MODEL)

    print("\nAblation checkpoint saved:", OUTPUT_MODEL)

    # Obtain ablation model predictions.
    model.eval()

    ablation_test_predictions = base.batch_predict(
        test_examples,
        model,
        tokenizer.pad_token_id,
    )

    ablation_validation_predictions = base.batch_predict(
        validation_examples,
        model,
        tokenizer.pad_token_id,
    )

    ablation_validation_cs = validation_code_switch_metrics(
        validation_examples,
        ablation_validation_predictions,
        validation_cs_ids,
        selected_threshold,
    )

    # Release the first encoder before loading V2 for paired evaluation.
    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n===== LOADING EXISTING V2 CHECKPOINT =====")

    v2_model, v2_checkpoint = load_v2_model(tokenizer)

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

    v2_selected_threshold = float(
        v2_checkpoint.get("selected_threshold", 0.20)
    )

    v2_validation_cs = validation_code_switch_metrics(
        validation_examples,
        v2_validation_predictions,
        validation_cs_ids,
        v2_selected_threshold,
    )

    del v2_model
    gc.collect()

    # Common threshold sweep. This is descriptive evaluation, not
    # threshold selection using the Russian test partition.
    thresholds = sorted(
        set(
            [round(float(x), 2) for x in base.THRESHOLDS]
            + [
                round(float(x), 2)
                for x in COMMON_THRESHOLDS
            ]
            + [
                round(float(selected_threshold), 2),
                round(float(v2_selected_threshold), 2),
            ]
        )
    )

    ablation_sweep = {}
    v2_sweep = {}

    for threshold in thresholds:
        key = f"{threshold:.2f}"

        ablation_sweep[key] = test_metrics(
            test_examples,
            ablation_test_predictions,
            test_cs_ids,
            threshold,
        )

        v2_sweep[key] = test_metrics(
            test_examples,
            v2_test_predictions,
            test_cs_ids,
            threshold,
        )

    ablation_selected_metrics = test_metrics(
        test_examples,
        ablation_test_predictions,
        test_cs_ids,
        selected_threshold,
    )

    v2_selected_metrics = test_metrics(
        test_examples,
        v2_test_predictions,
        test_cs_ids,
        v2_selected_threshold,
    )

    report = {
        "experiment": "polyshield_no_codeswitch_ablation",
        "status": "completed",
        "research_status": "synthetic_development_experiment",
        "ablation_checkpoint": str(OUTPUT_MODEL),
        "comparison_checkpoint": str(V2_CHECKPOINT),
        "dataset_audit": audit,
        "controlled_difference": {
            "v2_training_code_switch_count": 21,
            "ablation_training_code_switch_count": 0,
            "validation_code_switch_records_retained": 7,
            "test_code_switch_records_retained": 7,
            "other_training_configuration": (
                "Same base training function, seed, architecture, "
                "optimizer, batch size, learning rates, weight decay, "
                "gradient clipping, early stopping and validation procedure."
            ),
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
        },
        "ablation_validation": {
            "selected_threshold": float(selected_threshold),
            "overall_metrics": validation_metrics,
            "arabic_code_switch_metrics_at_selected_threshold": (
                ablation_validation_cs
            ),
        },
        "v2_validation_reference": {
            "checkpoint_selected_threshold": v2_selected_threshold,
            "arabic_code_switch_metrics_at_checkpoint_threshold": (
                v2_validation_cs
            ),
        },
        "russian_test_comparison": {
            "ablation_at_its_validation_selected_threshold": {
                "threshold": float(selected_threshold),
                "metrics": ablation_selected_metrics,
            },
            "v2_at_its_checkpoint_selected_threshold": {
                "threshold": v2_selected_threshold,
                "metrics": v2_selected_metrics,
            },
            "common_threshold_sweep": {
                "thresholds": thresholds,
                "ablation": ablation_sweep,
                "v2": v2_sweep,
            },
        },
        "threshold_interpretation": {
            "validation_threshold_selection": (
                "Each model's selected threshold comes from Arabic "
                "validation only."
            ),
            "common_thresholds": list(COMMON_THRESHOLDS),
            "threshold_sweep_policy": (
                "All Russian test threshold results are descriptive. "
                "No Russian test threshold is selected by this script."
            ),
            "important_caveat": (
                "The previously used 0.65 operating point was informed "
                "by earlier Russian evaluation observations. Results "
                "at 0.65 remain exploratory, not blind-test evidence."
            ),
        },
        "limitations": [
            "All attack and benign examples are synthetic.",
            "Benign candidates are not human-adjudicated.",
            "The five language-specific document families are reused.",
            "Russian code-switch examples were previously inspected.",
            "The Russian test partition is not an untouched blind test.",
            "This experiment does not establish real-world "
            "multilingual generalization.",
        ],
    }

    write_json(OUTPUT_REPORT, report)

    print("\n===== ABLATION COMPLETE =====")
    print("Ablation selected threshold:", selected_threshold)
    print("V2 checkpoint threshold:", v2_selected_threshold)
    print("\nAblation Russian code-switch metrics at 0.65:")
    print(json.dumps(ablation_sweep["0.65"]["russian_code_switch_test"],
                     ensure_ascii=False, indent=2))
    print("\nV2 Russian code-switch metrics at 0.65:")
    print(json.dumps(v2_sweep["0.65"]["russian_code_switch_test"],
                     ensure_ascii=False, indent=2))

    print("\nAblation checkpoint:", OUTPUT_MODEL)
    print("Comparison report:", OUTPUT_REPORT)
    print("Original V1 and V2 checkpoints were not modified.")
    print("Results are exploratory synthetic development evidence.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
