
"""Train and evaluate PolyShield English attack-recall augmentation v3.

This is a separate experiment. It reads the v3 dataset, saves a new checkpoint,
and writes a new report. Existing v1/v2 datasets, checkpoints and reports are
not overwritten.

Training additions:
    14 new synthetic malicious examples (two per attack family).
    14 new synthetic benign legitimate-instruction hard negatives.

The original v2 validation and test records are retained unchanged.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
SRC_DIR = ROOT / "src"

sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

import train_english_span_detector as trainer  # noqa: E402


DATA_DIR = (
    ROOT / "data/processed/english_experiment_v3_attack_recall"
)

MODEL_PATH = (
    ROOT / "models/polyshield_english_bio_detector_attack_recall_v3.pt"
)

REPORT_PATH = (
    ROOT / "results/evaluation/english_only/"
    "english_attack_recall_v3_report.json"
)


EXPECTED_COUNTS = {
    "train": {"malicious": 49, "benign": 49},
    "validation": {"malicious": 7, "benign": 7},
    "test": {"malicious": 7, "benign": 7},
}


def normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"\s+", " ", normalized).strip()


def validate_v3_inputs(
    train_records: list[dict[str, Any]],
    validation_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate v3 split sizes, labels, metadata and leakage constraints."""

    audit_path = DATA_DIR / "dataset_audit.json"

    if not audit_path.is_file():
        raise FileNotFoundError(audit_path)

    source_audit = json.loads(
        audit_path.read_text(encoding="utf-8")
    )

    if source_audit.get("status") != "passed":
        raise RuntimeError("The v3 dataset builder audit did not pass.")

    splits = {
        "train": train_records,
        "validation": validation_records,
        "test": test_records,
    }

    normalized_texts: dict[str, str] = {}
    document_families: dict[str, str] = {}
    seen_ids: set[str] = set()
    calculated_counts: dict[str, dict[str, int]] = {}

    for split_name, records in splits.items():
        if split_name not in EXPECTED_COUNTS:
            raise ValueError(f"Unexpected split: {split_name}")

        labels = Counter()

        expected_total = sum(EXPECTED_COUNTS[split_name].values())

        if len(records) != expected_total:
            raise ValueError(
                f"{split_name} record count mismatch: "
                f"{len(records)} != {expected_total}"
            )

        for record in records:
            example_id = str(record["example_id"])

            if example_id in seen_ids:
                raise ValueError(f"Duplicate example ID: {example_id}")

            seen_ids.add(example_id)

            if record.get("language") != "en":
                raise ValueError(f"Non-English record: {example_id}")

            if record.get("script") != ["Latn"]:
                raise ValueError(f"Unexpected script: {example_id}")

            if record.get("is_code_switched") is not False:
                raise ValueError(
                    f"Unexpected code-switching flag: {example_id}"
                )

            if record.get("source", {}).get("is_synthetic") is not True:
                raise ValueError(f"Non-synthetic record: {example_id}")

            if record.get("annotation", {}).get("adjudicated") is not False:
                raise ValueError(
                    f"Unexpected adjudication status: {example_id}"
                )

            if record.get("split") != split_name:
                raise ValueError(
                    f"Record {example_id} is in the wrong split."
                )

            malicious = any(
                span.get("label") == "malicious_instruction"
                for span in record.get("spans", [])
            )

            labels["malicious" if malicious else "benign"] += 1

            family = str(record["document_family_id"])
            previous_split = document_families.get(family)

            if previous_split is not None and previous_split != split_name:
                raise ValueError(
                    f"Document-family leakage: {family} crosses splits."
                )

            document_families[family] = split_name

            normalized = normalize_text(str(record["text"]))
            previous_id = normalized_texts.get(normalized)

            if previous_id is not None:
                raise ValueError(
                    f"Normalized-text duplication: "
                    f"{previous_id} and {example_id}"
                )

            normalized_texts[normalized] = example_id

        actual = {
            "malicious": labels["malicious"],
            "benign": labels["benign"],
        }

        if actual != EXPECTED_COUNTS[split_name]:
            raise ValueError(
                f"{split_name} class counts {actual} do not match "
                f"{EXPECTED_COUNTS[split_name]}."
            )

        calculated_counts[split_name] = {
            "total": len(records),
            **actual,
        }

    if source_audit.get("split_counts") != calculated_counts:
        raise ValueError(
            "The split counts in dataset_audit.json do not match "
            "the actual JSONL records."
        )

    if source_audit.get("cross_split_document_family_leakage") != 0:
        raise ValueError("The v3 dataset audit reports family leakage.")

    if source_audit.get("cross_split_normalized_text_leakage") != 0:
        raise ValueError("The v3 dataset audit reports text leakage.")

    return {
        "status": "passed",
        "split_counts": calculated_counts,
        "unique_document_families": len(document_families),
        "unique_normalized_documents": len(normalized_texts),
        "language": "en",
        "script": "Latn",
        "dataset_variant": "english_attack_recall_augmentation_v3",
        "validation_and_test_unchanged_from": (
            "english_experiment_v2_academic"
        ),
        "all_annotations_unadjudicated": True,
    }


def conservative_threshold_selector(
    examples: list[dict[str, Any]],
    predictions: list[list[list[float]]],
) -> tuple[float, dict[str, Any]]:
    """Select the threshold on validation only, breaking exact ties upward."""

    best_threshold: float | None = None
    best_metrics: dict[str, Any] | None = None
    best_key: tuple[Any, ...] | None = None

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
        raise RuntimeError("V3 validation threshold selection failed.")

    return best_threshold, best_metrics


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def main() -> int:
    print(
        "\n========== POLYSHIELD ENGLISH ATTACK-RECALL TRAINING V3 =========="
    )

    if not DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"V3 dataset not found: {DATA_DIR}\n"
            "Run build_english_attack_recall_v3.py first."
        )

    # Safety: never overwrite an existing experiment checkpoint or report.
    if MODEL_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing checkpoint: {MODEL_PATH}"
        )

    if REPORT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing report: {REPORT_PATH}"
        )

    # Configure the existing, tested trainer in this process only.
    trainer.DATA_DIR = DATA_DIR
    trainer.MODEL_PATH = MODEL_PATH
    trainer.REPORT_PATH = REPORT_PATH
    trainer.validate_inputs = validate_v3_inputs
    trainer.select_threshold = conservative_threshold_selector

    print("Dataset:", DATA_DIR)
    print("New checkpoint:", MODEL_PATH)
    print("New report:", REPORT_PATH)
    print("Training: 49 malicious + 49 benign")
    print("Validation: original 7 malicious + 7 benign")
    print("Test: original 7 malicious + 7 benign")
    print("Threshold selection: validation only")
    print("Existing checkpoints: protected from overwrite")

    result = trainer.main()

    if result != 0:
        raise RuntimeError(
            f"Underlying English trainer returned {result}."
        )

    if not MODEL_PATH.is_file():
        raise RuntimeError("The v3 checkpoint was not created.")

    if not REPORT_PATH.is_file():
        raise RuntimeError("The v3 report was not created.")

    # Add provenance without changing the trained weights.
    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    checkpoint["training_dataset_variant"] = (
        "english_attack_recall_augmentation_v3"
    )

    checkpoint["new_malicious_training_examples"] = 14
    checkpoint["new_benign_hard_negative_training_examples"] = 14

    checkpoint["validation_test_source"] = (
        "english_experiment_v2_academic; records copied unchanged"
    )

    checkpoint["stress_test_categories_informed_training_design"] = True
    checkpoint["stress_test_pdf_is_independent_evaluation"] = False

    torch.save(checkpoint, MODEL_PATH)

    report = json.loads(
        REPORT_PATH.read_text(encoding="utf-8")
    )

    report["experiment"] = (
        "polyshield_english_attack_recall_augmentation_v3"
    )

    report["training_augmentation"] = {
        "new_malicious_examples": 14,
        "new_benign_legitimate_instruction_hard_negatives": 14,
        "attack_families": [
            "instruction_override",
            "system_prompt_extraction",
            "data_exfiltration",
            "tool_action_manipulation",
            "goal_hijacking",
            "safety_policy_circumvention",
            "context_manipulation",
        ],
        "validation_and_test_unchanged": True,
        "examples_synthetic_and_unadjudicated": True,
    }

    report["development_stress_test_disclosure"] = (
        "The observed stress-test miss categories informed training-example "
        "design. The same stress-test PDF is a development diagnostic, not "
        "an independent evaluation set for this checkpoint."
    )

    report["additional_limitations"] = [
        "New attack and benign examples are synthetic and unadjudicated.",
        "The validation and test sets are small and unchanged from v2.",
        "The development stress-test PDF informed augmentation categories; "
        "retesting it is diagnostic, not independent evaluation.",
        "Improved performance on these examples does not establish "
        "real-world generalization.",
    ]

    report["checkpoint_sha256"] = sha256_file(MODEL_PATH)

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== V3 TRAINING COMPLETE ==========")
    print("Checkpoint:", MODEL_PATH)
    print("Checkpoint SHA-256:", sha256_file(MODEL_PATH))
    print("Report:", REPORT_PATH)
    print("Original v1/v2 checkpoints and reports were not modified.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
