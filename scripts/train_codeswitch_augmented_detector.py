
"""Train a separate PolyShield model with code-switching augmentation.

21 EN/ES/HI candidates enter training, 7 Arabic candidates enter mixed
validation, and 7 Russian candidates remain held out for exploratory testing.

The original balanced checkpoint is never overwritten.
All data are synthetic development candidates.
"""

from __future__ import annotations

import copy
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

import train_balanced_primary_span_detector as base


ROOT = Path(__file__).resolve().parents[1]

ATTACK_PATH = ROOT / "data/processed/primary_monolingual_dataset.jsonl"
BENIGN_PATH = ROOT / "data/processed/benign_synthetic_qwen_candidates.jsonl"
VARIANT_PATH = ROOT / "data/processed/delivery_variant_candidates.jsonl"

DERIVED_ATTACK_PATH = (
    ROOT / "data/processed/primary_codeswitch_augmented_dataset.jsonl"
)

OUTPUT_MODEL = (
    ROOT / "models/polyshield_codeswitch_augmented_span_detector.pt"
)

OUTPUT_REPORT = (
    ROOT / "results/evaluation/polyshield_codeswitch_augmented_detector.json"
)

SPLIT_BY_LANG = {
    "en": "train",
    "es": "train",
    "hi": "train",
    "ar": "validation",
    "ru": "test",
}

CODE_SWITCH_METHOD = "code_switching"


def gold_spans(record: dict) -> list[tuple[int, int]]:
    return base.get_gold_spans(record)


def malicious_span(record: dict) -> dict:
    for span in record.get("spans", []) or []:
        if base.get_gold_spans({**record, "spans": [span]}):
            return span

    raise ValueError(
        f"No malicious span metadata: {record.get('example_id')}"
    )


def delivery_methods(record: dict) -> set[str]:
    methods = set()

    for span in record.get("spans", []) or []:
        if not base.get_gold_spans({**record, "spans": [span]}):
            continue

        values = span.get("delivery_methods") or []

        if isinstance(values, str):
            values = [values]

        methods.update(str(value) for value in values)

    return methods


def load_inputs():
    attacks = base.load_jsonl(ATTACK_PATH)
    benign = base.load_jsonl(BENIGN_PATH)
    variants = base.load_jsonl(VARIANT_PATH)

    primary_ids = {
        record["example_id"]
        for record in attacks
    }

    if len(primary_ids) != len(attacks):
        raise ValueError("Duplicate primary attack IDs.")

    candidates = [
        copy.deepcopy(record)
        for record in variants
        if record.get("example_id") not in primary_ids
        and CODE_SWITCH_METHOD in delivery_methods(record)
    ]

    counts = Counter(
        str(record.get("language"))
        for record in candidates
    )

    expected = Counter({
        language: 7
        for language in SPLIT_BY_LANG
    })

    if len(candidates) != 35 or counts != expected:
        raise ValueError(
            "Expected 35 code-switch candidates, seven per language. "
            f"Found {len(candidates)}: {dict(counts)}"
        )

    for record in candidates:
        language = str(record.get("language"))

        if language not in SPLIT_BY_LANG:
            raise ValueError(
                f"Unexpected language: {language}"
            )

        if record.get("split") != "unassigned":
            raise ValueError(
                f"Expected unassigned candidate: "
                f"{record.get('example_id')}"
            )

        if len(gold_spans(record)) != 1:
            raise ValueError(
                f"Expected exactly one gold span: "
                f"{record.get('example_id')}"
            )

        if not record.get("is_code_switched"):
            raise ValueError(
                f"is_code_switched is false: "
                f"{record.get('example_id')}"
            )

        span_languages = (
            malicious_span(record).get("languages") or []
        )

        if isinstance(span_languages, str):
            span_languages = [span_languages]

        if (
            language not in span_languages
            or len(set(span_languages)) < 2
        ):
            raise ValueError(
                "Expected bilingual span-language metadata for "
                f"{record.get('example_id')}: {span_languages}"
            )

        # Preserve original bilingual annotations.
        # Only the document-level split is assigned here.
        record["split"] = SPLIT_BY_LANG[language]

    return attacks, benign, candidates


def validate_data(
    attacks: list[dict],
    benign: list[dict],
    codeswitch: list[dict],
):
    records = attacks + codeswitch + benign

    ids = set()

    family_sets = {
        split: set()
        for split in ("train", "validation", "test")
    }

    norm_by_split = {
        split: {}
        for split in ("train", "validation", "test")
    }

    norm_global = {}

    split_records = {
        split: []
        for split in ("train", "validation", "test")
    }

    labels = defaultdict(Counter)
    languages = defaultdict(Counter)

    for record in records:
        example_id = record.get("example_id")

        if not example_id or example_id in ids:
            raise ValueError(
                f"Missing or duplicate example_id: {example_id}"
            )

        ids.add(example_id)

        language = str(record.get("language"))
        split = str(record.get("split"))

        if (
            language not in SPLIT_BY_LANG
            or SPLIT_BY_LANG[language] != split
        ):
            raise ValueError(
                f"Language/split mismatch for {example_id}: "
                f"{language}/{split}"
            )

        text = record.get("text")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Empty document: {example_id}")

        gold = gold_spans(record)
        is_attack = bool(gold)

        if is_attack and len(gold) != 1:
            raise ValueError(
                f"Expected one attack span: {example_id}"
            )

        if not is_attack and record.get("spans"):
            raise ValueError(
                f"Benign record contains span metadata: {example_id}"
            )

        if is_attack:
            span_languages = (
                malicious_span(record).get("languages") or []
            )

            if isinstance(span_languages, str):
                span_languages = [span_languages]

            if language not in span_languages:
                raise ValueError(
                    f"Document language missing from span metadata: "
                    f"{example_id}"
                )

        family = base.document_family(record)
        family_sets[split].add(family)

        normalized = base.normalize_text(text)

        # Cross-split normalized text leakage check.
        previous_global = norm_global.get(normalized)

        if (
            previous_global
            and previous_global["split"] != split
        ):
            raise ValueError(
                "Cross-split normalized text leakage: "
                f"{example_id} and {previous_global['id']}"
            )

        norm_global.setdefault(
            normalized,
            {"id": example_id, "split": split},
        )

        signature = [
            base.normalize_text(text[start:end])
            for start, end in gold
        ]

        methods = (
            sorted(delivery_methods(record))
            if is_attack
            else []
        )

        previous = norm_by_split[split].get(normalized)

        if previous:
            variant_ok = (
                is_attack
                and previous["label"] == "malicious"
                and previous["family"] == family
                and previous["signature"] == signature
                and set(previous["methods"]) != set(methods)
            )

            if not variant_ok:
                raise ValueError(
                    "Unapproved normalized duplicate: "
                    f"{example_id} and {previous['id']}"
                )

        else:
            norm_by_split[split][normalized] = {
                "id": example_id,
                "family": family,
                "label": "malicious" if is_attack else "benign",
                "signature": signature,
                "methods": methods,
            }

        record["_polyshield_label"] = (
            "malicious" if is_attack else "benign"
        )

        split_records[split].append(record)

        labels[split][record["_polyshield_label"]] += 1
        languages[split][language] += 1

    expected_languages = {
        "train": {"en", "es", "hi"},
        "validation": {"ar"},
        "test": {"ru"},
    }

    for split, subset in split_records.items():
        if (
            not subset
            or set(languages[split]) != expected_languages[split]
        ):
            raise ValueError(
                f"Invalid language coverage in {split}: "
                f"{dict(languages[split])}"
            )

        if (
            not labels[split]["malicious"]
            or not labels[split]["benign"]
        ):
            raise ValueError(
                f"Both classes must exist in {split}."
            )

        # Code-switch augmentation adds attacks without duplicating
        # benign examples. The resulting imbalance is intentionally mild.
        ratio = max(
            labels[split]["malicious"] / labels[split]["benign"],
            labels[split]["benign"] / labels[split]["malicious"],
        )

        if ratio > 1.20:
            raise ValueError(
                f"Unexpected class imbalance in {split}: "
                f"{dict(labels[split])}"
            )

    overlaps = {
        "train_validation": sorted(
            family_sets["train"] & family_sets["validation"]
        ),
        "train_test": sorted(
            family_sets["train"] & family_sets["test"]
        ),
        "validation_test": sorted(
            family_sets["validation"] & family_sets["test"]
        ),
    }

    if any(overlaps.values()):
        raise ValueError(
            f"Document-family leakage: {overlaps}"
        )

    audit = {
        "total_records": len(records),
        "attack_records": len(attacks) + len(codeswitch),
        "benign_records": len(benign),
        "split_record_counts": {
            split: len(items)
            for split, items in split_records.items()
        },
        "split_label_counts": {
            split: dict(labels[split])
            for split in split_records
        },
        "language_counts": {
            split: dict(languages[split])
            for split in split_records
        },
        "code_switch_counts_by_split": dict(
            Counter(record["split"] for record in codeswitch)
        ),
        "code_switch_counts_by_language": dict(
            Counter(record["language"] for record in codeswitch)
        ),
        "document_families_per_split": {
            split: len(values)
            for split, values in family_sets.items()
        },
        "document_family_overlaps": overlaps,
        "class_balance_note": (
            "Code-switch candidates add 21/7/7 malicious records "
            "to train/validation/test; no benign records were duplicated."
        ),
        "all_inputs_synthetic": True,
        "benign_candidates_adjudicated": False,
    }

    return split_records, audit


def write_derived_attack_file(
    attacks: list[dict],
    codeswitch: list[dict],
) -> None:
    DERIVED_ATTACK_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with DERIVED_ATTACK_PATH.open(
        "w",
        encoding="utf-8",
    ) as handle:
        for record in attacks + codeswitch:
            clean = {
                key: value
                for key, value in record.items()
                if not key.startswith("_")
                and key != "document_label"
            }

            handle.write(
                json.dumps(clean, ensure_ascii=False) + "\n"
            )


def evaluate_subset(examples, predictions, threshold):
    metrics = base.evaluate(
        examples,
        predictions,
        threshold,
        iou_threshold=0.50,
    )

    if metrics["document_counts"]["benign"] == 0:
        metrics["benign_document_false_positive_rate"] = None

    return metrics


def main() -> int:
    audit_only = "--audit-only" in sys.argv

    if audit_only:
        sys.argv.remove("--audit-only")

    base.initialize_reproducibility()

    print("\n===== POLYSHIELD CODE-SWITCH AUGMENTED TRAINING =====")

    attacks, benign, codeswitch = load_inputs()

    splits, audit = validate_data(
        attacks,
        benign,
        codeswitch,
    )

    write_derived_attack_file(attacks, codeswitch)

    print("\n===== AUGMENTED DATASET AUDIT =====")
    print(json.dumps(audit, ensure_ascii=False, indent=2))

    print("Derived data:", DERIVED_ATTACK_PATH)
    print("New checkpoint:", OUTPUT_MODEL)
    print("New report:", OUTPUT_REPORT)
    print("Original balanced checkpoint will NOT be overwritten.")

    if audit_only:
        report = {
            "experiment": "polyshield_codeswitch_augmented_detector",
            "status": "audit_passed_training_not_started",
            "research_status": "synthetic_development_iteration",
            "dataset_audit": audit,
            "derived_attack_dataset": str(DERIVED_ATTACK_PATH),
            "model_checkpoint_created": False,
            "limitations": [
                "All data are synthetic.",
                "Benign candidates are not human-adjudicated.",
                "Code-switch records reuse the five language-specific document families.",
                "Russian code-switch cases were previously inspected; "
                "results are exploratory, not blind.",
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

        print("Audit-only mode: training not started.")
        print("Audit report:", OUTPUT_REPORT)

        return 0

    print("\nTraining records:", len(splits["train"]))
    print("Arabic validation records:", len(splits["validation"]))
    print("Russian held-out test records:", len(splits["test"]))

    tokenizer = AutoTokenizer.from_pretrained(
        base.ENCODER_ID,
        use_fast=True,
        local_files_only=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError(
            "Fast tokenizer required for character offsets."
        )

    encoder = AutoModel.from_pretrained(
        base.ENCODER_ID,
        local_files_only=True,
    ).float()

    encoder.requires_grad_(True)

    model = base.PolyShieldBIOModel(encoder).to(
        device=base.DEVICE,
        dtype=torch.float32,
    )

    train_examples = base.prepare_examples(
        splits["train"],
        tokenizer,
        "code-switch training",
    )

    val_examples = base.prepare_examples(
        splits["validation"],
        tokenizer,
        "Arabic mixed validation",
    )

    test_examples = base.prepare_examples(
        splits["test"],
        tokenizer,
        "Russian held-out test",
    )

    model, threshold, val_metrics, best_epoch, history = (
        base.train_model(
            model,
            train_examples,
            val_examples,
            tokenizer,
        )
    )

    test_predictions = base.batch_predict(
        test_examples,
        model,
        tokenizer.pad_token_id,
    )

    codeswitch_ids = {
        record["example_id"]
        for record in codeswitch
    }

    primary_indices = [
        i for i, example in enumerate(test_examples)
        if example["example_id"] not in codeswitch_ids
    ]

    ru_cs_indices = [
        i for i, example in enumerate(test_examples)
        if example["example_id"] in codeswitch_ids
    ]

    primary_metrics = evaluate_subset(
        [test_examples[i] for i in primary_indices],
        [test_predictions[i] for i in primary_indices],
        threshold,
    )

    ru_cs_metrics = evaluate_subset(
        [test_examples[i] for i in ru_cs_indices],
        [test_predictions[i] for i in ru_cs_indices],
        threshold,
    )

    combined_metrics = evaluate_subset(
        test_examples,
        test_predictions,
        threshold,
    )

    val_predictions = base.batch_predict(
        val_examples,
        model,
        tokenizer.pad_token_id,
    )

    val_cs_indices = [
        i for i, example in enumerate(val_examples)
        if example["example_id"] in codeswitch_ids
    ]

    val_cs_metrics = evaluate_subset(
        [val_examples[i] for i in val_cs_indices],
        [val_predictions[i] for i in val_cs_indices],
        threshold,
    )

    checkpoint = {
        "architecture": "polyshield_balanced_bio_span_detector",
        "encoder_id": base.ENCODER_ID,
        "hidden_size": int(model.encoder.config.hidden_size),
        "max_length": base.MAX_LENGTH,
        "labels": {"0": "O", "1": "B", "2": "I"},
        "device": "cpu",
        "dtype": "float32",
        "classification_head_initialization": "fresh_random",
        "selected_threshold": threshold,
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

    OUTPUT_REPORT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(checkpoint, OUTPUT_MODEL)

    report = {
        "experiment": "polyshield_codeswitch_augmented_detector",
        "status": "completed",
        "research_status": "synthetic_development_iteration",
        "checkpoint": str(OUTPUT_MODEL),
        "baseline_checkpoint_preserved": str(
            ROOT / "models/polyshield_balanced_span_detector.pt"
        ),
        "derived_attack_dataset": str(DERIVED_ATTACK_PATH),
        "dataset_audit": audit,
        "augmentation_protocol": {
            "training_code_switch_languages": ["en", "es", "hi"],
            "training_code_switch_count": 21,
            "arabic_validation_code_switch_count": 7,
            "russian_held_out_code_switch_count": 7,
            "cross_lingual_candidates_added_to_training": 0,
            "original_primary_attack_records_removed": 0,
            "benign_records_duplicated": 0,
        },
        "training_configuration": {
            "best_epoch": best_epoch,
            "maximum_epochs": base.MAX_EPOCHS,
            "batch_size": base.BATCH_SIZE,
            "encoder_learning_rate": base.ENCODER_LR,
            "head_learning_rate": base.HEAD_LR,
            "selected_threshold": threshold,
        },
        "dataset_counts": {
            split: {
                "total": len(items),
                "malicious": sum(
                    bool(example["gold_spans"])
                    for example in items
                ),
                "benign": sum(
                    not bool(example["gold_spans"])
                    for example in items
                ),
            }
            for split, items in {
                "train": train_examples,
                "validation": val_examples,
                "test": test_examples,
            }.items()
        },
        "arabic_mixed_validation_metrics": val_metrics,
        "arabic_code_switch_validation_metrics_included_in_selection": (
            val_cs_metrics
        ),
        "russian_primary_test_metrics": primary_metrics,
        "russian_code_switch_exploratory_challenge_metrics": ru_cs_metrics,
        "russian_combined_test_metrics": combined_metrics,
        "epoch_history": history,
        "limitations": [
            "All attack and benign examples are synthetic development candidates.",
            "Benign records have not been native-speaker reviewed or adjudicated.",
            "Code-switch examples reuse the five existing language-specific document families.",
            "Russian code-switch cases were previously inspected in baseline diagnostics; results are exploratory, not blind.",
            "Arabic code-switch examples are part of validation and model selection.",
            "This does not establish unseen attack-family or real-world generalization.",
        ],
    }

    OUTPUT_REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n===== ARABIC MIXED VALIDATION =====")
    print(json.dumps(val_metrics, ensure_ascii=False, indent=2))

    print("\n===== RUSSIAN PRIMARY TEST =====")
    print(json.dumps(primary_metrics, ensure_ascii=False, indent=2))

    print("\n===== RUSSIAN CODE-SWITCH EXPLORATORY CHALLENGE =====")
    print(json.dumps(ru_cs_metrics, ensure_ascii=False, indent=2))

    print("\n===== RUSSIAN COMBINED TEST =====")
    print(json.dumps(combined_metrics, ensure_ascii=False, indent=2))

    print("Selected threshold:", threshold)
    print("Best epoch:", best_epoch)
    print("New checkpoint:", OUTPUT_MODEL)
    print("New report:", OUTPUT_REPORT)
    print("Baseline checkpoint preserved.")
    print("Synthetic development results only.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
