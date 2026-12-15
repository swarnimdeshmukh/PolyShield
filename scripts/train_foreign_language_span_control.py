
"""Train a size-matched foreign-language-span augmentation control.

Training additions:
    7 English documents containing Russian attack spans.
    7 Spanish documents containing English attack spans.
    7 Hindi documents containing Spanish attack spans.

Each malicious span contains exactly one foreign language.

Evaluation:
    Retain the same seven Arabic bilingual-span validation cases
    and seven Russian bilingual-span exploratory test cases used by V2.

The existing V1, V2, and no-augmentation checkpoints are never overwritten.

All inputs are synthetic development candidates and are not
native-speaker adjudicated.
"""

from __future__ import annotations

import copy
import gc
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

import train_balanced_primary_span_detector as base
import train_codeswitch_augmented_detector as v2


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_MODEL = (
    ROOT
    / "models/polyshield_foreign_language_span_control_detector.pt"
)

OUTPUT_REPORT = (
    ROOT
    / "results/evaluation/polyshield_foreign_language_span_control.json"
)

AUDIT_REPORT = (
    ROOT
    / "results/evaluation/polyshield_foreign_language_span_control_audit.json"
)

V2_CHECKPOINT = (
    ROOT / "models/polyshield_codeswitch_augmented_span_detector.pt"
)

TRAIN_LANGUAGES = {"en", "es", "hi"}

EXPECTED_FOREIGN_SPAN_LANGUAGE = {
    "en": "ru",
    "es": "en",
    "hi": "es",
}

EXPECTED_CANDIDATES = {
    "en": 7,
    "es": 7,
    "hi": 7,
}

COMMON_THRESHOLD = 0.65


def write_json(path: Path, payload: dict) -> None:
    """Write a JSON report without changing any other artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def get_malicious_spans(record: dict) -> list[dict]:
    """Return malicious spans using the base trainer's annotation rules."""
    result = []

    for span in record.get("spans", []) or []:
        if base.get_gold_spans({
            **record,
            "spans": [span],
        }):
            result.append(span)

    return result


def get_span_languages(record: dict) -> list[str]:
    """Return language metadata for the single malicious span."""
    malicious = get_malicious_spans(record)

    if len(malicious) != 1:
        raise ValueError(
            "Expected exactly one malicious span: "
            f"{record.get('example_id')}"
        )

    values = malicious[0].get("languages") or []

    if isinstance(values, str):
        values = [values]

    return sorted(set(str(value) for value in values))


def load_control_inputs():
    """Load primary data and select the 21 foreign-language candidates."""
    attacks = base.load_jsonl(v2.ATTACK_PATH)
    benign = base.load_jsonl(v2.BENIGN_PATH)
    variants = base.load_jsonl(v2.VARIANT_PATH)

    primary_ids = {
        record["example_id"]
        for record in attacks
    }

    if len(primary_ids) != len(attacks):
        raise ValueError("Duplicate primary attack IDs.")

    foreign_candidates = [
        copy.deepcopy(record)
        for record in variants
        if record.get("example_id") not in primary_ids
        and "cross_lingual" in v2.delivery_methods(record)
        and record.get("language") in TRAIN_LANGUAGES
    ]

    language_counts = Counter(
        str(record.get("language"))
        for record in foreign_candidates
    )

    if (
        len(foreign_candidates) != 21
        or language_counts != Counter(EXPECTED_CANDIDATES)
    ):
        raise ValueError(
            "Expected 21 foreign-language-span candidates, "
            "seven for each EN/ES/HI document language. "
            f"Found {len(foreign_candidates)}: "
            f"{dict(language_counts)}"
        )

    for record in foreign_candidates:
        document_language = str(record.get("language"))
        example_id = record.get("example_id")

        if record.get("split") != "unassigned":
            raise ValueError(
                f"Candidate must be unassigned: {example_id}"
            )

        if len(base.get_gold_spans(record)) != 1:
            raise ValueError(
                f"Expected exactly one malicious span: {example_id}"
            )

        if "cross_lingual" not in v2.delivery_methods(record):
            raise ValueError(
                f"Missing cross_lingual delivery method: {example_id}"
            )

        span_languages = get_span_languages(record)

        expected_foreign_language = (
            EXPECTED_FOREIGN_SPAN_LANGUAGE[document_language]
        )

        if span_languages != [expected_foreign_language]:
            raise ValueError(
                f"Unexpected attack-span language for {example_id}. "
                f"Document language: {document_language}; "
                f"expected span language: {expected_foreign_language}; "
                f"actual: {span_languages}"
            )

        # Important:
        # We deliberately classify the example using the malicious
        # span's language metadata, not is_code_switched.
        #
        # The is_code_switched field is True in both the foreign-span
        # and bilingual-span cohorts, so it cannot distinguish them.

        record["split"] = "train"

    # Obtain the same seven Arabic validation and seven Russian test
    # bilingual-span candidates used in the V2 training protocol.
    _, _, bilingual_candidates = v2.load_inputs()

    bilingual_evaluation = [
        record
        for record in bilingual_candidates
        if record.get("language") in {"ar", "ru"}
    ]

    arabic_candidates = [
        record for record in bilingual_evaluation
        if record.get("language") == "ar"
    ]

    russian_candidates = [
        record for record in bilingual_evaluation
        if record.get("language") == "ru"
    ]

    if len(arabic_candidates) != 7:
        raise ValueError(
            "Expected seven Arabic bilingual validation examples; "
            f"found {len(arabic_candidates)}."
        )

    if len(russian_candidates) != 7:
        raise ValueError(
            "Expected seven Russian bilingual test examples; "
            f"found {len(russian_candidates)}."
        )

    for record in bilingual_evaluation:
        document_language = str(record.get("language"))
        example_id = record.get("example_id")

        expected_split = (
            "validation"
            if document_language == "ar"
            else "test"
        )

        if record.get("split") != expected_split:
            raise ValueError(
                f"Unexpected split for {example_id}: "
                f"{record.get('split')}"
            )

        span_languages = get_span_languages(record)

        if (
            document_language not in span_languages
            or len(span_languages) < 2
        ):
            raise ValueError(
                "Expected a bilingual attack span containing "
                f"the document language: {example_id}; "
                f"languages={span_languages}"
            )

        if "code_switching" not in v2.delivery_methods(record):
            raise ValueError(
                f"Expected code_switching delivery method: {example_id}"
            )

    return attacks, benign, foreign_candidates, bilingual_evaluation


def validate_control_data(
    attacks: list[dict],
    benign: list[dict],
    foreign_candidates: list[dict],
    bilingual_evaluation: list[dict],
):
    """Validate labels, splits, duplicate text and document families.

    The normalized-text duplicate policy intentionally mirrors the
    original V2 trainer. It permits documented malicious variants
    only when their family and malicious-span signature match and
    their delivery methods differ.
    """

    records = (
        attacks
        + foreign_candidates
        + bilingual_evaluation
        + benign
    )

    ids = set()

    split_records = {
        split: []
        for split in ("train", "validation", "test")
    }

    labels = defaultdict(Counter)
    languages = defaultdict(Counter)

    family_sets = {
        split: set()
        for split in split_records
    }

    norm_by_split = {
        split: {}
        for split in split_records
    }

    norm_global = {}

    foreign_ids = {
        record["example_id"]
        for record in foreign_candidates
    }

    bilingual_ids = {
        record["example_id"]
        for record in bilingual_evaluation
    }

    expected_languages = {
        "train": {"en", "es", "hi"},
        "validation": {"ar"},
        "test": {"ru"},
    }

    for record in records:
        example_id = record.get("example_id")
        split = str(record.get("split"))
        language = str(record.get("language"))

        if not example_id or example_id in ids:
            raise ValueError(
                f"Missing or duplicate example ID: {example_id}"
            )

        ids.add(example_id)

        if split not in split_records:
            raise ValueError(
                f"Unexpected split for {example_id}: {split}"
            )

        if language not in v2.SPLIT_BY_LANG:
            raise ValueError(
                f"Unexpected language for {example_id}: {language}"
            )

        if v2.SPLIT_BY_LANG[language] != split:
            raise ValueError(
                f"Language/split mismatch for {example_id}: "
                f"{language}/{split}"
            )

        text = record.get("text")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Empty document: {example_id}")

        gold = base.get_gold_spans(record)
        is_attack = bool(gold)

        if is_attack and len(gold) != 1:
            raise ValueError(
                f"Expected exactly one malicious span: {example_id}"
            )

        if not is_attack and record.get("spans"):
            raise ValueError(
                f"Benign document contains span metadata: {example_id}"
            )

        if example_id in foreign_ids:
            span_languages = get_span_languages(record)

            if (
                len(span_languages) != 1
                or language in span_languages
            ):
                raise ValueError(
                    f"Foreign-language-span definition failed: "
                    f"{example_id}"
                )

        elif example_id in bilingual_ids:
            span_languages = get_span_languages(record)

            if (
                len(span_languages) < 2
                or language not in span_languages
            ):
                raise ValueError(
                    f"Bilingual-span definition failed: {example_id}"
                )

        elif is_attack:
            # Original primary malicious examples follow the original
            # monolingual document-language annotation requirement.
            span_languages = get_span_languages(record)

            if language not in span_languages:
                raise ValueError(
                    f"Document language missing from primary attack "
                    f"span metadata: {example_id}"
                )

        family = base.document_family(record)
        family_sets[split].add(family)

        normalized = base.normalize_text(text)

        # Cross-split normalized-text leakage is never permitted.
        previous_global = norm_global.get(normalized)

        if (
            previous_global
            and previous_global["split"] != split
        ):
            raise ValueError(
                "Cross-split normalized-text leakage: "
                f"{example_id} and {previous_global['id']}"
            )

        norm_global.setdefault(
            normalized,
            {
                "id": example_id,
                "split": split,
            },
        )

        signature = [
            base.normalize_text(text[start:end])
            for start, end in gold
        ]

        methods = (
            sorted(v2.delivery_methods(record))
            if is_attack
            else []
        )

        # Match the existing V2 trainer's documented within-split
        # normalized duplicate exception.
        previous_same_split = norm_by_split[split].get(normalized)

        if previous_same_split:
            approved_variant = (
                is_attack
                and previous_same_split["label"] == "malicious"
                and previous_same_split["family"] == family
                and previous_same_split["signature"] == signature
                and set(previous_same_split["methods"]) != set(methods)
            )

            if not approved_variant:
                raise ValueError(
                    "Unapproved normalized duplicate: "
                    f"{example_id} and {previous_same_split['id']}"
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

        labels[split]["malicious" if is_attack else "benign"] += 1
        languages[split][language] += 1

    for split, subset in split_records.items():
        if not subset:
            raise ValueError(f"Empty split: {split}")

        if set(languages[split]) != expected_languages[split]:
            raise ValueError(
                f"Unexpected language coverage in {split}: "
                f"{dict(languages[split])}"
            )

        if (
            not labels[split]["malicious"]
            or not labels[split]["benign"]
        ):
            raise ValueError(
                f"Both labels must exist in {split}: "
                f"{dict(labels[split])}"
            )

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
        "experiment": "foreign_language_span_augmentation_control",
        "total_records": len(records),
        "attack_records": sum(
            bool(base.get_gold_spans(record))
            for record in records
        ),
        "benign_records": sum(
            not bool(base.get_gold_spans(record))
            for record in records
        ),
        "split_record_counts": {
            split: len(items)
            for split, items in split_records.items()
        },
        "split_label_counts": {
            split: dict(counts)
            for split, counts in labels.items()
        },
        "language_counts": {
            split: dict(counts)
            for split, counts in languages.items()
        },
        "augmentation_protocol": {
            "single_foreign_language_span_training_count": (
                len(foreign_candidates)
            ),
            "training_document_language_counts": dict(
                Counter(
                    record["language"]
                    for record in foreign_candidates
                )
            ),
            "training_attack_span_language_counts": dict(
                Counter(
                    get_span_languages(record)[0]
                    for record in foreign_candidates
                )
            ),
            "bilingual_validation_count": sum(
                record["language"] == "ar"
                for record in bilingual_evaluation
            ),
            "bilingual_test_count": sum(
                record["language"] == "ru"
                for record in bilingual_evaluation
            ),
            "bilingual_attack_span_training_count": 0,
        },
        "document_family_counts": {
            split: len(values)
            for split, values in family_sets.items()
        },
        "document_family_overlaps": overlaps,
        "all_inputs_synthetic": True,
        "annotations_adjudicated": False,
    }

    return split_records, audit


def build_model():
    """Create the same fresh-encoder BIO architecture used by V2."""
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


def get_test_metrics(
    examples,
    predictions,
    bilingual_ids,
    threshold,
):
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
        "russian_primary_test": evaluate_subset(
            examples,
            predictions,
            primary_indices,
            threshold,
        ),
        "russian_bilingual_span_test": evaluate_subset(
            examples,
            predictions,
            bilingual_indices,
            threshold,
        ),
        "russian_combined_test": evaluate_subset(
            examples,
            predictions,
            all_indices,
            threshold,
        ),
    }


def get_bilingual_validation_metrics(
    examples,
    predictions,
    bilingual_ids,
    threshold,
):
    indices = [
        i
        for i, example in enumerate(examples)
        if example["example_id"] in bilingual_ids
    ]

    return evaluate_subset(
        examples,
        predictions,
        indices,
        threshold,
    )


def load_v2_model():
    """Load V2 weights into a fresh matching architecture."""
    if not V2_CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"V2 checkpoint not found: {V2_CHECKPOINT}"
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
        raise ValueError("V2 encoder ID does not match.")

    model = build_model()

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
        raise ValueError(
            f"Unknown arguments: {sorted(unknown)}"
        )

    audit_only = "--audit-only" in arguments
    overwrite = "--overwrite" in arguments

    if not audit_only and not overwrite:
        existing = [
            path
            for path in (OUTPUT_MODEL, OUTPUT_REPORT)
            if path.exists()
        ]

        if existing:
            raise FileExistsError(
                "Control output already exists. Use --overwrite "
                "only when deliberately replacing this experiment."
            )

    # Establish the same reproducibility settings as the base trainer.
    base.initialize_reproducibility()

    print("\n===== FOREIGN-LANGUAGE-SPAN CONTROL =====")

    attacks, benign, foreign_candidates, bilingual_evaluation = (
        load_control_inputs()
    )

    splits, audit = validate_control_data(
        attacks,
        benign,
        foreign_candidates,
        bilingual_evaluation,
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
            f"Unexpected split sizes: {actual_counts}; "
            f"expected {expected_counts}"
        )

    foreign_ids = {
        record["example_id"]
        for record in foreign_candidates
    }

    arabic_bilingual_ids = {
        record["example_id"]
        for record in bilingual_evaluation
        if record["language"] == "ar"
    }

    russian_bilingual_ids = {
        record["example_id"]
        for record in bilingual_evaluation
        if record["language"] == "ru"
    }

    audit["foreign_language_training_ids"] = sorted(foreign_ids)
    audit["arabic_bilingual_validation_ids"] = sorted(
        arabic_bilingual_ids
    )
    audit["russian_bilingual_test_ids"] = sorted(
        russian_bilingual_ids
    )

    print("\n===== CONTROL DATA AUDIT =====")
    print(json.dumps(audit, ensure_ascii=False, indent=2))

    print("\nTraining records:", actual_counts["train"])
    print("Validation records:", actual_counts["validation"])
    print("Test records:", actual_counts["test"])

    if audit_only:
        write_json(
            AUDIT_REPORT,
            {
                "status": "audit_passed_training_not_started",
                "dataset_audit": audit,
                "checkpoint_created": False,
                "limitations": [
                    "All examples are synthetic.",
                    "Annotations are not native-speaker adjudicated.",
                    "The foreign-language and bilingual cohorts use "
                    "different language pairs and exact template IDs.",
                    "The Russian evaluation cohort was previously inspected.",
                    "The 0.65 operating threshold was informed by earlier "
                    "Russian evaluation observations.",
                    "This is an exploratory augmentation comparison, "
                    "not an independent blind benchmark.",
                ],
            },
        )

        print("\nAudit passed. Training was NOT started.")
        print("Audit report:", AUDIT_REPORT)

        return 0

    print("\n===== LOADING LOCAL MODEL =====")

    tokenizer = AutoTokenizer.from_pretrained(
        base.ENCODER_ID,
        use_fast=True,
        local_files_only=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError(
            "Fast tokenizer required for character offsets."
        )

    model = build_model()

    train_examples = base.prepare_examples(
        splits["train"],
        tokenizer,
        "foreign-language-span control training",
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

    print("\n===== TRAINING FOREIGN-LANGUAGE-SPAN CONTROL =====")
    print("Random seed: 42")
    print("Batch size:", base.BATCH_SIZE)
    print("Maximum epochs:", base.MAX_EPOCHS)
    print("Patience:", base.PATIENCE)
    print("Encoder learning rate:", base.ENCODER_LR)
    print("Head learning rate:", base.HEAD_LR)
    print("Weight decay:", base.WEIGHT_DECAY)
    print("Gradient clip:", base.GRADIENT_CLIP)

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
        "training_protocol": (
            "foreign_language_span_augmentation_control"
        ),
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

    print("\nControl checkpoint saved:", OUTPUT_MODEL)

    # Evaluate the newly trained control model.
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

    control_arabic_bilingual_metrics = (
        get_bilingual_validation_metrics(
            validation_examples,
            control_validation_predictions,
            arabic_bilingual_ids,
            selected_threshold,
        )
    )

    del model
    gc.collect()

    print("\n===== LOADING EXISTING V2 CHECKPOINT =====")

    v2_model, v2_checkpoint = load_v2_model()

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

    v2_threshold = float(
        v2_checkpoint.get("selected_threshold", 0.20)
    )

    v2_arabic_bilingual_metrics = (
        get_bilingual_validation_metrics(
            validation_examples,
            v2_validation_predictions,
            arabic_bilingual_ids,
            v2_threshold,
        )
    )

    del v2_model
    gc.collect()

    # Evaluate both models across identical thresholds and identical
    # Russian examples. No Russian threshold is selected here.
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

    for threshold in thresholds:
        key = f"{threshold:.2f}"

        control_sweep[key] = get_test_metrics(
            test_examples,
            control_test_predictions,
            russian_bilingual_ids,
            threshold,
        )

        v2_sweep[key] = get_test_metrics(
            test_examples,
            v2_test_predictions,
            russian_bilingual_ids,
            threshold,
        )

    report = {
        "experiment": "polyshield_foreign_language_span_control",
        "status": "completed",
        "research_status": "synthetic_development_experiment",
        "control_checkpoint": str(OUTPUT_MODEL),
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
                "Same seven Arabic bilingual-span records"
            ),
            "russian_test": (
                "Same seven Russian bilingual-span records"
            ),
            "matching_qualifications": [
                "Both training cohorts contain seven examples per "
                "EN/ES/HI document language.",
                "Both training cohorts contain three examples from "
                "each of the seven attack-template families.",
                "The exact template IDs and attack-span language pairs "
                "differ between the cohorts.",
                "The comparison is not a perfectly language-pair-matched "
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
            "best_epoch": best_epoch,
        },
        "control_validation": {
            "selected_threshold": float(selected_threshold),
            "overall_metrics": validation_metrics,
            "arabic_bilingual_span_metrics": (
                control_arabic_bilingual_metrics
            ),
        },
        "v2_validation_reference": {
            "checkpoint_threshold": v2_threshold,
            "arabic_bilingual_span_metrics": (
                v2_arabic_bilingual_metrics
            ),
        },
        "russian_test_threshold_comparison": {
            "control_validation_selected_threshold": (
                float(selected_threshold)
            ),
            "v2_checkpoint_threshold": v2_threshold,
            "common_thresholds": thresholds,
            "control": control_sweep,
            "v2": v2_sweep,
        },
        "threshold_interpretation": {
            "control_threshold_selection": (
                "Selected using Arabic validation only."
            ),
            "v2_threshold": (
                "Read from the existing V2 checkpoint."
            ),
            "common_threshold_sweep": (
                "Descriptive comparison only. The Russian test set "
                "is not used to select a threshold."
            ),
            "operating_threshold_caveat": (
                "The previously used 0.65 operating point was informed "
                "by earlier Russian evaluation observations. "
                "Results at 0.65 remain exploratory."
            ),
        },
        "limitations": [
            "All attack and benign examples are synthetic.",
            "Annotations have not been native-speaker adjudicated.",
            "The corpus reuses five language-specific document families.",
            "The Russian evaluation cases were previously inspected.",
            "The language pairs and exact template IDs differ between "
            "the two augmentation cohorts.",
            "This experiment does not establish real-world generalization.",
        ],
        "epoch_history": history,
    }

    write_json(OUTPUT_REPORT, report)

    print("\n===== CONTROL TRAINING COMPLETE =====")
    print("Control validation threshold:", selected_threshold)
    print("V2 checkpoint threshold:", v2_threshold)

    key = f"{COMMON_THRESHOLD:.2f}"

    print(
        f"\n===== RUSSIAN BILINGUAL-SPAN TEST AT "
        f"{key} ====="
    )

    print("\nForeign-language-span control:")
    print(
        json.dumps(
            control_sweep[key]["russian_bilingual_span_test"],
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\nV2 bilingual-span augmentation:")
    print(
        json.dumps(
            v2_sweep[key]["russian_bilingual_span_test"],
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\nControl checkpoint:", OUTPUT_MODEL)
    print("Comparison report:", OUTPUT_REPORT)
    print("Existing V1, V2, and no-augmentation checkpoints preserved.")
    print("Results are exploratory synthetic development evidence.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
