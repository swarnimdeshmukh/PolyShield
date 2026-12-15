
#!/usr/bin/env python3
"""
PolyShield — TechQA English-Only Language Manifest V2

Processes all 28,481 TechQA documents using the verified local
fastText language-identification model.

V2 improvements:
    1. Flags every document containing non-Latin letters.
    2. Applies the non-Latin check BEFORE the minimum-length check.
    3. Uses conservative English confidence and margin thresholds.
    4. Preserves top-three language predictions.
    5. Groups normalized duplicate documents deterministically.
    6. Selects a canonical document within every duplicate family.
    7. Preserves original document IDs and content hashes.
    8. Does not modify the original source corpus.
    9. Preserves V1 artifacts by writing separate V2 files.
    10. Does not create an approved training-data export.

Outputs:
    data/manifests/techqa_language_manifest_v2.jsonl

    results/source_audits/techqa_language_manifest_v2.json

Run from the PolyShield project root:
    .venv/bin/python scripts/build_techqa_language_manifest.py
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata

from collections import Counter, defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import fasttext

from datasets import DownloadConfig, load_dataset


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ID = "bowang0911/TechQA-RAG-Eval"
DATASET_CONFIG = "corpus"
DATASET_SPLIT = "train"

SOURCE_ID = "SRC-008"

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "language_id"
    / "lid.176.ftz"
)

EXPECTED_MODEL_SHA256 = (
    "8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83"
)

# V2 output paths. V1 is not overwritten.
MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "techqa_language_manifest_v2.jsonl"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "results"
    / "source_audits"
    / "techqa_language_manifest_v2.json"
)


# ==========================================================
# 2. CLASSIFICATION POLICY
# ==========================================================

MINIMUM_LETTERS = 80

MINIMUM_ENGLISH_CONFIDENCE = 0.80

MINIMUM_CONFIDENCE_MARGIN = 0.20

# Strict English-only script policy:
# Any non-Latin letter triggers review.
MAX_NON_LATIN_LETTER_RATIO = 0.0

TOP_LANGUAGE_PREDICTIONS = 3


# ==========================================================
# 3. HASHING UTILITIES
# ==========================================================

def sha256_text(text: str) -> str:
    """SHA-256 of the exact original text."""

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def normalized_text(text: str) -> str:
    """
    Normalize only for duplicate detection.

    Never use this normalized string as replacement source text.
    """

    value = unicodedata.normalize(
        "NFKC",
        text,
    )

    return " ".join(
        value.casefold().split()
    )


def sha256_file(path: Path) -> str:
    """Calculate the SHA-256 checksum of a file."""

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


# ==========================================================
# 4. SOURCE DOCUMENT UTILITIES
# ==========================================================

def extract_title(text: str) -> str:
    """Extract the embedded Title field."""

    match = re.search(
        r"(?im)^\s*Title:\s*(.*?)\s*$",
        text,
    )

    if match:
        return match.group(1).strip()

    return ""


def prepare_language_text(text: str) -> str:
    """
    Prepare text only for fastText inference.

    The original source document is never changed.
    """

    value = text.replace("\x00", " ")

    value = re.sub(
        r"\s+",
        " ",
        value,
    )

    return value.strip()


# ==========================================================
# 5. UNICODE SCRIPT ANALYSIS
# ==========================================================

def analyze_script(text: str) -> dict[str, Any]:
    """
    Identify Latin and non-Latin Unicode letters.

    Accented Latin letters remain Latin.

    A single non-Latin letter is sufficient to flag
    the document under the V2 strict policy.
    """

    latin_letters = 0
    non_latin_letters = 0

    non_latin_examples = Counter()

    non_latin_scripts = Counter()

    for character in text:

        if not unicodedata.category(
            character
        ).startswith("L"):
            continue

        unicode_name = unicodedata.name(
            character,
            "UNKNOWN",
        )

        if "LATIN" in unicode_name:

            latin_letters += 1

        else:

            non_latin_letters += 1

            non_latin_examples[
                character
            ] += 1

            # Diagnostic script grouping.
            if "HIRAGANA" in unicode_name:
                script = "Hiragana"
            elif "KATAKANA" in unicode_name:
                script = "Katakana"
            elif "HANGUL" in unicode_name:
                script = "Hangul"
            elif (
                "CJK" in unicode_name
                or "IDEOGRAPH" in unicode_name
            ):
                script = "CJK"
            elif "CYRILLIC" in unicode_name:
                script = "Cyrillic"
            elif "GREEK" in unicode_name:
                script = "Greek"
            elif "ARABIC" in unicode_name:
                script = "Arabic"
            elif "HEBREW" in unicode_name:
                script = "Hebrew"
            elif "DEVANAGARI" in unicode_name:
                script = "Devanagari"
            elif "BENGALI" in unicode_name:
                script = "Bengali"
            elif "TAMIL" in unicode_name:
                script = "Tamil"
            elif "TELUGU" in unicode_name:
                script = "Telugu"
            elif "THAI" in unicode_name:
                script = "Thai"
            else:
                script = "Other_non_Latin"

            non_latin_scripts[script] += 1

    total_letters = (
        latin_letters + non_latin_letters
    )

    ratio = (
        non_latin_letters / total_letters
        if total_letters
        else 0.0
    )

    return {
        "alphabetic_characters": total_letters,
        "latin_letters": latin_letters,
        "non_latin_letters": non_latin_letters,
        "non_latin_letter_ratio": round(
            ratio,
            6,
        ),
        "non_latin_script_counts": dict(
            sorted(non_latin_scripts.items())
        ),
        "non_latin_character_examples": [
            {
                "character": character,
                "unicode_name": unicodedata.name(
                    character,
                    "UNKNOWN",
                ),
                "count": count,
            }
            for character, count
            in non_latin_examples.most_common(10)
        ],
    }


# ==========================================================
# 6. FASTTEXT LANGUAGE IDENTIFICATION
# ==========================================================

def identify_language(
    model,
    original_text: str,
) -> dict[str, Any]:
    """
    Identify document language and make a conservative decision.

    Important ordering:
        1. Non-Latin script check.
        2. Minimum-length check.
        3. English confidence check.
        4. Other language / uncertainty checks.

    Therefore, no non-Latin document can become an English candidate.
    """

    inference_text = prepare_language_text(
        original_text
    )

    script_info = analyze_script(
        inference_text
    )

    alphabetic_count = script_info[
        "alphabetic_characters"
    ]

    non_latin_ratio = script_info[
        "non_latin_letter_ratio"
    ]

    non_latin_count = script_info[
        "non_latin_letters"
    ]

    # ----------------------------------------------
    # Predict language
    # ----------------------------------------------

    if inference_text and alphabetic_count > 0:

        labels, probabilities = model.predict(
            inference_text,
            k=TOP_LANGUAGE_PREDICTIONS,
        )

    else:

        labels = []
        probabilities = []

    predictions = []

    for label, probability in zip(
        labels,
        probabilities,
    ):

        raw_probability = float(
            probability
        )

        bounded_probability = min(
            1.0,
            max(
                0.0,
                raw_probability,
            ),
        )

        predictions.append(
            {
                "language": label.replace(
                    "__label__",
                    "",
                ),
                "confidence_raw": raw_probability,
                "confidence_bounded": bounded_probability,
            }
        )

    # ----------------------------------------------
    # No prediction
    # ----------------------------------------------

    if not predictions:

        return {
            **script_info,
            "top_language": None,
            "top_confidence_raw": None,
            "confidence_margin": None,
            "predictions": [],
            "decision": "review_uncertain",
            "decision_reason": (
                "No usable language prediction was returned."
            ),
        }

    first = predictions[0]

    second_confidence = (
        predictions[1]["confidence_bounded"]
        if len(predictions) > 1
        else 0.0
    )

    top_confidence = first[
        "confidence_bounded"
    ]

    confidence_margin = (
        top_confidence - second_confidence
    )

    top_language = first["language"]

    # ==================================================
    # CLASSIFICATION ORDER — DO NOT REARRANGE
    # ==================================================

    # RULE 1: Any non-Latin letter goes to review.
    # This overrides all model confidence predictions.

    if (
        non_latin_count > 0
        or non_latin_ratio > MAX_NON_LATIN_LETTER_RATIO
    ):

        decision = "review_non_latin_script"

        reason = (
            "Document contains at least one non-Latin "
            "letter. Excluded from the strict English-only "
            "candidate pool."
        )

    # RULE 2: Short or sparse text goes to review.

    elif alphabetic_count < MINIMUM_LETTERS:

        decision = "review_sparse_or_short"

        reason = (
            f"Document contains {alphabetic_count} alphabetic "
            f"characters; minimum required is {MINIMUM_LETTERS}."
        )

    # RULE 3: High-confidence English.

    elif (
        top_language == "en"
        and top_confidence >= MINIMUM_ENGLISH_CONFIDENCE
        and confidence_margin >= MINIMUM_CONFIDENCE_MARGIN
    ):

        decision = "english_candidate"

        reason = (
            "English is the top language prediction and "
            "meets confidence, confidence-margin and "
            "strict Latin-script requirements."
        )

    # RULE 4: Possible English but not confident enough.

    elif (
        top_language == "en"
        and top_confidence >= 0.50
    ):

        decision = "review_english_uncertain"

        reason = (
            "English is the top prediction but fails one "
            "or more English eligibility confidence thresholds."
        )

    # RULE 5: Confidently identified non-English language.

    elif (
        top_language != "en"
        and top_confidence >= 0.80
    ):

        decision = "exclude_non_english"

        reason = (
            f"Top language prediction is {top_language!r} "
            "with high confidence."
        )

    # RULE 6: Everything else remains uncertain.

    else:

        decision = "review_uncertain"

        reason = (
            "Language prediction does not meet the "
            "English inclusion or non-English exclusion thresholds."
        )

    return {
        **script_info,
        "top_language": top_language,
        "top_confidence_raw": first["confidence_raw"],
        "confidence_margin": round(
            confidence_margin,
            6,
        ),
        "predictions": predictions,
        "decision": decision,
        "decision_reason": reason,
    }


# ==========================================================
# 7. DUPLICATE FAMILY CONSTRUCTION
# ==========================================================

def assign_duplicate_families(
    records: list[dict],
) -> list[dict]:
    """
    Group records by normalized-text SHA-256.

    Canonical record selection is deterministic:
        Lexicographically smallest document ID.

    Original records remain untouched in the source corpus.
    """

    groups = defaultdict(list)

    for record in records:

        groups[
            record["normalized_text_sha256"]
        ].append(record)

    duplicate_group_report = []

    alias_count = 0

    for normalized_hash, members in groups.items():

        sorted_members = sorted(
            members,
            key=lambda item: item["document_id"],
        )

        canonical_id = sorted_members[0][
            "document_id"
        ]

        family_id = (
            f"techqa-family-{normalized_hash[:20]}"
        )

        for record in sorted_members:

            is_canonical = (
                record["document_id"] == canonical_id
            )

            record["document_family_id"] = family_id

            record["canonical_document_id"] = canonical_id

            record["duplicate_group_size"] = len(
                sorted_members
            )

            record["is_canonical"] = is_canonical

            record["is_duplicate_alias"] = not is_canonical

            if is_canonical:

                record["candidate_status"] = (
                    record["language"]["decision"]
                )

            else:

                record["candidate_status"] = (
                    "duplicate_alias"
                )

                alias_count += 1

        if len(sorted_members) > 1:

            duplicate_group_report.append(
                {
                    "duplicate_group_id": (
                        f"techqa-duplicate-{normalized_hash[:20]}"
                    ),
                    "normalized_text_sha256": normalized_hash,
                    "document_family_id": family_id,
                    "canonical_document_id": canonical_id,
                    "document_ids": [
                        item["document_id"]
                        for item in sorted_members
                    ],
                    "group_size": len(sorted_members),
                    "alias_count": len(sorted_members) - 1,
                }
            )

    duplicate_group_report.sort(
        key=lambda item: item["duplicate_group_id"]
    )

    return duplicate_group_report


# ==========================================================
# 8. MAIN MANIFEST BUILDER
# ==========================================================

def main() -> int:

    print(
        "\n========== TECHQA LANGUAGE MANIFEST V2 =========="
    )

    # ------------------------------------------------------
    # Verify model file
    # ------------------------------------------------------

    if not MODEL_PATH.is_file():

        raise SystemExit(
            f"Language model not found: {MODEL_PATH}"
        )

    model_hash = sha256_file(
        MODEL_PATH
    )

    if model_hash != EXPECTED_MODEL_SHA256:

        raise SystemExit(
            "FASTTEXT MODEL CHECKSUM MISMATCH.\n"
            f"Expected: {EXPECTED_MODEL_SHA256}\n"
            f"Actual:   {model_hash}"
        )

    print("Model checksum verified.")

    model = fasttext.load_model(
        str(MODEL_PATH)
    )

    language_label_count = len(
        model.get_labels()
    )

    if language_label_count != 176:

        raise SystemExit(
            f"Expected 176 labels, found {language_label_count}."
        )

    fasttext_version = version(
        "fasttext-wheel"
    )

    # ------------------------------------------------------
    # Load TechQA locally
    # ------------------------------------------------------

    print(
        "Loading TechQA from the existing local cache..."
    )

    dataset = load_dataset(
        DATASET_ID,
        DATASET_CONFIG,
        split=DATASET_SPLIT,
        download_mode="reuse_dataset_if_exists",
        download_config=DownloadConfig(
            local_files_only=True
        ),
    )

    expected_columns = {
        "_id",
        "title",
        "text",
    }

    missing_columns = (
        expected_columns - set(dataset.column_names)
    )

    if missing_columns:

        raise SystemExit(
            f"Unexpected corpus schema: {missing_columns}"
        )

    original_document_count = len(
        dataset
    )

    dataset_fingerprint = getattr(
        dataset,
        "_fingerprint",
        None,
    )

    print(
        "Documents loaded:",
        original_document_count,
    )

    # ------------------------------------------------------
    # Process every record
    # ------------------------------------------------------

    records = []

    seen_ids = set()

    language_counts = Counter()

    decision_counts = Counter()

    non_latin_document_count = 0

    print(
        "\n========== LANGUAGE CLASSIFICATION =========="
    )

    for index, row in enumerate(dataset):

        document_id = str(
            row.get("_id") or ""
        ).strip()

        original_text = str(
            row.get("text") or ""
        )

        if not document_id:

            raise SystemExit(
                f"Empty document ID at row {index}."
            )

        if document_id in seen_ids:

            raise SystemExit(
                f"Duplicate document ID found: {document_id}"
            )

        seen_ids.add(document_id)

        title = extract_title(
            original_text
        )

        exact_hash = sha256_text(
            original_text
        )

        normalized_hash = sha256_text(
            normalized_text(original_text)
        )

        language_result = identify_language(
            model,
            original_text,
        )

        language_counts[
            language_result["top_language"] or "unknown"
        ] += 1

        decision = language_result["decision"]

        decision_counts[decision] += 1

        if language_result["non_latin_letters"] > 0:
            non_latin_document_count += 1

        record = {
            "manifest_version": "2.0",

            "source_id": SOURCE_ID,

            "dataset_id": DATASET_ID,

            "dataset_config": DATASET_CONFIG,

            "dataset_split": DATASET_SPLIT,

            "source_row_index": index,

            "document_id": document_id,

            "title": title,

            "text_length_characters": len(
                original_text
            ),

            "raw_text_sha256": exact_hash,

            "normalized_text_sha256": normalized_hash,

            "language": language_result,

            "document_family_id": None,

            "canonical_document_id": None,

            "duplicate_group_size": None,

            "is_canonical": None,

            "is_duplicate_alias": None,

            "candidate_status": None,

            # Manifest contains metadata and hashes only.
            # Original document bodies are not exported.
            "raw_text_exported": False,
        }

        records.append(record)

        if (index + 1) % 5000 == 0:

            print(
                f"Processed {index + 1:,}/{original_document_count:,}"
            )

    # ------------------------------------------------------
    # Verify all non-Latin records are flagged
    # ------------------------------------------------------

    review_non_latin = decision_counts[
        "review_non_latin_script"
    ]

    if review_non_latin != non_latin_document_count:

        raise SystemExit(
            "STRICT SCRIPT POLICY FAILURE: "
            f"{non_latin_document_count} non-Latin documents found, "
            f"but only {review_non_latin} flagged."
        )

    # ------------------------------------------------------
    # Construct duplicate families
    # ------------------------------------------------------

    print(
        "\n========== DUPLICATE FAMILY CONSTRUCTION =========="
    )

    duplicate_group_report = assign_duplicate_families(
        records
    )

    alias_count = sum(
        1
        for record in records
        if record["is_duplicate_alias"]
    )

    unique_normalized_text_count = len(
        {
            record["normalized_text_sha256"]
            for record in records
        }
    )

    # ------------------------------------------------------
    # Count canonical English candidates
    # ------------------------------------------------------

    english_candidates_before_dedup = sum(
        1
        for record in records
        if record["language"]["decision"] == "english_candidate"
    )

    unique_english_candidates = sum(
        1
        for record in records
        if (
            record["language"]["decision"] == "english_candidate"
            and record["is_canonical"]
        )
    )

    # Every duplicate alias belongs to a canonical family.
    # Do not treat aliases as independent documents.

    english_candidates_without_non_latin = [
        record
        for record in records
        if (
            record["candidate_status"] == "english_candidate"
            and record["language"]["non_latin_letters"] == 0
            and record["is_canonical"]
        )
    ]

    if len(english_candidates_without_non_latin) != (
        unique_english_candidates
    ):

        raise SystemExit(
            "STRICT ENGLISH VALIDATION FAILED: "
            "An English candidate contains non-Latin letters."
        )

    # ------------------------------------------------------
    # Verify accounting
    # ------------------------------------------------------

    if sum(decision_counts.values()) != original_document_count:

        raise SystemExit(
            "Classification accounting does not match "
            "the original document count."
        )

    if len(records) != original_document_count:

        raise SystemExit(
            "Manifest record count does not match source corpus."
        )

    # ------------------------------------------------------
    # Sort records deterministically
    # ------------------------------------------------------

    records.sort(
        key=lambda item: item["document_id"]
    )

    # ------------------------------------------------------
    # Build aggregate report
    # ------------------------------------------------------

    summary = {
        "total_documents": original_document_count,

        "unique_document_ids": len(seen_ids),

        "unique_normalized_texts": unique_normalized_text_count,

        "duplicate_groups": len(
            duplicate_group_report
        ),

        "duplicate_aliases": alias_count,

        "documents_with_non_latin_letters": (
            non_latin_document_count
        ),

        "non_latin_documents_flagged_for_review": (
            review_non_latin
        ),

        "english_candidates_before_dedup": (
            english_candidates_before_dedup
        ),

        "unique_english_candidates": (
            unique_english_candidates
        ),

        "likely_non_english_excluded": (
            decision_counts["exclude_non_english"]
        ),

        "english_uncertain_review": (
            decision_counts["review_english_uncertain"]
        ),

        "non_latin_script_review": (
            decision_counts["review_non_latin_script"]
        ),

        "other_uncertain_review": (
            decision_counts["review_uncertain"]
        ),

        "short_or_sparse_review": (
            decision_counts["review_sparse_or_short"]
        ),

        "language_distribution": dict(
            sorted(language_counts.items())
        ),

        "decision_distribution": dict(
            sorted(decision_counts.items())
        ),
    }

    # ------------------------------------------------------
    # Manifest and report metadata
    # ------------------------------------------------------

    report = {
        "report_version": "2.0",

        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "source": {
            "source_id": SOURCE_ID,
            "dataset_id": DATASET_ID,
            "dataset_config": DATASET_CONFIG,
            "dataset_split": DATASET_SPLIT,
            "dataset_fingerprint": dataset_fingerprint,
            "original_document_count": original_document_count,
            "source_text_modified": False,
            "source_cache_modified": False,
        },

        "language_model": {
            "model_filename": MODEL_PATH.name,
            "model_sha256": model_hash,
            "fasttext_wheel_version": fasttext_version,
            "language_label_count": language_label_count,
            "model_is_local": True,
        },

        "classification_policy": {
            "english_only": True,
            "minimum_alphabetic_characters": MINIMUM_LETTERS,
            "minimum_english_confidence": MINIMUM_ENGLISH_CONFIDENCE,
            "minimum_confidence_margin": MINIMUM_CONFIDENCE_MARGIN,
            "maximum_non_latin_letter_ratio": (
                MAX_NON_LATIN_LETTER_RATIO
            ),
            "any_non_latin_letter_triggers_review": True,
            "non_latin_check_precedes_length_check": True,
            "uncertain_predictions_require_review": True,
            "original_text_is_preserved": True,
        },

        "summary": summary,

        "duplicate_groups": duplicate_group_report,

        "outputs": {
            "manifest_jsonl": str(
                MANIFEST_PATH.relative_to(PROJECT_ROOT)
            ),
            "report_json": str(
                REPORT_PATH.relative_to(PROJECT_ROOT)
            ),
        },

        "training_and_rights_gate": {
            "source_registry_status": "REVIEW_REQUIRED",
            "approved_for_inclusion": False,
            "redistribution_status": "unknown",
            "approved_training_export_created": False,
            "raw_document_text_exported": False,
            "reason": (
                "This is an eligibility and provenance manifest. "
                "The source-rights review must be resolved before "
                "creating a training-data export."
            ),
        },
    }

    # ------------------------------------------------------
    # Write JSONL atomically
    # ------------------------------------------------------

    MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_temp = MANIFEST_PATH.with_name(
        MANIFEST_PATH.name + ".tmp"
    )

    with manifest_temp.open(
        "w",
        encoding="utf-8",
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )

    manifest_temp.replace(
        MANIFEST_PATH
    )

    # ------------------------------------------------------
    # Write aggregate JSON report atomically
    # ------------------------------------------------------

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_temp = REPORT_PATH.with_name(
        REPORT_PATH.name + ".tmp"
    )

    report_temp.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    report_temp.replace(
        REPORT_PATH
    )

    # ------------------------------------------------------
    # Final output
    # ------------------------------------------------------

    print(
        "\n========== FINAL TECHQA V2 RESULTS =========="
    )

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        )
    )

    print(
        "\n========== STRICT ENGLISH VALIDATION =========="
    )

    print(
        "Non-Latin documents found:",
        non_latin_document_count,
    )

    print(
        "Non-Latin documents flagged:",
        review_non_latin,
    )

    print(
        "English candidates with non-Latin letters:",
        0,
    )

    print(
        "Strict validation:",
        "PASS",
    )

    print(
        "\n========== RIGHTS GATE =========="
    )

    print(
        "Source registry: REVIEW_REQUIRED"
    )

    print(
        "Approved training export: NOT CREATED"
    )

    print(
        "Original TechQA corpus modified: False"
    )

    print(
        "\n========== OUTPUT FILES =========="
    )

    print(
        "Manifest:",
        MANIFEST_PATH.resolve(),
    )

    print(
        "Report:",
        REPORT_PATH.resolve(),
    )

    print(
        "\nTECHQA LANGUAGE MANIFEST V2 COMPLETED."
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
