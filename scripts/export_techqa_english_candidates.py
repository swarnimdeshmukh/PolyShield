
#!/usr/bin/env python3
"""
PolyShield: Verified TechQA English candidate staging export.

Reads:
    data/manifests/techqa_language_manifest_v2.jsonl
    results/source_audits/techqa_language_manifest_v2.json

    Local Hugging Face TechQA corpus cache.

Writes:
    data/staging/techqa_english_candidates_v1.jsonl
    results/source_audits/techqa_candidate_export_v1.json

Safety:
    - Does not modify original TechQA documents.
    - Does not modify V1 or V2 manifests.
    - Does not modify source_registry.jsonl.
    - Does not label documents as benign.
    - Does not assign train/validation/test splits.
    - Does not create an approved training export.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import DownloadConfig, load_dataset


# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

DATASET_ID = "bowang0911/TechQA-RAG-Eval"

MANIFEST_PATH = (
    ROOT / "data/manifests/techqa_language_manifest_v2.jsonl"
)

AUDIT_PATH = (
    ROOT / "results/source_audits/techqa_language_manifest_v2.json"
)

OUTPUT_PATH = (
    ROOT / "data/staging/techqa_english_candidates_v1.jsonl"
)

REPORT_PATH = (
    ROOT / "results/source_audits/techqa_candidate_export_v1.json"
)

MINIMUM_ENGLISH_CONFIDENCE = 0.80
MINIMUM_CONFIDENCE_MARGIN = 0.20

SOURCE_RIGHTS_STATUS = "REVIEW_REQUIRED"


# ==========================================================
# UTILITIES
# ==========================================================

def sha256_text(value: str) -> str:
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def extract_title(text: str) -> str:
    match = re.search(
        r"(?im)^\s*Title:\s*(.*?)\s*$",
        text,
    )
    return match.group(1).strip() if match else ""


def contains_non_latin_letters(text: str) -> bool:
    for character in text:

        if not unicodedata.category(character).startswith("L"):
            continue

        name = unicodedata.name(character, "UNKNOWN")

        if "LATIN" not in name:
            return True

    return False


def read_jsonl(path: Path) -> list[dict[str, Any]]:

    if not path.is_file():
        raise FileNotFoundError(path)

    records = []

    with path.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL at line {line_number}: {exc}"
                ) from exc

    return records


# ==========================================================
# MAIN
# ==========================================================

def main() -> int:

    print("\n========== TECHQA ENGLISH CANDIDATE EXPORT ==========")

    # ------------------------------------------------------
    # Prevent accidental overwrites
    # ------------------------------------------------------

    if OUTPUT_PATH.exists() or REPORT_PATH.exists():
        raise SystemExit(
            "Output already exists. No files were changed.\n"
            f"Existing output: {OUTPUT_PATH}\n"
            f"Existing report: {REPORT_PATH}"
        )

    if not MANIFEST_PATH.is_file():
        raise SystemExit(
            f"V2 manifest not found: {MANIFEST_PATH}"
        )

    if not AUDIT_PATH.is_file():
        raise SystemExit(
            f"V2 audit report not found: {AUDIT_PATH}"
        )

    # ------------------------------------------------------
    # Read V2 audit
    # ------------------------------------------------------

    audit = json.loads(
        AUDIT_PATH.read_text(encoding="utf-8")
    )

    if audit.get("report_version") != "2.0":
        raise SystemExit("Unexpected manifest audit version.")

    if audit["source"]["dataset_id"] != DATASET_ID:
        raise SystemExit("Dataset ID mismatch.")

    expected_total = audit["summary"]["total_documents"]

    expected_candidates = (
        audit["summary"]["unique_english_candidates"]
    )

    if audit["training_and_rights_gate"][
        "source_registry_status"
    ] != SOURCE_RIGHTS_STATUS:

        raise SystemExit(
            "Unexpected source-rights status. "
            "Review before proceeding."
        )

    # ------------------------------------------------------
    # Read V2 manifest
    # ------------------------------------------------------

    print("Loading V2 manifest...")

    manifest = read_jsonl(MANIFEST_PATH)

    print("Manifest records:", len(manifest))

    if len(manifest) != expected_total:
        raise SystemExit(
            "V2 manifest record count does not match audit."
        )

    manifest_by_id = {}

    for record in manifest:

        document_id = record["document_id"]

        if document_id in manifest_by_id:
            raise SystemExit(
                f"Repeated document ID in manifest: {document_id}"
            )

        manifest_by_id[document_id] = record

    # ------------------------------------------------------
    # Load source corpus from local cache
    # ------------------------------------------------------

    print("Loading TechQA from local cache...")

    dataset = load_dataset(
        DATASET_ID,
        "corpus",
        split="train",
        download_mode="reuse_dataset_if_exists",
        download_config=DownloadConfig(
            local_files_only=True
        ),
    )

    if len(dataset) != expected_total:
        raise SystemExit(
            "Source corpus row count changed since V2 audit."
        )

    # ------------------------------------------------------
    # Verify and extract eligible candidates
    # ------------------------------------------------------

    candidates = []

    rejected = {
        "non_canonical": 0,
        "non_english_decision": 0,
        "wrong_language": 0,
        "non_latin_content": 0,
        "low_confidence": 0,
        "low_margin": 0,
        "hash_mismatch": 0,
    }

    source_ids_seen = set()

    for index, row in enumerate(dataset):

        document_id = str(row["_id"]).strip()

        original_text = str(row["text"] or "")

        if document_id in source_ids_seen:
            raise SystemExit(
                f"Duplicate ID in source corpus: {document_id}"
            )

        source_ids_seen.add(document_id)

        manifest_record = manifest_by_id.get(document_id)

        if manifest_record is None:
            raise SystemExit(
                f"Document missing from V2 manifest: {document_id}"
            )

        # ----------------------------------------------
        # Verify source text hash
        # ----------------------------------------------

        actual_hash = sha256_text(original_text)

        expected_hash = manifest_record["raw_text_sha256"]

        if actual_hash != expected_hash:
            rejected["hash_mismatch"] += 1
            raise SystemExit(
                f"Source hash mismatch: {document_id}"
            )

        # ----------------------------------------------
        # Eligibility checks
        # ----------------------------------------------

        if not manifest_record["is_canonical"]:
            rejected["non_canonical"] += 1
            continue

        language_info = manifest_record["language"]

        if manifest_record["candidate_status"] != "english_candidate":
            rejected["non_english_decision"] += 1
            continue

        if language_info["decision"] != "english_candidate":
            rejected["non_english_decision"] += 1
            continue

        if language_info["top_language"] != "en":
            rejected["wrong_language"] += 1
            continue

        if (
            language_info["non_latin_letters"] != 0
            or contains_non_latin_letters(original_text)
        ):
            rejected["non_latin_content"] += 1
            continue

        raw_confidence = float(
            language_info["top_confidence_raw"]
        )

        confidence = min(
            1.0,
            max(0.0, raw_confidence),
        )

        margin = float(
            language_info["confidence_margin"]
        )

        if confidence < MINIMUM_ENGLISH_CONFIDENCE:
            rejected["low_confidence"] += 1
            continue

        if margin < MINIMUM_CONFIDENCE_MARGIN:
            rejected["low_margin"] += 1
            continue

        # ----------------------------------------------
        # Construct candidate record
        # ----------------------------------------------

        candidate = {

            "record_version": "1.0",

            "source": {
                "source_id": "SRC-008",
                "dataset_id": DATASET_ID,
                "dataset_config": "corpus",
                "dataset_split": "train",
                "license_declared": "Apache-2.0",
                "rights_status": SOURCE_RIGHTS_STATUS,
                "redistribution_status": "unknown",
            },

            "example_id": (
                "techqa-"
                + sha256_text(
                    document_id + ":" + actual_hash
                )[:24]
            ),

            "document_id": document_id,

            "document_family_id": (
                manifest_record["document_family_id"]
            ),

            "canonical_document_id": (
                manifest_record["canonical_document_id"]
            ),

            "duplicate_group_size": (
                manifest_record["duplicate_group_size"]
            ),

            "title": extract_title(original_text),

            "text": original_text,

            "text_length_characters": len(original_text),

            "raw_text_sha256": actual_hash,

            "normalized_text_sha256": (
                manifest_record["normalized_text_sha256"]
            ),

            "language": "en",

            "script": "Latn",

            "is_code_switched": False,

            "language_evidence": {
                "model": "fastText lid.176.ftz",
                "top_confidence_raw": raw_confidence,
                "top_confidence_bounded": confidence,
                "confidence_margin": margin,
                "predictions": language_info["predictions"],
            },

            # Security annotation is deliberately absent.
            # These documents are not automatically benign.
            "security_annotation": {
                "status": "not_adjudicated",
                "document_label": "unlabeled",
                "spans": [],
            },

            # Splits are deliberately not assigned here.
            "split": "unassigned",

            "candidate_role": "retrieval_document_candidate",

            "approved_for_training": False,

            "raw_text_modified": False,
        }

        candidates.append(candidate)

        if len(candidates) % 5000 == 0:
            print(
                f"Verified candidates: {len(candidates):,}"
            )

    # ------------------------------------------------------
    # Final consistency checks
    # ------------------------------------------------------

    if len(candidates) != expected_candidates:
        raise SystemExit(
            "Candidate count mismatch.\n"
            f"Expected from V2: {expected_candidates}\n"
            f"Extracted: {len(candidates)}\n"
            f"Rejections: {rejected}"
        )

    candidate_ids = [
        item["document_id"]
        for item in candidates
    ]

    if len(candidate_ids) != len(set(candidate_ids)):
        raise SystemExit(
            "Duplicate candidate document IDs detected."
        )

    family_ids = [
        item["document_family_id"]
        for item in candidates
    ]

    if len(family_ids) != len(set(family_ids)):
        raise SystemExit(
            "Duplicate normalized document families "
            "remain in canonical candidate output."
        )

    if any(
        item["security_annotation"]["document_label"] != "unlabeled"
        for item in candidates
    ):
        raise SystemExit(
            "Unexpected security labels in candidate staging data."
        )

    if any(
        item["split"] != "unassigned"
        for item in candidates
    ):
        raise SystemExit(
            "Unexpected split assignment in candidate staging data."
        )

    # ------------------------------------------------------
    # Deterministic ordering
    # ------------------------------------------------------

    candidates.sort(
        key=lambda item: item["document_id"]
    )

    # ------------------------------------------------------
    # Write candidate JSONL
    # ------------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_output = OUTPUT_PATH.with_name(
        OUTPUT_PATH.name + ".tmp"
    )

    with temporary_output.open(
        "w",
        encoding="utf-8",
    ) as file:

        for record in candidates:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )

    temporary_output.replace(OUTPUT_PATH)

    # ------------------------------------------------------
    # Calculate output checksum
    # ------------------------------------------------------

    output_hash = hashlib.sha256(
        OUTPUT_PATH.read_bytes()
    ).hexdigest()

    # ------------------------------------------------------
    # Aggregate report
    # ------------------------------------------------------

    report = {

        "report_version": "1.0",

        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "source": {
            "source_id": "SRC-008",
            "dataset_id": DATASET_ID,
            "original_document_count": expected_total,
            "v2_manifest": str(
                MANIFEST_PATH.relative_to(ROOT)
            ),
        },

        "summary": {
            "source_documents": expected_total,
            "english_candidates_expected": expected_candidates,
            "english_candidates_exported": len(candidates),
            "unique_document_ids": len(candidate_ids),
            "unique_document_families": len(set(family_ids)),
            "non_latin_documents_in_export": 0,
            "hash_mismatches": rejected["hash_mismatch"],
            "security_labels_assigned": 0,
            "documents_assigned_to_splits": 0,
        },

        "rejections": rejected,

        "output": {
            "path": str(OUTPUT_PATH.relative_to(ROOT)),
            "sha256": output_hash,
            "size_bytes": OUTPUT_PATH.stat().st_size,
        },

        "research_status": {
            "candidate_staging_only": True,
            "clean_benign_status": "NOT_ADJUDICATED",
            "security_labels": "NOT_ASSIGNED",
            "split_status": "UNASSIGNED",
            "approved_for_training": False,
            "source_rights_status": SOURCE_RIGHTS_STATUS,
            "redistribution_status": "unknown",
            "public_distribution_allowed": False,
        },

        "integrity": {
            "source_text_hashes_verified": True,
            "all_candidates_have_latin_script": True,
            "duplicate_aliases_excluded": True,
            "canonical_family_ids_unique": True,
            "original_source_modified": False,
            "v1_and_v2_manifests_modified": False,
            "source_registry_modified": False,
        },
    }

    # ------------------------------------------------------
    # Write report
    # ------------------------------------------------------

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_report = REPORT_PATH.with_name(
        REPORT_PATH.name + ".tmp"
    )

    temporary_report.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary_report.replace(REPORT_PATH)

    # ------------------------------------------------------
    # Console output
    # ------------------------------------------------------

    print("\n========== FINAL CANDIDATE EXPORT RESULTS ==========")

    print(
        json.dumps(
            report["summary"],
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\n========== INTEGRITY ==========")

    for key, value in report["integrity"].items():
        print(f"{key}: {value}")

    print("\n========== RESEARCH STATUS ==========")

    for key, value in report["research_status"].items():
        print(f"{key}: {value}")

    print("\n========== OUTPUTS ==========")

    print("Candidate corpus:", OUTPUT_PATH.resolve())
    print("Audit report:", REPORT_PATH.resolve())
    print("SHA-256:", output_hash)

    print("\nTECHQA CANDIDATE STAGING EXPORT COMPLETED.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
