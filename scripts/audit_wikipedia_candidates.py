
from __future__ import annotations

import hashlib
import json
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from polyshield.ingestion.document_loader import extract_document


ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = (
    ROOT / "data/manifests/wikipedia/wikipedia_pilot_candidates.jsonl"
)

OUTPUT_PATH = (
    ROOT / "results/collection/wikipedia/"
    "wikipedia_candidate_quality_audit.json"
)

TARGET_LANGUAGES = {"en", "es", "hi", "ar", "ru"}
MINIMUM_CHARACTERS = 5000

EXPECTED_SCRIPTS = {
    "en": "Latin",
    "es": "Latin",
    "hi": "Devanagari",
    "ar": "Arabic",
    "ru": "Cyrillic",
}


def load_manifest() -> list[dict]:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(MANIFEST_PATH)

    return [
        json.loads(line)
        for line in MANIFEST_PATH.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def expected_hash(notes: str | None) -> str | None:
    if not notes:
        return None

    match = re.search(
        r"sha256=([a-fA-F0-9]{64})",
        notes,
    )

    return match.group(1).lower() if match else None


def main() -> int:
    rows = load_manifest()

    candidates = [
        row for row in rows
        if row.get("language") in TARGET_LANGUAGES
    ]

    results = []
    errors = []
    fingerprints = defaultdict(list)

    print("===== POLYSHIELD CANDIDATE QUALITY AUDIT =====")
    print("Manifest records:", len(rows))
    print("Primary-language candidates:", len(candidates))
    print("Minimum character threshold:", MINIMUM_CHARACTERS)

    for index, row in enumerate(candidates, start=1):
        document_id = row["document_id"]
        language = row["language"]
        path = ROOT / row["file_path"]

        print(
            f"\n[{index}/{len(candidates)}] "
            f"{language.upper()} | {document_id}"
        )

        if not path.is_file():
            error = {
                "document_id": document_id,
                "error": f"File not found: {path}",
            }
            errors.append(error)
            print("MISSING:", path)
            continue

        try:
            actual_hash = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            recorded_hash = expected_hash(row.get("notes"))

            hash_matches = (
                recorded_hash is not None
                and actual_hash == recorded_hash
            )

            extraction = extract_document(path)

            language_matches = (
                extraction.language_code == language
            )

            expected_script = EXPECTED_SCRIPTS[language]

            script_detected = (
                expected_script in extraction.detected_scripts
            )

            enough_text = (
                extraction.character_count >= MINIMUM_CHARACTERS
            )

            fingerprints[actual_hash].append(document_id)

            record = {
                "document_id": document_id,
                "document_family_id": row["document_family_id"],
                "language": language,
                "expected_script": expected_script,
                "file_path": row["file_path"],
                "sha256": actual_hash,
                "recorded_hash_matches": hash_matches,
                "extraction_status": extraction.extraction_status,
                "character_count": extraction.character_count,
                "word_count": extraction.word_count,
                "page_count": extraction.page_count,
                "enough_text": enough_text,
                "detected_language": extraction.language_code,
                "language_confidence": extraction.language_confidence,
                "language_is_confident": extraction.language_is_confident,
                "language_matches": language_matches,
                "primary_script": extraction.primary_script,
                "detected_scripts": extraction.detected_scripts,
                "script_character_counts": (
                    extraction.script_character_counts
                ),
                "expected_script_detected": script_detected,
                "mixed_script": extraction.mixed_script,
                "chunk_count": len(extraction.chunks),
                "chunk_analysis_status": (
                    extraction.chunk_analysis_status
                ),
                "warnings": extraction.warnings,
                "analysis_warnings": extraction.analysis_warnings,
                "rights_checked": (
                    row.get("document_level_rights_checked", False)
                ),
                "redistribution_status": (
                    row.get("redistribution_status", "unknown")
                ),
                "training_eligible": False,
            }

            results.append(record)

            print("Characters:", extraction.character_count)
            print("Words:", extraction.word_count)
            print("Detected language:", extraction.language_code)
            print("Language confidence:", extraction.language_confidence)
            print("Detected scripts:", extraction.detected_scripts)
            print("Extraction:", extraction.extraction_status)
            print("Hash matches:", hash_matches)

        except Exception as exc:
            errors.append({
                "document_id": document_id,
                "error": str(exc),
            })
            print("EXTRACTION ERROR:", exc)

    # Per-language summary.
    grouped = defaultdict(list)

    for record in results:
        grouped[record["language"]].append(record)

    language_summary = {}

    print("\n===== LANGUAGE SUMMARY =====")

    for language in sorted(TARGET_LANGUAGES):
        records = grouped[language]
        lengths = [
            record["character_count"]
            for record in records
        ]

        summary = {
            "candidate_count": len(records),
            "extraction_success": sum(
                record["extraction_status"] == "success"
                for record in records
            ),
            "meets_minimum_length": sum(
                record["enough_text"] for record in records
            ),
            "language_matches": sum(
                record["language_matches"] for record in records
            ),
            "language_confident": sum(
                record["language_is_confident"] for record in records
            ),
            "expected_script_detected": sum(
                record["expected_script_detected"]
                for record in records
            ),
            "median_characters": (
                int(statistics.median(lengths)) if lengths else 0
            ),
        }

        language_summary[language] = summary

        print(
            f"{language}: "
            f'{summary["candidate_count"]} candidates | '
            f'{summary["meets_minimum_length"]} meet length | '
            f'{summary["language_matches"]} language matches | '
            f'{summary["expected_script_detected"]} script matches'
        )

    duplicate_content = {
        digest: document_ids
        for digest, document_ids in fingerprints.items()
        if len(document_ids) > 1
    }

    report = {
        "project": "PolyShield",
        "audit_type": "candidate_quality_only",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest_path": str(MANIFEST_PATH),
        "minimum_characters": MINIMUM_CHARACTERS,
        "primary_languages": sorted(TARGET_LANGUAGES),
        "summary": {
            "manifest_records": len(rows),
            "primary_language_candidates": len(candidates),
            "extracted_records": len(results),
            "extraction_errors": len(errors),
            "hash_matches": sum(
                record["recorded_hash_matches"]
                for record in results
            ),
            "duplicate_content_groups": len(duplicate_content),
            "rights_pending_records": sum(
                not record["rights_checked"]
                or record["redistribution_status"] != "allowed"
                for record in results
            ),
            "training_eligible_records": 0,
        },
        "language_summary": language_summary,
        "duplicate_content": duplicate_content,
        "errors": errors,
        "documents": results,
        "limitations": [
            "This audit does not establish copyright or redistribution approval.",
            "This audit does not create annotations or ground-truth labels.",
            "Language detection results require manual review where uncertain.",
            "Candidate-quality results do not establish benchmark suitability.",
            "All records remain ineligible for training until the required "
            "rights and annotation checks are completed.",
        ],
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n===== AUDIT COMPLETE =====")
    print("Extracted:", len(results))
    print("Errors:", len(errors))
    print("Report:", OUTPUT_PATH)

    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
