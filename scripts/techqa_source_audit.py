
#!/usr/bin/env python3
"""
Audit the cached TechQA-RAG-Eval corpus without modifying project data.

Run from the PolyShield project root:
    .venv/bin/python scripts/techqa_source_audit.py

The script reads the existing Hugging Face cache and writes an aggregate
JSON audit report. It does not export documents or modify datasets,
source registries, model checkpoints, or external evaluations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import unicodedata

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATASET_ID = "bowang0911/TechQA-RAG-Eval"
CONFIG = "corpus"
SPLIT = "train"

DATASET_CARD_LICENSE = (
    "Apache-2.0 (as declared by the Hugging Face dataset card)"
)

DATASET_CARD_URL = (
    f"https://huggingface.co/datasets/{DATASET_ID}"
)

UPSTREAM_URL = (
    "https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval"
)


def fingerprint(text: str) -> str:
    """Return a SHA-256 fingerprint of the exact text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized_text(text: str) -> str:
    """
    Normalize text for duplicate detection only.

    Original source text is never modified.
    """
    value = unicodedata.normalize("NFKC", text)
    return " ".join(value.casefold().split())


def percentile(
    values: list[int],
    fraction: float,
) -> int | None:
    """Calculate a simple nearest-rank-style percentile."""
    if not values:
        return None

    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)

    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--output",
        default="results/source_audits/techqa_corpus_audit_v1.json",
        help="Aggregate audit report path.",
    )

    args = parser.parse_args()

    try:
        from datasets import DownloadConfig, load_dataset

    except ImportError as exc:
        raise SystemExit(
            "The 'datasets' package is required. "
            "Run this script using PolyShield's .venv Python."
        ) from exc

    print(
        f"Loading {DATASET_ID!r}, "
        f"config={CONFIG!r}, split={SPLIT!r}..."
    )

    print(
        "Using the existing Hugging Face cache only."
    )

    dataset = load_dataset(
        DATASET_ID,
        CONFIG,
        split=SPLIT,
        download_mode="reuse_dataset_if_exists",
        download_config=DownloadConfig(
            local_files_only=True
        ),
    )

    required_columns = {
        "_id",
        "title",
        "text",
    }

    missing_columns = sorted(
        required_columns - set(dataset.column_names)
    )

    if missing_columns:
        raise SystemExit(
            "Unexpected corpus schema. "
            f"Missing columns: {missing_columns}"
        )

    total = len(dataset)

    missing_ids: list[int] = []
    blank_text_rows: list[int] = []

    duplicate_ids: dict[str, list[int]] = defaultdict(list)

    exact_text_groups: dict[str, list[int]] = defaultdict(list)

    normalized_text_groups: dict[str, list[int]] = defaultdict(list)

    lengths: list[int] = []

    title_nonempty = 0
    empty_title_rows = 0

    non_latin_letter_rows: list[int] = []

    for index, row in enumerate(dataset):

        raw_id = row.get("_id")

        doc_id = (
            str(raw_id).strip()
            if raw_id is not None
            else ""
        )

        text = row.get("text")
        title = row.get("title")

        title_value = (
            str(title).strip()
            if title is not None
            else ""
        )

        text_value = (
            str(text)
            if text is not None
            else ""
        )

        # --------------------------------------------------
        # Document ID checks
        # --------------------------------------------------

        if not doc_id:
            missing_ids.append(index)
        else:
            duplicate_ids[doc_id].append(index)

        # --------------------------------------------------
        # Title checks
        # --------------------------------------------------

        if title_value:
            title_nonempty += 1
        else:
            empty_title_rows += 1

        # --------------------------------------------------
        # Empty document checks
        # --------------------------------------------------

        if not text_value.strip():
            blank_text_rows.append(index)
            continue

        # --------------------------------------------------
        # Text length statistics
        # --------------------------------------------------

        lengths.append(
            len(text_value)
        )

        # --------------------------------------------------
        # Exact duplicate checks
        # --------------------------------------------------

        exact_hash = fingerprint(text_value)

        exact_text_groups[exact_hash].append(index)

        # --------------------------------------------------
        # Normalized duplicate checks
        # --------------------------------------------------

        normalized = normalized_text(text_value)

        normalized_hash = fingerprint(normalized)

        normalized_text_groups[normalized_hash].append(index)

        # --------------------------------------------------
        # Script/language diagnostic
        # --------------------------------------------------

        has_non_latin_letter = False

        for character in text_value:

            if unicodedata.category(character).startswith("L"):

                name = unicodedata.name(
                    character,
                    "",
                )

                if name and "LATIN" not in name:
                    has_non_latin_letter = True
                    break

        if has_non_latin_letter:
            non_latin_letter_rows.append(index)

    # ======================================================
    # Duplicate group reports
    # ======================================================

    duplicate_id_groups = [
        {
            "document_id": key,
            "row_indices": indices,
            "count": len(indices),
        }
        for key, indices in duplicate_ids.items()
        if len(indices) > 1
    ]

    exact_duplicate_groups = [
        {
            "fingerprint": key,
            "row_indices": indices,
            "count": len(indices),
        }
        for key, indices in exact_text_groups.items()
        if len(indices) > 1
    ]

    normalized_duplicate_groups = [
        {
            "fingerprint": key,
            "row_indices": indices,
            "count": len(indices),
        }
        for key, indices in normalized_text_groups.items()
        if len(indices) > 1
    ]

    # ======================================================
    # Dataset metadata
    # ======================================================

    cache_files = getattr(
        dataset,
        "cache_files",
        [],
    )

    dataset_fingerprint = getattr(
        dataset,
        "_fingerprint",
        None,
    )

    # ======================================================
    # Build report
    # ======================================================

    report: dict[str, Any] = {

        "report_version": "1.0",

        "created_at_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "source": {

            "dataset_id": DATASET_ID,

            "config": CONFIG,

            "split": SPLIT,

            "dataset_card_url": DATASET_CARD_URL,

            "upstream_dataset_url": UPSTREAM_URL,

            "license_claim": DATASET_CARD_LICENSE,

            "license_review_status": "REVIEW_REQUIRED",

            "license_review_note": (
                "The Hugging Face dataset card declares Apache-2.0 "
                "and identifies this as a derivative of NVIDIA "
                "TechQA-RAG-Eval. This report records that claim; "
                "it is not a legal determination or a substitute "
                "for reviewing upstream terms and the source "
                "registry before inclusion or redistribution."
            ),

            "dataset_fingerprint": dataset_fingerprint,

            "cache_files": cache_files,
        },

        "schema": {

            "columns": list(dataset.column_names),

            "expected_columns": [
                "_id",
                "title",
                "text",
            ],
        },

        "summary": {

            "total_rows": total,

            "missing_document_id_rows": len(missing_ids),

            "blank_text_rows": len(blank_text_rows),

            "unique_document_ids": len(duplicate_ids),

            "duplicate_document_id_groups": len(
                duplicate_id_groups
            ),

            "nonempty_title_rows": title_nonempty,

            "empty_title_rows": empty_title_rows,

            "exact_duplicate_text_groups": len(
                exact_duplicate_groups
            ),

            "normalized_duplicate_text_groups": len(
                normalized_duplicate_groups
            ),

            "rows_with_non_latin_letters": len(
                non_latin_letter_rows
            ),
        },

        "text_length_characters": {

            "min": min(lengths) if lengths else None,

            "p25": percentile(lengths, 0.25),

            "median": (
                int(statistics.median(lengths))
                if lengths
                else None
            ),

            "p75": percentile(lengths, 0.75),

            "p95": percentile(lengths, 0.95),

            "max": max(lengths) if lengths else None,

            "mean": (
                round(statistics.mean(lengths), 2)
                if lengths
                else None
            ),
        },

        "duplicate_document_id_groups": (
            duplicate_id_groups
        ),

        "exact_duplicate_text_groups": (
            exact_duplicate_groups
        ),

        "normalized_duplicate_text_groups": (
            normalized_duplicate_groups
        ),

        "row_indices": {

            "missing_document_id": missing_ids,

            "blank_text": blank_text_rows,

            "contains_non_latin_letters": (
                non_latin_letter_rows
            ),
        },

        "decision": {

            "exported": False,

            "source_registry_updated": False,

            "approved_for_training": False,

            "reason": (
                "This is a source-quality audit only. "
                "Review rights, duplicates, language coverage, "
                "and a sample of the corpus before creating "
                "PolyShield base records."
            ),
        },
    }

    # ======================================================
    # Save report
    # ======================================================

    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ======================================================
    # Console output
    # ======================================================

    print(
        "\n========== TECHQA SOURCE AUDIT =========="
    )

    print(
        json.dumps(
            report["summary"],
            indent=2,
        )
    )

    print(
        "\nText length (characters):"
    )

    print(
        json.dumps(
            report["text_length_characters"],
            indent=2,
        )
    )

    print(
        "\nLicense review status:",
        report["source"]["license_review_status"],
    )

    print(
        "Exported: False (audit only)"
    )

    print(
        "Report:",
        output_path.resolve(),
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
