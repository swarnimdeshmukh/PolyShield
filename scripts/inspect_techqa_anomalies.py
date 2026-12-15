
#!/usr/bin/env python3
"""
Inspect TechQA duplicate groups, non-Latin text, embedded titles,
and unusually long documents.

This is a read-only inspection script. It does not modify or export
the source corpus or any existing PolyShield dataset.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from datasets import DownloadConfig, load_dataset


DATASET_ID = "bowang0911/TechQA-RAG-Eval"
CONFIG = "corpus"
SPLIT = "train"

OUTPUT_PATH = Path(
    "results/source_audits/techqa_anomaly_inspection_v1.json"
)

TOP_LONGEST_DOCUMENTS = 20
MAX_GROUP_EXAMPLES = 10


def exact_fingerprint(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.casefold().split())


def normalized_fingerprint(text: str) -> str:
    return exact_fingerprint(normalize(text))


def extract_embedded_title(text: str) -> str | None:
    """
    Extract the first line beginning with Title:.

    This is diagnostic only. It does not alter the original text.
    """
    match = re.search(
        r"(?im)^\s*Title:\s*(.+?)\s*$",
        text,
    )

    if match:
        return match.group(1).strip()

    return None


def script_bucket(unicode_name: str) -> str:
    """
    Approximate Unicode script grouping using character names.

    This is not a natural-language detector.
    """
    name = unicode_name.upper()

    groups = {
        "Greek": ("GREEK",),
        "Cyrillic": ("CYRILLIC",),
        "Arabic": ("ARABIC",),
        "Hebrew": ("HEBREW",),
        "Devanagari": ("DEVANAGARI",),
        "Bengali": ("BENGALI",),
        "Tamil": ("TAMIL",),
        "Telugu": ("TELUGU",),
        "Thai": ("THAI",),
        "Armenian": ("ARMENIAN",),
        "Georgian": ("GEORGIAN",),
        "Ethiopic": ("ETHIOPIC",),
        "CJK": (
            "CJK",
            "IDEOGRAPH",
        ),
        "Hiragana": ("HIRAGANA",),
        "Katakana": ("KATAKANA",),
        "Hangul": (
            "HANGUL",
        ),
        "Syriac": ("SYRIAC",),
        "Khmer": ("KHMER",),
        "Lao": ("LAO",),
        "Myanmar": ("MYANMAR",),
    }

    for group, markers in groups.items():
        if any(marker in name for marker in markers):
            return group

    return "Other_non_Latin"


def analyze_non_latin(text: str) -> dict:
    """
    Count non-Latin Unicode letters in a document.

    Latin letters with accents are still classified as Latin.
    Numbers, punctuation and symbols are not counted.
    """
    character_counts = Counter()
    script_counts = Counter()

    for character in text:
        if not unicodedata.category(character).startswith("L"):
            continue

        name = unicodedata.name(
            character,
            "UNKNOWN",
        )

        if "LATIN" in name:
            continue

        character_counts[character] += 1

        script_counts[
            script_bucket(name)
        ] += 1

    return {
        "non_latin_letter_count": sum(
            character_counts.values()
        ),
        "script_counts": dict(
            sorted(script_counts.items())
        ),
        "character_examples": [
            {
                "character": character,
                "unicode_name": unicodedata.name(
                    character,
                    "UNKNOWN",
                ),
                "count": count,
            }
            for character, count in character_counts.most_common(12)
        ],
    }


def duplicate_groups(
    buckets: dict[str, list[dict]],
) -> list[dict]:
    """
    Convert fingerprint buckets into duplicate group reports.

    Only metadata is emitted. Full document text is not included.
    """
    groups = []

    for fingerprint, records in buckets.items():
        if len(records) < 2:
            continue

        groups.append(
            {
                "fingerprint": fingerprint,
                "count": len(records),
                "documents": records[:MAX_GROUP_EXAMPLES],
            }
        )

    return sorted(
        groups,
        key=lambda item: (
            -item["count"],
            item["fingerprint"],
        ),
    )


def main() -> int:
    print("Loading cached TechQA corpus...")

    dataset = load_dataset(
        DATASET_ID,
        CONFIG,
        split=SPLIT,
        download_mode="reuse_dataset_if_exists",
        download_config=DownloadConfig(
            local_files_only=True
        ),
    )

    print("Rows:", len(dataset))
    print("Columns:", dataset.column_names)

    exact_groups = defaultdict(list)
    normalized_groups = defaultdict(list)

    non_latin_records = []
    script_record_counts = Counter()
    script_letter_counts = Counter()

    documents_without_embedded_title = []
    embedded_title_count = 0

    longest_documents = []

    length_values = []

    for index, row in enumerate(dataset):

        document_id = str(
            row.get("_id", "")
        ).strip()

        text = str(
            row.get("text") or ""
        )

        title = extract_embedded_title(text)

        length = len(text)
        length_values.append(length)

        metadata = {
            "row_index": index,
            "document_id": document_id,
            "text_length": length,
            "embedded_title": title,
        }

        # ------------------------------------------
        # Exact and normalized duplicates
        # ------------------------------------------

        exact_groups[
            exact_fingerprint(text)
        ].append(metadata)

        normalized_groups[
            normalized_fingerprint(text)
        ].append(metadata)

        # ------------------------------------------
        # Embedded title analysis
        # ------------------------------------------

        if title:
            embedded_title_count += 1
        else:
            documents_without_embedded_title.append(
                metadata
            )

        # ------------------------------------------
        # Non-Latin script analysis
        # ------------------------------------------

        non_latin = analyze_non_latin(text)

        if non_latin["non_latin_letter_count"] > 0:

            non_latin_records.append(
                {
                    **metadata,
                    **non_latin,
                }
            )

            for script, count in non_latin[
                "script_counts"
            ].items():

                script_record_counts[script] += 1
                script_letter_counts[script] += count

        # ------------------------------------------
        # Long-document candidate collection
        # ------------------------------------------

        longest_documents.append(
            metadata
        )

    # ==============================================
    # Duplicate reports
    # ==============================================

    exact_duplicate_report = duplicate_groups(
        exact_groups
    )

    normalized_duplicate_report = duplicate_groups(
        normalized_groups
    )

    # ==============================================
    # Long-document reports
    # ==============================================

    longest_documents.sort(
        key=lambda item: item["text_length"],
        reverse=True,
    )

    longest_documents = longest_documents[
        :TOP_LONGEST_DOCUMENTS
    ]

    # ==============================================
    # Summary
    # ==============================================

    summary = {

        "total_documents": len(dataset),

        "embedded_title_rows": embedded_title_count,

        "documents_without_embedded_title": len(
            documents_without_embedded_title
        ),

        "exact_duplicate_groups": len(
            exact_duplicate_report
        ),

        "normalized_duplicate_groups": len(
            normalized_duplicate_report
        ),

        "rows_with_non_latin_letters": len(
            non_latin_records
        ),

        "non_latin_script_record_counts": dict(
            sorted(script_record_counts.items())
        ),

        "non_latin_script_letter_counts": dict(
            sorted(script_letter_counts.items())
        ),

        "longest_document_characters": (
            longest_documents[0]["text_length"]
            if longest_documents
            else None
        ),
    }

    # ==============================================
    # Full report
    # ==============================================

    report = {

        "report_version": "1.0",

        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "source": {
            "dataset_id": DATASET_ID,
            "config": CONFIG,
            "split": SPLIT,
        },

        "summary": summary,

        "exact_duplicate_groups": (
            exact_duplicate_report
        ),

        "normalized_duplicate_groups": (
            normalized_duplicate_report
        ),

        "non_latin_records": non_latin_records,

        "documents_without_embedded_title": (
            documents_without_embedded_title[
                :MAX_GROUP_EXAMPLES
            ]
        ),

        "longest_documents": longest_documents,

        "text_length_distribution": {

            "minimum": min(length_values),

            "median": sorted(length_values)[
                len(length_values) // 2
            ],

            "maximum": max(length_values),

            "above_10000_characters": sum(
                value > 10000
                for value in length_values
            ),

            "above_25000_characters": sum(
                value > 25000
                for value in length_values
            ),

            "above_50000_characters": sum(
                value > 50000
                for value in length_values
            ),
        },

        "decisions": {

            "source_text_modified": False,

            "documents_deleted": False,

            "documents_exported": False,

            "automatic_language_exclusion": False,

            "automatic_deduplication": False,

            "purpose": (
                "Diagnostic inspection before TechQA "
                "document-family construction and "
                "split-aware dataset generation."
            ),
        },
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ==============================================
    # Console output
    # ==============================================

    print("\n========== TECHQA ANOMALY INSPECTION ==========")

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\n========== EXACT DUPLICATE GROUPS ==========")

    print(
        json.dumps(
            exact_duplicate_report,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\n========== NORMALIZED DUPLICATE GROUPS ==========")

    print(
        json.dumps(
            normalized_duplicate_report,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\n========== LONGEST DOCUMENTS ==========")

    print(
        json.dumps(
            longest_documents,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\n========== REPORT ==========")

    print(OUTPUT_PATH.resolve())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
