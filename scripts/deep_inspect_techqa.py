
#!/usr/bin/env python3
"""
Detailed TechQA source inspection.

Checks:
1. Latin vs non-Latin letter composition.
2. Context surrounding non-Latin characters.
3. Exact and normalized duplicate groups.
4. Raw-text similarity within duplicate groups.
5. Long-document structure and length distribution.

This script is read-only. It does not modify the source corpus.
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import unicodedata

from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from datasets import DownloadConfig, load_dataset


DATASET_ID = "bowang0911/TechQA-RAG-Eval"
CONFIG = "corpus"
SPLIT = "train"

OUTPUT_PATH = Path(
    "results/source_audits/deep_techqa_inspection_v1.json"
)

MAX_NON_LATIN_EXAMPLES = 40
MAX_LONG_DOCUMENTS = 10
SNIPPET_RADIUS = 150


# ==========================================================
# TEXT UTILITIES
# ==========================================================

def sha256(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def normalize(text: str) -> str:
    """
    Normalization is used only for duplicate comparison.
    Original corpus text remains unchanged.
    """
    text = unicodedata.normalize("NFKC", text)

    return " ".join(
        text.casefold().split()
    )


def extract_title(text: str) -> str | None:
    match = re.search(
        r"(?im)^\s*Title:\s*(.+?)\s*$",
        text,
    )

    return (
        match.group(1).strip()
        if match
        else None
    )


def get_script(name: str) -> str:
    name = name.upper()

    script_markers = {
        "CJK": ("CJK", "IDEOGRAPH"),
        "Hiragana": ("HIRAGANA",),
        "Katakana": ("KATAKANA",),
        "Hangul": ("HANGUL",),
        "Cyrillic": ("CYRILLIC",),
        "Greek": ("GREEK",),
        "Arabic": ("ARABIC",),
        "Hebrew": ("HEBREW",),
        "Devanagari": ("DEVANAGARI",),
        "Bengali": ("BENGALI",),
        "Tamil": ("TAMIL",),
        "Telugu": ("TELUGU",),
        "Thai": ("THAI",),
        "Armenian": ("ARMENIAN",),
        "Georgian": ("GEORGIAN",),
    }

    for script, markers in script_markers.items():
        if any(marker in name for marker in markers):
            return script

    return "Other_non_Latin"


def analyze_letters(text: str) -> dict:
    """
    Count Latin and non-Latin letters.

    The ratio is based on Unicode letters, not all characters.
    """
    latin_count = 0
    non_latin_count = 0
    script_counts = Counter()
    non_latin_positions = []

    for position, character in enumerate(text):

        if not unicodedata.category(character).startswith("L"):
            continue

        name = unicodedata.name(
            character,
            "UNKNOWN",
        )

        if "LATIN" in name:
            latin_count += 1
        else:
            non_latin_count += 1

            script = get_script(name)
            script_counts[script] += 1

            if len(non_latin_positions) < 10:
                non_latin_positions.append(
                    {
                        "position": position,
                        "character": character,
                        "unicode_name": name,
                        "script": script,
                    }
                )

    total = latin_count + non_latin_count

    ratio = (
        latin_count / total
        if total
        else None
    )

    return {
        "latin_letters": latin_count,
        "non_latin_letters": non_latin_count,
        "total_letters": total,
        "latin_letter_ratio": (
            round(ratio, 5)
            if ratio is not None
            else None
        ),
        "script_counts": dict(
            sorted(script_counts.items())
        ),
        "non_latin_positions": non_latin_positions,
    }


def excerpt_around(
    text: str,
    position: int,
    radius: int = SNIPPET_RADIUS,
) -> str:
    start = max(0, position - radius)
    end = min(len(text), position + radius)

    return text[start:end]


# ==========================================================
# DUPLICATE INSPECTION
# ==========================================================

def make_duplicate_buckets(
    documents: list[dict],
) -> tuple[dict, dict]:

    exact_groups = defaultdict(list)
    normalized_groups = defaultdict(list)

    for document in documents:

        text = document["text"]

        exact_groups[
            sha256(text)
        ].append(document)

        normalized_groups[
            sha256(normalize(text))
        ].append(document)

    exact_groups = {
        key: value
        for key, value in exact_groups.items()
        if len(value) > 1
    }

    normalized_groups = {
        key: value
        for key, value in normalized_groups.items()
        if len(value) > 1
    }

    return exact_groups, normalized_groups


def first_difference(
    left: str,
    right: str,
) -> dict:

    limit = min(
        len(left),
        len(right),
    )

    position = None

    for index in range(limit):
        if left[index] != right[index]:
            position = index
            break

    if position is None and len(left) != len(right):
        position = limit

    if position is None:
        return {
            "identical": True,
            "position": None,
            "left_excerpt": None,
            "right_excerpt": None,
        }

    start = max(0, position - 60)
    end = position + 100

    return {
        "identical": False,
        "position": position,
        "left_excerpt": left[start:end],
        "right_excerpt": right[start:end],
    }


def inspect_duplicate_groups(
    groups: dict,
) -> list[dict]:

    reports = []

    for fingerprint, members in groups.items():

        reference = members[0]
        reference_text = reference["text"]

        comparisons = []

        for other in members[1:]:

            other_text = other["text"]

            similarity = SequenceMatcher(
                None,
                reference_text,
                other_text,
                autojunk=False,
            ).ratio()

            comparisons.append(
                {
                    "reference_id": reference["document_id"],
                    "other_id": other["document_id"],
                    "raw_similarity": round(
                        similarity,
                        6,
                    ),
                    "same_raw_text": (
                        reference_text == other_text
                    ),
                    "normalized_text_equal": (
                        normalize(reference_text)
                        == normalize(other_text)
                    ),
                    "first_raw_difference": first_difference(
                        reference_text,
                        other_text,
                    ),
                }
            )

        reports.append(
            {
                "fingerprint": fingerprint,
                "group_size": len(members),
                "documents": [
                    {
                        "document_id": item["document_id"],
                        "row_index": item["row_index"],
                        "length": len(item["text"]),
                        "title": item["title"],
                    }
                    for item in members
                ],
                "comparisons": comparisons,
            }
        )

    return sorted(
        reports,
        key=lambda item: (
            -item["group_size"],
            item["fingerprint"],
        ),
    )


# ==========================================================
# LONG DOCUMENT INSPECTION
# ==========================================================

def inspect_structure(text: str) -> dict:

    lines = text.splitlines()

    nonempty_lines = [
        line for line in lines
        if line.strip()
    ]

    section_patterns = {
        "question": r"(?im)^\s*QUESTION\s*$",
        "answer": r"(?im)^\s*ANSWER\s*$",
        "description": r"(?im)^\s*DESCRIPTION\s*$",
        "prerequisites": r"(?im)^\s*PREREQUISITES?\s*$",
        "installation": r"(?im)^\s*INSTALLATION\s*$",
        "known_issues": r"(?im)^\s*KNOWN ISSUES\s*$",
        "fixes": r"(?im)^\s*(FIXES|FIX LIST)\s*$",
        "limitations": r"(?im)^\s*LIMITATIONS\s*$",
    }

    sections = {
        name: len(
            re.findall(pattern, text)
        )
        for name, pattern in section_patterns.items()
    }

    return {
        "line_count": len(lines),
        "nonempty_line_count": len(nonempty_lines),
        "maximum_line_length": max(
            (len(line) for line in lines),
            default=0,
        ),
        "section_marker_counts": sections,
        "contains_question_answer_markers": (
            sections["question"] > 0
            and sections["answer"] > 0
        ),
    }


# ==========================================================
# MAIN
# ==========================================================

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

    documents = []
    lengths = []

    script_record_counts = Counter()
    script_letter_counts = Counter()

    non_latin_documents = []
    documents_without_title = []

    for index, row in enumerate(dataset):

        document_id = str(
            row.get("_id", "")
        ).strip()

        text = str(
            row.get("text") or ""
        )

        title = extract_title(text)

        document = {
            "row_index": index,
            "document_id": document_id,
            "title": title,
            "text": text,
        }

        documents.append(document)
        lengths.append(len(text))

        if not title:
            documents_without_title.append(
                document_id
            )

        letter_info = analyze_letters(text)

        if letter_info["non_latin_letters"]:

            for script, count in letter_info[
                "script_counts"
            ].items():

                script_record_counts[script] += 1
                script_letter_counts[script] += count

            first_position = letter_info[
                "non_latin_positions"
            ][0]["position"]

            non_latin_documents.append(
                {
                    "row_index": index,
                    "document_id": document_id,
                    "title": title,
                    "text_length": len(text),
                    "latin_letters": letter_info["latin_letters"],
                    "non_latin_letters": letter_info[
                        "non_latin_letters"
                    ],
                    "latin_letter_ratio": letter_info[
                        "latin_letter_ratio"
                    ],
                    "script_counts": letter_info[
                        "script_counts"
                    ],
                    "character_examples": letter_info[
                        "non_latin_positions"
                    ],
                    "first_non_latin_context": excerpt_around(
                        text,
                        first_position,
                    ),
                }
            )

    # ------------------------------------------------------
    # Duplicate groups
    # ------------------------------------------------------

    exact_groups, normalized_groups = (
        make_duplicate_buckets(documents)
    )

    exact_report = inspect_duplicate_groups(
        exact_groups
    )

    normalized_report = inspect_duplicate_groups(
        normalized_groups
    )

    # ------------------------------------------------------
    # Non-Latin examples
    # ------------------------------------------------------

    non_latin_documents.sort(
        key=lambda item: (
            item["latin_letter_ratio"]
            if item["latin_letter_ratio"] is not None
            else 1.0,
            -item["non_latin_letters"],
        )
    )

    non_latin_examples = non_latin_documents[
        :MAX_NON_LATIN_EXAMPLES
    ]

    # ------------------------------------------------------
    # Longest documents
    # ------------------------------------------------------

    longest = sorted(
        documents,
        key=lambda item: len(item["text"]),
        reverse=True,
    )[:MAX_LONG_DOCUMENTS]

    longest_report = []

    for document in longest:

        text = document["text"]

        longest_report.append(
            {
                "document_id": document["document_id"],
                "row_index": document["row_index"],
                "title": document["title"],
                "text_length": len(text),
                "structure": inspect_structure(text),
                "opening_excerpt": text[:500],
            }
        )

    # ------------------------------------------------------
    # Length distribution
    # ------------------------------------------------------

    sorted_lengths = sorted(lengths)

    def nearest_rank(fraction: float) -> int:
        index = round(
            (len(sorted_lengths) - 1) * fraction
        )
        return sorted_lengths[index]

    # ------------------------------------------------------
    # Final report
    # ------------------------------------------------------

    summary = {

        "total_documents": len(documents),

        "documents_without_embedded_title": len(
            documents_without_title
        ),

        "documents_with_non_latin_letters": len(
            non_latin_documents
        ),

        "non_latin_percentage": round(
            len(non_latin_documents)
            / len(documents)
            * 100,
            4,
        ),

        "script_record_counts": dict(
            sorted(script_record_counts.items())
        ),

        "script_letter_counts": dict(
            sorted(script_letter_counts.items())
        ),

        "exact_duplicate_groups": len(
            exact_groups
        ),

        "normalized_duplicate_groups": len(
            normalized_groups
        ),

        "documents_above_10000_characters": sum(
            length > 10000
            for length in lengths
        ),

        "documents_above_25000_characters": sum(
            length > 25000
            for length in lengths
        ),

        "documents_above_50000_characters": sum(
            length > 50000
            for length in lengths
        ),
    }

    report = {

        "report_version": "1.0",

        "source": {
            "dataset_id": DATASET_ID,
            "config": CONFIG,
            "split": SPLIT,
        },

        "summary": summary,

        "text_length_distribution": {
            "min": min(lengths),
            "p25": nearest_rank(0.25),
            "median": int(statistics.median(lengths)),
            "p75": nearest_rank(0.75),
            "p95": nearest_rank(0.95),
            "max": max(lengths),
            "mean": round(statistics.mean(lengths), 2),
        },

        "non_latin_document_examples": non_latin_examples,

        "exact_duplicate_groups": exact_report,

        "normalized_duplicate_groups": normalized_report,

        "longest_documents": longest_report,

        "decisions": {
            "source_modified": False,
            "documents_deleted": False,
            "documents_exported": False,
            "automatic_language_filtering": False,
            "automatic_deduplication": False,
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

    # ------------------------------------------------------
    # Console output
    # ------------------------------------------------------

    print("\n========== SUMMARY ==========")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    print("\n========== TEXT LENGTH DISTRIBUTION ==========")
    print(
        json.dumps(
            report["text_length_distribution"],
            indent=2,
        )
    )

    print("\n========== NON-LATIN DOCUMENT EXAMPLES ==========")
    print(
        json.dumps(
            non_latin_examples,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\n========== EXACT DUPLICATE ANALYSIS ==========")
    print(
        json.dumps(
            exact_report,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\n========== NORMALIZED DUPLICATE ANALYSIS ==========")
    print(
        json.dumps(
            normalized_report,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\n========== LONGEST DOCUMENT STRUCTURE ==========")
    print(
        json.dumps(
            longest_report,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\n========== REPORT ==========")
    print(OUTPUT_PATH.resolve())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
