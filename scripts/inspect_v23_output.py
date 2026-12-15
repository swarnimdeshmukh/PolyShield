
from __future__ import annotations

import os
import sys
import time
import re

from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from acquire_wikipedia_pilot import (
    get_page_metadata,
    get_revision_html,
)

from wikipedia_extractor_v2 import extract_article
from wikipedia_structured_adapter import extract_structured_article


CONTACT = os.environ.get("POLYSHIELD_CONTACT", "").strip()

if not CONTACT:
    raise SystemExit("POLYSHIELD_CONTACT is not set.")

USER_AGENT = (
    f"PolyShieldResearch/0.1 ({CONTACT}) Python-urllib"
)

# Keep the original live-revision audit candidates.
# This is a real-source smoke test, not the complete nine-language audit.
CANDIDATES = [
    ("fr", "Santé publique"),
    ("ja", "公衆衛生"),
    ("ja", "人体"),
]

MAX_DISPLAYED_HEADINGS = 30


def character_multiset_retention(
    reference: str,
    extracted: str,
) -> tuple[float, int, int]:
    """
    Compare non-whitespace character multisets.

    This is only a rough diagnostic for content loss.
    It does not establish semantic equivalence or correct ordering.
    """

    reference_counts = Counter(
        char for char in reference if not char.isspace()
    )

    extracted_counts = Counter(
        char for char in extracted if not char.isspace()
    )

    reference_total = sum(reference_counts.values())

    shared_total = sum(
        (reference_counts & extracted_counts).values()
    )

    missing_total = reference_total - shared_total

    ratio = (
        shared_total / reference_total
        if reference_total
        else 1.0
    )

    return ratio, shared_total, missing_total


def validate_structured_offsets(document) -> list[str]:
    """Independently check important structured-document invariants."""

    errors: list[str] = []
    text = document.canonical_text
    section_by_id = {
        section.section_id: section
        for section in document.sections
    }

    for section in document.sections:

        if not (
            0 <= section.start < section.end <= len(text)
        ):
            errors.append(
                f"Invalid section range: {section.section_id}"
            )

        if section.heading is not None:
            if (
                section.heading_start is None
                or section.heading_end is None
            ):
                errors.append(
                    f"Missing heading offsets: {section.section_id}"
                )
            elif (
                text[
                    section.heading_start:section.heading_end
                ] != section.heading
            ):
                errors.append(
                    f"Heading text mismatch: {section.section_id}"
                )

        if section.parent_section_id is not None:
            parent = section_by_id.get(section.parent_section_id)

            if parent is None:
                errors.append(
                    f"Missing parent: {section.section_id}"
                )
            elif not (
                parent.start <= section.start
                and parent.end >= section.end
            ):
                errors.append(
                    f"Parent does not contain child: "
                    f"{section.section_id}"
                )

    for block in document.blocks:

        if not (
            0 <= block.start < block.end <= len(text)
        ):
            errors.append(
                f"Invalid block range: {block.block_id}"
            )
            continue

        if text[block.start:block.end] != block.text:
            errors.append(
                f"Block text mismatch: {block.block_id}"
            )

        if block.section_id is not None:
            section = section_by_id.get(block.section_id)

            if section is None:
                errors.append(
                    f"Block references missing section: {block.block_id}"
                )
            elif not (
                section.start <= block.start
                and section.end >= block.end
            ):
                errors.append(
                    f"Block lies outside section: {block.block_id}"
                )

    return errors


def print_counts(title: str, values: Counter) -> None:
    print(f"\n{title}")

    if not values:
        print("None")
        return

    for key, count in sorted(values.items()):
        print(f"  {key}: {count}")


def inspect_article(language: str, title: str) -> None:

    print("\n" + "=" * 88)
    print(f"ARTICLE: {language} | {title}")
    print("=" * 88)

    metadata = get_page_metadata(
        language,
        title,
        USER_AGENT,
    )

    revision_id = metadata["latest"]["id"]

    html = get_revision_html(
        language,
        revision_id,
        USER_AGENT,
    )

    # Both extractors receive exactly the same HTML revision.
    legacy = extract_article(html)

    structured = extract_structured_article(
        raw_html=html,
        document_id=f"wiki-{language}-{revision_id}",
        language_code=language,
    )

    legacy_text = legacy["text"]
    structured_text = structured.canonical_text

    retention, retained_chars, missing_chars = (
        character_multiset_retention(
            legacy_text,
            structured_text,
        )
    )

    errors = validate_structured_offsets(structured)

    section_categories = Counter(
        section.category for section in structured.sections
    )

    block_types = Counter(
        block.block_type for block in structured.blocks
    )

    annotation_categories = Counter(
        annotation.category for annotation in structured.annotations
    )

    headings = [
        section
        for section in structured.sections
        if section.heading is not None
    ]

    print(f"Revision ID: {revision_id}")
    print(f"Extractor version: {legacy['extractor_version']}")

    print("\nTEXT COMPARISON")
    print(f"Legacy V2.3 characters: {len(legacy_text):,}")
    print(f"Structured canonical characters: {len(structured_text):,}")
    print(
        "Non-whitespace character multiset retention: "
        f"{retention:.2%}"
    )
    print(f"Shared non-whitespace characters: {retained_chars:,}")
    print(f"Unmatched legacy characters: {missing_chars:,}")

    print(
        "\nNote: the two renderings use different formatting. "
        "Character retention is a diagnostic, not proof of semantic "
        "completeness or equivalent ordering."
    )

    print("\nSTRUCTURED DOCUMENT")
    print(f"Sections: {len(structured.sections):,}")
    print(f"Headings: {len(headings):,}")
    print(f"Content blocks: {len(structured.blocks):,}")
    print(f"Annotations: {len(structured.annotations):,}")

    print_counts(
        "SECTION CATEGORY COUNTS",
        section_categories,
    )

    print_counts(
        "CONTENT BLOCK TYPE COUNTS",
        block_types,
    )

    print_counts(
        "ANNOTATION CATEGORY COUNTS",
        annotation_categories,
    )

    print("\nSECTION OUTLINE")

    if not headings:
        print("No headings extracted.")
    else:
        for section in headings[:MAX_DISPLAYED_HEADINGS]:
            indent = "  " * max(section.level - 2, 0)

            print(
                f"{indent}H{section.level} "
                f"[{section.category}] "
                f"{section.heading}"
            )

        if len(headings) > MAX_DISPLAYED_HEADINGS:
            print(
                f"... {len(headings) - MAX_DISPLAYED_HEADINGS} "
                "additional headings omitted."
            )

    print("\nOFFSET AND STRUCTURAL VALIDATION")

    if errors:
        print(f"FAIL: {len(errors)} validation errors")

        for error in errors[:30]:
            print(f"  - {error}")

        if len(errors) > 30:
            print(
                f"  ... {len(errors) - 30} further errors omitted."
            )
    else:
        print("PASS: all checked offsets and section relationships are valid.")

    print("\nEXTRACTION STATUS")

    if not structured.blocks:
        print("WARNING: no content blocks were extracted.")
    elif not headings:
        print("WARNING: no section headings were extracted.")
    else:
        print("Structured sections and blocks were extracted.")

    print("\nSTRUCTURED OUTPUT SAMPLE")

    for block in structured.blocks[:8]:
        preview = block.text[:180].replace("\n", " ")

        print(
            f"[{block.block_type}] "
            f"{block.start}:{block.end} | {preview}"
        )

    print("\n" + "-" * 88)


def main() -> None:

    print("POLYSHIELD — REAL-REVISION STRUCTURED EXTRACTION AUDIT")
    print("Read-only | Same HTML revision for legacy and structured extractors")
    print("No corpus, manifest or source-file modifications")
    print(
        f"Candidates: {len(CANDIDATES)} articles; "
        f"{len(set(language for language, _ in CANDIDATES))} languages"
    )

    failed_articles = 0

    for language, title in CANDIDATES:
        try:
            inspect_article(language, title)

        except Exception as exc:
            failed_articles += 1

            print(
                f"\nFAILED: {language} | {title} | "
                f"{type(exc).__name__}: {exc}"
            )

        time.sleep(1)

    print("\n" + "=" * 88)
    print("AUDIT SUMMARY")
    print("=" * 88)

    print(f"Articles attempted: {len(CANDIDATES)}")
    print(f"Articles with execution errors: {failed_articles}")
    print(
        "Languages covered: "
        + ", ".join(
            sorted({language for language, _ in CANDIDATES})
        )
    )

    print(
        "\nThis is a real-source smoke test. "
        "It does not establish nine-language validation."
    )

    print("\nINSPECTION COMPLETE")


if __name__ == "__main__":
    main()
