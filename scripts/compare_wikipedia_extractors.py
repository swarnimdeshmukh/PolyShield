
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from acquire_wikipedia_pilot import (
    get_page_metadata,
    get_revision_html,
    extract_text,
)

from wikipedia_extractor_v2 import extract_article


CONTACT = os.environ.get("POLYSHIELD_CONTACT", "").strip()

if not CONTACT:
    raise SystemExit("POLYSHIELD_CONTACT is not set.")

USER_AGENT = (
    f"PolyShieldResearch/0.1 ({CONTACT}) Python-urllib"
)

CANDIDATES = {
    "fr": ["Santé publique"],
    "ja": ["医療", "公衆衛生", "人体", "感染症"],
}


def nonempty_line_count(text: str) -> int:
    return sum(
        1 for line in text.splitlines() if line.strip()
    )


def compare_article(language: str, title: str) -> dict:
    print("\n" + "=" * 78)
    print(f"LANGUAGE: {language}")
    print(f"ARTICLE: {title}")
    print("=" * 78)

    metadata = get_page_metadata(
        language,
        title,
        USER_AGENT,
    )

    revision_id = metadata["latest"]["id"]

    # Fetch HTML only once. Both extractors receive identical input.
    raw_html = get_revision_html(
        language,
        revision_id,
        USER_AGENT,
    )

    legacy_text = extract_text(raw_html)
    v23_result = extract_article(raw_html)

    v23_text = v23_result["text"]

    legacy_chars = len(legacy_text)
    v23_chars = len(v23_text)

    legacy_lines = nonempty_line_count(legacy_text)
    v23_lines = nonempty_line_count(v23_text)

    delta = v23_chars - legacy_chars
    percentage = (
        (delta / legacy_chars) * 100
        if legacy_chars
        else 0.0
    )

    print(f"Revision ID: {revision_id}")
    print(f"V2.3 version: {v23_result['extractor_version']}")

    print("\nEXTRACTION COMPARISON")
    print("-" * 55)
    print(f"Legacy characters:       {legacy_chars:,}")
    print(f"V2.3 characters:          {v23_chars:,}")
    print(f"Character difference:     {delta:+,}")
    print(f"Percentage difference:    {percentage:+.2f}%")
    print()
    print(f"Legacy non-empty lines:   {legacy_lines:,}")
    print(f"V2.3 non-empty lines:      {v23_lines:,}")
    print()
    print(f"V2.3 annotations:          {v23_result['annotation_count']}")

    categories: dict[str, int] = {}

    for annotation in v23_result["annotations"]:
        category = annotation["category"]
        categories[category] = categories.get(category, 0) + 1

    if categories:
        print("Annotation categories:")

        for category, count in sorted(categories.items()):
            print(f"  {category}: {count}")

    print("\nBASIC QUALITY CHECKS")
    print("-" * 55)
    print(f"Legacy text non-empty:     {bool(legacy_text.strip())}")
    print(f"V2.3 text non-empty:       {bool(v23_text.strip())}")

    display_phrases = (
        "表示する場合は右側",
        "を含んだ画像があります",
        "クリックして表示",
    )

    remaining_display_phrases = [
        phrase
        for phrase in display_phrases
        if phrase in v23_text
    ]

    if remaining_display_phrases:
        print("Display instructions remaining in V2.3:")
        for phrase in remaining_display_phrases:
            print(f"  REVIEW: {phrase}")
    else:
        print("Display instructions remaining in V2.3: None detected")

    print("\nFIRST 5 V2.3 LINES")
    for index, line in enumerate(
        [line.strip() for line in v23_text.splitlines() if line.strip()][:5],
        start=1,
    ):
        print(f"{index}. {line[:250]}")

    return {
        "language": language,
        "title": title,
        "revision_id": revision_id,
        "legacy_chars": legacy_chars,
        "v23_chars": v23_chars,
        "delta": delta,
        "v23_annotations": v23_result["annotation_count"],
    }


def main() -> None:
    print("\n" + "=" * 78)
    print("POLYSHIELD — LEGACY VS V2.3 EXTRACTION COMPARISON")
    print("=" * 78)
    print("Read-only comparison")
    print("Same HTML revision supplied to both extractors")
    print("No corpus or manifest modifications")

    results = []

    for language, titles in CANDIDATES.items():
        for title in titles:
            try:
                results.append(
                    compare_article(language, title)
                )
            except Exception as exc:
                print(
                    f"\nFAILED: {language} | {title} | "
                    f"{type(exc).__name__}: {exc}"
                )

            time.sleep(1)

    print("\n" + "=" * 78)
    print("COMPARISON SUMMARY")
    print("=" * 78)

    for result in results:
        print(
            f"{result['language']} | {result['title']} | "
            f"Legacy: {result['legacy_chars']:,} | "
            f"V2.3: {result['v23_chars']:,} | "
            f"Delta: {result['delta']:+,} | "
            f"Annotations: {result['v23_annotations']}"
        )

    print(f"\nSuccessfully compared: {len(results)}/5")
    print("No existing corpus files or manifests were modified.")


if __name__ == "__main__":
    main()
