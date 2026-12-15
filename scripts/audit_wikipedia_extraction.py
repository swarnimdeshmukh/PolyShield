
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from acquire_wikipedia_pilot import (
    get_page_metadata,
    get_revision_html,
    extract_text,
)

CONTACT = os.environ.get("POLYSHIELD_CONTACT", "").strip()

if not CONTACT:
    raise SystemExit("POLYSHIELD_CONTACT is not set.")

USER_AGENT = f"PolyShieldResearch/0.1 ({CONTACT}) Python-urllib"

CANDIDATES = {
    "fr": ["Santé publique"],
    "ja": ["医療", "公衆衛生", "人体", "感染症"],
}

# These patterns flag possible extraction artifacts.
# They do NOT automatically classify text as unwanted.
REVIEW_PATTERNS = {
    "image_or_display_instruction": (
        r"画像があります|表示する場合|クリック|"
        r"表示するには|画像を表示"
    ),
    "interface_or_editing_text": (
        r"編集|編集する|ページを編集|"
        r"edit this page|edit section"
    ),
    "navigation_or_language_artifact": (
        r"英語版|他言語版|関連項目|"
        r"ナビゲーション"
    ),
    "maintenance_or_warning_text": (
        r"この記事には|この記事は|"
        r"出典が必要|要出典|警告"
    ),
    "citation_or_reference_artifact": (
        r"\[要出典\]|\[出典明記\]|"
        r"citation needed|reference required"
    ),
}

COMPILED_PATTERNS = {
    name: re.compile(pattern, re.IGNORECASE)
    for name, pattern in REVIEW_PATTERNS.items()
}


def inspect_article(language: str, title: str):
    print("\n" + "=" * 75)
    print(f"LANGUAGE: {language}")
    print(f"ARTICLE: {title}")
    print("=" * 75)

    metadata = get_page_metadata(
        language,
        title,
        USER_AGENT,
    )

    revision_id = metadata["latest"]["id"]

    raw_html = get_revision_html(
        language,
        revision_id,
        USER_AGENT,
    )

    article_text = extract_text(raw_html)

    lines = [
        line.strip()
        for line in article_text.splitlines()
        if line.strip()
    ]

    flagged = []

    for line_number, line in enumerate(lines, start=1):
        reasons = [
            name
            for name, pattern in COMPILED_PATTERNS.items()
            if pattern.search(line)
        ]

        if reasons:
            flagged.append({
                "line": line_number,
                "reasons": reasons,
                "text": line,
            })

    print(f"Revision ID: {revision_id}")
    print(f"Extracted characters: {len(article_text)}")
    print(f"Non-empty lines: {len(lines)}")
    print(f"Flagged lines: {len(flagged)}")

    if flagged:
        print("\nPOSSIBLE ARTIFACTS — MANUAL REVIEW REQUIRED")

        for item in flagged:
            print(f"\nLine {item['line']}")
            print(f"Reason: {', '.join(item['reasons'])}")
            print(f"Text: {item['text'][:500]}")
    else:
        print("\nNo configured artifact patterns detected.")

    print("\nFIRST 10 NON-EMPTY LINES")

    for line_number, line in enumerate(lines[:10], start=1):
        print(f"{line_number}. {line[:300]}")

    return {
        "language": language,
        "title": title,
        "revision_id": revision_id,
        "character_count": len(article_text),
        "line_count": len(lines),
        "flagged_line_count": len(flagged),
    }


def main():
    print("\n========== POLYSHIELD EXTRACTION QUALITY AUDIT ==========")
    print("Mode: Read-only")
    print("Existing corpus files: Not modified")
    print("Existing manifests: Not modified")

    results = []

    for language, titles in CANDIDATES.items():
        for title in titles:
            try:
                result = inspect_article(language, title)
                results.append(result)

            except Exception as exc:
                print(
                    f"\nFAILED: {language} | {title} | "
                    f"{type(exc).__name__}: {exc}"
                )

    print("\n========== AUDIT SUMMARY ==========")

    for result in results:
        print(
            f"{result['language']} | {result['title']} | "
            f"{result['character_count']} characters | "
            f"{result['line_count']} lines | "
            f"{result['flagged_line_count']} flagged lines"
        )

    print(f"\nSuccessfully audited: {len(results)}/5")
    print("No automatic text removal was performed.")


if __name__ == "__main__":
    main()
