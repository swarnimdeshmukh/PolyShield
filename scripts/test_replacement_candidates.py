
from __future__ import annotations

import os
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

USER_AGENT = f"PolyShieldResearch/0.1 ({CONTACT})"

CANDIDATES = {
    "ja": {
        "healthcare": "医療",
        "public_health": "公衆衛生",
        "human_body": "人体",
        "medicine": "薬学",
        "infectious_disease": "感染症",
    }
}

MINIMUM_CHARACTERS = 3000


def main():
    total = 0
    passed = 0
    failed = 0

    print("\n========== JAPANESE HEALTHCARE CANDIDATE AUDIT ==========")

    for language, topics in CANDIDATES.items():
        for topic, title in topics.items():
            total += 1

            print("\n" + "=" * 65)
            print(f"Language: {language}")
            print(f"Topic: {topic}")
            print(f"Title: {title}")

            try:
                metadata = get_page_metadata(
                    language,
                    title,
                    USER_AGENT,
                )

                page_id = metadata.get("id")
                latest = metadata.get("latest", {})
                revision_id = latest.get("id")

                if not page_id or not revision_id:
                    raise ValueError("Missing page or revision ID.")

                raw_html = get_revision_html(
                    language,
                    revision_id,
                    USER_AGENT,
                )

                article_text = extract_text(raw_html)
                character_count = len(article_text)

                print(f"Page ID: {page_id}")
                print(f"Revision ID: {revision_id}")
                print(f"Revision timestamp: {latest.get('timestamp')}")
                print(f"Licence: {metadata.get('license')}")
                print(f"Characters: {character_count}")
                print(f"Preview: {article_text[:350]}")
                print(
                    f"Page URL: https://ja.wikipedia.org/wiki/"
                    f"{title.replace(' ', '_')}"
                )

                if character_count >= MINIMUM_CHARACTERS:
                    passed += 1
                    print("Status: LENGTH PASS — REVIEW REQUIRED")
                else:
                    failed += 1
                    print("Status: TOO SHORT — REJECT")

            except Exception as exc:
                failed += 1
                print(f"Status: FAILED — {type(exc).__name__}: {exc}")

    print("\n========== SUMMARY ==========")
    print(f"Candidates tested: {total}")
    print(f"Length passed: {passed}")
    print(f"Rejected/failed: {failed}")
    print("Automatic rights approvals: 0")


if __name__ == "__main__":
    main()
