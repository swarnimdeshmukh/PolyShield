
from __future__ import annotations

import os
import sys
from pathlib import Path
from html.parser import HTMLParser
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from acquire_wikipedia_pilot import (
    get_page_metadata,
    get_revision_html,
)

CONTACT = os.environ.get("POLYSHIELD_CONTACT", "").strip()

if not CONTACT:
    raise SystemExit(
        "POLYSHIELD_CONTACT is not set. "
        "Export it in your first Terminal before running this script."
    )

USER_AGENT = f"PolyShieldResearch/0.1 ({CONTACT})"

ARTICLES = {
    "fr": ["Santé publique"],
    "ja": ["医療", "公衆衛生", "人体", "感染症"],
}

TARGET_CLASSES = (
    "mw-parser-output",
    "mw-editsection",
    "thumb",
    "thumbinner",
    "thumbcaption",
    "hatnote",
    "ambox",
    "navbox",
    "catlinks",
    "reflist",
    "reference",
    "noprint",
    "metadata",
    "mw-empty-elt",
    "mw-references-wrap",
)

MAX_EXAMPLES_PER_CLASS = 5


class StructureInspector(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.class_counts = Counter()
        self.tag_counts = Counter()
        self.examples = {}
        self.stack = []
        self.capture = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        classes = attributes.get("class", "").split()

        self.tag_counts[tag] += 1

        for class_name in classes:
            self.class_counts[class_name] += 1

            if class_name in TARGET_CLASSES:
                if class_name not in self.examples:
                    self.examples[class_name] = []

                if len(self.examples[class_name]) < MAX_EXAMPLES_PER_CLASS:
                    self.examples[class_name].append(
                        {
                            "tag": tag,
                            "id": attributes.get("id"),
                            "role": attributes.get("role"),
                        }
                    )

        self.stack.append((tag, classes))

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                self.stack = self.stack[:index]
                break


def inspect_article(language: str, title: str):
    print("\n" + "=" * 75)
    print(f"LANGUAGE: {language}")
    print(f"ARTICLE: {title}")
    print("=" * 75)

    metadata = get_page_metadata(language, title, USER_AGENT)

    revision = metadata.get("latest", {})
    revision_id = revision.get("id")

    if not revision_id:
        raise ValueError("No revision ID returned by Wikipedia.")

    html = get_revision_html(language, revision_id, USER_AGENT)

    inspector = StructureInspector()
    inspector.feed(html)

    print(f"Revision ID: {revision_id}")
    print(f"HTML characters: {len(html):,}")

    print("\nTOP HTML TAGS")
    for tag, count in inspector.tag_counts.most_common(20):
        print(f"{tag:20} {count}")

    print("\nTARGET CSS CLASS COUNTS")
    for class_name in TARGET_CLASSES:
        count = inspector.class_counts.get(class_name, 0)
        if count:
            print(f"{class_name:25} {count}")

    print("\nTARGET CLASS EXAMPLES")
    for class_name, examples in inspector.examples.items():
        print(f"\n[{class_name}]")
        for example in examples:
            print(f"  {example}")

    print("\nARTICLE CONTAINER CHECK")
    print(
        "mw-parser-output present:",
        inspector.class_counts.get("mw-parser-output", 0) > 0,
    )

    print("Inspection completed.")


def main():
    print("\n========== WIKIPEDIA HTML STRUCTURE INSPECTION ==========")
    print("Read-only diagnostic.")
    print("No corpus files or manifests will be modified.")

    for language, titles in ARTICLES.items():
        for title in titles:
            try:
                inspect_article(language, title)
            except Exception as exc:
                print(f"\nFAILED: {language} / {title}")
                print(f"{type(exc).__name__}: {exc}")

    print("\n========== INSPECTION FINISHED ==========")


if __name__ == "__main__":
    main()
