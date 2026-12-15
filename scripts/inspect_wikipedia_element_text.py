
from __future__ import annotations

import os
import sys
from pathlib import Path
from html.parser import HTMLParser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from acquire_wikipedia_pilot import get_revision_html

CONTACT = os.environ.get("POLYSHIELD_CONTACT", "").strip()

if not CONTACT:
    raise SystemExit("POLYSHIELD_CONTACT is not set.")

USER_AGENT = f"PolyShieldResearch/0.1 ({CONTACT})"

ARTICLES = [
    ("ja", "111481399", "人体"),
    ("ja", "111340497", "公衆衛生"),
    ("ja", "111581477", "医療"),
    ("fr", "240707774", "Santé publique"),
]

TARGET_CLASSES = {
    "navbox",
    "reflist",
    "thumbcaption",
    "ambox",
    "metadata",
    "hatnote",
    "noprint",
}

MAX_EXAMPLES_PER_CLASS = 5
MAX_TEXT_LENGTH = 700

VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img",
    "input", "link", "meta", "param", "source", "track", "wbr",
}


class ElementTextInspector(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.examples = {name: [] for name in TARGET_CLASSES}

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        classes = set(attributes.get("class", "").split())

        capture_class = next(
            (name for name in TARGET_CLASSES if name in classes),
            None,
        )

        node = {
            "tag": tag,
            "capture_class": capture_class,
            "text_parts": [],
            "id": attributes.get("id"),
        }

        if capture_class:
            node["text_parts"] = []

        self.stack.append(node)

        if tag in VOID_TAGS:
            self._close_node(len(self.stack) - 1)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID_TAGS:
            self.handle_endtag(tag)

    def handle_data(self, data):
        for node in self.stack:
            if node["capture_class"]:
                node["text_parts"].append(data)

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index]["tag"] == tag:
                self._close_node(index)
                break

    def _close_node(self, index):
        closed = self.stack[index:]
        self.stack = self.stack[:index]

        for node in reversed(closed):
            class_name = node["capture_class"]

            if not class_name:
                continue

            examples = self.examples[class_name]

            if len(examples) >= MAX_EXAMPLES_PER_CLASS:
                continue

            text = " ".join(" ".join(node["text_parts"]).split())

            examples.append({
                "tag": node["tag"],
                "id": node["id"],
                "text": text[:MAX_TEXT_LENGTH],
                "truncated": len(text) > MAX_TEXT_LENGTH,
            })


def main():
    print("\n========== WIKIPEDIA ELEMENT TEXT INSPECTION ==========")
    print("Read-only. No corpus or manifest files will be modified.")

    for language, revision_id, title in ARTICLES:
        print("\n" + "=" * 75)
        print(f"{language} | {title} | revision {revision_id}")
        print("=" * 75)

        try:
            html = get_revision_html(
                language,
                revision_id,
                USER_AGENT,
            )

            inspector = ElementTextInspector()
            inspector.feed(html)

            for class_name in sorted(TARGET_CLASSES):
                examples = inspector.examples[class_name]

                if not examples:
                    continue

                print(f"\n--- CLASS: {class_name} ---")

                for number, example in enumerate(examples, start=1):
                    print(f"\nExample {number}")
                    print(f"Tag: {example['tag']}")
                    print(f"ID: {example['id']}")
                    print(f"Text: {example['text']!r}")

                    if example["truncated"]:
                        print("(Text truncated for display.)")

        except Exception as exc:
            print(f"FAILED: {type(exc).__name__}: {exc}")

    print("\n========== INSPECTION COMPLETE ==========")


if __name__ == "__main__":
    main()
