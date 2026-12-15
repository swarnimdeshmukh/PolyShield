
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup, Tag

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from acquire_wikipedia_pilot import get_revision_html
from wikipedia_extractor_v2 import (
    collect_annotations,
    extract_article,
    find_article_container,
)

CONTACT = os.environ.get("POLYSHIELD_CONTACT", "").strip()
if not CONTACT:
    raise SystemExit("POLYSHIELD_CONTACT is not set.")

USER_AGENT = f"PolyShieldResearch/0.1 ({CONTACT})"

DOCUMENTS = [
    ("de", 271712461, "Informationssicherheit"),
    ("ja", 111540680, "サイバーセキュリティ"),
    ("es", 176089111, "Cambio climático"),
]

TARGET_CLASSES = {
    "Vorlage_Uberarbeiten",
    "ambox",
    "metadata",
    "hatnote",
}

TARGET_PHRASES = (
    "bedarf einer grundsätzlichen überarbeitung",
    "加筆が望まれています",
    "necesita más para complementar su verificabilidad",
)


def get_classes(node: Tag) -> set[str]:
    value = node.get("class", [])
    return set(value.split()) if isinstance(value, str) else set(value)


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def describe(node: Tag) -> str:
    node_id = node.get("id") or "(no id)"
    classes = ".".join(sorted(get_classes(node))) or "(no classes)"
    return f"<{node.name}> #{node_id} classes={classes}"


def nearest_section(node: Tag) -> str:
    parent = node.parent

    while isinstance(parent, Tag):
        if parent.name == "section":
            heading = parent.find(["h1", "h2", "h3", "h4", "h5", "h6"])
            if heading:
                return clean_text(heading.get_text(" ", strip=True))
        parent = parent.parent

    return "(section heading unavailable)"


def main() -> None:
    print("=" * 90)
    print("POLYSHIELD — TARGETED MAINTENANCE TEMPLATE AUDIT")
    print("Read-only | No extractor or dataset changes")
    print("=" * 90)

    for language, revision_id, title in DOCUMENTS:
        print(f"\n{'=' * 90}")
        print(f"{language.upper()} | {title} | revision {revision_id}")
        print("=" * 90)

        try:
            html = get_revision_html(
                language,
                revision_id,
                USER_AGENT,
            )

            soup = BeautifulSoup(html, "html.parser")
            article = find_article_container(soup)

            if article is None:
                print("ERROR: Article container not found.")
                continue

            result = extract_article(html)
            annotations = collect_annotations(article)
            body = result["text"]

            candidates = []

            for node in article.find_all(True):
                classes = get_classes(node)
                text = clean_text(node.get_text(" ", strip=True))
                lower_text = text.lower()

                class_match = bool(classes.intersection(TARGET_CLASSES))
                phrase_match = any(
                    phrase in lower_text for phrase in TARGET_PHRASES
                )

                if class_match or phrase_match:
                    candidates.append(node)

            # Report the actual target elements, not every ancestor.
            minimal = []
            for node in candidates:
                nested_match = any(
                    child in candidates
                    for child in node.find_all(True)
                )
                if not nested_match:
                    minimal.append(node)

            print(f"Extracted body characters: {len(body):,}")
            print(f"V2.2 annotation records: {len(annotations)}")
            print(f"Target elements: {len(minimal)}")

            for index, node in enumerate(minimal, start=1):
                text = clean_text(node.get_text(" ", strip=True))
                classes = get_classes(node)

                print(f"\nELEMENT {index}")
                print(f"DOM: {describe(node)}")
                print(f"Section: {nearest_section(node)}")
                print(f"Text: {text[:700]}")

                exact_body_match = bool(text and text[:100] in body)
                annotation_match = any(
                    text[:100] in item["text"]
                    for item in annotations
                    if text
                )

                print(f"Text in extracted body: {exact_body_match}")
                print(f"Text in collected annotations: {annotation_match}")

                print(
                    "Classification hints:",
                    ", ".join(sorted(classes.intersection(TARGET_CLASSES)))
                    or "phrase-only match",
                )

        except Exception as exc:
            print(f"ERROR: {type(exc).__name__}: {exc}")

    print("\nAUDIT COMPLETE — no files or datasets modified.")


if __name__ == "__main__":
    main()
