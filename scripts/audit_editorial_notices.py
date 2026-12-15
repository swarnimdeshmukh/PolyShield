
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
    ("en", 1383409984, "Climate change"),
    ("es", 176089111, "Cambio climático"),
    ("de", 269977423, "Klimawandel"),
    ("de", 271858416, "Diabetes mellitus"),
    ("de", 271712461, "Informationssicherheit"),
    ("zh", 95232796, "氣候變化"),
    ("ja", 111540680, "サイバーセキュリティ"),
]

NOTICE_TERMS = (
    "überarbeitung",
    "verbesser",
    "aktualisier",
    "belege fehlen",
    "quellen fehlen",
    "citation needed",
    "needs improvement",
    "cleanup",
    "expand this article",
    "この記事",
    "出典",
    "要出典",
    "要改善",
    "翻訳",
    "更新",
)

NOTICE_CLASSES = {
    "ambox",
    "metadata",
    "tmbox",
    "ombox",
    "fmbox",
    "hatnote",
    "maintenance",
    "maintenance-box",
}


def classes_of(node: Tag) -> set[str]:
    value = node.get("class", [])
    return set(value.split()) if isinstance(value, str) else set(value)


def normalized(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def is_notice_candidate(node: Tag) -> bool:
    classes = classes_of(node)
    text = normalized(node.get_text(" ", strip=True)).lower()

    class_match = bool(classes.intersection(NOTICE_CLASSES))
    phrase_match = any(term in text for term in NOTICE_TERMS)

    return class_match or phrase_match


def describe(node: Tag) -> str:
    node_id = node.get("id") or "(no id)"
    classes = ".".join(sorted(classes_of(node))) or "(no classes)"
    return f"<{node.name}> #{node_id} classes={classes}"


def main() -> None:
    print("=" * 95)
    print("POLYSHIELD — EDITORIAL NOTICE AUDIT")
    print("Read-only | V2.2 unchanged | One fetch per revision")
    print("=" * 95)

    for language, revision_id, title in DOCUMENTS:
        print(f"\n{'=' * 95}")
        print(f"{language.upper()} | {title} | revision {revision_id}")
        print("=" * 95)

        try:
            raw_html = get_revision_html(
                language,
                revision_id,
                USER_AGENT,
            )

            soup = BeautifulSoup(raw_html, "html.parser")
            article = find_article_container(soup)

            if article is None:
                print("ERROR: Article container not found.")
                continue

            result = extract_article(raw_html)
            annotations = collect_annotations(article)
            body = result["text"]

            candidates = [
                node
                for node in article.find_all(True)
                if is_notice_candidate(node)
            ]

            # Retain the smallest matching notice elements to avoid
            # printing every ancestor wrapper as a separate notice.
            minimal = []
            for node in candidates:
                has_candidate_descendant = any(
                    child in candidates
                    for child in node.find_all(True)
                )
                if not has_candidate_descendant:
                    minimal.append(node)

            print(f"Extracted body characters: {len(body):,}")
            print(f"V2.2 annotations collected: {len(annotations)}")
            print(f"Notice candidate elements: {len(minimal)}")

            if annotations:
                print("\nANNOTATIONS COLLECTED BY V2.2:")
                for item in annotations:
                    print(f"  Category: {item['category']}")
                    print(f"  Text: {item['text'][:500]}")

            if not minimal:
                print("\nNo likely editorial notice elements detected.")
                continue

            print("\nNOTICE ELEMENTS:")
            for index, node in enumerate(minimal, start=1):
                text = normalized(node.get_text(" ", strip=True))
                print(f"\n  NOTICE {index}")
                print(f"  Element: {describe(node)}")

                parent = node.parent
                depth = 0
                while isinstance(parent, Tag) and depth < 4:
                    print(f"  Parent: {describe(parent)}")
                    parent = parent.parent
                    depth += 1

                print(f"  Text: {text[:800]}")
                print(
                    "  Present in extracted body:",
                    "YES" if text and text[:100] in body else "NOT EXACTLY CONFIRMED",
                )

        except Exception as exc:
            print(f"ERROR: {type(exc).__name__}: {exc}")

    print("\n" + "=" * 95)
    print("AUDIT COMPLETE — no source files or datasets were modified.")
    print("=" * 95)


if __name__ == "__main__":
    main()
