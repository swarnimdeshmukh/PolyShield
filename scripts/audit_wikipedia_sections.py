
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from acquire_wikipedia_pilot import (
    get_page_metadata,
    get_revision_html,
)

CONTACT = os.environ.get("POLYSHIELD_CONTACT", "").strip()

if not CONTACT:
    raise SystemExit("POLYSHIELD_CONTACT is not set.")

USER_AGENT = (
    f"PolyShieldResearch/0.1 ({CONTACT}) Python-urllib"
)

CANDIDATES = [
    ("fr", "Santé publique"),
    ("ja", "公衆衛生"),
    ("ja", "人体"),
]


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def find_article_container(soup: BeautifulSoup) -> Tag | None:
    return soup.select_one(".mw-parser-output")


def nearest_heading(node: NavigableString) -> Tag | None:
    parent = node.parent

    while isinstance(parent, Tag):
        if parent.name in {"h2", "h3", "h4"}:
            return parent

        parent = parent.parent

    return None


def is_main_text_node(node: object) -> bool:
    """
    Accept ordinary BeautifulSoup NavigableString nodes only.

    Excludes Comment, Script, Stylesheet and other special subclasses,
    matching BeautifulSoup's main-content text handling.
    """
    return type(node) is NavigableString


def collect_h2_sections(article: Tag) -> list[dict]:
    sections: list[dict] = []
    current_section = None

    for node in article.descendants:

        if isinstance(node, Tag) and node.name == "h2":
            title = normalize_text(
                node.get_text(" ", strip=True)
            )

            current_section = {
                "title": title,
                "fragments": [],
            }

            sections.append(current_section)
            continue

        if not is_main_text_node(node):
            continue

        if current_section is None:
            continue

        heading = nearest_heading(node)

        # H2 heading text is a section label, not section body.
        # H3 and H4 heading text belongs to the enclosing H2 section.
        if heading is not None and heading.name == "h2":
            continue

        value = str(node)

        if value.strip():
            current_section["fragments"].append(value)

    for section in sections:
        fragments = section["fragments"]
        section["text"] = normalize_text(" ".join(fragments))
        section["character_count"] = len(section["text"])
        section["source_node_characters"] = sum(
            len(fragment) for fragment in fragments
        )

    return sections


def print_heading_outline(article: Tag) -> None:
    headings = article.find_all(["h2", "h3", "h4"])

    print(f"Section headings found: {len(headings)}")
    print("\nHEADING OUTLINE")

    for index, heading in enumerate(headings, start=1):
        level = int(heading.name[1])
        label = heading.get_text(" ", strip=True)

        print(
            f"{index:03d}. H{level} | "
            f"{label[:150]} | id={heading.get('id', '')}"
        )


def print_section_sizes(article: Tag) -> None:
    sections = collect_h2_sections(article)

    # Use the same exact text-node types for the source denominator.
    visible_nodes = [
        str(node)
        for node in article.descendants
        if is_main_text_node(node)
    ]

    raw_node_characters = sum(
        len(value) for value in visible_nodes
    )

    assigned_node_characters = sum(
        int(section["source_node_characters"])
        for section in sections
    )

    unassigned_node_characters = (
        raw_node_characters - assigned_node_characters
    )

    raw_normalized_characters = len(
        normalize_text(article.get_text(" ", strip=True))
    )

    section_display_total = sum(
        int(section["character_count"])
        for section in sections
    )

    print("\nTOP-LEVEL SECTION SIZE ESTIMATES")
    print("(H3/H4 text is assigned to its enclosing H2.)")

    for index, section in enumerate(sections, start=1):
        print(
            f"{index:03d}. {section['title'][:100]} "
            f"| normalized chars: {section['character_count']:,} "
            f"| source-node chars: "
            f"{section['source_node_characters']:,}"
        )

    print("\nSECTION SIZE SANITY CHECK")
    print(
        f"Raw ordinary text-node characters: "
        f"{raw_node_characters:,}"
    )
    print(
        f"Assigned section text-node characters: "
        f"{assigned_node_characters:,}"
    )
    print(
        f"Unassigned text-node characters: "
        f"{unassigned_node_characters:,}"
    )
    print(
        f"Raw normalized article characters: "
        f"{raw_normalized_characters:,}"
    )
    print(
        f"Sum of normalized section characters: "
        f"{section_display_total:,}"
    )

    if (
        unassigned_node_characters < 0
        or assigned_node_characters > raw_node_characters
    ):
        print("FAIL: Text-node accounting is inconsistent.")
    else:
        print(
            "PASS: Each ordinary source text node is assigned "
            "at most once."
        )


def print_heading_structure(article: Tag) -> None:
    print("\nARTICLE HEADING STRUCTURE")

    for heading in article.find_all(["h2", "h3", "h4"]):
        print(
            f"H{heading.name[1]} | "
            f"{heading.get_text(' ', strip=True)}"
        )


def inspect_article(language: str, title: str) -> None:
    print("\n" + "=" * 78)
    print(f"ARTICLE: {language} | {title}")
    print("=" * 78)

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

    soup = BeautifulSoup(html, "html.parser")
    article = find_article_container(soup)

    if article is None:
        raise ValueError(
            "Wikipedia .mw-parser-output container not found."
        )

    print(f"Revision: {revision_id}")

    print_heading_outline(article)
    print_section_sizes(article)
    print_heading_structure(article)

    print("\nRead-only: source HTML and corpus unchanged.")


def main() -> None:
    print("=" * 78)
    print("POLYSHIELD — WIKIPEDIA SECTION STRUCTURE AUDIT")
    print("=" * 78)
    print("Read-only | Ordinary text-node accounting")

    successful = 0

    for language, title in CANDIDATES:
        try:
            inspect_article(language, title)
            successful += 1

        except Exception as exc:
            print(
                f"\nFAILED: {language} | {title} | "
                f"{type(exc).__name__}: {exc}"
            )

        time.sleep(1)

    print("\n" + "=" * 78)
    print("SECTION AUDIT COMPLETE")
    print(f"Successfully audited: {successful}/{len(CANDIDATES)}")
    print("No corpus or manifest files were modified.")


if __name__ == "__main__":
    main()
