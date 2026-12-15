
from __future__ import annotations

import os
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from bs4 import BeautifulSoup, Tag

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from acquire_wikipedia_pilot import get_revision_html
from wikipedia_extractor_v2 import (
    clean_article_tree,
    extract_article,
    find_article_container,
    normalize_text,
    render_node,
)


CONTACT = os.environ.get("POLYSHIELD_CONTACT", "").strip()
if not CONTACT:
    raise SystemExit("POLYSHIELD_CONTACT is not set.")

USER_AGENT = f"PolyShieldResearch/0.1 ({CONTACT})"

# The seven documents flagged by the 23-document regression.
DOCUMENTS = [
    ("en", 1383409984, "Climate change"),
    ("es", 176089111, "Cambio climático"),
    ("de", 269977423, "Klimawandel"),
    ("de", 271858416, "Diabetes mellitus"),
    ("de", 271712461, "Informationssicherheit"),
    ("zh", 95232796, "氣候變化"),
    ("ja", 111540680, "サイバーセキュリティ"),
]

MIN_BLOCK_LENGTH = 40


def normalize_for_comparison(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)
    value = value.replace("\u00a0", " ")
    return re.sub(r"\s+", " ", value).strip()


def split_blocks(text: str) -> list[str]:
    return [
        normalize_for_comparison(block)
        for block in re.split(r"\n\s*\n+", text)
        if normalize_for_comparison(block)
    ]


def find_duplicate_blocks(text: str) -> list[tuple[str, int]]:
    counts = Counter(
        block
        for block in split_blocks(text)
        if len(block) >= MIN_BLOCK_LENGTH
    )
    return sorted(
        [(block, count) for block, count in counts.items() if count > 1],
        key=lambda item: (-item[1], -len(item[0])),
    )


def element_description(node: Tag) -> str:
    tag = node.name or "unknown"
    node_id = node.get("id")
    classes = node.get("class", [])

    if isinstance(classes, str):
        classes = classes.split()

    class_text = ".".join(classes) if classes else "(no classes)"
    id_text = f"#{node_id}" if node_id else "(no id)"

    return f"<{tag}> {id_text} classes={class_text}"


def ancestor_context(node: Tag, limit: int = 5) -> list[str]:
    context = []
    parent = node.parent

    while isinstance(parent, Tag) and len(context) < limit:
        description = element_description(parent)
        context.append(description)
        parent = parent.parent

    return context


def trace_duplicate_in_cleaned_dom(
    cleaned_article: Tag,
    duplicate_block: str,
) -> list[Tag]:
    """
    Render each individual source element using V2.2's own render_node()
    function, then compare its normalized output to the duplicate block.

    This avoids comparing rendered Markdown-style text directly against
    raw HTML text, which was the flaw in the previous audit.
    """

    matches: list[Tag] = []

    for node in cleaned_article.find_all(True):
        try:
            rendered = normalize_for_comparison(render_node(node))
        except Exception:
            continue

        if rendered == duplicate_block:
            matches.append(node)

    # Keep the smallest matching elements, not their matching ancestors.
    minimal_matches: list[Tag] = []

    for node in matches:
        has_matching_descendant = any(
            descendant in matches
            for descendant in node.find_all(True)
        )
        if not has_matching_descendant:
            minimal_matches.append(node)

    return minimal_matches


def trace_duplicate_in_original_dom(
    original_article: Tag,
    duplicate_block: str,
) -> list[Tag]:
    """
    Run the same rendering comparison against the original DOM.

    This helps identify whether a matching element existed before
    the cleaning stage or only remains in the cleaned DOM.
    """

    matches: list[Tag] = []

    for node in original_article.find_all(True):
        try:
            rendered = normalize_for_comparison(render_node(node))
        except Exception:
            continue

        if rendered == duplicate_block:
            matches.append(node)

    minimal_matches: list[Tag] = []

    for node in matches:
        has_matching_descendant = any(
            descendant in matches
            for descendant in node.find_all(True)
        )
        if not has_matching_descendant:
            minimal_matches.append(node)

    return minimal_matches


def print_matches(label: str, matches: list[Tag]) -> None:
    print(f"\n{label}: {len(matches)} matching element(s)")

    if not matches:
        print("  No exact element-level rendering match.")
        return

    for index, node in enumerate(matches, start=1):
        print(f"\n  MATCH {index}")
        print(f"  Element: {element_description(node)}")

        for ancestor in ancestor_context(node):
            print(f"    Parent: {ancestor}")

        preview = normalize_for_comparison(node.get_text(" ", strip=True))
        print(f"  Raw element text preview: {preview[:300]}")


def inspect_document(
    language: str,
    revision_id: int,
    title: str,
) -> tuple[int, int, int]:
    print("\n" + "=" * 100)
    print(f"{language.upper()} | {title} | revision {revision_id}")
    print("=" * 100)

    # Fetch the exact revision only once.
    raw_html = get_revision_html(language, revision_id, USER_AGENT)
    print(f"Fetched HTML characters: {len(raw_html):,}")

    soup = BeautifulSoup(raw_html, "html.parser")
    original_article = find_article_container(soup)

    if original_article is None:
        raise RuntimeError("mw-parser-output article container not found.")

    result = extract_article(raw_html)
    extracted_text = result["text"]

    # Use the same source DOM and cleaning logic as the extractor.
    cleaned_article = clean_article_tree(original_article)

    duplicates = find_duplicate_blocks(extracted_text)

    print(f"Extractor version: {result.get('extractor_version', 'unknown')}")
    print(f"Extracted characters: {len(extracted_text):,}")
    print(f"Repeated blocks: {len(duplicates)}")

    source_supported = 0
    cleaned_only = 0
    unresolved = 0

    if not duplicates:
        print("No repeated blocks of 40 or more characters.")
        return 0, 0, 0

    for index, (block, extracted_count) in enumerate(duplicates, start=1):
        print("\n" + "-" * 100)
        print(f"DUPLICATE {index}")
        print(f"Extracted occurrences: {extracted_count}")
        print(f"Text length: {len(block)} characters")
        print(f"\nRepeated text:\n{block[:700]}")

        original_matches = trace_duplicate_in_original_dom(
            original_article,
            block,
        )
        cleaned_matches = trace_duplicate_in_cleaned_dom(
            cleaned_article,
            block,
        )

        print_matches("ORIGINAL DOM TRACE", original_matches)
        print_matches("CLEANED DOM TRACE", cleaned_matches)

        if len(original_matches) >= 2:
            classification = "SOURCE_DUPLICATION_SUPPORTED"
            source_supported += 1
        elif len(cleaned_matches) >= 2:
            classification = "CLEANED_DOM_DUPLICATION_SUPPORTED"
            cleaned_only += 1
        else:
            classification = "UNRESOLVED_ELEMENT_LEVEL_MATCH"
            unresolved += 1

        print(f"\nCLASSIFICATION: {classification}")

    return source_supported, cleaned_only, unresolved


def main() -> None:
    print("\n" + "=" * 100)
    print("POLYSHIELD — V2.2 DOM-LEVEL DUPLICATE PROVENANCE AUDIT")
    print("=" * 100)
    print("Mode: READ-ONLY")
    print("Each revision is fetched once and extracted once.")
    print("Uses V2.2 rendering rules for element-level comparisons.")
    print("No project files, manifests, or datasets will be modified.")

    total_source_supported = 0
    total_cleaned_only = 0
    total_unresolved = 0
    failures = 0

    for language, revision_id, title in DOCUMENTS:
        try:
            source_count, cleaned_count, unresolved_count = inspect_document(
                language,
                revision_id,
                title,
            )
            total_source_supported += source_count
            total_cleaned_only += cleaned_count
            total_unresolved += unresolved_count

        except Exception as exc:
            failures += 1
            print(
                f"\nFAILED | {language} | {title} | "
                f"{type(exc).__name__}: {exc}"
            )

    print("\n" + "=" * 100)
    print("FINAL SUMMARY")
    print("=" * 100)
    print(f"Documents inspected: {len(DOCUMENTS)}")
    print(f"Documents failed: {failures}")
    print(f"Duplicates supported by original DOM: {total_source_supported}")
    print(f"Duplicates found in cleaned DOM: {total_cleaned_only}")
    print(f"Unresolved duplicates: {total_unresolved}")

    print("\nInterpretation:")
    print("- Original DOM matches support source-side duplication.")
    print("- Cleaned DOM matches show repeated rendered elements remain.")
    print("- Unresolved matches need manual inspection; they are not proof")
    print("  of an extractor defect.")
    print("- This audit does not remove or alter any repeated content.")

    print("=" * 100)


if __name__ == "__main__":
    main()
