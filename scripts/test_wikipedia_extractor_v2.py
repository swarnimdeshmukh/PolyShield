
from __future__ import annotations

import re
import sys

import requests
from bs4 import BeautifulSoup


API_URL = "https://ja.wikipedia.org/w/api.php"

PAGE_TITLE = "公衆衛生"
REVISION_ID = 111340497

TARGETS = {
    "Lincoln Chen": [
        "Lincoln C Chen",
        "David Evans",
        "World Health Report 2006",
    ],
    "Joint Task Group": [
        "Joint Task Group",
        "Public Health Human Resources",
        "Building the public health workforce",
    ],
    "WHO breastfeeding facts": [
        "10 facts on breastfeeding",
        "World Health Organization",
        "breastfeeding",
    ],
}


def normalize(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def fetch_html() -> str:
    headers = {
        "User-Agent": (
            "PolyShieldResearch/1.0 "
            "(academic research; contact: swarnimd02@gmail.com)"
        )
    }

    # Use oldid alone. Wikipedia does not allow page + oldid together.
    params = {
        "action": "parse",
        "oldid": REVISION_ID,
        "prop": "text",
        "format": "json",
        "formatversion": "2",
    }

    response = requests.get(
        API_URL,
        params=params,
        headers=headers,
        timeout=60,
    )
    response.raise_for_status()

    payload = response.json()

    if "error" in payload:
        raise RuntimeError(payload["error"])

    return payload["parse"]["text"]


def find_reference_lists(soup: BeautifulSoup):
    containers = soup.select(
        ".reflist, .mw-references-wrap, ol.references"
    )

    unique = []
    seen = set()

    for container in containers:
        marker = id(container)

        if marker not in seen:
            seen.add(marker)
            unique.append(container)

    return unique


def inspect_target(label, terms, reference_lists, soup):
    print("\n" + "=" * 90)
    print(f"TARGET: {label}")
    print("=" * 90)

    matched_items = {}

    for container_index, container in enumerate(
        reference_lists, start=1
    ):
        items = container.find_all("li")

        for item in items:
            text = normalize(item.get_text(" ", strip=True))

            matched_terms = [
                term
                for term in terms
                if normalize(term) in text
            ]

            if matched_terms:
                item_id = item.get("id") or "(no id)"

                matched_items[item_id] = {
                    "text": item.get_text(" ", strip=True),
                    "terms": matched_terms,
                    "container": container_index,
                }

    print(f"Matching reference-list items: {len(matched_items)}")

    if matched_items:
        for index, (item_id, result) in enumerate(
            matched_items.items(), start=1
        ):
            print(f"\nMATCH {index}")
            print(f"Reference ID: {item_id}")
            print(f"Container: {result['container']}")
            print(f"Matched terms: {result['terms']}")
            print(f"Text: {result['text'][:1200]}")
    else:
        print("No matching reference-list items found.")

    print("\nSearching all source elements...")

    source_matches = []

    for tag in soup.find_all(True):
        text = normalize(tag.get_text(" ", strip=True))

        matched_terms = [
            term
            for term in terms
            if normalize(term) in text
        ]

        if matched_terms:
            source_matches.append(
                (
                    len(text),
                    tag.name,
                    tag.get("id"),
                    tag.get("class"),
                    matched_terms,
                    tag.get_text(" ", strip=True),
                )
            )

    # Smallest matching elements are the most informative.
    source_matches.sort(key=lambda item: item[0])

    print(f"Matching source elements: {len(source_matches)}")

    for index, match in enumerate(source_matches[:12], start=1):
        length, tag_name, tag_id, classes, matched_terms, text = match

        print(f"\nSOURCE ELEMENT {index}")
        print(f"Tag: {tag_name}")
        print(f"ID: {tag_id}")
        print(f"Classes: {classes}")
        print(f"Text length: {length}")
        print(f"Matched terms: {matched_terms}")
        print(f"Text: {text[:700]}")


def main():
    print("=" * 90)
    print("POLYSHIELD — UNRESOLVED WIKIPEDIA CITATION INVESTIGATION")
    print("=" * 90)

    print(f"Page: {PAGE_TITLE}")
    print(f"Revision: {REVISION_ID}")
    print("Mode: Read-only source HTML inspection")

    print("\nFetching original revision HTML...")

    html = fetch_html()
    soup = BeautifulSoup(html, "html.parser")

    reference_lists = find_reference_lists(soup)

    print(f"HTML characters: {len(html):,}")
    print(f"Reference containers found: {len(reference_lists)}")

    total_items = sum(
        len(container.find_all("li"))
        for container in reference_lists
    )

    print(f"Reference-list items found: {total_items}")

    for label, terms in TARGETS.items():
        inspect_target(
            label,
            terms,
            reference_lists,
            soup,
        )

    print("\n" + "=" * 90)
    print("INVESTIGATION COMPLETE")
    print("No project files or datasets were modified.")
    print("=" * 90)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}")
        sys.exit(1)
