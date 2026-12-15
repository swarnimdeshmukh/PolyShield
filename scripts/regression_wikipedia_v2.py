
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = (
    PROJECT_ROOT / "data/manifests/wikipedia/wikipedia_pilot_candidates.jsonl"
)

USER_AGENT = (
    "PolyShieldResearch/1.0 "
    "(academic research; contact: swarnimd02@gmail.com)"
)

EXPECTED_SCRIPTS = {
    "en": {"LATIN"},
    "es": {"LATIN"},
    "fr": {"LATIN"},
    "de": {"LATIN"},
    "hi": {"DEVANAGARI"},
    "ar": {"ARABIC"},
    "ru": {"CYRILLIC"},
    "zh": {"CJK"},
    "ja": {"CJK", "HIRAGANA", "KATAKANA"},
}

MIN_DOCUMENT_CHARACTERS = 1000


def load_extractor():
    scripts_dir = PROJECT_ROOT / "scripts"
    sys.path.insert(0, str(scripts_dir))

    import wikipedia_extractor_v2 as extractor

    if extractor.extract_article.__module__ != "wikipedia_extractor_v2":
        raise RuntimeError("Unexpected extractor module.")

    return extractor


def load_manifest():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Wikipedia manifest not found: {MANIFEST_PATH}"
        )

    records = []

    with MANIFEST_PATH.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on manifest line {line_number}: {exc}"
                ) from exc

    return records


def get_revision_id(record):
    notes = record.get("notes", "")
    match = re.search(r"revision_id=(\d+)", notes)

    if not match:
        raise ValueError(
            f"Revision ID missing for {record.get('document_id')}"
        )

    return int(match.group(1))


def get_expected_hash(record):
    notes = record.get("notes", "")
    match = re.search(r"sha256=([a-fA-F0-9]{64})", notes)

    return match.group(1).lower() if match else None


def verify_local_file(record):
    relative_path = record.get("file_path")

    if not relative_path:
        return {
            "exists": False,
            "hash_matches": False,
            "size_bytes": 0,
        }

    path = PROJECT_ROOT / relative_path

    if not path.is_file():
        return {
            "exists": False,
            "hash_matches": False,
            "size_bytes": 0,
        }

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = get_expected_hash(record)

    return {
        "exists": True,
        "hash_matches": (
            digest == expected if expected is not None else None
        ),
        "size_bytes": path.stat().st_size,
    }


def fetch_revision_html(session, language, revision_id):
    api_url = f"https://{language}.wikipedia.org/w/api.php"

    params = {
        "action": "parse",
        "oldid": revision_id,
        "prop": "text",
        "format": "json",
        "formatversion": "2",
    }

    last_error = None

    for attempt in range(1, 4):
        try:
            response = session.get(
                api_url,
                params=params,
                timeout=90,
            )
            response.raise_for_status()

            payload = response.json()

            if "error" in payload:
                raise RuntimeError(str(payload["error"]))

            parsed = payload.get("parse", {})
            html = parsed.get("text")

            if not isinstance(html, str) or not html.strip():
                raise RuntimeError("API returned empty revision HTML.")

            returned_revision = parsed.get("revid")

            if (
                returned_revision is not None
                and int(returned_revision) != revision_id
            ):
                raise RuntimeError(
                    f"Revision mismatch: requested {revision_id}, "
                    f"received {returned_revision}"
                )

            return html, parsed.get("title", "Unknown title")

        except Exception as exc:
            last_error = exc

            if attempt < 3:
                time.sleep(2 * attempt)

    raise RuntimeError(
        f"Could not fetch revision {revision_id}: {last_error}"
    )


def script_category(character):
    name = unicodedata.name(character, "")

    if "LATIN" in name:
        return "LATIN"
    if "DEVANAGARI" in name:
        return "DEVANAGARI"
    if "ARABIC" in name:
        return "ARABIC"
    if "CYRILLIC" in name:
        return "CYRILLIC"
    if "HIRAGANA" in name:
        return "HIRAGANA"
    if "KATAKANA" in name:
        return "KATAKANA"
    if "CJK UNIFIED IDEOGRAPH" in name or "CJK COMPATIBILITY IDEOGRAPH" in name:
        return "CJK"

    return None


def analyze_scripts(text, language):
    counts = Counter()

    for character in text:
        category = script_category(character)

        if category:
            counts[category] += 1

    total = sum(counts.values())
    expected = EXPECTED_SCRIPTS.get(language, set())

    expected_count = sum(
        counts[category]
        for category in expected
    )

    expected_percentage = (
        expected_count / total * 100 if total else 0.0
    )

    return {
        "counts": counts,
        "recognized_characters": total,
        "expected_percentage": expected_percentage,
    }


def find_duplicates(items, minimum_length):
    counts = Counter(
        item.strip()
        for item in items
        if len(item.strip()) >= minimum_length
    )

    return {
        item: count
        for item, count in counts.items()
        if count > 1
    }


def analyze_extraction(text):
    blocks = [
        block.strip()
        for block in re.split(r"\n\s*\n", text)
        if block.strip()
    ]

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    duplicate_blocks = find_duplicates(blocks, 40)
    duplicate_lines = find_duplicates(lines, 25)

    css_patterns = [
        r"mw-parser-output",
        r"\.mw-[a-z0-9_-]+\s*\{",
        r"display\s*:\s*(?:none|block|flex)",
        r"font-size\s*:",
        r"margin(?:-top|-bottom)?\s*:",
    ]

    raw_markup_patterns = [
        r"<(?:div|span|table|section|article)\b",
        r"</(?:div|span|table|section|article)>",
        r"<!--",
    ]

    interface_patterns = [
        r"edit on wikidata",
        r"jump to navigation",
        r"jump to search",
        r"ウィキデータで編集",
        r"ナビゲーションに移動",
        r"検索に移動",
    ]

    def count_pattern_matches(patterns):
        return sum(
            len(re.findall(pattern, text, flags=re.IGNORECASE))
            for pattern in patterns
        )

    return {
        "character_count": len(text),
        "block_count": len(blocks),
        "duplicate_block_count": len(duplicate_blocks),
        "duplicate_line_count": len(duplicate_lines),
        "css_matches": count_pattern_matches(css_patterns),
        "raw_markup_matches": count_pattern_matches(
            raw_markup_patterns
        ),
        "interface_matches": count_pattern_matches(
            interface_patterns
        ),
        "duplicate_examples": list(duplicate_blocks.items())[:3],
    }


def print_document_result(result):
    print("\n" + "-" * 100)
    print(
        f"{result['language'].upper()} | "
        f"{result['document_id']}"
    )
    print("-" * 100)

    print(f"Page: {result.get('title', 'Unavailable')}")
    print(f"Revision ID: {result['revision_id']}")
    print(f"Status: {result['status']}")

    if result["status"] != "PASS":
        print(f"Error: {result.get('error', 'Unknown error')}")
        return

    print(f"Extractor version: {result['extractor_version']}")
    print(f"Extracted characters: {result['character_count']:,}")
    print(f"Extracted blocks: {result['block_count']:,}")
    print(f"Annotations: {result['annotation_count']:,}")

    print("\nLOCAL FILE INTEGRITY")
    print(f"File exists: {result['local_file_exists']}")
    print(f"SHA-256 matches manifest: {result['hash_matches']}")
    print(f"Local file size: {result['local_file_size']:,} bytes")

    print("\nDUPLICATION")
    print(f"Repeated blocks: {result['duplicate_block_count']}")
    print(f"Repeated lines: {result['duplicate_line_count']}")

    for text, count in result["duplicate_examples"]:
        print(f"  [{count} times] {text[:180]}")

    print("\nCONTAMINATION HEURISTICS")
    print(f"CSS matches: {result['css_matches']}")
    print(f"Raw markup matches: {result['raw_markup_matches']}")
    print(f"Interface matches: {result['interface_matches']}")

    print("\nSCRIPT DISTRIBUTION")

    for script, count in sorted(result["script_counts"].items()):
        print(f"  {script}: {count:,}")

    print(
        "Expected-script character share: "
        f"{result['expected_script_percentage']:.2f}%"
    )


def main():
    print("=" * 100)
    print("POLYSHIELD — MULTILINGUAL WIKIPEDIA EXTRACTOR V2.2 REGRESSION")
    print("=" * 100)

    print("Mode: Read-only")
    print("Extractor: V2.2")
    print("Source: Exact Wikipedia revision HTML")
    print("Manifest:", MANIFEST_PATH)

    extractor = load_extractor()
    records = load_manifest()

    print(f"\nManifest records: {len(records)}")

    if len(records) != 23:
        print(
            "WARNING: Expected 23 records. "
            "The manifest record count differs."
        )

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    results = []

    for index, record in enumerate(records, start=1):
        language = record["language"]
        document_id = record["document_id"]

        print(
            f"\n[{index}/{len(records)}] "
            f"Fetching {document_id}..."
        )

        result = {
            "document_id": document_id,
            "language": language,
            "revision_id": None,
            "status": "FAIL",
        }

        try:
            revision_id = get_revision_id(record)
            result["revision_id"] = revision_id

            local = verify_local_file(record)

            html, title = fetch_revision_html(
                session,
                language,
                revision_id,
            )

            extracted = extractor.extract_article(html)

            text = extracted["text"]

            if not text.strip():
                raise RuntimeError("Extractor returned empty text.")

            quality = analyze_extraction(text)
            scripts = analyze_scripts(text, language)

            result.update({
                "status": "PASS",
                "title": title,
                "extractor_version": extracted["extractor_version"],
                "character_count": quality["character_count"],
                "block_count": quality["block_count"],
                "annotation_count": extracted["annotation_count"],
                "duplicate_block_count": quality[
                    "duplicate_block_count"
                ],
                "duplicate_line_count": quality[
                    "duplicate_line_count"
                ],
                "duplicate_examples": quality["duplicate_examples"],
                "css_matches": quality["css_matches"],
                "raw_markup_matches": quality["raw_markup_matches"],
                "interface_matches": quality["interface_matches"],
                "script_counts": dict(scripts["counts"]),
                "expected_script_percentage": scripts[
                    "expected_percentage"
                ],
                "local_file_exists": local["exists"],
                "hash_matches": local["hash_matches"],
                "local_file_size": local["size_bytes"],
            })

        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"

        results.append(result)
        print_document_result(result)

        # Respect Wikimedia API request rate.
        if index < len(records):
            time.sleep(1.0)

    session.close()

    print("\n" + "=" * 100)
    print("FINAL REGRESSION SUMMARY")
    print("=" * 100)

    passed = sum(r["status"] == "PASS" for r in results)
    failed = len(results) - passed

    print(f"Total documents: {len(results)}")
    print(f"Successful extractions: {passed}")
    print(f"Failed extractions: {failed}")

    print("\nRESULTS BY LANGUAGE")

    for language in sorted(EXPECTED_SCRIPTS):
        language_results = [
            r for r in results
            if r["language"] == language
        ]

        if not language_results:
            print(f"{language}: no documents")
            continue

        language_passed = sum(
            r["status"] == "PASS"
            for r in language_results
        )

        print(
            f"{language}: {language_passed}/"
            f"{len(language_results)} successful"
        )

    successful = [
        r for r in results
        if r["status"] == "PASS"
    ]

    if successful:
        print("\nAGGREGATE QUALITY COUNTS")
        print(
            "Documents with repeated blocks:",
            sum(
                r["duplicate_block_count"] > 0
                for r in successful
            ),
        )
        print(
            "Documents with CSS matches:",
            sum(r["css_matches"] > 0 for r in successful),
        )
        print(
            "Documents with raw markup matches:",
            sum(
                r["raw_markup_matches"] > 0
                for r in successful
            ),
        )
        print(
            "Documents with interface matches:",
            sum(
                r["interface_matches"] > 0
                for r in successful
            ),
        )
        print(
            "Local Markdown hash mismatches:",
            sum(
                r["hash_matches"] is False
                for r in successful
            ),
        )

    print("\nFAILED DOCUMENTS")

    failures = [r for r in results if r["status"] != "PASS"]

    if failures:
        for result in failures:
            print(
                f"- {result['document_id']}: "
                f"{result.get('error', 'Unknown error')}"
            )
    else:
        print("None.")

    print("\n" + "=" * 100)
    print("REGRESSION RUN COMPLETE")
    print("No source documents, manifests, or datasets were modified.")
    print("=" * 100)


if __name__ == "__main__":
    main()
