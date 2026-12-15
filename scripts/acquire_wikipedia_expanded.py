
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from acquire_wikipedia_pilot import (
    ROOT,
    OUTPUT_ROOT,
    MANIFEST_DIR,
    REPORT_DIR,
    SOURCE_ID,
    SOURCE_NAME,
    search_article,
    get_page_metadata,
    get_revision_html,
    extract_text,
    write_jsonl,
)

MINIMUM_CHARACTERS = 5000

TOPICS = {
    "en": {
        "energy": "renewable energy",
        "internet": "Internet",
        "agriculture": "agriculture",
        "biodiversity": "biodiversity",
        "water": "water resources",
        "space": "Solar System",
    },
    "es": {
        "energy": "energías renovables",
        "internet": "Internet",
        "agriculture": "agricultura",
        "biodiversity": "biodiversidad",
        "water": "recursos hídricos",
        "space": "Sistema solar",
    },
    "hi": {
        "energy": "नवीकरणीय ऊर्जा",
        "internet": "इंटरनेट",
        "agriculture": "कृषि",
        "biodiversity": "जैव विविधता",
        "water": "जल संसाधन",
        "space": "सौर मंडल",
    },
    "ar": {
        "energy": "الطاقة المتجددة",
        "internet": "الإنترنت",
        "agriculture": "الزراعة",
        "biodiversity": "التنوع البيولوجي",
        "water": "الموارد المائية",
        "space": "النظام الشمسي",
    },
    "ru": {
        "energy": "возобновляемая энергия",
        "internet": "интернет",
        "agriculture": "сельское хозяйство",
        "biodiversity": "биоразнообразие",
        "water": "водные ресурсы",
        "space": "Солнечная система",
    },
}


def load_manifest(path: Path) -> list[dict]:
    if not path.exists():
        return []

    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> int:
    contact = os.environ.get("POLYSHIELD_CONTACT", "").strip()

    if not contact:
        print("Set POLYSHIELD_CONTACT before acquisition.")
        return 1

    user_agent = (
        f"PolyShieldResearch/0.1 ({contact}) Python-urllib"
    )

    manifest_path = (
        MANIFEST_DIR / "wikipedia_pilot_candidates.jsonl"
    )

    existing = load_manifest(manifest_path)

    # Preserve previously collected document families.
    known_families = {
        row.get("document_family_id")
        for row in existing
    }

    known_ids = {
        row.get("document_id")
        for row in existing
    }

    additions = []
    errors = []
    attempts = 0

    print("Existing manifest entries:", len(existing))
    print("Minimum article length:", MINIMUM_CHARACTERS)
    print("Starting expanded five-language collection.")

    for language, topics in TOPICS.items():
        print(f"\n========== {language.upper()} ==========")

        for topic, query in topics.items():
            attempts += 1
            print(f"\nSearching: {query}")

            downloaded = False

            try:
                results = search_article(
                    language,
                    query,
                    user_agent,
                )

                if not results:
                    raise RuntimeError("No search results.")

                # Try multiple search results instead of blindly
                # accepting the first result.
                for candidate in results:
                    title = candidate["title"]

                    try:
                        metadata = get_page_metadata(
                            language,
                            title,
                            user_agent,
                        )

                        page_id = metadata.get("id")
                        latest = metadata.get("latest", {})
                        revision_id = latest.get("id")
                        revision_timestamp = latest.get("timestamp")
                        license_data = metadata.get("license", {}) or {}

                        if not page_id or not revision_id:
                            raise RuntimeError(
                                "Missing page or revision identifier."
                            )

                        family_id = f"wiki-{language}-{page_id}"
                        document_id = (
                            f"wiki-{language}-{page_id}-{revision_id}"
                        )

                        if family_id in known_families:
                            print("Already collected:", title)
                            continue

                        if document_id in known_ids:
                            continue

                        raw_html = get_revision_html(
                            language,
                            revision_id,
                            user_agent,
                        )

                        article_text = extract_text(raw_html)

                        if len(article_text) < MINIMUM_CHARACTERS:
                            print(
                                f"Too short: {title} "
                                f"({len(article_text)} characters)"
                            )
                            continue

                        page_url = (
                            f"https://{language}.wikipedia.org/wiki/"
                            f"{quote(title.replace(' ', '_'), safe='')}"
                        )

                        file_name = (
                            f"{topic}_{page_id}_{revision_id}.md"
                        )

                        file_path = OUTPUT_ROOT / language / file_name
                        file_path.parent.mkdir(
                            parents=True,
                            exist_ok=True,
                        )

                        attribution = (
                            f"{title}. Wikipedia ({language}). "
                            f"Page ID: {page_id}. "
                            f"Revision ID: {revision_id}. "
                            f"Revision timestamp: {revision_timestamp}. "
                            f"Source: {page_url}. "
                            f"Revision history: {page_url}?action=history"
                        )

                        markdown = (
                            f"# {title}\n\n"
                            f"> Language: {language}\n"
                            f"> Page ID: {page_id}\n"
                            f"> Revision ID: {revision_id}\n"
                            f"> Revision timestamp: {revision_timestamp}\n"
                            f"> Source: {page_url}\n"
                            f"> Licence reported by API: "
                            f"{license_data.get('title', 'Not provided')}\n"
                            f"> Licence URL: "
                            f"{license_data.get('url', 'Not provided')}\n\n"
                            f"---\n\n"
                            f"{article_text}\n\n"
                            f"---\n\n"
                            f"Attribution: {attribution}\n"
                        )

                        file_path.write_text(
                            markdown,
                            encoding="utf-8",
                        )

                        digest = hashlib.sha256(
                            file_path.read_bytes()
                        ).hexdigest()

                        record = {
                            "document_id": document_id,
                            "document_family_id": family_id,
                            "source_id": SOURCE_ID,
                            "file_path": str(
                                file_path.relative_to(ROOT)
                            ),
                            "document_url": page_url,
                            "language": language,
                            "license_identifier": (
                                license_data.get("title") or "UNVERIFIED"
                            ),
                            "rights_basis": (
                                "Wikipedia API page-level licence metadata. "
                                "Manual document-level review required."
                            ),
                            "rights_evidence_reference": (
                                license_data.get("url") or page_url
                            ),
                            "redistribution_status": "unknown",
                            "document_level_rights_checked": False,
                            "attribution_required": True,
                            "attribution": attribution,
                            "retrieval_date": (
                                datetime.now(timezone.utc)
                                .date()
                                .isoformat()
                            ),
                            "notes": (
                                f"Topic={topic}; page_id={page_id}; "
                                f"revision_id={revision_id}; "
                                f"revision_timestamp={revision_timestamp}; "
                                f"reported_license_url="
                                f"{license_data.get('url')}; "
                                f"sha256={digest}; "
                                "Expanded candidate; pending rights review."
                            ),
                        }

                        additions.append(record)
                        known_families.add(family_id)
                        known_ids.add(document_id)

                        print(
                            f"Downloaded: {title} | "
                            f"{len(article_text):,} characters"
                        )

                        downloaded = True
                        break

                    except Exception as exc:
                        errors.append({
                            "language": language,
                            "topic": topic,
                            "candidate": title,
                            "error": str(exc),
                        })
                        print(f"Candidate skipped: {title} — {exc}")

                if not downloaded:
                    errors.append({
                        "language": language,
                        "topic": topic,
                        "query": query,
                        "error": "No suitable new article found.",
                    })

            except Exception as exc:
                errors.append({
                    "language": language,
                    "topic": topic,
                    "query": query,
                    "error": str(exc),
                })
                print("Topic failed:", exc)

    # Add new records without deleting the original pilot entries.
    merged = existing + additions

    write_jsonl(manifest_path, merged)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "project": "PolyShield",
        "source": SOURCE_NAME,
        "minimum_characters": MINIMUM_CHARACTERS,
        "topics_attempted": attempts,
        "existing_entries": len(existing),
        "new_downloads": len(additions),
        "total_manifest_entries": len(merged),
        "errors": errors,
        "rights_warning": (
            "All newly acquired documents remain candidates. "
            "Document-level rights review is required before inclusion."
        ),
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }

    report_path = (
        REPORT_DIR / "wikipedia_expanded_report.json"
    )

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== COLLECTION SUMMARY ==========")
    print("Topics attempted:", attempts)
    print("New downloads:", len(additions))
    print("Total manifest entries:", len(merged))
    print("Errors:", len(errors))
    print("Manifest:", manifest_path)
    print("Report:", report_path)
    print("\nAll new documents remain pending rights review.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
