
from __future__ import annotations

import hashlib
import html
import json
import os
import re
import sys
import time

from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_ROOT = ROOT / "data/raw/collected/wikipedia"
MANIFEST_DIR = ROOT / "data/manifests/wikipedia"
REPORT_DIR = ROOT / "results/collection/wikipedia"

SOURCE_ID = "SRC-005"
SOURCE_NAME = "Wikimedia Wikipedia"

LANGUAGES = {
    "en": {
        "climate": "climate change",
        "health": "diabetes",
        "security": "cybersecurity",
    },
    "es": {
        "climate": "cambio climático",
        "health": "diabetes",
        "security": "ciberseguridad",
    },
    "fr": {
        "climate": "changement climatique",
        "health": "diabète",
        "security": "cybersécurité",
    },
    "de": {
        "climate": "Klimawandel",
        "health": "Diabetes",
        "security": "Cybersicherheit",
    },
    "hi": {
        "climate": "जलवायु परिवर्तन",
        "health": "मधुमेह",
        "security": "साइबर सुरक्षा",
    },
    "ar": {
        "climate": "تغير المناخ",
        "health": "داء السكري",
        "security": "الأمن السيبراني",
    },
    "ru": {
        "climate": "изменение климата",
        "health": "сахарный диабет",
        "security": "кибербезопасность",
    },
    "zh": {
        "climate": "气候变化",
        "health": "糖尿病",
        "security": "网络安全",
    },
    "ja": {
        "climate": "気候変動",
        "health": "糖尿病",
        "security": "サイバーセキュリティ",
    },
}

TOPICS = ("climate", "health", "security")

MINIMUM_CHARACTERS = 500
REQUEST_DELAY_SECONDS = 1.0


class ArticleTextParser(HTMLParser):
    """
    Extract text from the Wikipedia article body.

    The parser uses a stack so nested skipped elements cannot
    accidentally corrupt the skip state.
    """

    BLOCK_TAGS = {
        "p",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "li",
        "blockquote",
        "br",
        "div",
        "section",
    }

    SKIP_TAGS = {
        "script",
        "style",
        "table",
        "figure",
        "nav",
        "footer",
        "form",
        "button",
        "noscript",
        "svg",
        "math",
    }

    SKIP_CLASSES = {
        "mw-editsection",
        "reference",
        "references",
        "mw-references-wrap",
        "reflist",
        "navbox",
        "metadata",
        "ambox",
        "tmbox",
        "ombox",
        "fmbox",
        "catlinks",
        "authority-control",
        "sistersitebox",
        "portal",
        "mw-jump-link",
        "mw-empty-elt",
    }

    SKIP_IDS = {
        "toc",
        "mw-navigation",
        "mw-page-base",
        "mw-head-base",
        "footer",
        "catlinks",
    }

    VOID_TAGS = {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)

        self.parts: list[str] = []

        # Each stack entry:
        # (tag_name, skipped, article_container)
        self.stack: list[tuple[str, bool, bool]] = []

        self.article_found = False
        self.article_closed = False

    def _inside_article(self) -> bool:
        return any(entry[2] for entry in self.stack)

    def _inside_skipped_element(self) -> bool:
        return any(entry[1] for entry in self.stack)

    def _is_article_container(self, attrs: dict) -> bool:
        classes = set((attrs.get("class") or "").split())

        return "mw-parser-output" in classes

    def _should_skip(self, tag: str, attrs: dict) -> bool:
        if tag in self.SKIP_TAGS:
            return True

        classes = set((attrs.get("class") or "").split())

        if classes.intersection(self.SKIP_CLASSES):
            return True

        element_id = attrs.get("id")

        if element_id in self.SKIP_IDS:
            return True

        role = attrs.get("role", "")

        if role == "navigation":
            return True

        return False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)

        parent_skipped = self._inside_skipped_element()
        inside_article = self._inside_article()

        article_container = (
            not inside_article
            and not parent_skipped
            and self._is_article_container(attrs)
        )

        if article_container:
            self.article_found = True

        skipped = parent_skipped

        if not skipped and not article_container:
            if self._should_skip(tag, attrs):
                skipped = True

        self.stack.append((tag, skipped, article_container))

        if (
            self.article_found
            and not self.article_closed
            and not skipped
            and self._inside_article()
            and tag in self.BLOCK_TAGS
        ):
            self.parts.append("\n")

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

        if tag not in self.VOID_TAGS:
            self.handle_endtag(tag)

        elif self.stack:
            self.stack.pop()

    def handle_endtag(self, tag):
        if not self.stack:
            return

        matching_index = None

        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                matching_index = index
                break

        if matching_index is None:
            return

        removed = self.stack[matching_index:]

        for _, skipped, article_container in reversed(removed):
            if (
                self.article_found
                and not self.article_closed
                and not skipped
                and self._inside_article()
                and tag in self.BLOCK_TAGS
            ):
                self.parts.append("\n")

            if article_container:
                self.article_closed = True

        del self.stack[matching_index:]

    def handle_data(self, data):
        if not self.article_found or self.article_closed:
            return

        if self._inside_skipped_element():
            return

        if not self._inside_article():
            return

        cleaned = data.strip()

        if cleaned:
            self.parts.append(cleaned)

    def get_text(self):
        text = " ".join(self.parts)
        text = html.unescape(text)

        text = text.replace("\xa0", " ")
        text = re.sub(r"[ \t\f\v]+", " ", text)
        text = re.sub(r" *\n *", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()


def request_json(url: str, user_agent: str):
    request = Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/json",
        },
    )

    for attempt in range(5):
        try:
            with urlopen(request, timeout=45) as response:
                result = json.loads(
                    response.read().decode("utf-8")
                )

            time.sleep(REQUEST_DELAY_SECONDS)
            return result

        except HTTPError as exc:
            if exc.code in (429, 503):
                retry_after = exc.headers.get("Retry-After")

                wait = (
                    int(retry_after)
                    if retry_after and retry_after.isdigit()
                    else 2 ** (attempt + 1)
                )

                print(f"Rate limited. Waiting {wait} seconds...")
                time.sleep(wait)
                continue

            raise

        except (URLError, TimeoutError) as exc:
            if attempt == 4:
                raise

            wait = 2 ** (attempt + 1)

            print(
                f"Request failed: {exc}. "
                f"Retrying in {wait}s..."
            )

            time.sleep(wait)

    raise RuntimeError(f"Request failed after retries: {url}")


def search_article(language: str, query: str, user_agent: str):
    endpoint = f"https://{language}.wikipedia.org/w/api.php"

    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srnamespace": 0,
        "srlimit": 5,
        "format": "json",
        "formatversion": 2,
    }

    url = endpoint + "?" + urlencode(params)

    data = request_json(url, user_agent)

    results = data.get("query", {}).get("search", [])

    return results


def get_page_metadata(
    language: str,
    title: str,
    user_agent: str,
):
    encoded_title = quote(
        title.replace(" ", "_"),
        safe="",
    )

    url = (
        f"https://{language}.wikipedia.org"
        f"/w/rest.php/v1/page/{encoded_title}/bare"
    )

    return request_json(url, user_agent)


def get_revision_html(
    language: str,
    revision_id: int,
    user_agent: str,
):
    url = (
        f"https://{language}.wikipedia.org"
        f"/w/rest.php/v1/revision/{revision_id}/html"
    )

    request = Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "text/html",
        },
    )

    for attempt in range(5):
        try:
            with urlopen(request, timeout=60) as response:
                content = response.read().decode("utf-8")

            time.sleep(REQUEST_DELAY_SECONDS)
            return content

        except HTTPError as exc:
            if exc.code in (429, 503):
                retry_after = exc.headers.get("Retry-After")

                wait = (
                    int(retry_after)
                    if retry_after and retry_after.isdigit()
                    else 2 ** (attempt + 1)
                )

                print(f"Rate limited. Waiting {wait} seconds...")
                time.sleep(wait)
                continue

            raise

        except (URLError, TimeoutError):
            if attempt == 4:
                raise

            time.sleep(2 ** (attempt + 1))

    raise RuntimeError(
        f"Could not retrieve revision {revision_id}"
    )


def extract_text(raw_html: str):
    parser = ArticleTextParser()

    parser.feed(raw_html)
    parser.close()

    if not parser.article_found:
        raise ValueError(
            "Wikipedia article container "
            "'mw-parser-output' was not found."
        )

    text = parser.get_text()

    if not text:
        raise ValueError(
            "The Wikipedia article container was found, "
            "but no readable article text was extracted."
        )

    return text


def write_jsonl(path: Path, records: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def main():
    contact = os.environ.get("POLYSHIELD_CONTACT", "").strip()

    if not contact:
        print(
            "Set POLYSHIELD_CONTACT to a contact email "
            "or project URL before running this script."
        )
        sys.exit(1)

    user_agent = (
        f"PolyShieldResearch/0.1 ({contact}) Python-urllib"
    )

    for directory in (
        OUTPUT_ROOT,
        MANIFEST_DIR,
        REPORT_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    manifest_records = []

    report = {
        "project": "PolyShield",
        "source": SOURCE_NAME,
        "source_id": SOURCE_ID,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "minimum_characters": MINIMUM_CHARACTERS,
        "candidate_count": 0,
        "downloaded_count": 0,
        "rejected_count": 0,
        "errors": [],
        "documents": [],
        "approval_warning": (
            "Downloaded candidates are NOT approved for "
            "dataset inclusion. Verify each page's applicable "
            "licence, attribution and reuse conditions before "
            "collection."
        ),
    }

    for language, queries in LANGUAGES.items():
        print(f"\n========== LANGUAGE: {language} ==========")

        for topic in TOPICS:
            query = queries[topic]

            print(f"\nSearching: {query}")

            try:
                results = search_article(
                    language,
                    query,
                    user_agent,
                )

                if not results:
                    raise RuntimeError(
                        "Wikipedia search returned no results."
                    )

                selected = results[0]
                title = selected["title"]

                print(f"Selected candidate: {title}")

                metadata = get_page_metadata(
                    language,
                    title,
                    user_agent,
                )

                page_id = metadata.get("id")
                latest = metadata.get("latest", {})
                revision_id = latest.get("id")
                revision_timestamp = latest.get("timestamp")
                license_data = metadata.get("license", {})

                if not page_id or not revision_id:
                    raise RuntimeError(
                        "Missing page or revision identifier."
                    )

                raw_html = get_revision_html(
                    language,
                    revision_id,
                    user_agent,
                )

                article_text = extract_text(raw_html)

                if len(article_text) < MINIMUM_CHARACTERS:
                    raise RuntimeError(
                        "Extracted text too short: "
                        f"{len(article_text)} characters."
                    )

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

                document_id = (
                    f"wiki-{language}-{page_id}-{revision_id}"
                )

                manifest_records.append({
                    "document_id": document_id,
                    "document_family_id": (
                        f"wiki-{language}-{page_id}"
                    ),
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
                        "Manual page-level rights and reuse review "
                        "is still required."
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
                        "Candidate only; do not include "
                        "until rights review."
                    ),
                })

                report["downloaded_count"] += 1

                report["documents"].append({
                    "document_id": document_id,
                    "language": language,
                    "topic": topic,
                    "title": title,
                    "page_id": page_id,
                    "revision_id": revision_id,
                    "revision_timestamp": revision_timestamp,
                    "page_url": page_url,
                    "license": license_data,
                    "file_path": str(
                        file_path.relative_to(ROOT)
                    ),
                    "sha256": digest,
                    "character_count": len(article_text),
                    "status": (
                        "downloaded_pending_manual_review"
                    ),
                })

                print(
                    f"Downloaded {len(article_text)} characters. "
                    "Rights review pending."
                )

            except Exception as exc:
                report["rejected_count"] += 1

                error = {
                    "language": language,
                    "topic": topic,
                    "query": query,
                    "error": str(exc),
                }

                report["errors"].append(error)

                print(f"Candidate not downloaded: {exc}")

    manifest_path = (
        MANIFEST_DIR / "wikipedia_pilot_candidates.jsonl"
    )

    report_path = (
        REPORT_DIR / "wikipedia_pilot_report.json"
    )

    write_jsonl(manifest_path, manifest_records)

    report["candidate_count"] = (
        report["downloaded_count"]
        + report["rejected_count"]
    )

    report["finished_at"] = (
        datetime.now(timezone.utc).isoformat()
    )

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== ACQUISITION SUMMARY ==========")
    print(f"Candidates attempted: {report['candidate_count']}")
    print(f"Downloaded: {report['downloaded_count']}")
    print(f"Rejected/errors: {report['rejected_count']}")
    print(f"Manifest: {manifest_path.relative_to(ROOT)}")
    print(f"Report: {report_path.relative_to(ROOT)}")
    print("\nIMPORTANT: No document has been rights-approved.")


if __name__ == "__main__":
    main()
