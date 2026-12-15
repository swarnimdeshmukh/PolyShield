
from __future__ import annotations

import re
from typing import Any

from bs4 import BeautifulSoup, Tag

try:
    from .wikipedia_extractor_v2 import (
        MAX_ANNOTATION_LENGTH,
        annotation_category,
        annotation_text,
        clean_article_tree,
        element_classes,
        find_article_container,
        has_annotation_ancestor,
        normalize_text,
        render_node,
    )
except ImportError:
    from wikipedia_extractor_v2 import (
        MAX_ANNOTATION_LENGTH,
        annotation_category,
        annotation_text,
        clean_article_tree,
        element_classes,
        find_article_container,
        has_annotation_ancestor,
        normalize_text,
        render_node,
    )

from polyshield.ingestion.structured_document import (
    ContentBlock,
    DocumentAnnotation,
    DocumentSection,
    StructuredDocument,
    StructuredSourceMetadata,
)


EXTRACTOR_NAME = "wikipedia_extractor_v2"
EXTRACTOR_VERSION = "2.3"

HEADING_TAGS = {"h2", "h3", "h4", "h5", "h6"}

CONTENT_BLOCK_TAGS = {
    "address",
    "blockquote",
    "dl",
    "figure",
    "ol",
    "p",
    "table",
    "ul",
}

SECTION_TERMS = {
    "references": (
        "references", "notes et références", "références",
        "referencias", "notas", "einzelnachweise", "anmerkungen",
        "примечания", "сноски", "脚注", "注釈", "出典", "注释",
        "参考资料", "مراجع", "المراجع", "सन्दर्भ", "संदर्भ",
    ),
    "bibliography": (
        "bibliography", "bibliographie", "bibliografía",
        "webographie", "literatur", "参考文献", "文献",
        "литература", "المصادر", "ग्रंथ सूची",
    ),
    "related_topics": (
        "see also", "voir aussi", "articles connexes",
        "related articles", "ver también", "artículos relacionados",
        "siehe auch", "см. также", "関連項目", "参见", "另见",
        "انظر أيضا", "انظر أيضًا", "इन्हें भी देखें", "संबंधित विषय",
    ),
    "external_links": (
        "external links", "liens externes", "enlaces externos",
        "links externos", "外部リンク", "外部連結", "ссылки",
        "وصلات خارجية", "बाहरी कड़ियाँ",
    ),
}

SUPPORTING_CATEGORIES = {
    "references",
    "bibliography",
    "related_topics",
    "external_links",
}


class _TextBuilder:
    """Build canonical text while recording exact output offsets."""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.position = 0

    def append(self, value: str) -> tuple[int, int] | None:
        value = normalize_text(value)

        if not value:
            return None

        if self.parts:
            self.parts.append("\n\n")
            self.position += 2

        start = self.position
        self.parts.append(value)
        self.position += len(value)

        return start, self.position

    def build(self) -> str:
        return "".join(self.parts)


def _heading_category(heading: str) -> str:
    """Classify common section headings across supported languages."""

    key = normalize_text(heading).casefold()
    compact = re.sub(r"[\s:：]+", "", key)

    for category, terms in SECTION_TERMS.items():
        for term in terms:
            normalized_term = re.sub(
                r"[\s:：]+", "", term.casefold()
            )
            if compact == normalized_term:
                return category

    for category, terms in SECTION_TERMS.items():
        for term in terms:
            if term.casefold() in key:
                return category

    return "main_content"


def _special_container_role(node: Tag) -> str | None:
    """Recognize meaningful Wikipedia containers."""

    classes = element_classes(node)

    if "thumb" in classes:
        return "image_gallery"

    if "rellink" in classes:
        return "cross_reference"

    return None


def _is_content_block_node(node: Tag) -> bool:
    return (
        node.name in CONTENT_BLOCK_TAGS
        or _special_container_role(node) is not None
    )


def _has_block_ancestor(node: Tag, article: Tag) -> bool:
    """Avoid independently extracting nested content blocks."""

    for parent in node.parents:
        if parent is article:
            break

        if isinstance(parent, Tag) and _is_content_block_node(parent):
            return True

    return False


def _node_metadata(node: Tag) -> dict[str, Any]:
    return {
        "html_tag": node.name,
        "html_id": node.get("id"),
        "html_classes": sorted(element_classes(node)),
    }


def _block_metadata(node: Tag) -> dict[str, Any]:
    metadata = _node_metadata(node)
    role = _special_container_role(node)

    if role is not None:
        metadata["semantic_role"] = role

    return metadata


def _is_infobox(node: Tag) -> bool:
    """Recognize infobox tables through CSS classes."""

    for candidate in [node, *node.parents]:
        if not isinstance(candidate, Tag):
            continue

        classes = element_classes(candidate)

        if any(
            "infobox" in class_name.casefold()
            for class_name in classes
        ):
            return True

    return False


def _block_type(node: Tag, section_category: str) -> str:
    """Map HTML elements to block types, respecting section context."""

    role = _special_container_role(node)

    if role == "image_gallery":
        return "image_caption"

    if role == "cross_reference":
        return "other"

    # Tables retain their structural type even in supporting sections.
    if node.name == "table":
        return "infobox" if _is_infobox(node) else "table"

    # Supporting-section context takes precedence over generic list type.
    if node.name in {"ul", "ol", "dl"}:
        if section_category == "references":
            return "reference"
        if section_category == "bibliography":
            return "bibliography_entry"
        if section_category == "external_links":
            return "external_link"
        return "list"

    if node.name == "figure":
        if node.find("figcaption") is not None:
            return "image_caption"
        return "other"

    if node.name in {"p", "blockquote", "address"}:
        if section_category == "references":
            return "reference"
        if section_category == "bibliography":
            return "bibliography_entry"
        if section_category == "external_links":
            return "external_link"
        return "paragraph"

    if section_category == "references":
        return "reference"
    if section_category == "bibliography":
        return "bibliography_entry"
    if section_category == "external_links":
        return "external_link"

    return "other"


def _collect_structured_annotations(
    article: Tag,
) -> list[DocumentAnnotation]:
    """Keep annotations outside canonical article text."""

    annotations: list[DocumentAnnotation] = []

    for node in article.find_all(True):
        if node.attrs is None:
            continue

        category = annotation_category(node)

        if category is None or has_annotation_ancestor(node, article):
            continue

        text = annotation_text(node)

        if not text:
            continue

        annotations.append(
            DocumentAnnotation(
                annotation_id=f"annotation-{len(annotations) + 1:04d}",
                category=category,
                text=text[:MAX_ANNOTATION_LENGTH],
                section_id=None,
                source_element_id=node.get("id"),
                metadata=_node_metadata(node),
            )
        )

    return annotations


def extract_structured_article(
    raw_html: str,
    document_id: str,
    language_code: str,
    source_metadata: StructuredSourceMetadata | dict[str, Any] | None = None,
) -> StructuredDocument:
    """
    Extract a Wikipedia article into a structured document.

    Offsets use Python Unicode code-point indexing and end-exclusive ranges.
    Sections and blocks are recorded while canonical text is constructed.
    """

    if not isinstance(raw_html, str) or not raw_html.strip():
        raise ValueError("Input HTML is empty.")

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must not be empty.")

    if not isinstance(language_code, str) or not language_code.strip():
        raise ValueError("language_code must not be empty.")

    soup = BeautifulSoup(raw_html, "html.parser")
    original_article = find_article_container(soup)

    if original_article is None:
        raise ValueError(
            "Wikipedia article container 'mw-parser-output' was not found."
        )

    annotations = _collect_structured_annotations(original_article)
    article = clean_article_tree(original_article)

    builder = _TextBuilder()
    section_records: list[dict[str, Any]] = []
    block_records: list[ContentBlock] = []

    active_sections: list[dict[str, Any]] = []
    lead_section: dict[str, Any] | None = None

    def close_sections_before(level: int, next_start: int) -> None:
        while (
            active_sections
            and active_sections[-1]["level"] >= level
        ):
            active_sections.pop()["end"] = next_start

    def ensure_lead_section(start: int) -> dict[str, Any]:
        nonlocal lead_section

        if lead_section is None:
            lead_section = {
                "section_id": "section-lead",
                "heading": None,
                "level": 1,
                "start": start,
                "end": start,
                "heading_start": None,
                "heading_end": None,
                "parent_section_id": None,
                "category": "main_content",
                "metadata": {"section_type": "lead"},
            }
            section_records.append(lead_section)

        return lead_section

    def current_section() -> dict[str, Any] | None:
        return active_sections[-1] if active_sections else lead_section

    for node in article.find_all(True):

        # Headings inside tables and special containers are not
        # document-level section headings.
        if node.name in HEADING_TAGS:
            if _has_block_ancestor(node, article):
                continue

            heading = normalize_text(render_node(node))

            if not heading:
                continue

            appended = builder.append(heading)

            if appended is None:
                continue

            heading_start, heading_end = appended
            level = int(node.name[1])

            if (
                lead_section is not None
                and lead_section["end"] == lead_section["start"]
            ):
                lead_section["end"] = heading_start

            close_sections_before(level, heading_start)

            parent = active_sections[-1] if active_sections else None
            category = _heading_category(heading)

            if (
                category == "main_content"
                and parent is not None
                and parent["category"] in SUPPORTING_CATEGORIES
            ):
                category = parent["category"]

            section_number = (
                sum(
                    1 for record in section_records
                    if record["section_id"] != "section-lead"
                ) + 1
            )

            section = {
                "section_id": f"section-{section_number:04d}",
                "heading": heading,
                "level": level,
                "start": heading_start,
                "end": heading_end,
                "heading_start": heading_start,
                "heading_end": heading_end,
                "parent_section_id": (
                    parent["section_id"] if parent else None
                ),
                "category": category,
                "metadata": _node_metadata(node),
            }

            section_records.append(section)
            active_sections.append(section)
            continue

        if not _is_content_block_node(node):
            continue

        if _has_block_ancestor(node, article):
            continue

        text = normalize_text(render_node(node))

        if not text:
            continue

        appended = builder.append(text)

        if appended is None:
            continue

        start, end = appended
        section = current_section()

        if section is None:
            section = ensure_lead_section(start)

        section["end"] = end

        block_records.append(
            ContentBlock(
                block_id=f"block-{len(block_records) + 1:05d}",
                block_type=_block_type(node, section["category"]),
                text=text,
                start=start,
                end=end,
                section_id=section["section_id"],
                metadata=_block_metadata(node),
            )
        )

    canonical_text = builder.build()

    if not canonical_text:
        raise ValueError(
            "Article container found, but no readable article text "
            "was extracted."
        )

    for section in active_sections:
        section["end"] = len(canonical_text)

    if lead_section is not None:
        if lead_section["end"] == lead_section["start"]:
            lead_section["end"] = len(canonical_text)

    for section in section_records:
        if section["end"] <= section["start"]:
            section["end"] = (
                section["heading_end"]
                if section["heading_end"] is not None
                else len(canonical_text)
            )

    sections = [
        DocumentSection(**record)
        for record in section_records
    ]

    if source_metadata is None:
        source = StructuredSourceMetadata(
            source_id=document_id,
            extractor_name=EXTRACTOR_NAME,
            extractor_version=EXTRACTOR_VERSION,
        )
    elif isinstance(source_metadata, dict):
        source = StructuredSourceMetadata.model_validate(source_metadata)
    elif isinstance(source_metadata, StructuredSourceMetadata):
        source = source_metadata
    else:
        raise TypeError(
            "source_metadata must be StructuredSourceMetadata, "
            "a dictionary, or None."
        )

    return StructuredDocument(
        document_id=document_id,
        canonical_text=canonical_text,
        language_code=language_code,
        source=source,
        sections=sections,
        blocks=block_records,
        annotations=annotations,
    )
