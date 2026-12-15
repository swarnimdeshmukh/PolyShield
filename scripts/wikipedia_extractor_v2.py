
from __future__ import annotations

import re
from copy import deepcopy
from typing import Any

from bs4 import BeautifulSoup, Comment, NavigableString, Tag


EXCLUDED_TAGS = {
    "script",
    "style",
    "nav",
    "footer",
    "form",
    "button",
    "noscript",
    "svg",
    "math",
}

EXCLUDED_CLASSES = {
    "mw-editsection",
    "navbox",
    "vertical-navbox",
    "catlinks",
    "authority-control",
    "sistersitebox",
    "mw-jump-link",
    "mw-empty-elt",
    "sidebar",
}

EXCLUDED_IDS = {
    "toc",
    "mw-navigation",
    "mw-page-base",
    "mw-head-base",
    "footer",
    "catlinks",
}

# Specific maintenance templates take precedence over generic classes.
MAINTENANCE_TEMPLATE_CLASSES = {
    "Vorlage_Uberarbeiten",
}

# Fixed priority makes category assignment deterministic when an element
# has more than one annotation class.
ANNOTATION_CLASS_PRIORITY = (
    "ambox",
    "tmbox",
    "ombox",
    "fmbox",
    "hatnote",
    "metadata",
)

BLOCK_TAGS = {
    "address",
    "article",
    "blockquote",
    "dd",
    "div",
    "dl",
    "dt",
    "figcaption",
    "figure",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "li",
    "ol",
    "p",
    "section",
    "table",
    "tr",
    "ul",
}

REMOVE_EXACT_NORPRINT_TEXT = {
    "[脚注の使い方]",
    "脚注の使い方",
    "表話編歴",
    "（英語版）",
    "(英語版)",
    "英語版",
    "v·m",
}

REMOVE_INTERFACE_PHRASES = (
    "表示する場合は右側の",
    "クリックして表示",
    "click to show",
)

IMAGE_WARNING_PHRASES = (
    "を含んだ画像があります",
    "表示する場合は右側",
)

WIKIDATA_EDIT_PHRASES = (
    "ウィキデータで編集",
    "edit on wikidata",
)

MAX_ANNOTATION_LENGTH = 20000


def normalize_text(value: str) -> str:
    """Normalize whitespace without removing meaningful punctuation."""
    value = value.replace("\xa0", " ")
    value = re.sub(r"[ \t\f\v]+", " ", value)
    value = re.sub(r" *\n *", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def compact_text(value: str) -> str:
    """Remove whitespace for exact interface-label comparisons."""
    return re.sub(r"\s+", "", value)


def element_classes(node: Tag) -> set[str]:
    """Safely retrieve CSS classes from a BeautifulSoup element."""
    if not isinstance(node, Tag) or node.attrs is None:
        return set()

    classes = node.get("class", [])
    return set(classes.split()) if isinstance(classes, str) else set(classes)


def has_excluded_class(node: Tag) -> bool:
    return bool(element_classes(node).intersection(EXCLUDED_CLASSES))


def should_exclude(node: Tag) -> bool:
    if not isinstance(node, Tag) or node.attrs is None:
        return True

    return (
        node.name in EXCLUDED_TAGS
        or has_excluded_class(node)
        or node.get("id") in EXCLUDED_IDS
        or node.get("role") == "navigation"
    )


def remove_matching_descendants(root: Tag, predicate) -> None:
    """Remove matching descendants deepest-first."""
    candidates = list(root.find_all(True))

    for node in reversed(candidates):
        if node.attrs is not None and predicate(node):
            node.decompose()


def is_maintenance_template(node: Tag) -> bool:
    """Identify explicitly recognized localized maintenance templates."""
    return bool(
        element_classes(node).intersection(
            MAINTENANCE_TEMPLATE_CLASSES
        )
    )


def annotation_category(node: Tag) -> str | None:
    """Return a deterministic annotation category for an element."""
    if is_maintenance_template(node):
        return "maintenance_template"

    classes = element_classes(node)

    for category in ANNOTATION_CLASS_PRIORITY:
        if category in classes:
            return category

    return None


def is_wikidata_edit_row(node: Tag) -> bool:
    """Identify a table row used only for the Wikidata edit link."""
    if node.name != "tr" or "noprint" not in element_classes(node):
        return False

    text = compact_text(node.get_text(" ", strip=True)).lower()

    return any(
        compact_text(phrase).lower() in text
        for phrase in WIKIDATA_EDIT_PHRASES
    )


def is_image_warning_block(node: Tag) -> bool:
    """Remove only the warning heading inside a collapsible image template."""
    if node.name != "div":
        return False

    parent = node.parent
    inside_collapsible = False

    while isinstance(parent, Tag):
        if "mw-collapsible" in element_classes(parent):
            inside_collapsible = True
            break
        parent = parent.parent

    if not inside_collapsible:
        return False

    text = compact_text(node.get_text(" ", strip=True))

    return any(
        compact_text(phrase) in text
        for phrase in IMAGE_WARNING_PHRASES
    )


def clean_clone(node: Tag) -> Tag:
    """Clone an element and remove excluded descendants."""
    clone = deepcopy(node)

    remove_matching_descendants(clone, should_exclude)
    remove_matching_descendants(clone, is_wikidata_edit_row)

    return clone


def annotation_text(node: Tag) -> str:
    """Extract annotation text without CSS or script contents."""
    clone = clean_clone(node)

    remove_matching_descendants(
        clone,
        lambda child: child.name in {"style", "script"},
    )

    return normalize_text(clone.get_text(" ", strip=True))


def has_annotation_ancestor(node: Tag, article: Tag) -> bool:
    """Prevent nested annotation elements from being collected separately."""
    for parent in node.parents:
        if parent is article:
            break

        if isinstance(parent, Tag) and annotation_category(parent):
            return True

    return False


def collect_annotations(article: Tag) -> list[dict[str, str]]:
    """Collect maintenance notices and contextual information separately."""
    annotations: list[dict[str, str]] = []

    for node in article.find_all(True):
        if node.attrs is None:
            continue

        category = annotation_category(node)

        if category is None:
            continue

        if has_annotation_ancestor(node, article):
            continue

        text = annotation_text(node)

        if text:
            annotations.append(
                {
                    "category": category,
                    "text": text[:MAX_ANNOTATION_LENGTH],
                }
            )

    return annotations


def is_annotation_node(node: Tag) -> bool:
    """Identify elements that must be kept outside ordinary article text."""
    return annotation_category(node) is not None


def is_interface_only_noprint(node: Tag) -> bool:
    """Remove known interface labels without deleting citation markers."""
    if "noprint" not in element_classes(node):
        return False

    text = normalize_text(node.get_text(" ", strip=True))
    compact = compact_text(text)

    labels = {
        compact_text(value)
        for value in REMOVE_EXACT_NORPRINT_TEXT
    }

    if compact in labels or not text:
        return True

    if any(
        phrase in text.lower()
        for phrase in REMOVE_INTERFACE_PHRASES
    ):
        return True

    if compact in {"v·m", "v·d·e"}:
        return True

    return text.startswith("Sur les autres projets Wikimedia")


def clean_article_tree(article: Tag) -> Tag:
    """Create a clean article copy, keeping annotations separate."""
    clone = deepcopy(article)

    remove_matching_descendants(clone, should_exclude)
    remove_matching_descendants(clone, is_annotation_node)
    remove_matching_descendants(clone, is_interface_only_noprint)
    remove_matching_descendants(clone, is_wikidata_edit_row)
    remove_matching_descendants(clone, is_image_warning_block)

    # HTML comments may contain obsolete wikitext or editorial notes.
    for comment in list(
        clone.find_all(
            string=lambda value: isinstance(value, Comment)
        )
    ):
        comment.extract()

    return clone


def render_node(node: Tag | NavigableString) -> str:
    """Render article content while preserving basic block structure."""
    if isinstance(node, Comment):
        return ""

    if isinstance(node, NavigableString):
        return str(node)

    if not isinstance(node, Tag):
        return ""

    if (
        should_exclude(node)
        or is_annotation_node(node)
        or is_interface_only_noprint(node)
        or is_wikidata_edit_row(node)
        or is_image_warning_block(node)
    ):
        return ""

    tag_name = node.name

    if tag_name == "br":
        return "\n"

    if tag_name == "img":
        return ""

    if tag_name in {"td", "th"}:
        return "".join(
            render_node(child)
            for child in node.children
        ).strip()

    if tag_name == "tr":
        cells = [
            render_node(child).strip()
            for child in node.find_all(
                ["td", "th"],
                recursive=False,
            )
        ]

        cells = [cell for cell in cells if cell]

        return " | ".join(cells) + "\n" if cells else ""

    if tag_name == "li":
        content = "".join(
            render_node(child)
            for child in node.children
        ).strip()

        return f"\n- {content}\n" if content else ""

    content = "".join(
        render_node(child)
        for child in node.children
    )

    return f"\n{content}\n" if tag_name in BLOCK_TAGS else content


def render_article_text(article: Tag) -> str:
    """Render the cleaned article into readable text."""
    cleaned = clean_article_tree(article)

    text = "".join(
        render_node(child)
        for child in cleaned.children
    )

    return normalize_text(text)


def find_article_container(soup: BeautifulSoup) -> Tag | None:
    """Find Wikipedia's main article content container."""
    candidates = soup.find_all(
        lambda node: (
            isinstance(node, Tag)
            and "mw-parser-output" in element_classes(node)
        )
    )

    return candidates[0] if candidates else None


def extract_article(raw_html: str) -> dict[str, Any]:
    """Extract article text and separately retained annotations."""
    if not isinstance(raw_html, str) or not raw_html.strip():
        raise ValueError("Input HTML is empty.")

    soup = BeautifulSoup(raw_html, "html.parser")
    article = find_article_container(soup)

    if article is None:
        raise ValueError(
            "Wikipedia article container 'mw-parser-output' was not found."
        )

    annotations = collect_annotations(article)
    text = render_article_text(article)

    if not text:
        raise ValueError(
            "Article container found, but no readable article text was extracted."
        )

    return {
        "text": text,
        "annotations": annotations,
        "character_count": len(text),
        "annotation_count": len(annotations),
        "extractor_version": "2.3",
    }
