
from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Any


VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img",
    "input", "link", "meta", "param", "source", "track", "wbr",
}

BLOCK_TAGS = {
    "address", "article", "blockquote", "dd", "div", "dl",
    "dt", "figcaption", "figure", "h1", "h2", "h3", "h4",
    "h5", "h6", "li", "ol", "p", "section", "table",
    "tr", "ul",
}

ALWAYS_EXCLUDE_TAGS = {
    "script", "style", "nav", "footer", "form", "button",
    "noscript", "svg", "math",
}

EXCLUDE_CLASSES = {
    "mw-editsection",
    "navbox",
    "vertical-navbox",
    "catlinks",
    "authority-control",
    "sistersitebox",
    "mw-jump-link",
    "mw-empty-elt",
}

ANNOTATION_CLASSES = {
    "metadata",
    "ambox",
    "tmbox",
    "ombox",
    "fmbox",
}

SEPARATE_CLASSES = {"hatnote"}

EXCLUDE_IDS = {
    "toc",
    "mw-navigation",
    "mw-page-base",
    "mw-head-base",
    "footer",
    "catlinks",
}

REMOVE_EXACT_NORPRINT_TEXT = {
    "[脚注の使い方]",
    "脚注の使い方",
    "表 話 編 歴",
    "（英語版）",
    "(英語版)",
    "英語版",
}


class Node:
    def __init__(self, tag: str, attrs: dict[str, str] | None = None):
        self.tag = tag
        self.attrs = attrs or {}
        self.children: list[Node | str] = []


class ArticleDOMParser(HTMLParser):
    """Build a lightweight DOM tree using Python's standard library."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("document")
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = Node(tag, dict(attrs))
        self.stack[-1].children.append(node)

        if tag not in VOID_TAGS:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        node = Node(tag, dict(attrs))
        self.stack[-1].children.append(node)

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                return

    def handle_data(self, data):
        self.stack[-1].children.append(data)


def normalized_text(value: str) -> str:
    value = value.replace("\xa0", " ")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def node_text(node: Node) -> str:
    """Return descendant text without script/style contents."""
    parts = []

    for child in node.children:
        if isinstance(child, str):
            parts.append(child)
        elif child.tag not in ALWAYS_EXCLUDE_TAGS:
            parts.append(node_text(child))

    return normalized_text(" ".join(parts))


def find_article_container(root: Node) -> Node | None:
    for child in root.children:
        if not isinstance(child, Node):
            continue

        classes = set((child.attrs.get("class") or "").split())

        if "mw-parser-output" in classes:
            return child

        found = find_article_container(child)

        if found is not None:
            return found

    return None


def element_classes(node: Node) -> set[str]:
    return set((node.attrs.get("class") or "").split())


def should_exclude(node: Node) -> bool:
    if node.tag in ALWAYS_EXCLUDE_TAGS:
        return True

    classes = element_classes(node)

    if classes.intersection(EXCLUDE_CLASSES):
        return True

    if node.attrs.get("id") in EXCLUDE_IDS:
        return True

    if node.attrs.get("role") == "navigation":
        return True

    return False


def collect_annotations(article: Node) -> list[dict[str, str]]:
    annotations = []

    def walk(node: Node):
        for child in node.children:
            if not isinstance(child, Node):
                continue

            if should_exclude(child):
                continue

            classes = element_classes(child)

            annotation_class = next(
                (
                    name for name in ANNOTATION_CLASSES
                    if name in classes
                ),
                None,
            )

            separate_class = next(
                (
                    name for name in SEPARATE_CLASSES
                    if name in classes
                ),
                None,
            )

            category = annotation_class or separate_class

            if category:
                text = node_text(child)

                if text:
                    annotations.append({
                        "category": category,
                        "text": text,
                    })

                continue

            walk(child)

    walk(article)
    return annotations


def render_article_text(article: Node) -> str:
    parts: list[str] = []

    def walk(node: Node):
        classes = element_classes(node)
        text = node_text(node)

        if "noprint" in classes:
            if text in REMOVE_EXACT_NORPRINT_TEXT:
                return

        if should_exclude(node):
            return

        if node.tag in BLOCK_TAGS:
            parts.append("\n")

        for child in node.children:
            if isinstance(child, str):
                cleaned = child.replace("\xa0", " ")
                if cleaned:
                    parts.append(cleaned)
            elif isinstance(child, Node):
                walk(child)

        if node.tag in BLOCK_TAGS:
            parts.append("\n")

    for child in article.children:
        if isinstance(child, str):
            parts.append(child)
        else:
            walk(child)

    text = "".join(parts)
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def extract_article(raw_html: str) -> dict[str, Any]:
    parser = ArticleDOMParser()
    parser.feed(raw_html)
    parser.close()

    article = find_article_container(parser.root)

    if article is None:
        raise ValueError(
            "Wikipedia article container "
            "'mw-parser-output' was not found."
        )

    text = render_article_text(article)
    annotations = collect_annotations(article)

    if not text:
        raise ValueError(
            "Article container found, but no readable "
            "article text was extracted."
        )

    return {
        "text": text,
        "annotations": annotations,
        "character_count": len(text),
        "annotation_count": len(annotations),
        "extractor_version": "2.0",
    }


def extract_text(raw_html: str) -> str:
    """Compatibility wrapper for callers expecting a string."""
    return extract_article(raw_html)["text"]
