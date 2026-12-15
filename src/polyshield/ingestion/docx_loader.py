"""Safe text extraction from DOCX Office Open XML packages.

Reads DOCX ZIP entries directly without extracting files to disk.

Supported text:
- Main document paragraphs and tables
- Headers and footers
- Footnotes, endnotes and comments
- Hyperlink text and drawing text boxes

Embedded images are not OCR-processed.
"""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterable

WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
DRAWING_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"

W = f"{{{WORD_NS}}}"
A = f"{{{DRAWING_NS}}}"

TAG_PARAGRAPH = W + "p"
TAG_TABLE = W + "tbl"
TAG_TEXT = W + "t"
TAG_TAB = W + "tab"
TAG_BREAK = W + "br"
TAG_CARRIAGE_RETURN = W + "cr"
DRAWING_TEXT_TAG = A + "t"

MAX_DOCX_FILE_BYTES = 50 * 1024 * 1024
MAX_DOCX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
MAX_DOCX_ENTRIES = 20_000

CONTAINER_TAGS = {
    W + "body",
    W + "hdr",
    W + "ftr",
    W + "footnotes",
    W + "footnote",
    W + "endnotes",
    W + "endnote",
    W + "comments",
    W + "comment",
    W + "sdt",
    W + "sdtContent",
    W + "customXml",
    W + "smartTag",
    W + "ins",
    W + "moveTo",
    W + "txbxContent",
}


def _paragraph_text(paragraph: ET.Element) -> str:
    """Extract paragraph text, including tabs and explicit line breaks."""
    parts: list[str] = []

    for element in paragraph.iter():
        if element.tag in {TAG_TEXT, DRAWING_TEXT_TAG}:
            if element.text:
                parts.append(element.text)

        elif element.tag == TAG_TAB:
            parts.append("\t")

        elif element.tag in {TAG_BREAK, TAG_CARRIAGE_RETURN}:
            parts.append("\n")

    return "".join(parts)


def _extract_blocks(container: ET.Element) -> list[str]:
    """Extract paragraphs and tables in XML document order."""
    blocks: list[str] = []

    for child in list(container):
        if child.tag == TAG_PARAGRAPH:
            value = _paragraph_text(child).strip()

            if value:
                blocks.append(value)

        elif child.tag == TAG_TABLE:
            value = _extract_table(child)

            if value:
                blocks.append(value)

        elif child.tag in CONTAINER_TAGS:
            blocks.extend(_extract_blocks(child))

    return blocks


def _extract_table(table: ET.Element) -> str:
    """Represent a Word table using pipe-separated cells."""
    rows: list[str] = []

    for row in table.findall("./" + W + "tr"):
        cells: list[str] = []

        for cell in row.findall("./" + W + "tc"):
            cell_blocks = _extract_blocks(cell)

            cell_text = " ".join(block.strip() for block in cell_blocks if block.strip())

            cells.append(cell_text)

        if any(cell.strip() for cell in cells):
            rows.append(" | ".join(cells))

    if not rows:
        return ""

    return "[Table]\n" + "\n".join(rows) + "\n[/Table]"


def _parse_xml_part(
    package: zipfile.ZipFile,
    part_name: str,
) -> ET.Element:
    """Read and parse one XML part, rejecting DTD/entity declarations."""
    try:
        raw_xml = package.read(part_name)
    except KeyError as exc:
        raise ValueError(f"DOCX package is missing required part: {part_name}") from exc

    upper_xml = raw_xml.upper()

    if b"<!DOCTYPE" in upper_xml or b"<!ENTITY" in upper_xml:
        raise ValueError(f"DTD/entity declarations are not permitted in {part_name}.")

    try:
        return ET.fromstring(raw_xml)
    except ET.ParseError as exc:
        raise ValueError(f"DOCX contains malformed XML in {part_name}.") from exc


def _story_part_names(names: Iterable[str]) -> list[str]:
    """Return supplementary Word parts that may contain visible text."""
    prefixes = (
        "word/header",
        "word/footer",
    )

    exact_parts = {
        "word/footnotes.xml",
        "word/endnotes.xml",
        "word/comments.xml",
    }

    selected: list[str] = []

    for name in names:
        if name in exact_parts:
            selected.append(name)

        elif name.startswith(prefixes) and name.endswith(".xml"):
            selected.append(name)

    return sorted(selected)


def extract_docx(
    content: bytes,
) -> tuple[str, list[str], list[str]]:
    """
    Extract text from DOCX package bytes.

    Returns:
        text: Combined extracted text.
        page_texts: One logical document section. DOCX pagination is
                    renderer-dependent, so physical pages are not asserted.
        warnings: Extraction limitations such as embedded media.
    """
    if not isinstance(content, bytes):
        raise TypeError("DOCX content must be bytes.")

    if not content:
        raise ValueError("DOCX file is empty.")

    if len(content) > MAX_DOCX_FILE_BYTES:
        raise ValueError("DOCX compressed file exceeds the 50 MiB limit.")

    warnings: list[str] = []
    sections: list[str] = []

    try:
        with zipfile.ZipFile(
            io.BytesIO(content),
            mode="r",
        ) as package:
            infos = package.infolist()
            names = {item.filename for item in infos}

            if len(infos) > MAX_DOCX_ENTRIES:
                raise ValueError("DOCX package contains too many ZIP entries.")

            total_uncompressed = sum(item.file_size for item in infos)

            if total_uncompressed > MAX_DOCX_UNCOMPRESSED_BYTES:
                raise ValueError("DOCX package exceeds the 100 MiB uncompressed limit.")

            if "[Content_Types].xml" not in names:
                raise ValueError("File is not a valid DOCX Office Open XML package.")

            main_part = "word/document.xml"

            if main_part not in names:
                raise ValueError("DOCX package is missing word/document.xml.")

            main_root = _parse_xml_part(
                package,
                main_part,
            )

            body = main_root.find(".//" + W + "body")

            if body is None:
                raise ValueError("DOCX main document does not contain a Word body.")

            main_blocks = _extract_blocks(body)

            if main_blocks:
                sections.append("\n\n".join(main_blocks))

            # Extract supplementary text-bearing Word stories.
            for part_name in _story_part_names(names):
                root = _parse_xml_part(package, part_name)
                part_blocks = _extract_blocks(root)

                if part_blocks:
                    label = part_name.rsplit("/", 1)[-1]

                    sections.append(
                        f"[Supplementary Word content: {label}]\n" + "\n\n".join(part_blocks)
                    )

            if any(name.startswith("word/media/") for name in names):
                warnings.append(
                    "The DOCX contains embedded media. Image content was not OCR-extracted."
                )

            if any(
                name.startswith(
                    (
                        "word/charts/",
                        "word/embeddings/",
                        "word/diagrams/",
                    )
                )
                for name in names
            ):
                warnings.append(
                    "The DOCX contains charts or embedded objects. "
                    "Their internal content may not be represented "
                    "in extracted text."
                )

            if any(name.startswith("word/activeX/") for name in names):
                warnings.append("The DOCX contains ActiveX content that was not processed.")

    except zipfile.BadZipFile as exc:
        raise ValueError(
            "Unable to read DOCX: file is not a valid ZIP-based Office Open XML package."
        ) from exc

    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Unable to read DOCX package: {exc}") from exc

    text = "\n\n".join(section for section in sections if section.strip()).strip()

    return text, [text], warnings
