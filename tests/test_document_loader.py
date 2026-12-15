"""Tests for PolyShield document extraction."""

import hashlib

import fitz
import pytest

from polyshield.ingestion.document_loader import (
    DocumentExtraction,
    extract_document,
    load_text,
)


def test_extract_plain_text_file(tmp_path):
    path = tmp_path / "manual.txt"
    path.write_text("Store the device below 25 degrees.", encoding="utf-8")

    result = extract_document(path)

    assert isinstance(result, DocumentExtraction)
    assert result.text == "Store the device below 25 degrees."
    assert result.file_extension == ".txt"
    assert result.page_count == 1
    assert result.extraction_status == "success"


def test_extract_markdown_file(tmp_path):
    path = tmp_path / "manual.md"
    path.write_text("# Device Manual\n\nKeep the device dry.", encoding="utf-8")

    result = extract_document(path)

    assert "# Device Manual" in result.text
    assert result.file_extension == ".md"
    assert result.word_count > 0


def test_utf8_bom_is_handled(tmp_path):
    path = tmp_path / "bom.txt"
    path.write_bytes(b"\xef\xbb\xbfHello PolyShield")

    result = extract_document(path)

    assert result.text == "Hello PolyShield"


def test_invalid_utf8_is_rejected(tmp_path):
    path = tmp_path / "invalid.txt"
    path.write_bytes(b"\xff\xfe\xfa")

    with pytest.raises(ValueError, match="not valid UTF-8"):
        extract_document(path)


def test_missing_file_is_rejected(tmp_path):
    path = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError):
        extract_document(path)


def test_unsupported_format_is_rejected(tmp_path):
    path = tmp_path / "document.rtf"
    path.write_text("Unsupported", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file extension"):
        extract_document(path)


def test_empty_document_is_flagged(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("   \n  ", encoding="utf-8")

    result = extract_document(path)

    assert result.extraction_status == "empty"
    assert result.text == ""
    assert result.character_count == 0
    assert any("no extractable text" in warning for warning in result.warnings)


def test_pdf_extraction_preserves_pages(tmp_path):
    path = tmp_path / "manual.pdf"

    with fitz.open() as pdf:
        first = pdf.new_page()
        first.insert_text((72, 72), "First page content.")

        second = pdf.new_page()
        second.insert_text((72, 72), "Second page content.")

        pdf.save(path)

    result = extract_document(path)

    assert result.file_extension == ".pdf"
    assert result.page_count == 2
    assert len(result.page_texts) == 2
    assert "First page content." in result.page_texts[0]
    assert "Second page content." in result.page_texts[1]
    assert "[Page 1]" in result.text
    assert "[Page 2]" in result.text
    assert result.extraction_status == "success"


def test_pdf_with_empty_page_is_flagged(tmp_path):
    path = tmp_path / "partial.pdf"

    with fitz.open() as pdf:
        first = pdf.new_page()
        first.insert_text((72, 72), "Readable page.")

        pdf.new_page()

        pdf.save(path)

    result = extract_document(path)

    assert result.page_count == 2
    assert result.extraction_status == "partial"
    assert any("Page 2" in warning for warning in result.warnings)


def test_sha256_matches_original_file(tmp_path):
    path = tmp_path / "fingerprint.txt"
    original = b"PolyShield provenance verification"
    path.write_bytes(original)

    result = extract_document(path)

    expected = hashlib.sha256(original).hexdigest()
    assert result.sha256 == expected


def test_load_text_backward_compatibility(tmp_path):
    path = tmp_path / "legacy.txt"
    path.write_text("Backward compatibility test.", encoding="utf-8")

    assert load_text(path) == "Backward compatibility test."
