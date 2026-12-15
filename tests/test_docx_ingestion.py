"""Tests for PolyShield DOCX extraction and document-loader integration."""

from __future__ import annotations

import hashlib
import zipfile

import pytest

from polyshield.ingestion.document_loader import (
    SUPPORTED_EXTENSIONS,
    extract_document,
)

WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def make_minimal_docx(path):
    """Create a small valid DOCX package without external dependencies."""

    content_types = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels"
    ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml"
    ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/header1.xml"
    ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/>
</Types>
"""

    long_paragraph = (
        "PolyShield DOCX extraction test. "
        "This academic document describes computer security, "
        "prompt injection detection, retrieval augmented generation, "
        "evidence preservation, and document ingestion. "
    ) * 5

    escaped_text = long_paragraph.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    document_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="{WORD_NS}">
  <w:body>
    <w:p>
      <w:r>
        <w:t>{escaped_text}</w:t>
      </w:r>
    </w:p>

    <w:tbl>
      <w:tr>
        <w:tc>
          <w:p><w:r><w:t>Dataset</w:t></w:r></w:p>
        </w:tc>
        <w:tc>
          <w:p><w:r><w:t>Records</w:t></w:r></w:p>
        </w:tc>
      </w:tr>
      <w:tr>
        <w:tc>
          <w:p><w:r><w:t>English pilot</w:t></w:r></w:p>
        </w:tc>
        <w:tc>
          <w:p><w:r><w:t>98</w:t></w:r></w:p>
        </w:tc>
      </w:tr>
    </w:tbl>

    <w:p>
      <w:r>
        <w:t>Text after the table remains in document order.</w:t>
      </w:r>
    </w:p>

    <w:sectPr/>
  </w:body>
</w:document>
"""

    header_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<w:hdr xmlns:w="{WORD_NS}">
  <w:p>
    <w:r>
      <w:t>Document header text.</w:t>
    </w:r>
  </w:p>
</w:hdr>
"""

    relationships = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1"
    Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"
    Target="word/document.xml"/>
</Relationships>
"""

    with zipfile.ZipFile(
        path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
    ) as package:
        package.writestr(
            "[Content_Types].xml",
            content_types,
        )
        package.writestr(
            "_rels/.rels",
            relationships,
        )
        package.writestr(
            "word/document.xml",
            document_xml,
        )
        package.writestr(
            "word/header1.xml",
            header_xml,
        )


def test_docx_is_a_supported_extension():
    assert ".docx" in SUPPORTED_EXTENSIONS
    assert ".pdf" in SUPPORTED_EXTENSIONS
    assert ".txt" in SUPPORTED_EXTENSIONS
    assert ".md" in SUPPORTED_EXTENSIONS


def test_docx_extracts_paragraphs_tables_and_header(tmp_path):
    path = tmp_path / "sample.docx"
    make_minimal_docx(path)

    result = extract_document(
        path,
        chunk_size=300,
        chunk_overlap=30,
    )

    assert result.file_extension == ".docx"
    assert result.file_name == "sample.docx"
    assert result.extraction_status == "success"

    assert "PolyShield DOCX extraction test." in result.text
    assert "[Table]" in result.text
    assert "Dataset | Records" in result.text
    assert "English pilot | 98" in result.text
    assert "Document header text." in result.text

    assert (
        result.text.index("PolyShield DOCX extraction test.")
        < result.text.index("[Table]")
        < result.text.index("Text after the table")
    )

    assert result.page_count == 1
    assert result.page_texts == [result.text]
    assert result.character_count == len(result.text)
    assert result.word_count == len(result.text.split())


def test_docx_sha256_uses_original_file_bytes(tmp_path):
    path = tmp_path / "fingerprint.docx"
    make_minimal_docx(path)

    result = extract_document(path)

    expected = hashlib.sha256(path.read_bytes()).hexdigest()

    assert result.sha256 == expected


def test_docx_chunk_offsets_match_extracted_text(tmp_path):
    path = tmp_path / "chunked.docx"
    make_minimal_docx(path)

    result = extract_document(
        path,
        chunk_size=100,
        chunk_overlap=15,
    )

    assert result.chunk_analysis_status == "success"
    assert len(result.chunks) > 1

    for chunk in result.chunks:
        assert result.text[chunk.start : chunk.end] == chunk.text


def test_corrupt_docx_is_rejected(tmp_path):
    path = tmp_path / "corrupt.docx"
    path.write_bytes(b"This is not a valid DOCX ZIP package.")

    with pytest.raises(ValueError):
        extract_document(path)


def test_legacy_doc_extension_remains_unsupported(tmp_path):
    path = tmp_path / "legacy.doc"
    path.write_bytes(b"Legacy Word binary file.")

    with pytest.raises(
        ValueError,
        match="Unsupported file extension",
    ):
        extract_document(path)


def test_empty_docx_is_reported_as_empty(tmp_path):
    path = tmp_path / "empty.docx"

    content_types = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels"
    ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml"
    ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>
"""

    document_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="{WORD_NS}">
  <w:body>
    <w:sectPr/>
  </w:body>
</w:document>
"""

    with zipfile.ZipFile(path, "w") as package:
        package.writestr(
            "[Content_Types].xml",
            content_types,
        )
        package.writestr(
            "word/document.xml",
            document_xml,
        )

    result = extract_document(path)

    assert result.extraction_status == "empty"
    assert result.text == ""
    assert result.chunks == []
    assert result.chunk_analysis_status == "not_applicable"
