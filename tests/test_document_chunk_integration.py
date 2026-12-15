import pytest

from polyshield.ingestion.document_loader import extract_document


def test_document_contains_chunk_analysis(tmp_path):
    path = tmp_path / "english.txt"
    path.write_text(
        "This document describes computer security and artificial intelligence. " * 20,
        encoding="utf-8",
    )

    result = extract_document(path, chunk_size=100, chunk_overlap=20)

    assert result.chunk_analysis_status == "success"
    assert len(result.chunks) > 1
    assert result.chunks[0].start == 0


def test_chunk_offsets_match_original_document(tmp_path):
    text = "Computer security and artificial intelligence. " * 20
    path = tmp_path / "english.txt"
    path.write_text(text, encoding="utf-8")

    result = extract_document(path, chunk_size=100, chunk_overlap=20)

    for chunk in result.chunks:
        assert result.text[chunk.start : chunk.end] == chunk.text


def test_document_text_is_preserved(tmp_path):
    text = "Original   text.\n\nनमस्ते दुनिया."
    path = tmp_path / "mixed.txt"
    path.write_text(text, encoding="utf-8")

    result = extract_document(path)

    assert result.text == text
    assert result.character_count == len(text)


def test_chunk_analysis_has_language_and_script_metadata(tmp_path):
    path = tmp_path / "english.txt"
    path.write_text(
        "This document explains computer security and technology. " * 10,
        encoding="utf-8",
    )

    result = extract_document(path, chunk_size=100, chunk_overlap=10)

    for chunk in result.chunks:
        assert chunk.language_status in {
            "ok",
            "low_confidence",
            "insufficient_text",
        }
        assert chunk.primary_script != "Unknown"


def test_empty_document_has_no_chunks(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("", encoding="utf-8")

    result = extract_document(path)

    assert result.extraction_status == "empty"
    assert result.chunks == []
    assert result.chunk_analysis_status == "not_applicable"


def test_invalid_chunk_size_is_rejected(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("Some text.", encoding="utf-8")

    with pytest.raises(ValueError):
        extract_document(path, chunk_size=0)


def test_invalid_chunk_overlap_is_rejected(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("Some text.", encoding="utf-8")

    with pytest.raises(ValueError):
        extract_document(path, chunk_size=10, chunk_overlap=10)


def test_original_extraction_status_is_independent_of_language(tmp_path):
    path = tmp_path / "english.txt"
    path.write_text("This is a valid document.", encoding="utf-8")

    result = extract_document(path)

    assert result.extraction_status == "success"
    assert result.language_analysis_status in {
        "analyzed",
        "insufficient_text",
        "analysis_error",
    }
