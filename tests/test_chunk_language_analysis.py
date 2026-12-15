import pytest

from polyshield.ingestion.chunking import (
    analyze_text_chunks,
    chunk_text,
    chunk_text_with_offsets,
)
from polyshield.language import LanguageIdentificationResult


class FakeAnalyzer:
    """Deterministic analyzer for chunking unit tests."""

    def __init__(self):
        self.calls = []

    def analyze(self, text):
        self.calls.append(text)

        language = "hi" if any("\u0900" <= char <= "\u097f" for char in text) else "en"

        script = "Devanagari" if language == "hi" else "Latin"

        return type(
            "FakeAnalysis",
            (),
            {
                "language": LanguageIdentificationResult(
                    language=language,
                    confidence=0.95,
                    is_confident=True,
                    status="ok",
                    model_path="fake-model",
                ),
                "script": type(
                    "FakeScript",
                    (),
                    {
                        "primary_script": script,
                        "scripts": (script,),
                        "character_counts": {script: len(text)},
                        "mixed_script": False,
                    },
                )(),
                "alphabetic_character_count": len(text),
                "analysis_status": "analyzed",
            },
        )()


def test_chunks_preserve_exact_source_offsets():
    text = "abcdefghijklmnopqrst"

    chunks = chunk_text_with_offsets(
        text,
        chunk_size=8,
        overlap=2,
    )

    assert chunks[0].start == 0
    assert chunks[0].end == 8
    assert chunks[0].text == text[0:8]

    for chunk in chunks:
        assert chunk.text == text[chunk.start : chunk.end]


def test_chunk_ids_are_sequential():
    chunks = chunk_text_with_offsets(
        "abcdefghijklmnopqrstuvwxyz",
        chunk_size=10,
        overlap=2,
    )

    assert [chunk.chunk_id for chunk in chunks] == list(range(len(chunks)))


def test_overlap_is_preserved():
    chunks = chunk_text_with_offsets(
        "abcdefghijklmnopqrst",
        chunk_size=8,
        overlap=2,
    )

    assert chunks[0].text[-2:] == chunks[1].text[:2]


def test_backward_compatible_chunk_text():
    text = "abcdefghijklmnopqrstuvwxyz"

    old_result = chunk_text(
        text,
        chunk_size=10,
        overlap=2,
    )

    new_result = [
        chunk.text
        for chunk in chunk_text_with_offsets(
            text,
            chunk_size=10,
            overlap=2,
        )
    ]

    assert old_result == new_result


def test_empty_text_returns_no_chunks():
    assert chunk_text_with_offsets("") == []
    assert chunk_text("") == []
    assert analyze_text_chunks("") == []


def test_invalid_chunk_size_is_rejected():
    with pytest.raises(ValueError):
        chunk_text_with_offsets("hello", chunk_size=0)


def test_invalid_overlap_is_rejected():
    with pytest.raises(ValueError):
        chunk_text_with_offsets(
            "hello",
            chunk_size=5,
            overlap=5,
        )


def test_non_string_input_is_rejected():
    with pytest.raises(TypeError):
        chunk_text_with_offsets(None)


def test_analyzes_each_chunk():
    text = "English text. " * 10
    fake_analyzer = FakeAnalyzer()

    results = analyze_text_chunks(
        text,
        chunk_size=40,
        overlap=5,
        analyzer=fake_analyzer,
    )

    assert len(results) > 1
    assert len(fake_analyzer.calls) == len(results)

    for result in results:
        assert result.language_code == "en"
        assert result.primary_script == "Latin"
        assert result.analysis_status == "analyzed"


def test_detects_language_changes_between_chunks():
    english = "English security information. " * 4
    hindi = "यह हिंदी सुरक्षा जानकारी है। " * 4
    text = english + hindi

    fake_analyzer = FakeAnalyzer()

    results = analyze_text_chunks(
        text,
        chunk_size=len(english),
        overlap=0,
        analyzer=fake_analyzer,
    )

    assert results[0].language_code == "en"
    assert results[1].language_code == "hi"


def test_chunk_offsets_reference_original_text():
    text = "English content. " * 20

    results = analyze_text_chunks(
        text,
        chunk_size=50,
        overlap=10,
        analyzer=FakeAnalyzer(),
    )

    for result in results:
        chunk = result.chunk

        assert text[chunk.start : chunk.end] == chunk.text


def test_original_document_is_not_modified():
    text = "English   text.\n\nनमस्ते"

    original = text

    analyze_text_chunks(
        text,
        chunk_size=10,
        overlap=2,
        analyzer=FakeAnalyzer(),
    )

    assert text == original
