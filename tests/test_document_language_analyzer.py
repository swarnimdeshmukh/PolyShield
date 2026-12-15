import pytest

from polyshield.language import (
    DocumentLanguageAnalyzer,
    LanguageIdentificationResult,
)


class FakeLanguageIdentifier:
    def __init__(
        self,
        language="en",
        confidence=0.95,
        status="ok",
        is_confident=True,
    ):
        self.result = LanguageIdentificationResult(
            language=language,
            confidence=confidence,
            is_confident=is_confident,
            status=status,
            model_path="fake-model.ftz",
        )

    def identify(self, text):
        return self.result


def test_analyzes_english_document():
    analyzer = DocumentLanguageAnalyzer(language_identifier=FakeLanguageIdentifier())

    result = analyzer.analyze(
        "This document describes computer security and information technology."
    )

    assert result.language.language == "en"
    assert result.script.primary_script == "Latin"
    assert result.analysis_status == "analyzed"
    assert result.alphabetic_character_count > 0


def test_analyzes_devanagari_script():
    analyzer = DocumentLanguageAnalyzer(language_identifier=FakeLanguageIdentifier(language="hi"))

    result = analyzer.analyze("यह दस्तावेज़ कंप्यूटर सुरक्षा के बारे में जानकारी देता है।")

    assert result.language.language == "hi"
    assert result.script.primary_script == "Devanagari"
    assert result.analysis_status == "analyzed"


def test_detects_mixed_scripts():
    analyzer = DocumentLanguageAnalyzer(language_identifier=FakeLanguageIdentifier())

    result = analyzer.analyze("Security सुरक्षा information")

    assert result.script.mixed_script is True
    assert set(result.script.scripts) == {
        "Latin",
        "Devanagari",
    }


def test_short_document_is_flagged():
    analyzer = DocumentLanguageAnalyzer(
        language_identifier=FakeLanguageIdentifier(
            language="unknown",
            confidence=0.0,
            status="insufficient_text",
            is_confident=False,
        )
    )

    result = analyzer.analyze("Hello")

    assert result.analysis_status == "insufficient_text"
    assert result.language.language == "unknown"


def test_uncertain_language_is_flagged():
    analyzer = DocumentLanguageAnalyzer(
        language_identifier=FakeLanguageIdentifier(
            language="unknown",
            confidence=0.45,
            status="low_confidence",
            is_confident=False,
        )
    )

    result = analyzer.analyze("A sufficiently long example document for language analysis.")

    assert result.analysis_status == "language_uncertain"
    assert result.language.confidence == pytest.approx(0.45)


def test_empty_text_is_handled():
    analyzer = DocumentLanguageAnalyzer()

    result = analyzer.analyze("")

    assert result.analysis_status == "no_alphabetic_content"
    assert result.alphabetic_character_count == 0
    assert result.script.primary_script == "Unknown"


def test_non_string_input_is_rejected():
    analyzer = DocumentLanguageAnalyzer()

    with pytest.raises(TypeError):
        analyzer.analyze(None)
