import pytest

from polyshield.language import LanguageIdentifier, ScriptDetector


class FakeFastTextModel:
    """Small fake model for deterministic unit tests."""

    def __init__(self, label="__label__en", confidence=0.95):
        self.label = label
        self.confidence = confidence
        self.received_text = None

    def predict(self, text, k=1):
        self.received_text = text
        return ([self.label], [self.confidence])


def test_detects_latin_script():
    result = ScriptDetector().detect("Hello world")

    assert result.primary_script == "Latin"
    assert result.scripts == ("Latin",)
    assert result.mixed_script is False


def test_detects_devanagari_script():
    result = ScriptDetector().detect("नमस्ते दुनिया")

    assert result.primary_script == "Devanagari"
    assert "Devanagari" in result.scripts


def test_detects_arabic_script():
    result = ScriptDetector().detect("مرحبا بالعالم")

    assert result.primary_script == "Arabic"


def test_detects_cyrillic_script():
    result = ScriptDetector().detect("Привет мир")

    assert result.primary_script == "Cyrillic"


def test_detects_han_script():
    result = ScriptDetector().detect("中文测试")

    assert result.primary_script == "Han"


def test_detects_bengali_script():
    result = ScriptDetector().detect("বাংলা ভাষা")

    assert result.primary_script == "Bengali"


def test_detects_mixed_latin_and_devanagari():
    result = ScriptDetector().detect("Hello नमस्ते")

    assert result.mixed_script is True
    assert set(result.scripts) == {"Latin", "Devanagari"}


def test_ignores_numbers_punctuation_and_whitespace():
    result = ScriptDetector().detect("123 !!! 456")

    assert result.primary_script == "Unknown"
    assert result.scripts == ()
    assert result.total_script_characters == 0


def test_empty_text_returns_unknown():
    result = ScriptDetector().detect("")

    assert result.primary_script == "Unknown"
    assert result.mixed_script is False


def test_script_detector_rejects_non_string():
    with pytest.raises(TypeError):
        ScriptDetector().detect(None)


def test_language_identifier_returns_insufficient_text():
    identifier = LanguageIdentifier(minimum_characters=20)

    result = identifier.identify("Hello")

    assert result.language == "unknown"
    assert result.status == "insufficient_text"
    assert result.is_confident is False


def test_language_identifier_uses_model_prediction():
    identifier = LanguageIdentifier(minimum_characters=5)
    fake_model = FakeFastTextModel("__label__en", 0.95)
    identifier._model = fake_model

    result = identifier.identify("This is a sufficiently long English sentence.")

    assert result.language == "en"
    assert result.confidence == pytest.approx(0.95)
    assert result.is_confident is True
    assert result.status == "ok"


def test_low_confidence_prediction_returns_unknown():
    identifier = LanguageIdentifier(
        confidence_threshold=0.80,
        minimum_characters=5,
    )
    identifier._model = FakeFastTextModel("__label__fr", 0.65)

    result = identifier.identify("Ceci est une phrase suffisamment longue.")

    assert result.language == "unknown"
    assert result.confidence == pytest.approx(0.65)
    assert result.is_confident is False
    assert result.status == "low_confidence"


def test_language_identifier_collapses_whitespace_for_prediction():
    identifier = LanguageIdentifier(minimum_characters=5)
    fake_model = FakeFastTextModel()
    identifier._model = fake_model

    identifier.identify("This is a\nsentence with   spaces.")

    assert "\n" not in fake_model.received_text
    assert "  " not in fake_model.received_text


def test_language_identifier_rejects_non_string():
    identifier = LanguageIdentifier()

    with pytest.raises(TypeError):
        identifier.identify(None)


def test_invalid_confidence_threshold_is_rejected():
    with pytest.raises(ValueError):
        LanguageIdentifier(confidence_threshold=1.5)


def test_missing_model_file_raises_clear_error(tmp_path):
    identifier = LanguageIdentifier(
        model_path=tmp_path / "missing.ftz",
        minimum_characters=5,
    )

    with pytest.raises(FileNotFoundError):
        identifier.identify("This sentence has enough characters.")
