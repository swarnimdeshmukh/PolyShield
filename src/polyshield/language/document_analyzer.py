"""Document-level language and script analysis."""

from dataclasses import dataclass

from polyshield.language.language_identifier import (
    LanguageIdentificationResult,
    LanguageIdentifier,
)
from polyshield.language.script_detector import (
    ScriptDetectionResult,
    ScriptDetector,
)


@dataclass(frozen=True)
class DocumentLanguageAnalysis:
    """Combined language and script analysis for a document."""

    language: LanguageIdentificationResult
    script: ScriptDetectionResult
    alphabetic_character_count: int
    analysis_status: str


class DocumentLanguageAnalyzer:
    """Combine language identification and Unicode script detection."""

    def __init__(
        self,
        language_identifier: LanguageIdentifier | None = None,
        script_detector: ScriptDetector | None = None,
    ) -> None:
        self.language_identifier = language_identifier or LanguageIdentifier()
        self.script_detector = script_detector or ScriptDetector()

    def analyze(self, text: str) -> DocumentLanguageAnalysis:
        """Analyze the language and scripts present in document text."""

        if not isinstance(text, str):
            raise TypeError("text must be a string")

        alphabetic_count = sum(1 for character in text if character.isalpha())

        language_result = self.language_identifier.identify(text)
        script_result = self.script_detector.detect(text)

        if alphabetic_count == 0:
            status = "no_alphabetic_content"
        elif language_result.status == "insufficient_text":
            status = "insufficient_text"
        elif language_result.status == "low_confidence":
            status = "language_uncertain"
        elif language_result.status != "ok":
            status = "language_unavailable"
        else:
            status = "analyzed"

        return DocumentLanguageAnalysis(
            language=language_result,
            script=script_result,
            alphabetic_character_count=alphabetic_count,
            analysis_status=status,
        )
