"""Local language identification using the fastText lid.176 model."""

import os
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LanguageIdentificationResult:
    """Language prediction and confidence information."""

    language: str
    confidence: float
    is_confident: bool
    status: str
    model_path: str


class LanguageIdentifier:
    """Identify languages with a locally stored fastText model."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        confidence_threshold: float = 0.60,
        minimum_characters: int = 20,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")

        if minimum_characters < 1:
            raise ValueError("minimum_characters must be at least 1")

        self.model_path = self._resolve_model_path(model_path)
        self.confidence_threshold = confidence_threshold
        self.minimum_characters = minimum_characters
        self._model = None

    @staticmethod
    def _resolve_model_path(
        model_path: str | Path | None,
    ) -> Path:
        """Resolve an explicit path or find the project-local model."""

        if model_path is not None:
            return Path(model_path).expanduser().resolve()

        # Allow users to configure a model stored elsewhere.
        configured_path = os.environ.get("POLYSHIELD_LANGUAGE_MODEL")
        if configured_path:
            return Path(configured_path).expanduser().resolve()

        relative_path = Path("models/language_id/lid.176.ftz")

        # First search from the current working directory. This supports
        # normal project execution even when the package is installed.
        for directory in (Path.cwd(), *Path.cwd().parents):
            candidate = directory / relative_path
            if candidate.is_file():
                return candidate.resolve()

        # Also support source-tree execution.
        module_path = Path(__file__).resolve()
        for directory in module_path.parents:
            candidate = directory / relative_path
            if candidate.is_file():
                return candidate.resolve()

        # Return the expected project-relative path so the error is useful.
        return (Path.cwd() / relative_path).resolve()

    def _load_model(self):
        """Load the model on first use."""

        if self._model is not None:
            return self._model

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"fastText language model not found: {self.model_path}. "
                "Download lid.176.ftz into models/language_id/, or set "
                "POLYSHIELD_LANGUAGE_MODEL to its location."
            )

        try:
            import fasttext
        except ImportError as exc:
            raise ImportError(
                "fasttext-wheel is required. Install it with "
                "'python -m pip install fasttext-wheel'."
            ) from exc

        self._model = fasttext.load_model(str(self.model_path))
        return self._model

    @staticmethod
    def _prepare_text(text: str) -> str:
        """Prepare temporary prediction input without modifying source text."""

        return re.sub(r"\s+", " ", text).strip()

    def identify(self, text: str) -> LanguageIdentificationResult:
        """Predict the most likely language for a text sample."""

        if not isinstance(text, str):
            raise TypeError("text must be a string")

        prepared_text = self._prepare_text(text)
        character_count = sum(1 for character in prepared_text if character.isalpha())

        if not prepared_text or character_count < self.minimum_characters:
            return LanguageIdentificationResult(
                language="unknown",
                confidence=0.0,
                is_confident=False,
                status="insufficient_text",
                model_path=str(self.model_path),
            )

        model = self._load_model()
        labels, probabilities = model.predict(prepared_text, k=1)

        if not labels or not probabilities:
            return LanguageIdentificationResult(
                language="unknown",
                confidence=0.0,
                is_confident=False,
                status="no_prediction",
                model_path=str(self.model_path),
            )

        language = labels[0].removeprefix("__label__")
        confidence = float(probabilities[0])
        is_confident = confidence >= self.confidence_threshold

        return LanguageIdentificationResult(
            language=language if is_confident else "unknown",
            confidence=confidence,
            is_confident=is_confident,
            status="ok" if is_confident else "low_confidence",
            model_path=str(self.model_path),
        )
