"""PolyShield's in-house character n-gram span detector.

This model uses character TF-IDF features and Logistic Regression.
It does not use pretrained prompt-injection detector weights or APIs.

The training caller must supply:
- positive_texts: malicious instruction spans
- negative_texts: benign text spans

Predicted offsets refer to the original input text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


@dataclass(frozen=True)
class SpanPrediction:
    """One predicted malicious span in the original document."""

    start: int
    end: int
    text: str
    score: float


class CharacterNgramSpanDetector:
    """Multilingual character n-gram classifier with span proposals."""

    MODEL_VERSION = "0.1.0"

    def __init__(
        self,
        ngram_range: tuple[int, int] = (2, 5),
        max_features: int = 200_000,
        regularization: float = 2.0,
        max_iter: int = 1000,
        random_state: int = 42,
    ) -> None:
        if ngram_range[0] < 1 or ngram_range[1] < ngram_range[0]:
            raise ValueError("Invalid character n-gram range.")

        if max_features < 1:
            raise ValueError("max_features must be positive.")

        if regularization <= 0:
            raise ValueError("regularization must be positive.")

        self.ngram_range = ngram_range
        self.max_features = max_features
        self.regularization = regularization
        self.max_iter = max_iter
        self.random_state = random_state

        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=ngram_range,
            lowercase=False,
            strip_accents=None,
            sublinear_tf=True,
            max_features=max_features,
            min_df=1,
            dtype=np.float32,
        )

        self.classifier = LogisticRegression(
            C=regularization,
            class_weight="balanced",
            max_iter=max_iter,
            random_state=random_state,
            solver="lbfgs",
        )

        self.candidate_token_lengths: tuple[int, ...] = ()
        self.positive_training_examples = 0
        self.negative_training_examples = 0
        self.is_fitted = False

    @staticmethod
    def _clean_texts(texts: Iterable[str]) -> list[str]:
        cleaned = []

        for text in texts:
            if not isinstance(text, str):
                continue

            value = text.strip()
            if value:
                cleaned.append(value)

        return cleaned

    @staticmethod
    def _token_lengths(texts: Sequence[str]) -> list[int]:
        lengths = []

        for text in texts:
            count = len(re.findall(r"\S+", text))
            if count > 0:
                lengths.append(count)

        return lengths

    @staticmethod
    def _select_candidate_lengths(
        positive_texts: Sequence[str],
    ) -> tuple[int, ...]:
        lengths = CharacterNgramSpanDetector._token_lengths(positive_texts)

        if not lengths:
            raise ValueError("Unable to derive candidate lengths from positive examples.")

        quantiles = np.quantile(
            lengths,
            [0.10, 0.25, 0.50, 0.75, 0.90],
        )

        selected = set()

        for value in quantiles:
            center = max(1, int(round(float(value))))
            selected.update(
                {
                    max(1, center - 1),
                    center,
                    center + 1,
                }
            )

        return tuple(sorted(selected))

    def fit(
        self,
        positive_texts: Iterable[str],
        negative_texts: Iterable[str],
    ) -> CharacterNgramSpanDetector:
        """Train using explicitly labelled malicious and benign spans.

        Negative examples must not overlap malicious instructions.
        Keep related template variants in the same dataset split.
        """

        positives = self._clean_texts(positive_texts)
        negatives = self._clean_texts(negative_texts)

        if len(positives) < 2:
            raise ValueError("At least two positive training examples are required.")

        if len(negatives) < 2:
            raise ValueError("At least two negative training examples are required.")

        texts = positives + negatives
        labels = np.concatenate(
            [
                np.ones(len(positives), dtype=np.int32),
                np.zeros(len(negatives), dtype=np.int32),
            ]
        )

        self.vectorizer.fit(texts)
        features = self.vectorizer.transform(texts)

        self.classifier.fit(features, labels)

        self.candidate_token_lengths = self._select_candidate_lengths(positives)

        self.positive_training_examples = len(positives)
        self.negative_training_examples = len(negatives)
        self.is_fitted = True

        return self

    def _candidate_windows(
        self,
        text: str,
    ) -> list[tuple[int, int]]:
        """Generate word-boundary candidate spans."""

        tokens = list(re.finditer(r"\S+", text))

        if not tokens:
            return []

        candidates = set()

        for token_count in self.candidate_token_lengths:
            if token_count > len(tokens):
                continue

            for start_index in range(
                0,
                len(tokens) - token_count + 1,
            ):
                end_index = start_index + token_count - 1

                start = tokens[start_index].start()
                end = tokens[end_index].end()

                if end > start:
                    candidates.add((start, end))

        return sorted(candidates)

    @staticmethod
    def _overlap_fraction(
        first: tuple[int, int],
        second: tuple[int, int],
    ) -> float:
        intersection = max(
            0,
            min(first[1], second[1]) - max(first[0], second[0]),
        )

        shorter = min(
            first[1] - first[0],
            second[1] - second[0],
        )

        if shorter <= 0:
            return 0.0

        return intersection / shorter

    def predict_spans(
        self,
        text: str,
        threshold: float = 0.50,
        max_spans: int = 20,
        overlap_threshold: float = 0.60,
    ) -> list[SpanPrediction]:
        """Predict malicious spans and return original-text offsets.

        Candidate boundaries are whitespace-token boundaries. This is a
        proposal mechanism, not a guarantee of exact gold-span boundaries.
        """

        if not self.is_fitted:
            raise RuntimeError("Detector has not been trained. Call fit() first.")

        if not isinstance(text, str):
            raise TypeError("text must be a string.")

        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1.")

        if max_spans < 1:
            raise ValueError("max_spans must be positive.")

        if not 0.0 <= overlap_threshold <= 1.0:
            raise ValueError("overlap_threshold must be between 0 and 1.")

        candidates = self._candidate_windows(text)

        if not candidates:
            return []

        candidate_texts = [text[start:end] for start, end in candidates]

        features = self.vectorizer.transform(candidate_texts)
        probabilities = self.classifier.predict_proba(features)

        positive_class_index = list(self.classifier.classes_).index(1)

        scores = probabilities[:, positive_class_index]

        ranked = sorted(
            zip(candidates, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        selected: list[SpanPrediction] = []

        for (start, end), score in ranked:
            score = float(score)

            if score < threshold:
                break

            candidate = (start, end)

            overlaps_existing = any(
                self._overlap_fraction(
                    candidate,
                    (prediction.start, prediction.end),
                )
                >= overlap_threshold
                for prediction in selected
            )

            if overlaps_existing:
                continue

            selected.append(
                SpanPrediction(
                    start=start,
                    end=end,
                    text=text[start:end],
                    score=score,
                )
            )

            if len(selected) >= max_spans:
                break

        return sorted(selected, key=lambda prediction: prediction.start)

    def save(self, path: str | Path) -> Path:
        """Save the complete detector for reproducible inference."""

        if not self.is_fitted:
            raise RuntimeError("Cannot save an untrained detector.")

        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(self, output_path)
        return output_path

    @classmethod
    def load(
        cls,
        path: str | Path,
    ) -> CharacterNgramSpanDetector:
        """Load a previously saved PolyShield detector."""

        model_path = Path(path)

        if not model_path.is_file():
            raise FileNotFoundError(model_path)

        detector = joblib.load(model_path)

        if not isinstance(detector, cls):
            raise TypeError("Saved file is not a CharacterNgramSpanDetector.")

        if not detector.is_fitted:
            raise ValueError("Saved detector is not fitted.")

        return detector

    def get_metadata(self) -> dict:
        """Return model configuration and training counts."""

        return {
            "model_name": "PolyShield Character N-gram Span Detector",
            "model_version": self.MODEL_VERSION,
            "architecture": ("Character TF-IDF + Logistic Regression"),
            "pretrained_detector": False,
            "external_inference_api": False,
            "ngram_range": list(self.ngram_range),
            "max_features": self.max_features,
            "regularization": self.regularization,
            "max_iter": self.max_iter,
            "positive_training_examples": (self.positive_training_examples),
            "negative_training_examples": (self.negative_training_examples),
            "candidate_token_lengths": list(self.candidate_token_lengths),
            "is_fitted": self.is_fitted,
        }
