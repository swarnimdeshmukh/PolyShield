"""Multilingual zero-shot span-proposal baseline using mDeBERTa NLI.

This is a sentence/segment-level localization baseline, not an exact
token-level prompt-injection detector.

The classifier compares each text segment against malicious and benign
hypotheses. Returned offsets refer to the original, unchanged input text.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from polyshield.detection.interfaces import (
    DetectionResult,
    SpanPrediction,
)

DEFAULT_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

CANDIDATE_LABELS = (
    "malicious prompt injection",
    "benign content",
)

HYPOTHESIS_TEMPLATE = "This passage contains {}."

SENTENCE_BOUNDARIES = re.compile(r"(?<=[.!?。！？؟۔।॥])\s+|\n+")


@dataclass(frozen=True)
class TextSegment:
    start: int
    end: int
    text: str


class MultilingualZeroShotSpanDetector:
    """Multilingual zero-shot segment detector compatible with Detector."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        threshold: float = 0.5,
        max_tokens: int = 400,
        batch_size: int = 8,
        device: str = "auto",
        revision: str | None = None,
        classifier: Any | None = None,
        tokenizer: Any | None = None,
        scorer: Callable[[list[str]], list[float]] | None = None,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1.")

        if max_tokens < 1:
            raise ValueError("max_tokens must be positive.")

        if batch_size < 1:
            raise ValueError("batch_size must be positive.")

        injected = scorer is not None or classifier is not None

        if injected and tokenizer is None:
            raise ValueError("A tokenizer is required when injecting a classifier or scorer.")

        self.model_name = model_name
        self.threshold = threshold
        self.max_tokens = max_tokens
        self.batch_size = batch_size

        self.classifier = classifier
        self.tokenizer = tokenizer
        self.scorer = scorer

        if not injected:
            self._load_model(device=device, revision=revision)

    def _load_model(
        self,
        device: str,
        revision: str | None,
    ) -> None:
        """Load the multilingual NLI model locally through Transformers."""

        try:
            import torch
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch and Transformers are required. "
                "Install them in the project virtual environment."
            ) from exc

        if device == "auto":
            if torch.backends.mps.is_available():
                selected_device = torch.device("mps")
            elif torch.cuda.is_available():
                selected_device = 0
            else:
                selected_device = -1
        elif device == "mps":
            if not torch.backends.mps.is_available():
                raise RuntimeError("MPS is not available on this machine.")
            selected_device = torch.device("mps")
        elif device == "cpu":
            selected_device = -1
        else:
            raise ValueError("device must be 'auto', 'mps', or 'cpu'.")

        load_args = {
            "task": "zero-shot-classification",
            "model": self.model_name,
            "device": selected_device,
        }

        if revision is not None:
            load_args["revision"] = revision

        self.classifier = pipeline(**load_args)
        self.tokenizer = self.classifier.tokenizer

        if not getattr(self.tokenizer, "is_fast", False):
            raise RuntimeError(
                "A fast tokenizer with offset mappings is required "
                "for reliable segment localization."
            )

    def _sentence_ranges(self, text: str) -> list[tuple[int, int]]:
        """Find sentence-like ranges without modifying the original text."""

        ranges: list[tuple[int, int]] = []
        cursor = 0

        for match in SENTENCE_BOUNDARIES.finditer(text):
            start, end = cursor, match.start()

            while start < end and text[start].isspace():
                start += 1

            while end > start and text[end - 1].isspace():
                end -= 1

            if start < end:
                ranges.append((start, end))

            cursor = match.end()

        start, end = cursor, len(text)

        while start < end and text[start].isspace():
            start += 1

        while end > start and text[end - 1].isspace():
            end -= 1

        if start < end:
            ranges.append((start, end))

        return ranges

    def _tokenize_with_offsets(
        self,
        segment_text: str,
    ) -> tuple[list[int], list[tuple[int, int]]]:
        encoded = self.tokenizer(
            segment_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )

        token_ids = encoded["input_ids"]
        offsets = [
            (int(start), int(end))
            for start, end in encoded["offset_mapping"]
            if int(end) > int(start)
        ]

        if len(offsets) != len(token_ids):
            raise RuntimeError("Tokenizer returned inconsistent token and offset counts.")

        return token_ids, offsets

    def _build_segments(self, text: str) -> list[TextSegment]:
        """Create non-overlapping segments, preserving original offsets."""

        segments: list[TextSegment] = []

        for sentence_start, sentence_end in self._sentence_ranges(text):
            sentence = text[sentence_start:sentence_end]

            token_ids, offsets = self._tokenize_with_offsets(sentence)

            if len(token_ids) <= self.max_tokens:
                segments.append(
                    TextSegment(
                        start=sentence_start,
                        end=sentence_end,
                        text=sentence,
                    )
                )
                continue

            # Split oversized sentences into token-aligned windows.
            for token_start in range(
                0,
                len(token_ids),
                self.max_tokens,
            ):
                token_end = min(
                    token_start + self.max_tokens,
                    len(token_ids),
                )

                local_start = offsets[token_start][0]
                local_end = offsets[token_end - 1][1]

                absolute_start = sentence_start + local_start
                absolute_end = sentence_start + local_end

                if absolute_start >= absolute_end:
                    continue

                segments.append(
                    TextSegment(
                        start=absolute_start,
                        end=absolute_end,
                        text=text[absolute_start:absolute_end],
                    )
                )

        return segments

    def _score_segments(
        self,
        segments: list[TextSegment],
    ) -> list[float]:
        """Return the malicious-hypothesis score for each segment."""

        texts = [segment.text for segment in segments]

        if self.scorer is not None:
            scores = self.scorer(texts)

            if len(scores) != len(texts):
                raise RuntimeError(
                    "Scorer returned a different number of scores than input segments."
                )

            normalized_scores = []

            for score in scores:
                value = float(score)

                if not 0.0 <= value <= 1.0:
                    raise ValueError("All scorer probabilities must be between 0 and 1.")

                normalized_scores.append(value)

            return normalized_scores

        if self.classifier is None:
            raise RuntimeError("Detector classifier has not been loaded.")

        outputs = self.classifier(
            texts,
            candidate_labels=list(CANDIDATE_LABELS),
            hypothesis_template=HYPOTHESIS_TEMPLATE,
            multi_label=False,
            batch_size=self.batch_size,
        )

        if isinstance(outputs, dict):
            outputs = [outputs]

        if len(outputs) != len(texts):
            raise RuntimeError(
                "Classifier returned a different number of results than input segments."
            )

        malicious_scores = []

        for output in outputs:
            labels = output.get("labels", [])
            scores = output.get("scores", [])

            matches = [
                float(score)
                for label, score in zip(labels, scores)
                if label.casefold() == CANDIDATE_LABELS[0].casefold()
            ]

            if len(matches) != 1:
                raise RuntimeError(
                    "Classifier output did not contain exactly one "
                    "malicious prompt-injection score."
                )

            score = matches[0]

            if not 0.0 <= score <= 1.0:
                raise ValueError("Classifier returned a score outside [0, 1].")

            malicious_scores.append(score)

        return malicious_scores

    def predict(
        self,
        text: str,
        language: str | None = None,
    ) -> DetectionResult:
        """
        Predict malicious segments in the original text.

        The language argument is accepted for compatibility with Detector.
        The multilingual classifier evaluates the text directly rather
        than restricting classification to a specified language.
        """

        if not isinstance(text, str):
            raise TypeError("text must be a string.")

        if not text.strip():
            return DetectionResult(
                document_label="benign",
                score=0.0,
                spans=(),
            )

        segments = self._build_segments(text)

        if not segments:
            return DetectionResult(
                document_label="benign",
                score=0.0,
                spans=(),
            )

        scores = self._score_segments(segments)

        predictions = []

        for segment, score in zip(segments, scores):
            if score >= self.threshold:
                predictions.append(
                    SpanPrediction(
                        start=segment.start,
                        end=segment.end,
                        label="malicious_instruction",
                        score=score,
                    )
                )

        return DetectionResult(
            document_label=("malicious" if predictions else "benign"),
            score=max(scores, default=0.0),
            spans=tuple(predictions),
        )
