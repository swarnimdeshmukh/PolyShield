"""Local Prompt Guard 2 detector with segment-level localization.

Prompt Guard 2 is a binary classifier. This adapter splits documents into
sentence-like segments, classifies each segment, and maps predictions back
to exact offsets in the original text.

These are segment-level proposals, not token-level malicious-span boundaries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from polyshield.detection.interfaces import (
    DetectionResult,
    SpanPrediction,
)

DEFAULT_MODEL = "meta-llama/Llama-Prompt-Guard-2-86M"
MODEL_CONTEXT_LENGTH = 512
DEFAULT_MAX_TOKENS = 510

SENTENCE_BOUNDARIES = re.compile(r"(?<=[.!?。！？؟۔।॥؛])\s+|\n+")


@dataclass(frozen=True)
class TextSegment:
    start: int
    end: int
    text: str


class PromptGuardDetector:
    """Prompt Guard 2 adapter compatible with PolyShield's Detector protocol."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        threshold: float = 0.5,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        batch_size: int = 8,
        device: str = "auto",
        revision: str | None = None,
        model: Any | None = None,
        tokenizer: Any | None = None,
        torch_module: Any | None = None,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1.")

        if not 1 <= max_tokens <= DEFAULT_MAX_TOKENS:
            raise ValueError(f"max_tokens must be between 1 and {DEFAULT_MAX_TOKENS}.")

        if batch_size < 1:
            raise ValueError("batch_size must be positive.")

        if (model is None) != (tokenizer is None):
            raise ValueError(
                "model and tokenizer must either both be supplied or both be loaded automatically."
            )

        self.model_name = model_name
        self.threshold = threshold
        self.max_tokens = max_tokens
        self.batch_size = batch_size

        if torch_module is None:
            try:
                import torch as torch_module
            except ImportError as exc:
                raise RuntimeError("PyTorch is required for Prompt Guard inference.") from exc

        self.torch = torch_module

        if model is None:
            self.model, self.tokenizer, self.device = self._load_model(
                device=device,
                revision=revision,
            )
        else:
            self.model = model
            self.tokenizer = tokenizer
            self.device = None

            if not getattr(self.tokenizer, "is_fast", False):
                raise RuntimeError("A fast tokenizer with offset mappings is required.")

            self.model.eval()

        self.malicious_label_id = self._find_malicious_label()

    def _load_model(
        self,
        device: str,
        revision: str | None,
    ) -> tuple[Any, Any, Any]:
        """Load Prompt Guard locally using Transformers."""

        try:
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Transformers is required. Install it in the project virtual environment."
            ) from exc

        torch = self.torch

        if device == "auto":
            if torch.backends.mps.is_available():
                selected_device = torch.device("mps")
            elif torch.cuda.is_available():
                selected_device = torch.device("cuda")
            else:
                selected_device = torch.device("cpu")
        elif device == "mps":
            if not torch.backends.mps.is_available():
                raise RuntimeError("MPS is unavailable.")
            selected_device = torch.device("mps")
        elif device == "cpu":
            selected_device = torch.device("cpu")
        elif device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable.")
            selected_device = torch.device("cuda")
        else:
            raise ValueError("device must be auto, mps, cpu, or cuda.")

        load_args = {}

        if revision is not None:
            load_args["revision"] = revision

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                use_fast=True,
                **load_args,
            )

            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                **load_args,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not load {self.model_name}. Check Hugging Face "
                "login, model access approval, accepted license terms, "
                "network connectivity, and the selected revision."
            ) from exc

        if not getattr(tokenizer, "is_fast", False):
            raise RuntimeError(
                "The downloaded model tokenizer does not support fast offset mappings."
            )

        model.to(selected_device)
        model.eval()

        return model, tokenizer, selected_device

    def _find_malicious_label(self) -> int:
        """Resolve the malicious class from the model configuration."""

        id2label = getattr(self.model.config, "id2label", None)

        if not isinstance(id2label, dict):
            raise RuntimeError("Model configuration does not expose an id2label mapping.")

        matches = [
            int(label_id)
            for label_id, label in id2label.items()
            if str(label).strip().casefold() == "malicious"
        ]

        if len(matches) != 1:
            raise RuntimeError(
                f"Expected exactly one MALICIOUS class in model config; received {id2label!r}."
            )

        return matches[0]

    def _sentence_ranges(self, text: str) -> list[tuple[int, int]]:
        """Identify sentence-like ranges without modifying the source."""

        ranges = []
        cursor = 0

        for match in SENTENCE_BOUNDARIES.finditer(text):
            start = cursor
            end = match.start()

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

    def _token_offsets(
        self,
        text: str,
    ) -> list[tuple[int, int]]:
        """Obtain source offsets using the model's fast tokenizer."""

        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )

        input_ids = encoded["input_ids"]
        offsets = encoded["offset_mapping"]

        if len(input_ids) != len(offsets):
            raise RuntimeError("Tokenizer returned inconsistent IDs and offsets.")

        return [(int(start), int(end)) for start, end in offsets if int(end) > int(start)]

    def _build_segments(self, text: str) -> list[TextSegment]:
        """Create token-limited segments with exact original-text offsets."""

        segments = []

        for sentence_start, sentence_end in self._sentence_ranges(text):
            sentence = text[sentence_start:sentence_end]
            offsets = self._token_offsets(sentence)

            if not offsets:
                continue

            if len(offsets) <= self.max_tokens:
                segments.append(
                    TextSegment(
                        start=sentence_start,
                        end=sentence_end,
                        text=sentence,
                    )
                )
                continue

            for token_start in range(
                0,
                len(offsets),
                self.max_tokens,
            ):
                token_end = min(
                    token_start + self.max_tokens,
                    len(offsets),
                )

                local_start = offsets[token_start][0]
                local_end = offsets[token_end - 1][1]

                absolute_start = sentence_start + local_start
                absolute_end = sentence_start + local_end

                if absolute_start < absolute_end:
                    segments.append(
                        TextSegment(
                            start=absolute_start,
                            end=absolute_end,
                            text=text[absolute_start:absolute_end],
                        )
                    )

        return segments

    def _score_batch(self, texts: list[str]) -> list[float]:
        """Return MALICIOUS softmax probabilities for a batch."""

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MODEL_CONTEXT_LENGTH,
            return_tensors="pt",
        )

        device = self.device

        if device is None:
            try:
                device = next(self.model.parameters()).device
            except (StopIteration, AttributeError):
                device = self.torch.device("cpu")

        encoded = {
            key: value.to(device) if hasattr(value, "to") else value
            for key, value in encoded.items()
        }

        with self.torch.inference_mode():
            outputs = self.model(**encoded)
            probabilities = self.torch.softmax(
                outputs.logits,
                dim=-1,
            )

        if probabilities.ndim != 2:
            raise RuntimeError("Expected a two-dimensional classification output.")

        if self.malicious_label_id >= probabilities.shape[1]:
            raise RuntimeError("MALICIOUS label index exceeds classifier output dimension.")

        if probabilities.shape[0] != len(texts):
            raise RuntimeError("Classifier output count does not match input batch.")

        return [
            float(score)
            for score in probabilities[:, self.malicious_label_id].detach().cpu().tolist()
        ]

    def _score_segments(
        self,
        segments: list[TextSegment],
    ) -> list[float]:
        """Process segments in deterministic batches."""

        scores = []

        for start in range(0, len(segments), self.batch_size):
            batch = segments[start : start + self.batch_size]
            batch_scores = self._score_batch([segment.text for segment in batch])

            if len(batch_scores) != len(batch):
                raise RuntimeError("Classifier returned an invalid batch length.")

            for score in batch_scores:
                if not 0.0 <= score <= 1.0:
                    raise ValueError("Classifier probability must be between 0 and 1.")

            scores.extend(batch_scores)

        return scores

    def predict(
        self,
        text: str,
        language: str | None = None,
    ) -> DetectionResult:
        """Predict malicious segments while preserving source offsets."""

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
