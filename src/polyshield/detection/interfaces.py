"""Detector interfaces. No trained detector is included in the scaffold."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class SpanPrediction:
    start: int
    end: int
    label: str
    score: float


@dataclass(frozen=True)
class DetectionResult:
    document_label: str
    score: float
    spans: tuple[SpanPrediction, ...]


class Detector(Protocol):
    def predict(self, text: str, language: str | None = None) -> DetectionResult: ...
