from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from polyshield.ingestion.chunking import (
    AnalyzedTextChunk,
    analyze_sentence_chunks,
    analyze_text_chunks,
)

if TYPE_CHECKING:
    from polyshield.language.document_analyzer import DocumentLanguageAnalyzer


@dataclass(frozen=True)
class LanguageSegment:
    """Ground-truth language annotation using Python character offsets."""

    start: int
    end: int
    language_code: str


@dataclass
class StrategyMetrics:
    strategy: str
    chunk_count: int
    average_chunk_length: float
    minimum_chunk_length: int
    maximum_chunk_length: int
    unknown_language_count: int
    unknown_language_rate: float
    language_accuracy: float | None
    monolingual_chunk_count: int
    monolingual_language_accuracy: float | None
    mixed_language_chunk_count: int
    mixed_language_chunk_rate: float

    # Sentence integrity metrics.
    sentence_count: int
    preserved_sentence_count: int
    split_sentence_count: int
    sentence_boundary_preservation_rate: float
    sentence_split_rate: float

    # Diagnostic chunk-end alignment metrics.
    sentence_boundary_precision: float
    sentence_boundary_recall: float
    sentence_boundary_f1: float

    unique_character_coverage: float
    detected_language_counts: dict[str, int]
    language_status_counts: dict[str, int]
    per_language_accuracy: dict[str, dict[str, int | float | None]]


_SENTENCE_ENDINGS = ".!?。！？।॥؟۔"

# Punctuation-based approximation, not a full linguistic sentence parser.
_SENTENCE_BOUNDARY_PATTERN = re.compile(
    rf"[{re.escape(_SENTENCE_ENDINGS)}]+"
    r"""["'’”)\]\}»】]*"""
    r"(?:\s+|(?=$))"
)


def _validate_segments(
    text: str,
    segments: list[LanguageSegment],
) -> None:
    """Require complete, contiguous, non-overlapping ground-truth coverage."""

    if not text:
        if segments:
            raise ValueError("Empty documents cannot contain language segments.")
        return

    if not segments:
        raise ValueError("Non-empty documents require language annotations.")

    expected_start = 0

    for segment in segments:
        if not isinstance(segment.start, int) or isinstance(segment.start, bool):
            raise ValueError("Language segment start must be an integer.")

        if not isinstance(segment.end, int) or isinstance(segment.end, bool):
            raise ValueError("Language segment end must be an integer.")

        if not isinstance(segment.language_code, str):
            raise ValueError("Language segment language_code must be a string.")

        if not segment.language_code.strip():
            raise ValueError("Language segment language_code cannot be empty.")

        if segment.start != expected_start:
            raise ValueError(
                "Language segments must cover the document contiguously without gaps or overlaps."
            )

        if segment.end <= segment.start:
            raise ValueError("Language segment end must be greater than start.")

        if segment.end > len(text):
            raise ValueError("Language segment offsets are outside the document.")

        expected_start = segment.end

    if expected_start != len(text):
        raise ValueError("Language segments must cover the complete document.")


def _alphabetic_overlap(
    text: str,
    chunk_start: int,
    chunk_end: int,
    segment_start: int,
    segment_end: int,
) -> int:
    start = max(chunk_start, segment_start)
    end = min(chunk_end, segment_end)

    if end <= start:
        return 0

    return sum(character.isalpha() for character in text[start:end])


def _ground_truth_for_chunk(
    text: str,
    chunk_start: int,
    chunk_end: int,
    segments: list[LanguageSegment],
) -> tuple[dict[str, int], bool]:
    """Return alphabetic-character counts for every language in a chunk."""

    counts: Counter[str] = Counter()

    for segment in segments:
        overlap = _alphabetic_overlap(
            text,
            chunk_start,
            chunk_end,
            segment.start,
            segment.end,
        )

        if overlap:
            counts[segment.language_code] += overlap

    return dict(counts), len(counts) > 1


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """
    Return approximate sentence spans as half-open character intervals.

    Whitespace following sentence punctuation is included in the preceding
    sentence. Text without recognized punctuation is treated as one sentence.
    """

    if not text:
        return []

    spans: list[tuple[int, int]] = []
    cursor = 0

    for match in _SENTENCE_BOUNDARY_PATTERN.finditer(text):
        end = match.end()

        if end > cursor:
            spans.append((cursor, end))
            cursor = end

    if cursor < len(text):
        spans.append((cursor, len(text)))

    return spans


def _sentence_boundary_positions(text: str) -> set[int]:
    """Return punctuation-based sentence boundary offsets."""

    return {
        match.end()
        for match in _SENTENCE_BOUNDARY_PATTERN.finditer(text)
        if match.end() < len(text)
    }


def _boundary_metrics(
    text: str,
    chunks: list[AnalyzedTextChunk],
) -> tuple[float, float, float]:
    """
    Calculate chunk-end alignment precision, recall and F1.

    These are diagnostic alignment metrics. They are NOT sentence-preservation
    metrics: a chunk can preserve several complete sentences internally.
    """

    sentence_boundaries = _sentence_boundary_positions(text)

    predicted_boundaries = {
        item.chunk.end for item in chunks[:-1] if 0 < item.chunk.end < len(text)
    }

    if not predicted_boundaries and not sentence_boundaries:
        return 1.0, 1.0, 1.0

    if not predicted_boundaries or not sentence_boundaries:
        return 0.0, 0.0, 0.0

    intersection = predicted_boundaries & sentence_boundaries

    precision = len(intersection) / len(predicted_boundaries)
    recall = len(intersection) / len(sentence_boundaries)

    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return precision, recall, f1


def _sentence_integrity_metrics(
    text: str,
    chunks: list[AnalyzedTextChunk],
) -> tuple[int, int, int, float, float]:
    """
    Measure whether each reference sentence fits completely inside a chunk.

    A sentence is preserved if at least one chunk fully contains its complete
    character span. This correctly handles overlapping chunks.
    """

    sentence_spans = _sentence_spans(text)
    sentence_count = len(sentence_spans)

    if sentence_count == 0:
        return 0, 0, 0, 1.0, 0.0

    chunk_intervals = [
        (item.chunk.start, item.chunk.end) for item in chunks if item.chunk.end > item.chunk.start
    ]

    preserved_count = 0

    for sentence_start, sentence_end in sentence_spans:
        fully_contained = any(
            chunk_start <= sentence_start and chunk_end >= sentence_end
            for chunk_start, chunk_end in chunk_intervals
        )

        if fully_contained:
            preserved_count += 1

    split_count = sentence_count - preserved_count
    preservation_rate = preserved_count / sentence_count
    split_rate = split_count / sentence_count

    return (
        sentence_count,
        preserved_count,
        split_count,
        preservation_rate,
        split_rate,
    )


def _unique_character_coverage(
    text: str,
    chunks: list[AnalyzedTextChunk],
) -> float:
    """Calculate the fraction of document characters covered at least once."""

    if not text:
        return 1.0

    intervals = sorted(
        (
            max(0, item.chunk.start),
            min(len(text), item.chunk.end),
        )
        for item in chunks
        if item.chunk.end > item.chunk.start
    )

    if not intervals:
        return 0.0

    covered = 0
    current_start, current_end = intervals[0]

    for start, end in intervals[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            covered += current_end - current_start
            current_start, current_end = start, end

    covered += current_end - current_start

    return min(covered / len(text), 1.0)


def _empty_metrics(strategy: str) -> StrategyMetrics:
    return StrategyMetrics(
        strategy=strategy,
        chunk_count=0,
        average_chunk_length=0.0,
        minimum_chunk_length=0,
        maximum_chunk_length=0,
        unknown_language_count=0,
        unknown_language_rate=0.0,
        language_accuracy=None,
        monolingual_chunk_count=0,
        monolingual_language_accuracy=None,
        mixed_language_chunk_count=0,
        mixed_language_chunk_rate=0.0,
        sentence_count=0,
        preserved_sentence_count=0,
        split_sentence_count=0,
        sentence_boundary_preservation_rate=1.0,
        sentence_split_rate=0.0,
        sentence_boundary_precision=1.0,
        sentence_boundary_recall=1.0,
        sentence_boundary_f1=1.0,
        unique_character_coverage=1.0,
        detected_language_counts={},
        language_status_counts={},
        per_language_accuracy={},
    )


def _calculate_metrics(
    text: str,
    chunks: list[AnalyzedTextChunk],
    segments: list[LanguageSegment],
    strategy: str,
) -> StrategyMetrics:
    if not chunks:
        return _empty_metrics(strategy)

    lengths = [len(item.chunk.text) for item in chunks]

    unknown_count = sum(
        not item.language_is_confident or item.language_code == "unknown" for item in chunks
    )

    monolingual_correct = 0
    monolingual_evaluated = 0
    mixed_count = 0

    detected_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()

    language_totals: Counter[str] = Counter()
    language_correct: Counter[str] = Counter()

    for item in chunks:
        predicted = item.language_code

        detected_counts[predicted] += 1
        status_counts[item.language_status] += 1

        language_counts, is_mixed = _ground_truth_for_chunk(
            text,
            item.chunk.start,
            item.chunk.end,
            segments,
        )

        if is_mixed:
            mixed_count += 1
            continue

        if not language_counts:
            continue

        expected = next(iter(language_counts))
        prediction_is_usable = item.language_is_confident and predicted != "unknown"

        monolingual_evaluated += 1
        language_totals[expected] += 1

        if prediction_is_usable and predicted == expected:
            monolingual_correct += 1
            language_correct[expected] += 1

    accuracy = monolingual_correct / monolingual_evaluated if monolingual_evaluated else None

    per_language_accuracy = {
        language: {
            "correct": language_correct[language],
            "total": total,
            "accuracy": (language_correct[language] / total if total else None),
        }
        for language, total in sorted(language_totals.items())
    }

    boundary_precision, boundary_recall, boundary_f1 = _boundary_metrics(
        text,
        chunks,
    )

    (
        sentence_count,
        preserved_sentence_count,
        split_sentence_count,
        preservation_rate,
        split_rate,
    ) = _sentence_integrity_metrics(text, chunks)

    return StrategyMetrics(
        strategy=strategy,
        chunk_count=len(chunks),
        average_chunk_length=sum(lengths) / len(lengths),
        minimum_chunk_length=min(lengths),
        maximum_chunk_length=max(lengths),
        unknown_language_count=unknown_count,
        unknown_language_rate=unknown_count / len(chunks),
        language_accuracy=accuracy,
        monolingual_chunk_count=monolingual_evaluated,
        monolingual_language_accuracy=accuracy,
        mixed_language_chunk_count=mixed_count,
        mixed_language_chunk_rate=mixed_count / len(chunks),
        sentence_count=sentence_count,
        preserved_sentence_count=preserved_sentence_count,
        split_sentence_count=split_sentence_count,
        sentence_boundary_preservation_rate=preservation_rate,
        sentence_split_rate=split_rate,
        sentence_boundary_precision=boundary_precision,
        sentence_boundary_recall=boundary_recall,
        sentence_boundary_f1=boundary_f1,
        unique_character_coverage=_unique_character_coverage(text, chunks),
        detected_language_counts=dict(detected_counts),
        language_status_counts=dict(status_counts),
        per_language_accuracy=per_language_accuracy,
    )


def compare_chunking_strategies(
    text: str,
    language_segments: list[LanguageSegment],
    analyzer: DocumentLanguageAnalyzer,
    chunk_size: int = 1600,
    character_overlap: int = 200,
    sentence_overlap: int = 1,
) -> dict:
    """Compare character-based and sentence-aware chunking."""

    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    _validate_segments(text, language_segments)

    character_chunks = analyze_text_chunks(
        text=text,
        chunk_size=chunk_size,
        overlap=character_overlap,
        analyzer=analyzer,
    )

    sentence_chunks = analyze_sentence_chunks(
        text=text,
        chunk_size=chunk_size,
        sentence_overlap=sentence_overlap,
        analyzer=analyzer,
    )

    character_metrics = _calculate_metrics(
        text,
        character_chunks,
        language_segments,
        "character",
    )

    sentence_metrics = _calculate_metrics(
        text,
        sentence_chunks,
        language_segments,
        "sentence",
    )

    character_accuracy = character_metrics.language_accuracy
    sentence_accuracy = sentence_metrics.language_accuracy

    return {
        "document": {
            "character_count": len(text),
            "language_segment_count": len(language_segments),
            "chunk_size": chunk_size,
            "character_overlap": character_overlap,
            "sentence_overlap": sentence_overlap,
        },
        "character_based": asdict(character_metrics),
        "sentence_aware": asdict(sentence_metrics),
        "comparison": {
            "chunk_count_difference": (
                sentence_metrics.chunk_count - character_metrics.chunk_count
            ),
            "unknown_language_rate_difference": (
                sentence_metrics.unknown_language_rate - character_metrics.unknown_language_rate
            ),
            "language_accuracy_difference": (
                sentence_accuracy - character_accuracy
                if (sentence_accuracy is not None and character_accuracy is not None)
                else None
            ),
            "mixed_language_chunk_rate_difference": (
                sentence_metrics.mixed_language_chunk_rate
                - character_metrics.mixed_language_chunk_rate
            ),
            "sentence_preservation_rate_difference": (
                sentence_metrics.sentence_boundary_preservation_rate
                - character_metrics.sentence_boundary_preservation_rate
            ),
            "sentence_split_rate_difference": (
                sentence_metrics.sentence_split_rate - character_metrics.sentence_split_rate
            ),
            "chunk_end_boundary_f1_difference": (
                sentence_metrics.sentence_boundary_f1 - character_metrics.sentence_boundary_f1
            ),
            "unique_character_coverage_difference": (
                sentence_metrics.unique_character_coverage
                - character_metrics.unique_character_coverage
            ),
        },
    }
