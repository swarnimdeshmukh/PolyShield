from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from polyshield.language.document_analyzer import DocumentLanguageAnalyzer


@dataclass(frozen=True)
class TextChunk:
    chunk_id: int
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class AnalyzedTextChunk:
    chunk: TextChunk
    language_code: str
    language_confidence: float
    language_is_confident: bool
    language_status: str
    primary_script: str
    detected_scripts: list[str]
    script_character_counts: dict[str, int]
    mixed_script: bool
    alphabetic_character_count: int
    analysis_status: str


# Punctuation conventions represented in the current development benchmark.
_SENTENCE_ENDINGS = ".!?。！？।॥؟۔።។"

_SENTENCE_BOUNDARY_PATTERN = re.compile(
    rf"[{re.escape(_SENTENCE_ENDINGS)}]+"
    r"""["'’”)\]\}»】]*"""
    r"[ \t]*(?:\r?\n+|[ \t]+|(?=$))"
    r"|\r?\n+"
)


def _validate_chunk_parameters(chunk_size: int, overlap: int) -> None:
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise TypeError("chunk_size must be an integer.")

    if not isinstance(overlap, int) or isinstance(overlap, bool):
        raise TypeError("overlap must be an integer.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0:
        raise ValueError("overlap cannot be negative.")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")


def chunk_text_with_offsets(
    text: str,
    chunk_size: int = 1600,
    overlap: int = 200,
) -> list[TextChunk]:
    """Split text into fixed-character chunks with original-text offsets."""

    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    _validate_chunk_parameters(chunk_size, overlap)

    if not text:
        return []

    chunks: list[TextChunk] = []
    start = 0
    step = chunk_size - overlap

    while start < len(text):
        end = min(start + chunk_size, len(text))

        chunks.append(
            TextChunk(
                chunk_id=len(chunks),
                start=start,
                end=end,
                text=text[start:end],
            )
        )

        if end == len(text):
            break

        start += step

    return chunks


def chunk_text(
    text: str,
    chunk_size: int = 1600,
    overlap: int = 200,
) -> list[str]:
    """Backward-compatible character-based chunking interface."""

    return [chunk.text for chunk in chunk_text_with_offsets(text, chunk_size, overlap)]


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """
    Find approximate sentence spans while preserving original characters.

    Recognizes common punctuation across several scripts and newline-based
    boundaries. This is a heuristic, not a language-specific NLP parser.
    """

    if not text:
        return []

    spans: list[tuple[int, int]] = []
    start = 0

    for match in _SENTENCE_BOUNDARY_PATTERN.finditer(text):
        end = match.end()

        if end > start:
            spans.append((start, end))
            start = end

    if start < len(text):
        spans.append((start, len(text)))

    return spans


def sentence_aware_chunk_text_with_offsets(
    text: str,
    chunk_size: int = 1600,
    sentence_overlap: int = 1,
) -> list[TextChunk]:
    """
    Group complete sentences into chunks.

    New chunks advance by at least one sentence. Oversized sentences use
    fixed-character splitting without overlap.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise TypeError("chunk_size must be an integer.")

    if not isinstance(sentence_overlap, int) or isinstance(sentence_overlap, bool):
        raise TypeError("sentence_overlap must be an integer.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if sentence_overlap < 0:
        raise ValueError("sentence_overlap cannot be negative.")

    sentences = _sentence_spans(text)

    if not sentences:
        return []

    groups: list[tuple[int, int]] = []
    index = 0

    while index < len(sentences):
        group_start = sentences[index][0]
        group_end = sentences[index][1]
        group_last_index = index

        # Oversized sentences cannot fit into one chunk.
        if group_end - group_start > chunk_size:
            for part in chunk_text_with_offsets(
                text[group_start:group_end],
                chunk_size=chunk_size,
                overlap=0,
            ):
                groups.append(
                    (
                        group_start + part.start,
                        group_start + part.end,
                    )
                )

            index += 1
            continue

        next_index = index + 1

        while next_index < len(sentences):
            candidate_end = sentences[next_index][1]

            if candidate_end - group_start > chunk_size:
                break

            group_end = candidate_end
            group_last_index = next_index
            next_index += 1

        groups.append((group_start, group_end))

        if next_index >= len(sentences):
            break

        next_start_index = group_last_index + 1

        overlap_count = min(
            sentence_overlap,
            group_last_index - index + 1,
        )

        if overlap_count > 0:
            next_start_index = max(
                index + 1,
                group_last_index - overlap_count + 1,
            )

        index = next_start_index

    return [
        TextChunk(
            chunk_id=chunk_id,
            start=start,
            end=end,
            text=text[start:end],
        )
        for chunk_id, (start, end) in enumerate(groups)
    ]


def analyze_text_chunks(
    text: str,
    chunk_size: int = 1600,
    overlap: int = 200,
    analyzer: DocumentLanguageAnalyzer | None = None,
) -> list[AnalyzedTextChunk]:
    """Analyze language and script in fixed-character chunks."""

    if analyzer is None:
        from polyshield.language.document_analyzer import (
            DocumentLanguageAnalyzer,
        )

        analyzer = DocumentLanguageAnalyzer()

    chunks = chunk_text_with_offsets(text, chunk_size, overlap)

    return _analyze_chunks(chunks, analyzer)


def analyze_sentence_chunks(
    text: str,
    chunk_size: int = 1600,
    sentence_overlap: int = 1,
    analyzer: DocumentLanguageAnalyzer | None = None,
) -> list[AnalyzedTextChunk]:
    """Analyze language and script in sentence-aware chunks."""

    if analyzer is None:
        from polyshield.language.document_analyzer import (
            DocumentLanguageAnalyzer,
        )

        analyzer = DocumentLanguageAnalyzer()

    chunks = sentence_aware_chunk_text_with_offsets(
        text,
        chunk_size,
        sentence_overlap,
    )

    return _analyze_chunks(chunks, analyzer)


def _analyze_chunks(
    chunks: list[TextChunk],
    analyzer: DocumentLanguageAnalyzer,
) -> list[AnalyzedTextChunk]:
    results: list[AnalyzedTextChunk] = []

    for chunk in chunks:
        analysis = analyzer.analyze(chunk.text)

        results.append(
            AnalyzedTextChunk(
                chunk=chunk,
                language_code=analysis.language.language,
                language_confidence=analysis.language.confidence,
                language_is_confident=analysis.language.is_confident,
                language_status=analysis.language.status,
                primary_script=analysis.script.primary_script,
                detected_scripts=analysis.script.scripts,
                script_character_counts=analysis.script.character_counts,
                mixed_script=analysis.script.mixed_script,
                alphabetic_character_count=analysis.alphabetic_character_count,
                analysis_status=analysis.analysis_status,
            )
        )

    return results
