from types import SimpleNamespace

import pytest

from polyshield.evaluation.chunking_comparison import (
    LanguageSegment,
    compare_chunking_strategies,
)


class FakeAnalyzer:
    def analyze(self, text):
        has_devanagari = any("\u0900" <= character <= "\u097f" for character in text)
        has_latin = any("a" <= character.lower() <= "z" for character in text)

        if has_devanagari and not has_latin:
            language = "hi"
        elif has_latin and not has_devanagari:
            language = "en"
        else:
            language = "unknown"

        confident = language != "unknown"

        return SimpleNamespace(
            language=SimpleNamespace(
                language=language,
                confidence=0.95 if confident else 0.0,
                is_confident=confident,
                status="predicted" if confident else "language_uncertain",
            ),
            script=SimpleNamespace(
                primary_script="Devanagari" if has_devanagari else "Latin",
                scripts=(
                    ["Latin", "Devanagari"]
                    if has_latin and has_devanagari
                    else ["Devanagari"]
                    if has_devanagari
                    else ["Latin"]
                    if has_latin
                    else []
                ),
                character_counts={},
                mixed_script=has_latin and has_devanagari,
            ),
            alphabetic_character_count=sum(character.isalpha() for character in text),
            analysis_status="analyzed",
        )


def compare(text, segments, chunk_size=100, overlap=0, sentence_overlap=0):
    return compare_chunking_strategies(
        text,
        segments,
        FakeAnalyzer(),
        chunk_size=chunk_size,
        character_overlap=overlap,
        sentence_overlap=sentence_overlap,
    )


def test_comparison_returns_both_strategies():
    text = "First English sentence. Second English sentence."
    result = compare(text, [LanguageSegment(0, len(text), "en")], 30)

    assert "character_based" in result
    assert "sentence_aware" in result
    assert "comparison" in result


def test_comparison_reports_document_metadata():
    text = "This is an English sentence."
    result = compare(text, [LanguageSegment(0, len(text), "en")])

    assert result["document"]["character_count"] == len(text)
    assert result["document"]["language_segment_count"] == 1
    assert result["document"]["chunk_size"] == 100


def test_single_language_document_has_ground_truth_accuracy():
    text = "This is an English sentence. Another English sentence."
    result = compare(text, [LanguageSegment(0, len(text), "en")])

    assert result["character_based"]["language_accuracy"] == 1.0
    assert result["sentence_aware"]["language_accuracy"] == 1.0


def test_mixed_language_chunks_are_excluded_from_accuracy():
    english = "English security information. "
    hindi = "यह हिंदी सुरक्षा जानकारी है। "
    text = english + hindi

    segments = [
        LanguageSegment(0, len(english), "en"),
        LanguageSegment(len(english), len(text), "hi"),
    ]

    result = compare(text, segments, chunk_size=len(text))

    metrics = result["sentence_aware"]

    assert metrics["mixed_language_chunk_count"] == 1
    assert metrics["mixed_language_chunk_rate"] == 1.0
    assert metrics["language_accuracy"] is None
    assert metrics["monolingual_language_accuracy"] is None


def test_per_language_accuracy_is_reported():
    english = "English sentence. "
    hindi = "हिंदी वाक्य। "
    text = english + hindi

    result = compare(
        text,
        [
            LanguageSegment(0, len(english), "en"),
            LanguageSegment(len(english), len(text), "hi"),
        ],
        chunk_size=20,
    )

    metrics = result["sentence_aware"]

    assert metrics["per_language_accuracy"]["en"]["accuracy"] == 1.0
    assert metrics["per_language_accuracy"]["hi"]["accuracy"] == 1.0


def test_sentence_boundary_alignment_metrics_are_reported():
    text = "First sentence. Second sentence. Third sentence."

    result = compare(
        text,
        [LanguageSegment(0, len(text), "en")],
        chunk_size=32,
    )

    metrics = result["sentence_aware"]

    assert metrics["sentence_boundary_precision"] == 1.0
    assert metrics["sentence_boundary_recall"] == 0.5
    assert "sentence_boundary_f1" in metrics


def test_sentence_preservation_is_distinct_from_boundary_recall():
    text = "First sentence. Second sentence. Third sentence."

    result = compare(
        text,
        [LanguageSegment(0, len(text), "en")],
        chunk_size=32,
    )

    metrics = result["sentence_aware"]

    assert metrics["sentence_count"] == 3
    assert metrics["preserved_sentence_count"] == 3
    assert metrics["split_sentence_count"] == 0
    assert metrics["sentence_boundary_preservation_rate"] == 1.0
    assert metrics["sentence_split_rate"] == 0.0

    # All sentences can be preserved even when not every sentence boundary
    # is also a chunk endpoint.
    assert metrics["sentence_boundary_recall"] < 1.0


def test_character_chunking_boundary_metrics_are_not_assumed_perfect():
    text = "First sentence. Second sentence. Third sentence."

    result = compare(
        text,
        [LanguageSegment(0, len(text), "en")],
        chunk_size=20,
        overlap=0,
    )

    metrics = result["character_based"]

    assert metrics["sentence_boundary_precision"] < 1.0


def test_character_chunking_reports_sentences_split_by_chunk_boundaries():
    text = "First sentence. Second sentence. Third sentence."

    result = compare(
        text,
        [LanguageSegment(0, len(text), "en")],
        chunk_size=20,
        overlap=0,
    )

    metrics = result["character_based"]

    assert metrics["sentence_count"] == 3
    assert metrics["split_sentence_count"] > 0
    assert metrics["sentence_split_rate"] > 0.0
    assert metrics["sentence_boundary_preservation_rate"] < 1.0
    assert (
        metrics["preserved_sentence_count"] + metrics["split_sentence_count"]
        == metrics["sentence_count"]
    )


def test_unique_character_coverage_accounts_for_overlap():
    text = "This is a sufficiently long English document for testing."

    result = compare(
        text,
        [LanguageSegment(0, len(text), "en")],
        chunk_size=20,
        overlap=5,
    )

    assert result["character_based"]["unique_character_coverage"] == 1.0
    assert result["sentence_aware"]["unique_character_coverage"] == 1.0


def test_overlapping_chunks_can_preserve_a_complete_sentence():
    text = "First sentence. Second sentence. Third sentence."

    result = compare(
        text,
        [LanguageSegment(0, len(text), "en")],
        chunk_size=25,
        overlap=15,
    )

    metrics = result["character_based"]

    assert metrics["sentence_count"] == 3
    assert metrics["preserved_sentence_count"] + metrics["split_sentence_count"] == 3


def test_invalid_segment_outside_document_is_rejected():
    text = "A short document."

    with pytest.raises(ValueError):
        compare(text, [LanguageSegment(0, len(text) + 5, "en")])


def test_overlapping_language_segments_are_rejected():
    text = "This is a document."

    with pytest.raises(ValueError):
        compare(
            text,
            [
                LanguageSegment(0, 10, "en"),
                LanguageSegment(5, len(text), "hi"),
            ],
        )


def test_annotation_gaps_are_rejected():
    text = "This is a document."

    with pytest.raises(ValueError, match="contiguously"):
        compare(
            text,
            [
                LanguageSegment(0, 5, "en"),
                LanguageSegment(6, len(text), "en"),
            ],
        )


def test_incomplete_annotation_coverage_is_rejected():
    text = "This is a document."

    with pytest.raises(ValueError, match="complete document"):
        compare(text, [LanguageSegment(0, 5, "en")])


def test_empty_text_returns_valid_empty_metrics():
    result = compare("", [])

    assert result["character_based"]["chunk_count"] == 0
    assert result["sentence_aware"]["chunk_count"] == 0
    assert result["character_based"]["language_accuracy"] is None
    assert result["sentence_aware"]["language_accuracy"] is None
    assert result["character_based"]["sentence_count"] == 0
    assert result["sentence_aware"]["sentence_count"] == 0


def test_comparison_does_not_modify_original_text():
    english = "English   text.\n\n"
    hindi = "नमस्ते दुनिया."
    text = english + hindi
    original = text

    compare(
        text,
        [
            LanguageSegment(0, len(english), "en"),
            LanguageSegment(len(english), len(text), "hi"),
        ],
        chunk_size=20,
        overlap=5,
    )

    assert text == original


def test_comparison_reports_detected_language_counts():
    text = "This is an English sentence."

    result = compare(text, [LanguageSegment(0, len(text), "en")])

    assert result["character_based"]["detected_language_counts"] == {"en": 1}
    assert result["sentence_aware"]["detected_language_counts"] == {"en": 1}


def test_unknown_predictions_count_as_incorrect():
    text = "English sentence. हिंदी वाक्य।"

    result = compare(
        text,
        [
            LanguageSegment(0, len("English sentence. "), "en"),
            LanguageSegment(len("English sentence. "), len(text), "hi"),
        ],
        chunk_size=100,
    )

    metrics = result["sentence_aware"]

    assert metrics["unknown_language_count"] == 1
    assert metrics["unknown_language_rate"] == 1.0
    assert metrics["language_accuracy"] is None


def test_single_chunk_with_multiple_sentences_preserves_all_sentences():
    text = "First sentence. Second sentence. Third sentence."

    result = compare(
        text,
        [LanguageSegment(0, len(text), "en")],
        chunk_size=len(text) + 10,
        overlap=0,
        sentence_overlap=0,
    )

    metrics = result["sentence_aware"]

    assert metrics["chunk_count"] == 1
    assert metrics["sentence_boundary_precision"] == 0.0
    assert metrics["sentence_boundary_recall"] == 0.0
    assert metrics["sentence_count"] == 3
    assert metrics["preserved_sentence_count"] == 3
    assert metrics["split_sentence_count"] == 0
    assert metrics["sentence_boundary_preservation_rate"] == 1.0
    assert metrics["sentence_split_rate"] == 0.0


def test_document_without_sentence_boundaries_has_one_preserved_span():
    text = "A document without terminal punctuation"

    result = compare(
        text,
        [LanguageSegment(0, len(text), "en")],
        chunk_size=len(text) + 10,
        overlap=0,
        sentence_overlap=0,
    )

    metrics = result["sentence_aware"]

    assert metrics["chunk_count"] == 1
    assert metrics["sentence_count"] == 1
    assert metrics["preserved_sentence_count"] == 1
    assert metrics["split_sentence_count"] == 0
    assert metrics["sentence_boundary_precision"] == 1.0
    assert metrics["sentence_boundary_recall"] == 1.0
    assert metrics["sentence_boundary_preservation_rate"] == 1.0
