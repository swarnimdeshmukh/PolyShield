from types import SimpleNamespace

import pytest

from polyshield.ingestion.structured_chunking import (
    analyze_structured_chunks,
    analyze_structured_document,
    chunk_structured_document,
)
from polyshield.ingestion.structured_document import (
    ContentBlock,
    DocumentSection,
    StructuredDocument,
)


def make_document():
    text = "Methods\n\nAlpha sentence. Beta sentence.\n\nSecond paragraph."

    first_start = text.index("Alpha")
    first_end = text.index("\n\nSecond")
    second_start = text.index("Second")

    return StructuredDocument(
        document_id="DOC-CHUNK-001",
        canonical_text=text,
        language_code="en",
        sections=[
            DocumentSection(
                section_id="methods",
                heading="Methods",
                level=2,
                start=0,
                end=len(text),
                heading_start=0,
                heading_end=7,
                category="main_content",
            )
        ],
        blocks=[
            ContentBlock(
                block_id="paragraph-1",
                block_type="paragraph",
                text=text[first_start:first_end],
                start=first_start,
                end=first_end,
                section_id="methods",
            ),
            ContentBlock(
                block_id="paragraph-2",
                block_type="paragraph",
                text=text[second_start:],
                start=second_start,
                end=len(text),
                section_id="methods",
            ),
        ],
    )


class FakeLanguageAnalyzer:
    """Deterministic analyzer for structured chunk tests."""

    def __init__(self):
        self.analyzed_texts = []

    def analyze(self, text):
        self.analyzed_texts.append(text)

        return SimpleNamespace(
            language=SimpleNamespace(
                language="ja",
                confidence=0.98,
                is_confident=True,
                status="ok",
            ),
            script=SimpleNamespace(
                primary_script="Han",
                scripts=["Han"],
                character_counts={"Han": sum(1 for char in text if "\u4e00" <= char <= "\u9fff")},
                mixed_script=False,
            ),
            alphabetic_character_count=sum(char.isalpha() for char in text),
            analysis_status="analyzed",
        )


def test_structured_document_produces_chunks():
    document = make_document()

    chunks = chunk_structured_document(document)

    assert len(chunks) == 1
    assert chunks[0].section_id == "methods"
    assert chunks[0].section_heading == "Methods"


def test_chunk_offsets_match_canonical_text():
    document = make_document()

    chunks = chunk_structured_document(document)

    for chunk in chunks:
        assert document.canonical_text[chunk.start : chunk.end] == chunk.text
        assert chunk.end - chunk.start == len(chunk.text)


def test_adjacent_paragraphs_are_grouped():
    document = make_document()

    chunks = chunk_structured_document(
        document,
        chunk_size=200,
        sentence_overlap=0,
    )

    assert len(chunks) == 1
    assert chunks[0].block_ids == [
        "paragraph-1",
        "paragraph-2",
    ]


def test_chunks_do_not_cross_section_boundaries():
    text = "Alpha sentence.\n\nBeta sentence."

    alpha_start = text.index("Alpha")
    alpha_end = text.index("\n\n")
    beta_start = text.index("Beta")

    document = StructuredDocument(
        document_id="DOC-SECTIONS",
        canonical_text=text,
        sections=[
            DocumentSection(
                section_id="section-a",
                heading=None,
                level=1,
                start=0,
                end=alpha_end,
                category="main_content",
            ),
            DocumentSection(
                section_id="section-b",
                heading=None,
                level=1,
                start=beta_start,
                end=len(text),
                category="references",
            ),
        ],
        blocks=[
            ContentBlock(
                block_id="block-a",
                block_type="paragraph",
                text=text[alpha_start:alpha_end],
                start=alpha_start,
                end=alpha_end,
                section_id="section-a",
            ),
            ContentBlock(
                block_id="block-b",
                block_type="paragraph",
                text=text[beta_start:],
                start=beta_start,
                end=len(text),
                section_id="section-b",
            ),
        ],
    )

    chunks = chunk_structured_document(
        document,
        sentence_overlap=0,
    )

    assert len(chunks) == 2
    assert [chunk.section_id for chunk in chunks] == [
        "section-a",
        "section-b",
    ]


def test_different_content_types_are_not_grouped():
    text = "A paragraph.\n\nTable | Value"

    paragraph_start = 0
    paragraph_end = text.index("\n\n")
    table_start = text.index("Table")

    document = StructuredDocument(
        document_id="DOC-TYPES",
        canonical_text=text,
        sections=[
            DocumentSection(
                section_id="body",
                heading=None,
                level=1,
                start=0,
                end=len(text),
            )
        ],
        blocks=[
            ContentBlock(
                block_id="paragraph",
                block_type="paragraph",
                text=text[paragraph_start:paragraph_end],
                start=paragraph_start,
                end=paragraph_end,
                section_id="body",
            ),
            ContentBlock(
                block_id="table",
                block_type="table",
                text=text[table_start:],
                start=table_start,
                end=len(text),
                section_id="body",
            ),
        ],
    )

    chunks = chunk_structured_document(document)

    assert len(chunks) == 2
    assert chunks[0].content_types == ["paragraph"]
    assert chunks[1].content_types == ["table"]


def test_large_block_is_split_without_losing_offsets():
    text = "First sentence. " * 30

    document = StructuredDocument(
        document_id="DOC-LARGE",
        canonical_text=text,
        sections=[
            DocumentSection(
                section_id="body",
                heading=None,
                level=1,
                start=0,
                end=len(text),
            )
        ],
        blocks=[
            ContentBlock(
                block_id="large-block",
                block_type="paragraph",
                text=text,
                start=0,
                end=len(text),
                section_id="body",
            )
        ],
    )

    chunks = chunk_structured_document(
        document,
        chunk_size=60,
        sentence_overlap=0,
    )

    assert len(chunks) > 1

    for chunk in chunks:
        assert document.canonical_text[chunk.start : chunk.end] == chunk.text
        assert chunk.end - chunk.start <= 60


def test_empty_block_collection_returns_no_chunks():
    document = StructuredDocument(
        document_id="DOC-EMPTY",
        canonical_text="Some source text.",
    )

    assert chunk_structured_document(document) == []


def test_invalid_chunk_size_is_rejected():
    document = make_document()

    with pytest.raises(ValueError, match="greater than zero"):
        chunk_structured_document(document, chunk_size=0)


def test_negative_sentence_overlap_is_rejected():
    document = make_document()

    with pytest.raises(ValueError, match="cannot be negative"):
        chunk_structured_document(
            document,
            sentence_overlap=-1,
        )


def test_overlapping_content_blocks_are_rejected():
    text = "Alpha beta gamma."

    document = StructuredDocument(
        document_id="DOC-OVERLAP",
        canonical_text=text,
        blocks=[
            ContentBlock(
                block_id="block-a",
                block_type="paragraph",
                text="Alpha beta",
                start=0,
                end=10,
            ),
            ContentBlock(
                block_id="block-b",
                block_type="paragraph",
                text="beta gamma.",
                start=6,
                end=len(text),
            ),
        ],
    )

    with pytest.raises(ValueError, match="overlap"):
        chunk_structured_document(document)


def test_chunk_language_and_script_metadata_is_populated():
    document = make_document()
    analyzer = FakeLanguageAnalyzer()

    chunks = chunk_structured_document(document)

    analyzed = analyze_structured_chunks(
        chunks,
        analyzer=analyzer,
    )

    assert len(analyzed) == len(chunks)
    assert analyzed[0].language_code == "ja"
    assert analyzed[0].language_confidence == 0.98
    assert analyzed[0].language_is_confident is True
    assert analyzed[0].language_status == "ok"
    assert analyzed[0].primary_script == "Han"
    assert analyzed[0].detected_scripts == ["Han"]
    assert analyzed[0].mixed_script is False
    assert analyzed[0].analysis_status == "analyzed"


def test_one_analyzer_is_reused_for_all_chunks():
    document = make_document()
    analyzer = FakeLanguageAnalyzer()

    chunks = chunk_structured_document(
        document,
        chunk_size=20,
        sentence_overlap=0,
    )

    analyzed = analyze_structured_chunks(
        chunks,
        analyzer=analyzer,
    )

    assert len(chunks) > 1
    assert len(analyzer.analyzed_texts) == len(chunks)
    assert len(analyzed) == len(chunks)


def test_empty_chunk_list_requires_no_analyzer():
    assert analyze_structured_chunks([]) == []


def test_analyze_structured_document_runs_both_stages():
    document = make_document()
    analyzer = FakeLanguageAnalyzer()

    analyzed = analyze_structured_document(
        document,
        chunk_size=20,
        sentence_overlap=0,
        analyzer=analyzer,
    )

    assert len(analyzed) > 1
    assert all(chunk.analysis_status == "analyzed" for chunk in analyzed)
    assert all(chunk.section_id == "methods" for chunk in analyzed)


def test_analyzer_errors_propagate_to_caller():
    class FailingAnalyzer:
        def analyze(self, text):
            raise RuntimeError("Test analyzer failure")

    document = make_document()
    chunks = chunk_structured_document(document)

    with pytest.raises(RuntimeError, match="Test analyzer failure"):
        analyze_structured_chunks(
            chunks,
            analyzer=FailingAnalyzer(),
        )
