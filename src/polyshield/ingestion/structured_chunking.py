"""Section-aware, offset-preserving chunking and analysis for PolyShield."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import Field, model_validator

from polyshield.ingestion.chunking import (
    sentence_aware_chunk_text_with_offsets,
)
from polyshield.ingestion.structured_document import (
    ContentBlockType,
    SectionCategory,
    StrictModel,
    StructuredDocument,
)

if TYPE_CHECKING:
    from polyshield.language.document_analyzer import DocumentLanguageAnalyzer


class StructuredChunk(StrictModel):
    """A chunk linked to its source section, blocks and language analysis."""

    chunk_id: int = Field(ge=0)

    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str = Field(min_length=1)

    section_id: str | None = None
    section_heading: str | None = None
    section_level: int | None = Field(default=None, ge=1, le=6)
    section_category: SectionCategory = "other"

    block_ids: list[str] = Field(min_length=1)
    content_types: list[ContentBlockType] = Field(min_length=1)

    # Language and script analysis.
    language_code: str = "unknown"
    language_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    language_is_confident: bool = False
    language_status: str = "unavailable"

    primary_script: str = "Unknown"
    detected_scripts: list[str] = Field(default_factory=list)
    script_character_counts: dict[str, int] = Field(default_factory=dict)
    mixed_script: bool = False

    alphabetic_character_count: int = Field(default=0, ge=0)
    analysis_status: str = "not_run"

    @model_validator(mode="after")
    def validate_chunk(self) -> StructuredChunk:
        if self.end <= self.start:
            raise ValueError("Chunk end must be greater than chunk start.")

        if self.end - self.start != len(self.text):
            raise ValueError("Chunk text length must equal end - start.")

        if len(set(self.block_ids)) != len(self.block_ids):
            raise ValueError("Chunk block IDs must be unique.")

        if len(set(self.content_types)) != len(self.content_types):
            raise ValueError("Chunk content types must be unique.")

        if self.section_id is None:
            if self.section_heading is not None:
                raise ValueError("A chunk without a section ID cannot have a section heading.")
            if self.section_level is not None:
                raise ValueError("A chunk without a section ID cannot have a section level.")

        if self.alphabetic_character_count > len(self.text):
            raise ValueError("Alphabetic character count cannot exceed chunk length.")

        return self


def _validate_parameters(
    chunk_size: int,
    sentence_overlap: int,
) -> None:
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise TypeError("chunk_size must be an integer.")

    if not isinstance(sentence_overlap, int) or isinstance(sentence_overlap, bool):
        raise TypeError("sentence_overlap must be an integer.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if sentence_overlap < 0:
        raise ValueError("sentence_overlap cannot be negative.")


def _group_contiguous_blocks(document: StructuredDocument) -> list[list]:
    """Group adjacent compatible blocks without crossing section boundaries.

    Blocks are grouped only when:
    - They belong to the same section.
    - They have the same block type.
    - They do not overlap.
    - The text between them contains whitespace only.
    """
    ordered_blocks = sorted(
        document.blocks,
        key=lambda block: (block.start, block.end, block.block_id),
    )

    groups: list[list] = []
    current_group: list = []

    for block in ordered_blocks:
        if not current_group:
            current_group = [block]
            continue

        previous = current_group[-1]

        if block.start < previous.end:
            raise ValueError(
                f"Content blocks '{previous.block_id}' and '{block.block_id}' overlap."
            )

        gap = document.canonical_text[previous.end : block.start]

        can_merge = (
            block.section_id == previous.section_id
            and block.block_type == previous.block_type
            and (not gap or gap.isspace())
        )

        if can_merge:
            current_group.append(block)
        else:
            groups.append(current_group)
            current_group = [block]

    if current_group:
        groups.append(current_group)

    return groups


def chunk_structured_document(
    document: StructuredDocument,
    chunk_size: int = 1600,
    sentence_overlap: int = 1,
) -> list[StructuredChunk]:
    """Create section-aware chunks from a validated structured document.

    Chunks are built from content blocks rather than complete parent-section
    ranges, avoiding duplication of nested subsection content.

    Offsets refer directly to document.canonical_text.
    """
    if not isinstance(document, StructuredDocument):
        raise TypeError("document must be a StructuredDocument instance.")

    _validate_parameters(chunk_size, sentence_overlap)

    if not document.blocks:
        return []

    sections_by_id = {section.section_id: section for section in document.sections}

    block_groups = _group_contiguous_blocks(document)

    chunks: list[StructuredChunk] = []

    for group in block_groups:
        first_block = group[0]
        last_block = group[-1]

        group_start = first_block.start
        group_end = last_block.end

        group_text = document.canonical_text[group_start:group_end]

        section = (
            sections_by_id.get(first_block.section_id)
            if first_block.section_id is not None
            else None
        )

        relative_chunks = sentence_aware_chunk_text_with_offsets(
            group_text,
            chunk_size=chunk_size,
            sentence_overlap=sentence_overlap,
        )

        for relative_chunk in relative_chunks:
            absolute_start = group_start + relative_chunk.start
            absolute_end = group_start + relative_chunk.end

            overlapping_blocks = [
                block
                for block in group
                if (block.start < absolute_end and block.end > absolute_start)
            ]

            if not overlapping_blocks:
                continue

            exact_text = document.canonical_text[absolute_start:absolute_end]

            content_types: list[ContentBlockType] = []

            for block in overlapping_blocks:
                if block.block_type not in content_types:
                    content_types.append(block.block_type)

            chunks.append(
                StructuredChunk(
                    chunk_id=len(chunks),
                    start=absolute_start,
                    end=absolute_end,
                    text=exact_text,
                    section_id=first_block.section_id,
                    section_heading=(section.heading if section is not None else None),
                    section_level=(section.level if section is not None else None),
                    section_category=(section.category if section is not None else "other"),
                    block_ids=[block.block_id for block in overlapping_blocks],
                    content_types=content_types,
                )
            )

    return chunks


def analyze_structured_chunks(
    chunks: list[StructuredChunk],
    analyzer: DocumentLanguageAnalyzer | None = None,
) -> list[StructuredChunk]:
    """Analyze language and scripts in structured chunks.

    One shared analyzer is reused for all chunks, matching the existing
    PolyShield chunk-language analysis implementation.

    Analyzer failures propagate to the caller, which can record an
    appropriate pipeline-level failure status.
    """
    if not isinstance(chunks, list):
        raise TypeError("chunks must be a list.")

    if any(not isinstance(chunk, StructuredChunk) for chunk in chunks):
        raise TypeError("Every item in chunks must be a StructuredChunk instance.")

    if not chunks:
        return []

    if analyzer is None:
        from polyshield.language.document_analyzer import (
            DocumentLanguageAnalyzer,
        )

        analyzer = DocumentLanguageAnalyzer()

    analyzed_chunks: list[StructuredChunk] = []

    for chunk in chunks:
        analysis = analyzer.analyze(chunk.text)

        payload = chunk.model_dump()

        payload.update(
            {
                "language_code": analysis.language.language,
                "language_confidence": analysis.language.confidence,
                "language_is_confident": analysis.language.is_confident,
                "language_status": analysis.language.status,
                "primary_script": analysis.script.primary_script,
                "detected_scripts": list(analysis.script.scripts),
                "script_character_counts": dict(analysis.script.character_counts),
                "mixed_script": analysis.script.mixed_script,
                "alphabetic_character_count": (analysis.alphabetic_character_count),
                "analysis_status": analysis.analysis_status,
            }
        )

        analyzed_chunks.append(StructuredChunk.model_validate(payload))

    return analyzed_chunks


def analyze_structured_document(
    document: StructuredDocument,
    chunk_size: int = 1600,
    sentence_overlap: int = 1,
    analyzer: DocumentLanguageAnalyzer | None = None,
) -> list[StructuredChunk]:
    """Create structured chunks and analyze their language and scripts."""
    chunks = chunk_structured_document(
        document,
        chunk_size=chunk_size,
        sentence_overlap=sentence_overlap,
    )

    return analyze_structured_chunks(
        chunks,
        analyzer=analyzer,
    )
