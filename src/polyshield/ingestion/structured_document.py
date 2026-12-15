"""Hierarchical document models for PolyShield ingestion.

All offsets are Python Unicode code-point offsets into canonical_text.
Offsets use half-open ranges: start is inclusive, end is exclusive.

The models preserve source text exactly. They do not normalize or rewrite
canonical_text after offsets have been assigned.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

SectionCategory = Literal[
    "main_content",
    "references",
    "bibliography",
    "related_topics",
    "external_links",
    "other",
]

ContentBlockType = Literal[
    "paragraph",
    "list",
    "table",
    "infobox",
    "reference",
    "bibliography_entry",
    "external_link",
    "image_caption",
    "other",
]


class StrictModel(BaseModel):
    """Base model that rejects undeclared fields."""

    model_config = ConfigDict(extra="forbid")


class StructuredSourceMetadata(StrictModel):
    """Provenance information for a structured document."""

    source_id: str | None = None
    source_url: str | None = None
    license_identifier: str | None = None
    attribution: str | None = None

    revision_id: str | None = None
    revision_timestamp: str | None = None
    retrieved_at: str | None = None

    extractor_name: str | None = None
    extractor_version: str | None = None


class DocumentSection(StrictModel):
    """A section or subsection within the canonical document text.

    A section range includes its heading and body. A lead section may have
    no heading and represents content before the first explicit heading.
    Parent sections may contain the ranges of their child sections.
    """

    section_id: str = Field(min_length=1)
    heading: str | None = None
    level: int = Field(ge=1, le=6)

    start: int = Field(ge=0)
    end: int = Field(gt=0)

    heading_start: int | None = Field(default=None, ge=0)
    heading_end: int | None = Field(default=None, gt=0)

    parent_section_id: str | None = None
    category: SectionCategory = "main_content"

    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_section(self) -> DocumentSection:
        if self.end <= self.start:
            raise ValueError("Section end must be greater than section start.")

        has_heading_start = self.heading_start is not None
        has_heading_end = self.heading_end is not None

        if has_heading_start != has_heading_end:
            raise ValueError(
                "heading_start and heading_end must either both be set or both be None."
            )

        if self.heading is None:
            if has_heading_start:
                raise ValueError("A section without a heading cannot have heading offsets.")
        else:
            if not has_heading_start:
                raise ValueError("A section with a heading must have heading offsets.")

            if self.heading_end <= self.heading_start:
                raise ValueError("heading_end must be greater than heading_start.")

            if self.heading_start < self.start:
                raise ValueError("Heading cannot begin before its section.")

            if self.heading_end > self.end:
                raise ValueError("Heading cannot extend beyond its section.")

        if self.parent_section_id == self.section_id:
            raise ValueError("A section cannot be its own parent.")

        return self


class ContentBlock(StrictModel):
    """A source-text block belonging to a document section."""

    block_id: str = Field(min_length=1)
    block_type: ContentBlockType

    text: str = Field(min_length=1)

    start: int = Field(ge=0)
    end: int = Field(gt=0)

    section_id: str | None = None

    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_block(self) -> ContentBlock:
        if self.end <= self.start:
            raise ValueError("Block end must be greater than block start.")

        if self.end - self.start != len(self.text):
            raise ValueError("Block text length must equal end - start.")

        return self


class DocumentAnnotation(StrictModel):
    """An annotation retained separately from ordinary article text.

    Examples include maintenance notices, hatnotes and extraction metadata.
    Such annotations may not have offsets in canonical_text when they have
    intentionally been excluded from the readable article body.
    """

    annotation_id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    text: str = Field(min_length=1)

    section_id: str | None = None
    source_element_id: str | None = None

    metadata: dict[str, Any] = Field(default_factory=dict)


class StructuredDocument(StrictModel):
    """Canonical source text with hierarchical sections and content blocks."""

    document_id: str = Field(min_length=1)
    document_family_id: str | None = None

    canonical_text: str

    language_code: str = "unknown"

    source: StructuredSourceMetadata = Field(default_factory=StructuredSourceMetadata)

    sections: list[DocumentSection] = Field(default_factory=list)
    blocks: list[ContentBlock] = Field(default_factory=list)
    annotations: list[DocumentAnnotation] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_document(self) -> StructuredDocument:
        text_length = len(self.canonical_text)

        section_by_id = {section.section_id: section for section in self.sections}

        if len(section_by_id) != len(self.sections):
            raise ValueError("Section IDs must be unique.")

        block_ids = [block.block_id for block in self.blocks]
        if len(set(block_ids)) != len(block_ids):
            raise ValueError("Block IDs must be unique.")

        annotation_ids = [annotation.annotation_id for annotation in self.annotations]
        if len(set(annotation_ids)) != len(annotation_ids):
            raise ValueError("Annotation IDs must be unique.")

        # Validate section boundaries and exact heading offsets.
        for section in self.sections:
            if section.end > text_length:
                raise ValueError(f"Section '{section.section_id}' exceeds canonical_text.")

            if section.heading is not None:
                actual_heading = self.canonical_text[section.heading_start : section.heading_end]

                if actual_heading != section.heading:
                    raise ValueError(
                        f"Heading text for section '{section.section_id}' "
                        "does not match canonical_text at its offsets."
                    )

            if section.parent_section_id is not None:
                parent = section_by_id.get(section.parent_section_id)

                if parent is None:
                    raise ValueError(f"Unknown parent section '{section.parent_section_id}'.")

                if not (parent.start <= section.start and section.end <= parent.end):
                    raise ValueError(
                        f"Parent section '{parent.section_id}' must contain "
                        f"child section '{section.section_id}'."
                    )

                if parent.level >= section.level:
                    raise ValueError(
                        "A parent section must have a lower heading level than its child."
                    )

        # Sections with the same parent must not overlap.
        sibling_groups: dict[str | None, list[DocumentSection]] = {}

        for section in self.sections:
            sibling_groups.setdefault(
                section.parent_section_id,
                [],
            ).append(section)

        for siblings in sibling_groups.values():
            ordered = sorted(siblings, key=lambda item: item.start)

            for left, right in zip(ordered, ordered[1:]):
                if left.end > right.start:
                    raise ValueError(
                        f"Sibling sections '{left.section_id}' and '{right.section_id}' overlap."
                    )

        # Validate block offsets against the exact canonical source text.
        for block in self.blocks:
            if block.end > text_length:
                raise ValueError(f"Block '{block.block_id}' exceeds canonical_text.")

            actual_text = self.canonical_text[block.start : block.end]

            if actual_text != block.text:
                raise ValueError(
                    f"Block '{block.block_id}' does not match canonical_text at its offsets."
                )

            if block.section_id is not None:
                section = section_by_id.get(block.section_id)

                if section is None:
                    raise ValueError(
                        f"Block '{block.block_id}' references unknown section '{block.section_id}'."
                    )

                if not (section.start <= block.start and block.end <= section.end):
                    raise ValueError(
                        f"Block '{block.block_id}' lies outside its section '{section.section_id}'."
                    )

        # Validate annotation-to-section references.
        for annotation in self.annotations:
            if annotation.section_id is not None and annotation.section_id not in section_by_id:
                raise ValueError(
                    f"Annotation '{annotation.annotation_id}' references "
                    f"unknown section '{annotation.section_id}'."
                )

        return self

    def get_section_text(self, section_id: str) -> str:
        """Return the exact canonical text covered by a section."""
        section = next(
            (item for item in self.sections if item.section_id == section_id),
            None,
        )

        if section is None:
            raise KeyError(f"Unknown section ID: {section_id}")

        return self.canonical_text[section.start : section.end]

    def get_block_text(self, block_id: str) -> str:
        """Return the exact canonical text covered by a block."""
        block = next(
            (item for item in self.blocks if item.block_id == block_id),
            None,
        )

        if block is None:
            raise KeyError(f"Unknown block ID: {block_id}")

        return self.canonical_text[block.start : block.end]
