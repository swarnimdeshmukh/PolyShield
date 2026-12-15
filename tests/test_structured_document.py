import pytest
from pydantic import ValidationError

from polyshield.ingestion.structured_document import (
    ContentBlock,
    DocumentSection,
    StructuredDocument,
)


def make_valid_document():
    text = "Intro\nMethods\nEvidence."

    return StructuredDocument(
        document_id="DOC-001",
        document_family_id="FAMILY-001",
        canonical_text=text,
        language_code="en",
        sections=[
            DocumentSection(
                section_id="lead",
                heading=None,
                level=1,
                start=0,
                end=6,
                category="main_content",
            ),
            DocumentSection(
                section_id="methods",
                heading="Methods",
                level=2,
                start=6,
                end=len(text),
                heading_start=6,
                heading_end=13,
                category="main_content",
            ),
        ],
        blocks=[
            ContentBlock(
                block_id="block-001",
                block_type="paragraph",
                text="Intro",
                start=0,
                end=5,
                section_id="lead",
            ),
            ContentBlock(
                block_id="block-002",
                block_type="paragraph",
                text="Evidence.",
                start=14,
                end=23,
                section_id="methods",
            ),
        ],
    )


def test_valid_structured_document_is_created():
    document = make_valid_document()

    assert document.document_id == "DOC-001"
    assert len(document.sections) == 2
    assert len(document.blocks) == 2


def test_section_text_uses_original_offsets():
    document = make_valid_document()

    assert document.get_section_text("methods") == ("Methods\nEvidence.")


def test_block_text_uses_original_offsets():
    document = make_valid_document()

    assert document.get_block_text("block-002") == "Evidence."


def test_nested_section_must_be_contained_by_parent():
    text = "Methods\nDetails\nEvidence."

    document = StructuredDocument(
        document_id="DOC-002",
        canonical_text=text,
        sections=[
            DocumentSection(
                section_id="methods",
                heading="Methods",
                level=2,
                start=0,
                end=len(text),
                heading_start=0,
                heading_end=7,
            ),
            DocumentSection(
                section_id="details",
                heading="Details",
                level=3,
                start=8,
                end=len(text),
                heading_start=8,
                heading_end=15,
                parent_section_id="methods",
            ),
        ],
    )

    assert len(document.sections) == 2


def test_heading_must_match_canonical_text():
    document = make_valid_document()
    data = document.model_dump()

    data["sections"][1]["heading"] = "Wrong heading"

    with pytest.raises(ValidationError, match="does not match"):
        StructuredDocument.model_validate(data)


def test_block_must_match_canonical_text():
    document = make_valid_document()
    data = document.model_dump()

    data["blocks"][0]["text"] = "Other"

    with pytest.raises(ValidationError, match="does not match"):
        StructuredDocument.model_validate(data)


def test_unknown_parent_section_is_rejected():
    text = "Methods\nDetails"

    with pytest.raises(ValidationError, match="Unknown parent"):
        StructuredDocument(
            document_id="DOC-003",
            canonical_text=text,
            sections=[
                DocumentSection(
                    section_id="details",
                    heading="Details",
                    level=3,
                    start=8,
                    end=len(text),
                    heading_start=8,
                    heading_end=15,
                    parent_section_id="missing",
                )
            ],
        )


def test_overlapping_sibling_sections_are_rejected():
    with pytest.raises(ValidationError, match="overlap"):
        StructuredDocument(
            document_id="DOC-004",
            canonical_text="A" * 20,
            sections=[
                DocumentSection(
                    section_id="first",
                    level=1,
                    start=0,
                    end=12,
                ),
                DocumentSection(
                    section_id="second",
                    level=1,
                    start=10,
                    end=20,
                ),
            ],
        )


def test_block_cannot_reference_unknown_section():
    text = "Evidence."

    with pytest.raises(ValidationError, match="unknown section"):
        StructuredDocument(
            document_id="DOC-005",
            canonical_text=text,
            blocks=[
                ContentBlock(
                    block_id="block-001",
                    block_type="paragraph",
                    text=text,
                    start=0,
                    end=len(text),
                    section_id="missing",
                )
            ],
        )


def test_annotations_are_preserved_separately():
    document = make_valid_document()

    data = document.model_dump()
    data["annotations"] = [
        {
            "annotation_id": "ANN-001",
            "category": "maintenance_template",
            "text": "This article needs improvement.",
            "section_id": "methods",
            "source_element_id": "maintenance-001",
        }
    ]

    result = StructuredDocument.model_validate(data)

    assert result.annotations[0].category == "maintenance_template"
    assert result.annotations[0].text == ("This article needs improvement.")


def test_duplicate_section_ids_are_rejected():
    with pytest.raises(ValidationError, match="unique"):
        StructuredDocument(
            document_id="DOC-006",
            canonical_text="A" * 20,
            sections=[
                DocumentSection(
                    section_id="duplicate",
                    level=1,
                    start=0,
                    end=10,
                ),
                DocumentSection(
                    section_id="duplicate",
                    level=1,
                    start=10,
                    end=20,
                ),
            ],
        )


def test_missing_section_lookup_raises_key_error():
    document = make_valid_document()

    with pytest.raises(KeyError):
        document.get_section_text("missing")
