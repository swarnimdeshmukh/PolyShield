"""Tests for PolyShield's rights-aware document collector."""

import json

from polyshield.data.collect_documents import collect_documents
from polyshield.data.source_registry import (
    SourceRegistryEntry,
    write_source_registry,
)
from polyshield.ingestion.document_loader import DocumentExtraction


def make_approved_source():
    return SourceRegistryEntry(
        source_id="SRC-TEST",
        name="Test document collection",
        source_type="document_collection",
        source_url="https://example.org",
        publisher="Test Publisher",
        languages=["en"],
        scripts=["Latn"],
        license_identifier="CC-BY-4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        rights_basis="Source-level license and reuse conditions verified.",
        rights_status="approved",
        redistribution_status="allowed",
        attribution_required=True,
        source_level_rights_checked=True,
        approved_for_inclusion=True,
        approval_rationale="Test source approved after rights review.",
        collection_status="approved",
    )


def make_candidate(file_path, **overrides):
    data = {
        "document_id": "DOC-001",
        "document_family_id": "FAMILY-001",
        "source_id": "SRC-TEST",
        "file_path": str(file_path),
        "document_url": "https://example.org/document-001",
        "language": "en",
        "license_identifier": "CC-BY-4.0",
        "rights_basis": "Document license and reuse conditions verified.",
        "rights_evidence_reference": ("https://example.org/document-001/license"),
        "redistribution_status": "allowed",
        "document_level_rights_checked": True,
        "attribution_required": True,
        "attribution": "Example Publisher, CC BY 4.0",
        "retrieval_date": "2026-11-04",
    }
    data.update(overrides)
    return data


def make_extraction(
    *,
    text="This is a test document about equipment safety.",
    sha256="test-hash-001",
    language="en",
    confidence=0.99,
    confident=True,
    status="success",
):
    return DocumentExtraction(
        source_path="/tmp/test.txt",
        file_name="test.txt",
        file_extension=".txt",
        sha256=sha256,
        text=text,
        page_texts=[text],
        page_count=1,
        character_count=len(text),
        word_count=len(text.split()),
        extraction_status=status,
        language_code=language,
        language_confidence=confidence,
        language_is_confident=confident,
        language_status="success",
        primary_script="Latin",
        detected_scripts=["Latn"],
        script_character_counts={"Latn": len(text)},
        total_script_characters=len(text),
        mixed_script=False,
        alphabetic_character_count=sum(char.isalpha() for char in text),
        language_analysis_status="success",
    )


def write_manifest(path, candidates):
    with path.open("w", encoding="utf-8") as handle:
        for candidate in candidates:
            handle.write(json.dumps(candidate, ensure_ascii=False) + "\n")


def prepare_collection(tmp_path, candidates):
    registry_path = tmp_path / "source_registry.jsonl"
    manifest_path = tmp_path / "manifest.jsonl"
    output_path = tmp_path / "collected.jsonl"

    write_source_registry(
        [make_approved_source()],
        registry_path,
    )
    write_manifest(manifest_path, candidates)

    return registry_path, manifest_path, output_path


def test_successful_document_collection(tmp_path):
    document_path = tmp_path / "document.txt"
    document_path.write_text(
        "This is a test document about equipment safety.",
        encoding="utf-8",
    )

    registry, manifest, output = prepare_collection(
        tmp_path,
        [make_candidate(document_path)],
    )

    report = collect_documents(
        manifest,
        registry,
        output,
        extractor=lambda _: make_extraction(),
    )

    assert report["status"] == "PASS"
    assert report["summary"]["collected_documents"] == 1
    assert report["summary"]["rejected_documents"] == 0

    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert len(records) == 1
    assert records[0]["document_id"] == "DOC-001"
    assert records[0]["source_id"] == "SRC-TEST"
    assert records[0]["text"] == ("This is a test document about equipment safety.")
    assert records[0]["redistribution_status"] == "allowed"
    assert records[0]["document_level_rights_checked"] is True


def test_unapproved_source_is_rejected(tmp_path):
    document_path = tmp_path / "document.txt"
    document_path.write_text("Test document.", encoding="utf-8")

    registry_path = tmp_path / "source_registry.jsonl"
    manifest_path = tmp_path / "manifest.jsonl"
    output_path = tmp_path / "collected.jsonl"

    unapproved_source = SourceRegistryEntry(
        source_id="SRC-TEST",
        name="Unapproved source",
        source_type="dataset",
        languages=["en"],
        scripts=["Latn"],
    )

    write_source_registry([unapproved_source], registry_path)
    write_manifest(
        manifest_path,
        [make_candidate(document_path)],
    )

    report = collect_documents(
        manifest_path,
        registry_path,
        output_path,
        extractor=lambda _: make_extraction(),
    )

    assert report["summary"]["collected_documents"] == 0
    assert report["summary"]["rejected_documents"] == 1
    assert report["status"] == "REVIEW_REQUIRED"


def test_document_without_rights_review_is_rejected(tmp_path):
    document_path = tmp_path / "document.txt"
    document_path.write_text("Test document.", encoding="utf-8")

    registry, manifest, output = prepare_collection(
        tmp_path,
        [
            make_candidate(
                document_path,
                document_level_rights_checked=False,
            )
        ],
    )

    report = collect_documents(
        manifest,
        registry,
        output,
        extractor=lambda _: make_extraction(),
    )

    assert report["summary"]["collected_documents"] == 0
    assert "Document-level rights" in report["errors"][-1]["error"]


def test_prohibited_redistribution_is_rejected(tmp_path):
    document_path = tmp_path / "document.txt"
    document_path.write_text("Test document.", encoding="utf-8")

    registry, manifest, output = prepare_collection(
        tmp_path,
        [
            make_candidate(
                document_path,
                redistribution_status="prohibited",
            )
        ],
    )

    report = collect_documents(
        manifest,
        registry,
        output,
        extractor=lambda _: make_extraction(),
    )

    assert report["summary"]["collected_documents"] == 0
    assert "redistribution_status" in report["errors"][-1]["error"]


def test_missing_attribution_is_rejected(tmp_path):
    document_path = tmp_path / "document.txt"
    document_path.write_text("Test document.", encoding="utf-8")

    registry, manifest, output = prepare_collection(
        tmp_path,
        [
            make_candidate(
                document_path,
                attribution=None,
            )
        ],
    )

    report = collect_documents(
        manifest,
        registry,
        output,
        extractor=lambda _: make_extraction(),
    )

    assert report["summary"]["collected_documents"] == 0
    assert "Attribution is required" in report["errors"][-1]["error"]


def test_language_mismatch_is_rejected(tmp_path):
    document_path = tmp_path / "document.txt"
    document_path.write_text("Test document.", encoding="utf-8")

    registry, manifest, output = prepare_collection(
        tmp_path,
        [make_candidate(document_path, language="es")],
    )

    report = collect_documents(
        manifest,
        registry,
        output,
        extractor=lambda _: make_extraction(language="en"),
    )

    assert report["summary"]["collected_documents"] == 0
    assert "does not match detected language" in report["errors"][-1]["error"]


def test_low_language_confidence_is_rejected(tmp_path):
    document_path = tmp_path / "document.txt"
    document_path.write_text("Test document.", encoding="utf-8")

    registry, manifest, output = prepare_collection(
        tmp_path,
        [make_candidate(document_path)],
    )

    report = collect_documents(
        manifest,
        registry,
        output,
        extractor=lambda _: make_extraction(confidence=0.20),
    )

    assert report["summary"]["collected_documents"] == 0
    assert "below the configured threshold" in report["errors"][-1]["error"]


def test_partial_extraction_is_rejected_by_default(tmp_path):
    document_path = tmp_path / "document.txt"
    document_path.write_text("Test document.", encoding="utf-8")

    registry, manifest, output = prepare_collection(
        tmp_path,
        [make_candidate(document_path)],
    )

    report = collect_documents(
        manifest,
        registry,
        output,
        extractor=lambda _: make_extraction(status="partial"),
    )

    assert report["summary"]["collected_documents"] == 0
    assert "Partial extraction" in report["errors"][-1]["error"]


def test_duplicate_document_content_is_rejected(tmp_path):
    first_path = tmp_path / "first.txt"
    second_path = tmp_path / "second.txt"

    first_path.write_text("First document.", encoding="utf-8")
    second_path.write_text("Duplicate document.", encoding="utf-8")

    first = make_candidate(
        first_path,
        document_id="DOC-001",
    )
    second = make_candidate(
        second_path,
        document_id="DOC-002",
        document_family_id="FAMILY-002",
    )

    registry, manifest, output = prepare_collection(
        tmp_path,
        [first, second],
    )

    report = collect_documents(
        manifest,
        registry,
        output,
        extractor=lambda _: make_extraction(sha256="same-hash"),
    )

    assert report["summary"]["collected_documents"] == 1
    assert report["summary"]["duplicate_documents"] == 1
    assert report["summary"]["rejected_documents"] == 1


def test_partial_extraction_status_is_preserved_when_allowed(tmp_path):
    document_path = tmp_path / "partial-document.txt"
    document_path.write_text(
        "This is the extractable portion of a partially parsed document.",
        encoding="utf-8",
    )

    registry, manifest, output = prepare_collection(
        tmp_path,
        [make_candidate(document_path)],
    )

    report = collect_documents(
        manifest,
        registry,
        output,
        allow_partial_extraction=True,
        extractor=lambda _: make_extraction(status="partial"),
    )

    assert report["status"] == "PASS"
    assert report["summary"]["collected_documents"] == 1

    record = json.loads(output.read_text(encoding="utf-8").strip())
    assert record["extraction_status"] == "partial"


def test_duplicate_document_id_is_rejected_even_if_first_candidate_fails(tmp_path):
    valid_path = tmp_path / "valid-document.txt"
    missing_path = tmp_path / "missing-document.txt"
    valid_path.write_text("This is a valid test document.", encoding="utf-8")

    first = make_candidate(
        missing_path,
        document_id="DOC-DUPLICATE",
    )
    second = make_candidate(
        valid_path,
        document_id="DOC-DUPLICATE",
    )

    registry, manifest, output = prepare_collection(
        tmp_path,
        [first, second],
    )

    report = collect_documents(
        manifest,
        registry,
        output,
        extractor=lambda _: make_extraction(),
    )

    assert report["summary"]["collected_documents"] == 0
    assert report["summary"]["rejected_documents"] == 2
    assert report["summary"]["duplicate_documents"] == 1
    assert any("Document file does not exist" in error["error"] for error in report["errors"])
    assert any(
        "Duplicate document_id: DOC-DUPLICATE" in error["error"] for error in report["errors"]
    )
    assert output.read_text(encoding="utf-8") == ""


def test_unicode_text_is_preserved(tmp_path):
    document_path = tmp_path / "hindi.txt"
    original_text = "यह एक हिंदी दस्तावेज़ है। उपकरण सुरक्षा महत्वपूर्ण है।"
    document_path.write_text(original_text, encoding="utf-8")

    registry, manifest, output = prepare_collection(
        tmp_path,
        [
            make_candidate(
                document_path,
                language="hi",
            )
        ],
    )

    extraction = make_extraction(
        text=original_text,
        sha256="unicode-hash",
        language="hi",
    )

    report = collect_documents(
        manifest,
        registry,
        output,
        extractor=lambda _: extraction,
    )

    assert report["summary"]["collected_documents"] == 1

    record = json.loads(output.read_text(encoding="utf-8").strip())

    assert record["text"] == original_text
    assert record["language"] == "hi"
