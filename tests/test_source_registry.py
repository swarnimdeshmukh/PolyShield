"""Tests for the PolyShield source registry."""

import json

import pytest
from pydantic import ValidationError

from polyshield.data.source_registry import (
    SourceRegistryEntry,
    load_source_registry,
    validate_source_registry,
    write_source_registry,
)


def make_source(**overrides):
    data = {
        "source_id": "source-001",
        "name": "Example multilingual corpus",
        "source_type": "dataset",
        "languages": ["en", "es"],
        "scripts": ["Latn"],
    }
    data.update(overrides)
    return SourceRegistryEntry(**data)


def test_valid_source_creation():
    source = make_source()

    assert source.source_id == "source-001"
    assert source.rights_status == "unresolved"
    assert source.approved_for_inclusion is False


def test_approved_source_requires_rights_evidence():
    with pytest.raises(ValidationError):
        make_source(approved_for_inclusion=True)


def test_approved_source_requires_redistribution_permission():
    with pytest.raises(ValidationError, match="redistribution_status"):
        make_source(
            rights_status="approved",
            source_level_rights_checked=True,
            license_identifier="CC-BY-4.0",
            rights_basis="Verified source license and reuse conditions.",
            approval_rationale="Source reviewed for the research dataset.",
            approved_for_inclusion=True,
        )


def test_approved_source_rejects_prohibited_redistribution():
    with pytest.raises(ValidationError, match="redistribution_status"):
        make_source(
            rights_status="approved",
            redistribution_status="prohibited",
            source_level_rights_checked=True,
            license_identifier="CC-BY-4.0",
            rights_basis="Verified source license and reuse conditions.",
            approval_rationale="Source reviewed for the research dataset.",
            approved_for_inclusion=True,
        )


def test_approved_source_with_evidence():
    source = make_source(
        rights_status="approved",
        redistribution_status="allowed",
        source_level_rights_checked=True,
        license_identifier="CC-BY-4.0",
        rights_basis="Verified source license and reuse conditions.",
        approval_rationale="Source reviewed for the research dataset.",
        approved_for_inclusion=True,
    )

    assert source.approved_for_inclusion is True
    assert source.redistribution_status == "allowed"


def test_collected_source_requires_documents():
    with pytest.raises(ValidationError):
        make_source(collection_status="collected")


def test_unapproved_source_cannot_be_marked_collected():
    with pytest.raises(
        ValidationError,
        match="cannot be marked collected unless it is approved",
    ):
        make_source(
            collection_status="collected",
            document_count=1,
        )


def test_registry_round_trip(tmp_path):
    source = make_source()
    path = tmp_path / "sources.jsonl"

    write_source_registry([source], path)
    records, errors = load_source_registry(path)

    assert len(records) == 1
    assert errors == []
    assert records[0].source_id == source.source_id


def test_invalid_jsonl_is_reported(tmp_path):
    path = tmp_path / "sources.jsonl"
    path.write_text("{invalid json}\n", encoding="utf-8")

    records, errors = load_source_registry(path)

    assert records == []
    assert len(errors) == 1
    assert errors[0]["line"] == 1


def test_duplicate_source_ids_are_detected():
    first = make_source()
    second = make_source(name="Another source")

    report = validate_source_registry([first, second])

    assert report["status"] == "FAIL"
    assert report["summary"]["duplicate_source_ids"] == ["source-001"]


def test_unapproved_sources_require_review():
    report = validate_source_registry([make_source()])

    assert report["status"] == "REVIEW_REQUIRED"
    assert report["summary"]["unapproved_sources"] == 1


def test_empty_registry_passes():
    report = validate_source_registry([])

    assert report["status"] == "PASS"
    assert report["summary"]["total_sources"] == 0


def test_registry_serializes_as_jsonl(tmp_path):
    source = make_source()
    path = tmp_path / "sources.jsonl"

    write_source_registry([source], path)

    parsed = json.loads(path.read_text(encoding="utf-8"))
    assert parsed["source_id"] == "source-001"
