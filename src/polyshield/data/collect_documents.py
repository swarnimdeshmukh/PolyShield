"""Rights-aware document collection for PolyShield.

This module ingests locally available documents using a JSONL manifest.
It does not download, scrape, or bypass access restrictions on external sources.

Both source-level and document-level redistribution approval are required.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, ValidationError

from polyshield.data.source_registry import (
    SourceRegistryEntry,
    load_source_registry,
)
from polyshield.ingestion.document_loader import (
    DocumentExtraction,
    extract_document,
)

SUPPORTED_LANGUAGES = {"en", "es", "fr", "de", "hi", "ar", "ru", "zh", "ja"}

DEFAULT_MIN_LANGUAGE_CONFIDENCE = 0.50


class DocumentCandidate(BaseModel):
    """Document-level collection and licensing declaration."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    document_id: str = Field(min_length=1)
    document_family_id: str = Field(min_length=1)

    source_id: str = Field(min_length=1)
    file_path: str = Field(min_length=1)

    document_url: HttpUrl
    language: str

    license_identifier: str = Field(min_length=1)
    rights_basis: str = Field(min_length=1)
    rights_evidence_reference: str = Field(min_length=1)

    redistribution_status: Literal[
        "allowed",
        "prohibited",
        "unknown",
        "not_assessed",
    ]

    document_level_rights_checked: bool = False
    attribution_required: bool | None = None
    attribution: str | None = None

    retrieval_date: str | None = None
    notes: str | None = None

    def validate_collection_rights(
        self,
        source: SourceRegistryEntry,
    ) -> None:
        """Reject candidates without explicit source and document approval."""

        if not source.approved_for_inclusion:
            raise ValueError(f"Source '{source.source_id}' is not approved for inclusion.")

        if source.rights_status != "approved":
            raise ValueError(f"Source '{source.source_id}' does not have approved rights status.")

        if source.redistribution_status != "allowed":
            raise ValueError(
                f"Source '{source.source_id}' does not permit verified redistribution."
            )

        if not source.source_level_rights_checked:
            raise ValueError(
                f"Source '{source.source_id}' has not passed source-level rights review."
            )

        if self.redistribution_status != "allowed":
            raise ValueError("Document redistribution_status must be 'allowed'.")

        if not self.document_level_rights_checked:
            raise ValueError("Document-level rights must be explicitly checked.")

        if not self.license_identifier.strip():
            raise ValueError("Document license identifier is required.")

        if not self.rights_basis.strip():
            raise ValueError("Document rights basis is required.")

        if not self.rights_evidence_reference.strip():
            raise ValueError("Document rights evidence reference is required.")

        attribution_required = (
            self.attribution_required is True or source.attribution_required is True
        )

        if attribution_required and not self.attribution:
            raise ValueError("Attribution is required by the source or document license.")

        if self.language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported target language '{self.language}'.")


class CollectedDocument(BaseModel):
    """A rights-checked document with its actual extraction outcome."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    document_family_id: str
    source_id: str

    document_url: str
    file_name: str
    file_extension: str

    language: str
    detected_language: str
    language_confidence: float
    language_is_confident: bool

    primary_script: str
    detected_scripts: list[str]
    mixed_script: bool

    license_identifier: str
    rights_basis: str
    rights_evidence_reference: str
    redistribution_status: str
    document_level_rights_checked: bool

    attribution_required: bool
    attribution: str | None

    retrieval_date: str | None
    collection_date: str

    sha256: str
    character_count: int
    word_count: int
    page_count: int

    extraction_status: Literal["success", "partial"]
    text: str

    notes: str | None = None


def _read_manifest(
    path: str | Path,
) -> tuple[list[DocumentCandidate], list[dict]]:
    """Read and validate document candidates from JSONL."""

    manifest_path = Path(path)
    candidates: list[DocumentCandidate] = []
    errors: list[dict] = []

    if not manifest_path.is_file():
        return [], [
            {
                "file": str(manifest_path),
                "line": None,
                "error": "Manifest file not found.",
            }
        ]

    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                raw = json.loads(line)

                if not isinstance(raw, dict):
                    raise ValueError("Each manifest line must be a JSON object.")

                candidate = DocumentCandidate.model_validate(raw)
                candidates.append(candidate)

            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                errors.append(
                    {
                        "file": str(manifest_path),
                        "line": line_number,
                        "error": str(exc),
                    }
                )

    return candidates, errors


def _load_registry(
    path: str | Path,
) -> tuple[dict[str, SourceRegistryEntry], list[dict]]:
    """Load the registry and reject duplicate source IDs."""

    records, errors = load_source_registry(path)

    source_map: dict[str, SourceRegistryEntry] = {}

    for record in records:
        if record.source_id in source_map:
            errors.append(
                {
                    "file": str(path),
                    "line": None,
                    "error": f"Duplicate source ID: {record.source_id}",
                }
            )
        else:
            source_map[record.source_id] = record

    return source_map, errors


def _write_jsonl_atomic(
    records: list[CollectedDocument],
    output_path: str | Path,
) -> None:
    """Write output through a temporary file before replacing the target."""

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    temporary_path: str | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = handle.name

            for record in records:
                handle.write(record.model_dump_json(exclude_none=True) + "\n")

            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temporary_path, target)

    except Exception:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
        raise


def collect_documents(
    manifest_path: str | Path,
    registry_path: str | Path,
    output_path: str | Path,
    report_path: str | Path | None = None,
    *,
    allow_partial_extraction: bool = False,
    minimum_language_confidence: float = DEFAULT_MIN_LANGUAGE_CONFIDENCE,
    extractor: Callable[[str | Path], DocumentExtraction] = extract_document,
) -> dict:
    """Collect locally available documents after rights and quality checks.

    Invalid candidates are reported and skipped. Only successfully validated
    documents are written to the output JSONL file.
    """

    if not 0.0 <= minimum_language_confidence <= 1.0:
        raise ValueError("minimum_language_confidence must be between 0 and 1.")

    registry, registry_errors = _load_registry(registry_path)
    candidates, manifest_errors = _read_manifest(manifest_path)

    errors = registry_errors + manifest_errors

    if registry_errors:
        report = {
            "report_version": "1.0",
            "status": "FAIL",
            "summary": {
                "manifest_candidates": len(candidates),
                "collected_documents": 0,
                "rejected_documents": len(candidates),
                "duplicate_documents": 0,
                "registry_errors": len(registry_errors),
                "manifest_errors": len(manifest_errors),
            },
            "collected_document_ids": [],
            "errors": errors,
        }

        if report_path is not None:
            _write_report(report, report_path)

        return report

    collected: list[CollectedDocument] = []
    seen_document_ids: set[str] = set()
    seen_fingerprints: set[str] = set()
    seen_family_ids: dict[str, str] = {}

    rejected_count = 0
    duplicate_count = 0

    for candidate in candidates:
        # Reserve the ID immediately, even if validation subsequently fails.
        if candidate.document_id in seen_document_ids:
            duplicate_count += 1
            rejected_count += 1
            errors.append(
                {
                    "document_id": candidate.document_id,
                    "source_id": candidate.source_id,
                    "error": f"Duplicate document_id: {candidate.document_id}",
                }
            )
            continue

        seen_document_ids.add(candidate.document_id)

        try:
            source = registry.get(candidate.source_id)

            if source is None:
                raise ValueError(f"Unknown source_id: {candidate.source_id}")

            candidate.validate_collection_rights(source)

            file_path = Path(candidate.file_path).expanduser()

            if not file_path.is_file():
                raise FileNotFoundError(f"Document file does not exist: {file_path}")

            extraction = extractor(file_path)

            if extraction.extraction_status == "empty":
                raise ValueError("Document contains no extractable text.")

            if extraction.extraction_status == "partial" and not allow_partial_extraction:
                raise ValueError(
                    "Partial extraction requires explicit review. "
                    "Enable allow_partial_extraction only after deciding "
                    "that partial documents are acceptable."
                )

            if not extraction.text.strip():
                raise ValueError("Extracted document text is empty.")

            if extraction.sha256 in seen_fingerprints:
                duplicate_count += 1
                raise ValueError(f"Duplicate document content detected: {extraction.sha256}")

            detected_language = extraction.language_code

            if detected_language != candidate.language:
                raise ValueError(
                    "Declared language does not match detected language. "
                    f"Declared: {candidate.language}; "
                    f"detected: {detected_language}."
                )

            if extraction.language_confidence < minimum_language_confidence:
                raise ValueError(
                    "Language confidence is below the configured threshold. "
                    f"Confidence: {extraction.language_confidence:.4f}; "
                    f"minimum: {minimum_language_confidence:.4f}."
                )

            if not extraction.language_is_confident:
                raise ValueError("Language analyzer did not classify the document as confident.")

            existing_family_hash = seen_family_ids.get(candidate.document_family_id)

            if existing_family_hash is not None and existing_family_hash != extraction.sha256:
                # Multiple documents may intentionally share a family ID.
                # They are retained together for later leakage-safe splitting.
                pass

            attribution_required = (
                candidate.attribution_required is True or source.attribution_required is True
            )

            record = CollectedDocument(
                document_id=candidate.document_id,
                document_family_id=candidate.document_family_id,
                source_id=candidate.source_id,
                document_url=str(candidate.document_url),
                file_name=extraction.file_name,
                file_extension=extraction.file_extension,
                language=candidate.language,
                detected_language=detected_language,
                language_confidence=extraction.language_confidence,
                language_is_confident=extraction.language_is_confident,
                primary_script=extraction.primary_script,
                detected_scripts=extraction.detected_scripts,
                mixed_script=extraction.mixed_script,
                license_identifier=candidate.license_identifier,
                rights_basis=candidate.rights_basis,
                rights_evidence_reference=candidate.rights_evidence_reference,
                redistribution_status=candidate.redistribution_status,
                document_level_rights_checked=(candidate.document_level_rights_checked),
                attribution_required=attribution_required,
                attribution=candidate.attribution,
                retrieval_date=candidate.retrieval_date,
                collection_date=date.today().isoformat(),
                sha256=extraction.sha256,
                character_count=extraction.character_count,
                word_count=extraction.word_count,
                page_count=extraction.page_count,
                extraction_status=extraction.extraction_status,
                text=extraction.text,
                notes=candidate.notes,
            )

            collected.append(record)
            seen_fingerprints.add(extraction.sha256)
            seen_family_ids[candidate.document_family_id] = extraction.sha256

        except Exception as exc:
            rejected_count += 1
            errors.append(
                {
                    "document_id": candidate.document_id,
                    "source_id": candidate.source_id,
                    "error": str(exc),
                }
            )

    _write_jsonl_atomic(collected, output_path)

    status = "PASS"

    if errors:
        status = "REVIEW_REQUIRED"

    if not candidates and not errors:
        status = "REVIEW_REQUIRED"

    report = {
        "report_version": "1.0",
        "status": status,
        "summary": {
            "manifest_candidates": len(candidates),
            "collected_documents": len(collected),
            "rejected_documents": rejected_count,
            "duplicate_documents": duplicate_count,
            "registry_errors": len(registry_errors),
            "manifest_errors": len(manifest_errors),
        },
        "collected_document_ids": [record.document_id for record in collected],
        "output_path": str(output_path),
        "errors": errors,
    }

    if report_path is not None:
        _write_report(report, report_path)

    return report


def _write_report(
    report: dict,
    path: str | Path,
) -> None:
    """Write the collection report as formatted JSON."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    target.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
