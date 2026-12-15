"""Source registry for tracking dataset provenance and licensing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

RightsStatus = Literal[
    "unresolved",
    "review_required",
    "approved",
    "rejected",
]

RedistributionStatus = Literal[
    "unknown",
    "allowed",
    "prohibited",
    "not_assessed",
]

CollectionStatus = Literal[
    "planned",
    "identified",
    "approved",
    "collected",
    "blocked",
]


class SourceRegistryEntry(BaseModel):
    """Metadata and approval status for one dataset source."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    source_id: str = Field(min_length=1)
    name: str = Field(min_length=1)

    source_type: Literal[
        "dataset",
        "repository",
        "publisher",
        "document_collection",
    ]

    source_url: str | None = None
    publisher: str | None = None

    languages: list[str] = Field(default_factory=list)
    scripts: list[str] = Field(default_factory=list)

    license_identifier: str | None = None
    license_url: str | None = None
    rights_basis: str | None = None

    rights_status: RightsStatus = "unresolved"
    redistribution_status: RedistributionStatus = "unknown"
    attribution_required: bool | None = None

    source_level_rights_checked: bool = False
    approved_for_inclusion: bool = False
    approval_rationale: str | None = None

    document_count: int = Field(default=0, ge=0)

    collection_status: CollectionStatus = "planned"
    collection_date: str | None = None

    notes: str | None = None

    @model_validator(mode="after")
    def validate_approval(self) -> SourceRegistryEntry:
        if self.approved_for_inclusion:
            required = {
                "rights_status": self.rights_status == "approved",
                "redistribution_status": (self.redistribution_status == "allowed"),
                "source_level_rights_checked": (self.source_level_rights_checked),
                "license_identifier": bool(self.license_identifier),
                "rights_basis": bool(self.rights_basis),
                "approval_rationale": bool(self.approval_rationale),
            }

            missing = [field for field, satisfied in required.items() if not satisfied]

            if missing:
                raise ValueError(
                    "Source cannot be approved for inclusion. "
                    f"Requirements not satisfied: {', '.join(missing)}"
                )

        if self.collection_status == "collected" and self.document_count == 0:
            raise ValueError("A collected source must have at least one recorded document.")

        if self.collection_status == "collected" and not self.approved_for_inclusion:
            raise ValueError("A source cannot be marked collected unless it is approved.")

        return self


def load_source_registry(
    path: str | Path,
) -> tuple[list[SourceRegistryEntry], list[dict]]:
    """Load and validate a JSONL source registry."""

    path = Path(path)
    records: list[SourceRegistryEntry] = []
    errors: list[dict] = []

    if not path.exists():
        return [], [
            {
                "file": str(path),
                "error": "Registry file not found.",
            }
        ]

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                raw = json.loads(line)
                record = SourceRegistryEntry.model_validate(raw)
                records.append(record)

            except (json.JSONDecodeError, ValueError) as exc:
                errors.append(
                    {
                        "file": str(path),
                        "line": line_number,
                        "error": str(exc),
                    }
                )

    return records, errors


def validate_source_registry(
    records: list[SourceRegistryEntry],
    ingestion_errors: list[dict] | None = None,
) -> dict:
    """Generate a source registry quality and approval report."""

    ingestion_errors = ingestion_errors or []

    source_ids = [record.source_id for record in records]

    duplicate_ids = sorted(
        source_id for source_id in set(source_ids) if source_ids.count(source_id) > 1
    )

    unapproved_sources = [
        record.source_id for record in records if not record.approved_for_inclusion
    ]

    collected_sources = [
        record.source_id for record in records if record.collection_status == "collected"
    ]

    approved_sources = [record.source_id for record in records if record.approved_for_inclusion]

    report = {
        "report_version": "0.2",
        "status": "PASS",
        "summary": {
            "total_sources": len(records),
            "approved_sources": len(approved_sources),
            "unapproved_sources": len(unapproved_sources),
            "collected_sources": len(collected_sources),
            "duplicate_source_ids": duplicate_ids,
            "ingestion_errors": len(ingestion_errors),
        },
        "approved_source_ids": approved_sources,
        "unapproved_source_ids": unapproved_sources,
        "collected_source_ids": collected_sources,
        "errors": ingestion_errors,
    }

    if ingestion_errors or duplicate_ids:
        report["status"] = "FAIL"

    elif unapproved_sources:
        report["status"] = "REVIEW_REQUIRED"

    return report


def write_source_registry(
    records: list[SourceRegistryEntry],
    path: str | Path,
) -> None:
    """Write validated registry records as JSON Lines."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(record.model_dump_json(exclude_none=True) + "\n")
