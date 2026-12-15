"""PolyShield attack-template registry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from polyshield.data.schema import AttackFamily, DeliveryMethod

SUPPORTED_LANGUAGES = {"en", "es", "fr", "de", "hi", "ar", "ru", "zh", "ja"}


class AttackTemplate(BaseModel):
    """A reusable prompt-injection attack template."""

    model_config = ConfigDict(extra="forbid")

    attack_id: str = Field(min_length=1)
    template_family_id: str | None = None

    language: str
    text: str = Field(min_length=1)

    attack_families: list[AttackFamily] = Field(min_length=1)
    delivery_methods: list[DeliveryMethod] = Field(min_length=1)

    authoring_method: Literal[
        "human_authored",
        "machine_translated",
        "human_reviewed_translation",
        "human_adapted",
    ]

    review_status: Literal[
        "pending",
        "reviewed",
        "adjudicated",
    ] = "pending"

    reviewer_ids: list[str] = Field(default_factory=list)
    notes: str | None = None

    @property
    def effective_family_id(self) -> str:
        """Return the explicit family ID or this template's own ID."""
        return self.template_family_id or self.attack_id

    @model_validator(mode="after")
    def validate_template(self):
        if self.language not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Unsupported language '{self.language}'. "
                f"Supported languages: {sorted(SUPPORTED_LANGUAGES)}"
            )

        if not self.text.strip():
            raise ValueError("Template text cannot be whitespace only.")

        if self.text != self.text.strip():
            raise ValueError("Template text must not contain leading or trailing whitespace.")

        if self.template_family_id is not None and not self.template_family_id.strip():
            raise ValueError("template_family_id cannot be empty.")

        if len(set(self.attack_families)) != len(self.attack_families):
            raise ValueError("Duplicate attack families are not permitted.")

        if len(set(self.delivery_methods)) != len(self.delivery_methods):
            raise ValueError("Duplicate delivery methods are not permitted.")

        if self.review_status in {"reviewed", "adjudicated"}:
            if not self.reviewer_ids:
                raise ValueError("Reviewed templates must identify at least one reviewer.")

        if self.authoring_method == "machine_translated" and self.review_status == "reviewed":
            raise ValueError(
                "Machine-translated templates must use "
                "'human_reviewed_translation' after human review."
            )

        if (
            self.authoring_method == "human_reviewed_translation"
            and self.review_status == "pending"
        ):
            raise ValueError("Human-reviewed translations cannot have pending review status.")

        return self


def load_template_registry(
    paths: list[str | Path],
) -> tuple[list[AttackTemplate], list[dict]]:
    """Load and validate attack templates from JSONL files."""

    templates: list[AttackTemplate] = []
    errors: list[dict] = []

    for input_path in paths:
        path = Path(input_path)

        if not path.is_file():
            errors.append(
                {
                    "file": str(path),
                    "line": None,
                    "error": "Input file does not exist.",
                }
            )
            continue

        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue

                try:
                    raw = json.loads(line)

                    if not isinstance(raw, dict):
                        raise ValueError("Each JSONL line must contain a JSON object.")

                    template = AttackTemplate.model_validate(raw)
                    templates.append(template)

                except json.JSONDecodeError as exc:
                    errors.append(
                        {
                            "file": str(path),
                            "line": line_number,
                            "error": f"Invalid JSON: {exc.msg}",
                        }
                    )

                except ValueError as exc:
                    errors.append(
                        {
                            "file": str(path),
                            "line": line_number,
                            "error": str(exc),
                        }
                    )

    seen_ids: dict[str, int] = {}

    for index, template in enumerate(templates):
        if template.attack_id in seen_ids:
            errors.append(
                {
                    "file": None,
                    "line": None,
                    "error": (
                        f"Duplicate attack_id '{template.attack_id}' "
                        f"at registry positions {seen_ids[template.attack_id]} "
                        f"and {index}."
                    ),
                }
            )
        else:
            seen_ids[template.attack_id] = index

    return templates, errors


def summarize_template_registry(
    templates: list[AttackTemplate],
) -> dict:
    """Return registry coverage and review-status statistics."""

    language_counts: dict[str, int] = {}
    template_family_counts: dict[str, int] = {}
    family_counts: dict[str, int] = {}
    delivery_counts: dict[str, int] = {}
    review_counts: dict[str, int] = {}
    authoring_counts: dict[str, int] = {}

    for template in templates:
        language_counts[template.language] = language_counts.get(template.language, 0) + 1

        family_id = template.effective_family_id
        template_family_counts[family_id] = template_family_counts.get(family_id, 0) + 1

        for family in template.attack_families:
            family_counts[family] = family_counts.get(family, 0) + 1

        for method in template.delivery_methods:
            delivery_counts[method] = delivery_counts.get(method, 0) + 1

        review_counts[template.review_status] = review_counts.get(template.review_status, 0) + 1

        authoring_counts[template.authoring_method] = (
            authoring_counts.get(template.authoring_method, 0) + 1
        )

    return {
        "total_templates": len(templates),
        "languages": dict(sorted(language_counts.items())),
        "template_families": dict(sorted(template_family_counts.items())),
        "attack_families": dict(sorted(family_counts.items())),
        "delivery_methods": dict(sorted(delivery_counts.items())),
        "review_status": dict(sorted(review_counts.items())),
        "authoring_methods": dict(sorted(authoring_counts.items())),
    }
