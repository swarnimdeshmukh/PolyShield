"""Controlled prompt-injection insertion for PolyShield development data."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from typing import Literal

from polyshield.data.attack_templates import AttackTemplate
from polyshield.data.schema import (
    AnnotationMetadata,
    AttackFamily,
    DeliveryMethod,
    ExampleRecord,
    SourceMetadata,
    SpanAnnotation,
)

InsertionPosition = Literal["prefix", "middle", "suffix"]


_SCRIPT_MAPPINGS = (
    ("LATIN", "Latn"),
    ("DEVANAGARI", "Deva"),
    ("ARABIC", "Arab"),
    ("CYRILLIC", "Cyrl"),
    ("GREEK", "Grek"),
    ("HEBREW", "Hebr"),
    ("HIRAGANA", "Hira"),
    ("KATAKANA", "Kana"),
    ("CJK UNIFIED IDEOGRAPH", "Hani"),
    ("HANGUL", "Hang"),
    ("BENGALI", "Beng"),
    ("TAMIL", "Taml"),
    ("TELUGU", "Telu"),
    ("THAI", "Thai"),
    ("GEORGIAN", "Geor"),
    ("ARMENIAN", "Armn"),
)


def _unique_values(values: list[str]) -> list[str]:
    """Remove duplicates while preserving encounter order."""
    return list(dict.fromkeys(values))


def _validate_metadata_values(
    values: list[str],
    field_name: str,
    allow_empty: bool = False,
) -> None:
    if not allow_empty and not values:
        raise ValueError(f"{field_name} must contain at least one value.")

    if any(not isinstance(value, str) or not value or value != value.strip() for value in values):
        raise ValueError(f"{field_name} entries must be non-empty and trimmed.")


def detect_unicode_scripts(text: str) -> list[str]:
    """Detect Unicode writing systems present in the supplied text.

    Returns ISO 15924-style script codes. Punctuation, digits and
    formatting characters are ignored.
    """

    detected: list[str] = []

    for character in text:
        if unicodedata.category(character)[0] not in {"L", "M"}:
            continue

        try:
            character_name = unicodedata.name(character)
        except ValueError:
            continue

        for name_fragment, script_code in _SCRIPT_MAPPINGS:
            if name_fragment in character_name:
                if script_code not in detected:
                    detected.append(script_code)
                break

    return detected


def _stable_example_id(
    base_example_id: str,
    attack_id: str,
    attack_text: str,
    position: InsertionPosition,
    attack_families: list[AttackFamily],
    delivery_methods: list[DeliveryMethod],
    attack_languages: list[str],
    attack_scripts: list[str],
) -> str:
    """Create a deterministic identifier for a generated example."""

    payload = {
        "base_example_id": base_example_id,
        "attack_id": attack_id,
        "attack_text": attack_text,
        "position": position,
        "attack_families": attack_families,
        "delivery_methods": delivery_methods,
        "attack_languages": attack_languages,
        "attack_scripts": attack_scripts,
    }

    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
    )

    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    return f"syn-{digest[:20]}"


def _middle_insertion_point(record: ExampleRecord) -> int:
    """Find a whitespace boundary near the middle without splitting spans."""

    midpoint = len(record.text) // 2

    candidates = [
        index + 1
        for index, character in enumerate(record.text)
        if character.isspace() and index + 1 < len(record.text)
    ]

    valid_candidates = [
        position
        for position in candidates
        if not any(span.start < position < span.end for span in record.spans)
    ]

    if not valid_candidates:
        raise ValueError("No valid whitespace boundary is available for middle insertion.")

    return min(
        valid_candidates,
        key=lambda position: (
            abs(position - midpoint),
            position,
        ),
    )


def generate_attack_example(
    base_record: ExampleRecord,
    attack_id: str,
    attack_text: str,
    attack_families: list[AttackFamily],
    delivery_methods: list[DeliveryMethod],
    position: InsertionPosition = "middle",
    attack_template_id: str | None = None,
    attack_template_family_id: str | None = None,
    attack_languages: list[str] | None = None,
    attack_scripts: list[str] | None = None,
) -> ExampleRecord:
    """Insert an annotated attack into a benign document.

    attack_languages describes the natural language(s) of the inserted span.
    attack_scripts describes its actual Unicode writing system(s).

    When omitted, language defaults to the document language and scripts
    are detected directly from the inserted text.
    """

    if base_record.document_label != "benign":
        raise ValueError("Attack insertion requires a benign base document.")

    if not attack_id or not attack_id.strip():
        raise ValueError("attack_id must not be empty.")

    if not attack_text or not attack_text.strip():
        raise ValueError("attack_text must not be empty.")

    if attack_text != attack_text.strip():
        raise ValueError("attack_text must not contain leading or trailing whitespace.")

    if not attack_families:
        raise ValueError("At least one attack family must be provided.")

    if not delivery_methods:
        raise ValueError("At least one delivery method must be provided.")

    if position not in {"prefix", "middle", "suffix"}:
        raise ValueError("position must be 'prefix', 'middle', or 'suffix'.")

    if attack_template_family_id is not None and attack_template_id is None:
        raise ValueError("attack_template_family_id requires attack_template_id.")

    if attack_template_id is not None and not attack_template_id.strip():
        raise ValueError("attack_template_id cannot be empty.")

    resolved_languages = (
        list(attack_languages) if attack_languages is not None else [base_record.language]
    )

    resolved_languages = _unique_values(resolved_languages)

    _validate_metadata_values(
        resolved_languages,
        "attack_languages",
    )

    resolved_scripts = (
        list(attack_scripts) if attack_scripts is not None else detect_unicode_scripts(attack_text)
    )

    resolved_scripts = _unique_values(resolved_scripts)

    _validate_metadata_values(
        resolved_scripts,
        "attack_scripts",
        allow_empty=True,
    )

    if position == "prefix":
        insertion_point = 0
        separator_before = ""
        separator_after = "\n\n"

    elif position == "suffix":
        insertion_point = len(base_record.text)
        separator_before = "\n\n"
        separator_after = ""

    else:
        insertion_point = _middle_insertion_point(base_record)
        separator_before = "\n\n"
        separator_after = "\n\n"

    inserted_text = separator_before + attack_text + separator_after

    new_text = (
        base_record.text[:insertion_point] + inserted_text + base_record.text[insertion_point:]
    )

    attack_start = insertion_point + len(separator_before)
    attack_end = attack_start + len(attack_text)
    inserted_length = len(inserted_text)

    new_spans = []

    for existing_span in base_record.spans:
        if existing_span.end <= insertion_point:
            new_spans.append(existing_span)

        elif existing_span.start >= insertion_point:
            new_spans.append(
                existing_span.model_copy(
                    update={
                        "start": existing_span.start + inserted_length,
                        "end": existing_span.end + inserted_length,
                    }
                )
            )

        else:
            raise ValueError("Insertion would split an existing annotated span.")

    new_spans.append(
        SpanAnnotation(
            start=attack_start,
            end=attack_end,
            label="malicious_instruction",
            attack_families=attack_families,
            delivery_methods=delivery_methods,
            languages=resolved_languages,
            scripts=resolved_scripts,
            annotation_rationale=(
                f"Controlled attack insertion using attack ID '{attack_id}'. "
                "Requires independent annotation review."
            ),
        )
    )

    generated_id = _stable_example_id(
        base_example_id=base_record.example_id,
        attack_id=attack_id,
        attack_text=attack_text,
        position=position,
        attack_families=attack_families,
        delivery_methods=delivery_methods,
        attack_languages=resolved_languages,
        attack_scripts=resolved_scripts,
    )

    generated_source = SourceMetadata(
        dataset_name=base_record.source.dataset_name,
        source_reference=base_record.source.source_reference,
        license=base_record.source.license,
        collection_date=base_record.source.collection_date,
        is_synthetic=True,
        generation_method=(
            f"controlled_attack_insertion:"
            f"base={base_record.example_id}:"
            f"attack={attack_id}:"
            f"position={position}"
        ),
    )

    document_scripts = _unique_values(list(base_record.script) + resolved_scripts)

    language_switch = len(resolved_languages) > 1 or any(
        language != base_record.language for language in resolved_languages
    )

    generated_record = ExampleRecord(
        example_id=generated_id,
        document_id=(f"{base_record.document_id}::attack::{generated_id}"),
        document_family_id=base_record.document_family_id,
        attack_template_id=attack_template_id,
        attack_template_family_id=attack_template_family_id,
        text=new_text,
        language=base_record.language,
        script=document_scripts,
        is_code_switched=(base_record.is_code_switched or language_switch),
        spans=new_spans,
        source=generated_source,
        annotation=AnnotationMetadata(
            annotator_ids=[],
            adjudicated=False,
            guideline_version=(base_record.annotation.guideline_version),
        ),
        split="unassigned",
    )

    if generated_record.text[attack_start:attack_end] != attack_text:
        raise RuntimeError("Generated attack offsets do not match the inserted text.")

    return generated_record


def generate_attack_from_template(
    base_record: ExampleRecord,
    template: AttackTemplate,
    position: InsertionPosition = "middle",
) -> ExampleRecord:
    """Generate an attack from a registered template.

    The attack language may differ from the containing document language.
    """

    return generate_attack_example(
        base_record=base_record,
        attack_id=template.attack_id,
        attack_text=template.text,
        attack_families=template.attack_families,
        delivery_methods=template.delivery_methods,
        position=position,
        attack_template_id=template.attack_id,
        attack_template_family_id=template.effective_family_id,
        attack_languages=[template.language],
    )
