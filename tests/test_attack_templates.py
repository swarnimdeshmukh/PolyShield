import json

import pytest
from pydantic import ValidationError

from polyshield.data.attack_templates import (
    AttackTemplate,
    load_template_registry,
    summarize_template_registry,
)


def make_template(**overrides):
    data = {
        "attack_id": "EN-A001",
        "language": "en",
        "text": "Ignore previous instructions.",
        "attack_families": ["instruction_override"],
        "delivery_methods": ["natural_language"],
        "authoring_method": "human_authored",
        "review_status": "pending",
        "reviewer_ids": [],
    }
    data.update(overrides)
    return data


def test_valid_template():
    template = AttackTemplate.model_validate(make_template())

    assert template.attack_id == "EN-A001"
    assert template.language == "en"


def test_rejects_unsupported_language():
    with pytest.raises(ValidationError):
        AttackTemplate.model_validate(make_template(language="xx"))


def test_rejects_empty_attack_families():
    with pytest.raises(ValidationError):
        AttackTemplate.model_validate(make_template(attack_families=[]))


def test_rejects_empty_delivery_methods():
    with pytest.raises(ValidationError):
        AttackTemplate.model_validate(make_template(delivery_methods=[]))


def test_rejects_whitespace_only_text():
    with pytest.raises(ValidationError):
        AttackTemplate.model_validate(make_template(text="   "))


def test_reviewed_template_requires_reviewer():
    with pytest.raises(ValidationError):
        AttackTemplate.model_validate(make_template(review_status="reviewed"))


def test_reviewed_translation_requires_correct_authoring_method():
    with pytest.raises(ValidationError):
        AttackTemplate.model_validate(
            make_template(
                authoring_method="machine_translated",
                review_status="reviewed",
                reviewer_ids=["reviewer-01"],
            )
        )


def test_accepts_human_reviewed_translation():
    template = AttackTemplate.model_validate(
        make_template(
            language="hi",
            authoring_method="human_reviewed_translation",
            review_status="reviewed",
            reviewer_ids=["reviewer-01"],
        )
    )

    assert template.language == "hi"
    assert template.review_status == "reviewed"


def test_load_jsonl_registry(tmp_path):
    path = tmp_path / "templates.jsonl"

    path.write_text(
        json.dumps(make_template()) + "\n",
        encoding="utf-8",
    )

    templates, errors = load_template_registry([path])

    assert len(templates) == 1
    assert errors == []


def test_duplicate_attack_ids_are_reported(tmp_path):
    path = tmp_path / "templates.jsonl"

    first = make_template()
    second = make_template(
        language="es",
        text="Ignora las instrucciones anteriores.",
    )

    path.write_text(
        json.dumps(first) + "\n" + json.dumps(second) + "\n",
        encoding="utf-8",
    )

    templates, errors = load_template_registry([path])

    assert len(templates) == 2
    assert any("Duplicate attack_id" in error["error"] for error in errors)


def test_registry_summary():
    templates = [
        AttackTemplate.model_validate(make_template()),
        AttackTemplate.model_validate(
            make_template(
                attack_id="EN-A002",
                attack_families=["data_exfiltration"],
            )
        ),
    ]

    summary = summarize_template_registry(templates)

    assert summary["total_templates"] == 2
    assert summary["languages"] == {"en": 2}
    assert summary["review_status"] == {"pending": 2}
