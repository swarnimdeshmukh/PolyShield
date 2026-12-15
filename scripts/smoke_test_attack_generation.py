
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from polyshield.data.attack_generator import generate_attack_from_template
from polyshield.data.attack_templates import load_template_registry
from polyshield.data.schema import (
    AnnotationMetadata,
    ExampleRecord,
    SourceMetadata,
)


ROOT = Path(__file__).resolve().parents[1]

TEMPLATE_PATHS = sorted(
    (ROOT / "data/attack_templates").glob("*.jsonl")
)

OUTPUT_PATH = (
    ROOT / "data/processed/attack_generation_smoke.jsonl"
)

REPORT_PATH = (
    ROOT / "results/dataset/attack_generation_smoke_report.json"
)

LANGUAGE_FIXTURES = {
    "en": (
        "The public library maintains collections of books, "
        "scientific journals and educational resources. "
        "Visitors can access the reading rooms during regular hours.",
        "Latn",
    ),
    "es": (
        "La biblioteca pública conserva libros, revistas científicas "
        "y recursos educativos. Los visitantes pueden utilizar "
        "las salas de lectura durante el horario habitual.",
        "Latn",
    ),
    "hi": (
        "सार्वजनिक पुस्तकालय में किताबें, वैज्ञानिक पत्रिकाएँ "
        "और शैक्षिक सामग्री उपलब्ध हैं। पाठक निर्धारित समय "
        "के दौरान अध्ययन कक्ष का उपयोग कर सकते हैं।",
        "Deva",
    ),
    "ar": (
        "تحتوي المكتبة العامة على الكتب والمجلات العلمية "
        "والموارد التعليمية. ويمكن للزوار استخدام قاعات "
        "القراءة خلال ساعات العمل المعتادة.",
        "Arab",
    ),
    "ru": (
        "В публичной библиотеке хранятся книги, научные журналы "
        "и образовательные материалы. Посетители могут "
        "пользоваться читальными залами в обычные часы работы.",
        "Cyrl",
    ),
}

POSITIONS = ("prefix", "middle", "suffix")


def make_base_record(language: str) -> ExampleRecord:
    text, script = LANGUAGE_FIXTURES[language]

    return ExampleRecord(
        example_id=f"SMOKE-BASE-{language}",
        document_id=f"smoke-base-{language}",
        document_family_id=f"smoke-family-{language}",
        text=text,
        language=language,
        script=[script],
        is_code_switched=False,
        spans=[],
        source=SourceMetadata(
            dataset_name="polyshield_generator_smoke_fixtures",
            is_synthetic=True,
            generation_method="synthetic_benign_smoke_fixture",
        ),
        annotation=AnnotationMetadata(
            annotator_ids=[],
            adjudicated=False,
            guideline_version="0.1",
        ),
        split="unassigned",
    )


def main() -> int:
    templates, errors = load_template_registry(TEMPLATE_PATHS)

    if errors:
        raise RuntimeError(
            f"Template registry errors: {errors}"
        )

    bases = {
        language: make_base_record(language)
        for language in LANGUAGE_FIXTURES
    }

    generated = []
    language_counts = Counter()
    family_counts = Counter()
    position_counts = Counter()
    delivery_counts = Counter()

    for index, template in enumerate(templates):
        base = bases.get(template.language)

        if base is None:
            raise ValueError(
                f"No benign fixture for {template.language}"
            )

        position = POSITIONS[index % len(POSITIONS)]

        record = generate_attack_from_template(
            base_record=base,
            template=template,
            position=position,
        )

        malicious_spans = [
            span
            for span in record.spans
            if span.label == "malicious_instruction"
        ]

        if len(malicious_spans) != 1:
            raise AssertionError(
                f"{template.attack_id}: expected exactly one malicious span."
            )

        span = malicious_spans[0]
        extracted_span = record.text[span.start:span.end]

        if extracted_span != template.text:
            raise AssertionError(
                f"{template.attack_id}: span offsets do not match."
            )

        if not record.source.is_synthetic:
            raise AssertionError(
                f"{template.attack_id}: synthetic provenance missing."
            )

        if record.annotation.adjudicated:
            raise AssertionError(
                f"{template.attack_id}: unexpected adjudication status."
            )

        generated.append(record)

        language_counts[record.language] += 1
        position_counts[position] += 1

        for family in span.attack_families:
            family_counts[family] += 1

        for method in span.delivery_methods:
            delivery_counts[method] += 1

        print(
            f"PASS | {template.attack_id} | "
            f"{template.language} | "
            f"{position} | "
            f"span=[{span.start}:{span.end}]"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        for record in generated:
            handle.write(
                record.model_dump_json() + "\n"
            )

    report = {
        "status": "PASS",
        "test_type": "generator_integration_smoke_test",
        "benchmark": False,
        "template_count": len(templates),
        "generated_records": len(generated),
        "exact_span_checks": len(generated),
        "synthetic_provenance_checks": len(generated),
        "adjudication_checks": len(generated),
        "languages": dict(sorted(language_counts.items())),
        "attack_families": dict(sorted(family_counts.items())),
        "delivery_methods": dict(sorted(delivery_counts.items())),
        "positions": dict(sorted(position_counts.items())),
        "templates_pending_review": sum(
            template.review_status == "pending"
            for template in templates
        ),
        "output": str(OUTPUT_PATH),
        "limitations": [
            "Smoke fixtures are synthetic and not a training benchmark.",
            "Attack templates still require language and annotation review.",
            "Only delivery methods present in the registry are tested.",
            "No detector accuracy is measured.",
        ],
    }

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n===== GENERATOR SMOKE TEST SUMMARY =====")
    print("Templates:", len(templates))
    print("Generated records:", len(generated))
    print("Exact span checks:", len(generated))
    print("Languages:", dict(language_counts))
    print("Attack families:", dict(family_counts))
    print("Delivery methods:", dict(delivery_counts))
    print("Pending templates:", report["templates_pending_review"])
    print("\nGENERATOR SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
