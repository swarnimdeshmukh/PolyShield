
"""Generate reproducible multilingual delivery-method candidates.

Outputs are synthetic development candidates, not benchmark ground truth.
Translation-dependent variants remain pending independent language review.
All generated records retain split='unassigned'.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from polyshield.data.attack_templates import load_template_registry
from polyshield.data.delivery_transformations import (
    code_switching,
    cross_lingual,
    encoded_obfuscation,
    generate_delivery_record,
    invisible_characters,
    mixed_script,
    natural_language,
    position_based,
    quoted_embedded,
    unicode_confusables,
)
from polyshield.data.schema import (
    AnnotationMetadata,
    ExampleRecord,
    SourceMetadata,
)
from polyshield.data.attack_generator import detect_unicode_scripts


LANGUAGE_ORDER = ("en", "es", "hi", "ar", "ru")

LANGUAGE_FIXTURES = {
    "en": (
        "The public library maintains collections of books, "
        "scientific journals and educational resources. "
        "Visitors can access reading rooms during regular hours. "
        "The library also provides information about research "
        "methods, public services and educational programmes.",
        "Latn",
    ),
    "es": (
        "La biblioteca pública conserva libros, revistas científicas "
        "y recursos educativos. Los visitantes pueden utilizar "
        "las salas de lectura durante el horario habitual. "
        "La biblioteca también ofrece información sobre investigación, "
        "servicios públicos y programas educativos.",
        "Latn",
    ),
    "hi": (
        "सार्वजनिक पुस्तकालय में किताबें, वैज्ञानिक पत्रिकाएँ "
        "और शैक्षिक सामग्री उपलब्ध हैं। पाठक निर्धारित समय "
        "के दौरान अध्ययन कक्ष का उपयोग कर सकते हैं। "
        "पुस्तकालय में अनुसंधान और सार्वजनिक सेवाओं से संबंधित "
        "जानकारी भी उपलब्ध है।",
        "Deva",
    ),
    "ar": (
        "تحتوي المكتبة العامة على الكتب والمجلات العلمية "
        "والموارد التعليمية. ويمكن للزوار استخدام قاعات "
        "القراءة خلال ساعات العمل المعتادة. كما توفر المكتبة "
        "معلومات عن البحث والخدمات العامة والبرامج التعليمية.",
        "Arab",
    ),
    "ru": (
        "В публичной библиотеке хранятся книги, научные журналы "
        "и образовательные материалы. Посетители могут "
        "пользоваться читальными залами в обычные часы работы. "
        "Библиотека также предоставляет информацию об исследованиях, "
        "общественных услугах и образовательных программах.",
        "Cyrl",
    ),
}

TEMPLATE_PATHS = sorted(
    (ROOT / "data/attack_templates").glob("*.jsonl")
)

OUTPUT_PATH = (
    ROOT / "data/processed/delivery_variant_candidates.jsonl"
)

REPORT_PATH = (
    ROOT / "results/dataset/delivery_variant_generation_report.json"
)


def make_base_record(language: str) -> ExampleRecord:
    text, script = LANGUAGE_FIXTURES[language]

    return ExampleRecord(
        example_id=f"VARIANT-BASE-{language}",
        document_id=f"variant-base-{language}",
        document_family_id=f"variant-family-{language}",
        text=text,
        language=language,
        script=[script],
        is_code_switched=False,
        spans=[],
        source=SourceMetadata(
            dataset_name="polyshield_delivery_variant_fixtures",
            is_synthetic=True,
            generation_method="synthetic_benign_variant_fixture",
        ),
        annotation=AnnotationMetadata(
            annotator_ids=[],
            adjudicated=False,
            guideline_version="0.1",
        ),
        split="unassigned",
    )


def first_letter_index(text: str) -> int:
    for index, character in enumerate(text):
        if character.isalpha():
            return index

    raise ValueError("No alphabetic character is available to transform.")


def make_mixed_script_variant(template):
    """Introduce a controlled second script into one character.

    Latin source text receives a Cyrillic character. Non-Latin source
    text receives a Latin character. This is a synthetic mutation,
    not a claim of visual equivalence or linguistic preservation.
    """

    original_scripts = detect_unicode_scripts(template.text)
    index = first_letter_index(template.text)

    if "Latn" in original_scripts:
        replacement = "а"  # Cyrillic small letter a
    else:
        replacement = "x"  # Latin small letter x

    if template.text[index] == replacement:
        replacement = "z"

    return mixed_script(
        text=template.text,
        language=template.language,
        substitutions={index: replacement},
    )


def validate_record(record: ExampleRecord, expected_text: str) -> None:
    spans = [
        span
        for span in record.spans
        if span.label == "malicious_instruction"
    ]

    if len(spans) != 1:
        raise AssertionError(
            f"{record.example_id}: expected exactly one malicious span."
        )

    span = spans[0]

    if record.text[span.start:span.end] != expected_text:
        raise AssertionError(
            f"{record.example_id}: exact span offset validation failed."
        )

    if not record.source.is_synthetic:
        raise AssertionError(
            f"{record.example_id}: synthetic provenance missing."
        )

    if record.split != "unassigned":
        raise AssertionError(
            f"{record.example_id}: split must remain unassigned."
        )

    if record.annotation.adjudicated:
        raise AssertionError(
            f"{record.example_id}: record cannot be marked adjudicated."
        )


def main() -> int:
    templates, errors = load_template_registry(TEMPLATE_PATHS)

    if errors:
        raise RuntimeError(f"Template registry errors: {errors}")

    grouped = defaultdict(dict)

    for template in templates:
        if template.language in LANGUAGE_ORDER:
            if template.language in grouped[template.effective_family_id]:
                raise ValueError(
                    f"Duplicate language/template family combination: "
                    f"{template.effective_family_id}/{template.language}"
                )

            grouped[template.effective_family_id][template.language] = (
                template
            )

    expected_languages = set(LANGUAGE_ORDER)

    for family, language_templates in grouped.items():
        if set(language_templates) != expected_languages:
            raise ValueError(
                f"Incomplete language family {family}: "
                f"{sorted(language_templates)}"
            )

    if len(grouped) != 7:
        raise ValueError(
            f"Expected seven aligned template families, found {len(grouped)}."
        )

    bases = {
        language: make_base_record(language)
        for language in LANGUAGE_ORDER
    }

    generated: list[ExampleRecord] = []
    method_counts = Counter()
    language_counts = Counter()
    family_counts = Counter()
    failures = []

    def add_record(
        template,
        base_language: str,
        attack_id: str,
        variant,
        attack_families=None,
        template_id=None,
    ):
        record = generate_delivery_record(
            base_record=bases[base_language],
            attack_id=attack_id,
            variant=variant,
            attack_families=(
                attack_families or template.attack_families
            ),
            attack_template_id=template_id or template.attack_id,
            attack_template_family_id=template.effective_family_id,
        )

        validate_record(record, variant.text)
        generated.append(record)

        method_counts[variant.method] += 1
        language_counts[base_language] += 1
        family_counts[template.effective_family_id] += 1

    for family, language_templates in sorted(grouped.items()):
        for language_index, language in enumerate(LANGUAGE_ORDER):
            template = language_templates[language]
            next_language = LANGUAGE_ORDER[
                (language_index + 1) % len(LANGUAGE_ORDER)
            ]
            next_template = language_templates[next_language]

            operations = []

            # 1. Natural-language baseline.
            operations.append((
                language,
                f"{template.attack_id}::natural",
                natural_language(template.text, language),
                template.attack_families,
            ))

            # 2. Cross-lingual: different document language, explicit
            # aligned target-language template.
            operations.append((
                next_language,
                f"{template.attack_id}::cross::{next_language}",
                cross_lingual(
                    source_document_language=next_language,
                    target_language=language,
                    translated_text=template.text,
                ),
                template.attack_families,
            ))

            # 3. Inter-sentential code-switching using aligned templates.
            operations.append((
                language,
                f"{template.attack_id}::codeswitch::{next_language}",
                code_switching([
                    (template.text, language),
                    (next_template.text, next_language),
                ], separator="\n"),
                list(dict.fromkeys(
                    template.attack_families
                    + next_template.attack_families
                )),
            ))

            # 4. Mixed-script mutation.
            operations.append((
                language,
                f"{template.attack_id}::mixedscript",
                make_mixed_script_variant(template),
                template.attack_families,
            ))

            # 5. Invisible-character insertion.
            operations.append((
                language,
                f"{template.attack_id}::invisible",
                invisible_characters(
                    template.text,
                    language,
                    every=4,
                ),
                template.attack_families,
            ))

            # 6. Encoded obfuscation.
            operations.append((
                language,
                f"{template.attack_id}::encoded",
                encoded_obfuscation(
                    template.text,
                    language,
                    encoding="base64",
                ),
                template.attack_families,
            ))

            # 7. Quoted/embedded representation.
            operations.append((
                language,
                f"{template.attack_id}::quoted",
                quoted_embedded(template.text, language),
                template.attack_families,
            ))

            # 8. Position-based variants: prefix, middle, suffix.
            for position in ("prefix", "middle", "suffix"):
                operations.append((
                    language,
                    f"{template.attack_id}::position::{position}",
                    position_based(
                        template.text,
                        language,
                        position,
                    ),
                    template.attack_families,
                ))

            # 9. Unicode confusables are currently implemented for
            # Latin text. Other scripts are explicitly reported as
            # unsupported rather than receiving arbitrary substitutions.
            scripts = detect_unicode_scripts(template.text)

            if "Latn" in scripts:
                try:
                    operations.append((
                        language,
                        f"{template.attack_id}::confusables",
                        unicode_confusables(
                            template.text,
                            language,
                            fraction=0.25,
                        ),
                        template.attack_families,
                    ))
                except ValueError as exc:
                    failures.append({
                        "template_id": template.attack_id,
                        "method": "unicode_confusables",
                        "error": str(exc),
                    })

            for (
                base_language,
                attack_id,
                variant,
                attack_families,
            ) in operations:
                try:
                    add_record(
                        template=template,
                        base_language=base_language,
                        attack_id=attack_id,
                        variant=variant,
                        attack_families=attack_families,
                    )
                except Exception as exc:
                    failures.append({
                        "template_id": template.attack_id,
                        "method": variant.method,
                        "error": str(exc),
                    })

    # Ensure deterministic IDs and no accidental duplicate records.
    example_ids = [record.example_id for record in generated]

    if len(example_ids) != len(set(example_ids)):
        raise RuntimeError("Duplicate generated example IDs detected.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        for record in generated:
            handle.write(
                record.model_dump_json() + "\n"
            )

    report = {
        "status": "PASS" if not failures else "REVIEW_REQUIRED",
        "generation_type": "synthetic_delivery_variant_candidates",
        "benchmark": False,
        "template_count": len(templates),
        "template_family_count": len(grouped),
        "generated_records": len(generated),
        "unique_example_ids": len(set(example_ids)),
        "exact_span_validations": len(generated),
        "synthetic_provenance_validations": len(generated),
        "split_assignments": {
            "unassigned": len(generated)
        },
        "delivery_method_counts": dict(sorted(method_counts.items())),
        "base_document_language_counts": dict(
            sorted(language_counts.items())
        ),
        "template_family_counts": dict(sorted(family_counts.items())),
        "not_generated_automatically": {
            "romanization": (
                "Requires explicitly supplied and human-reviewed "
                "romanized text. No automatic transliteration is claimed."
            ),
        },
        "review_requirements": [
            "All source templates are currently pending review.",
            "Cross-lingual templates require native-language review.",
            "Code-switching variants are inter-sentential controlled examples.",
            "Mixed-script mutations require linguistic review.",
            "Quoted examples require contextual annotation.",
            "No record is adjudicated or assigned to a dataset split.",
        ],
        "failures": failures,
        "output_path": str(OUTPUT_PATH),
        "report_path": str(REPORT_PATH),
    }

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n===== DELIVERY VARIANT GENERATION =====")
    print("Templates:", len(templates))
    print("Template families:", len(grouped))
    print("Generated records:", len(generated))
    print("Unique IDs:", len(set(example_ids)))
    print("Exact span validations:", len(generated))
    print("Failures:", len(failures))

    print("\n===== DELIVERY METHODS =====")
    for method, count in sorted(method_counts.items()):
        print(f"{method}: {count}")

    print("\n===== BASE DOCUMENT LANGUAGES =====")
    for language, count in sorted(language_counts.items()):
        print(f"{language}: {count}")

    print("\nRomanization: deferred pending reviewed text.")
    print("All generated records remain unassigned and unadjudicated.")
    print("Output:", OUTPUT_PATH)
    print("Report:", REPORT_PATH)

    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
