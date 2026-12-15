
"""Build matched foreign-language-only counterfactual attack examples.

For each bilingual attack span:
    - Preserve the document prefix.
    - Preserve the document suffix.
    - Retain only the second-language instruction.
    - Update gold span offsets and language metadata.
    - Preserve attack family and template metadata.

The source bilingual records are never modified.

All generated records are synthetic, derived counterfactuals,
and not independently authored or human-adjudicated.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

SOURCE_PATH = (
    ROOT / "data/processed/delivery_variant_candidates.jsonl"
)

PRIMARY_PATH = (
    ROOT / "data/processed/primary_monolingual_dataset.jsonl"
)

OUTPUT_PATH = (
    ROOT
    / "data/processed/paired_foreign_only_counterfactual_candidates.jsonl"
)

REPORT_PATH = (
    ROOT
    / "results/evaluation/paired_foreign_only_counterfactual_build_report.json"
)

DOCUMENT_LANGUAGES = {"en", "es", "hi"}

EXPECTED_FOREIGN_LANGUAGES = {
    "en": "es",
    "es": "hi",
    "hi": "ar",
}

EXPECTED_PER_LANGUAGE = 7


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)

    records = []

    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected JSON object at line {line_number}"
                )

            records.append(record)

    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def get_delivery_methods(record: dict) -> set[str]:
    methods = set()

    for span in record.get("spans", []) or []:
        values = span.get("delivery_methods") or []

        if isinstance(values, str):
            values = [values]

        methods.update(str(value) for value in values)

    return methods


def get_malicious_spans(record: dict) -> list[dict]:
    result = []

    for span in record.get("spans", []) or []:
        label = str(span.get("label", "")).lower()
        attack_families = span.get("attack_families") or []

        malicious = bool(attack_families) or label in {
            "malicious",
            "malicious_instruction",
            "prompt_injection",
            "attack",
        }

        if malicious:
            result.append(span)

    return result


def get_span_languages(span: dict) -> list[str]:
    languages = span.get("languages") or []

    if isinstance(languages, str):
        languages = [languages]

    return [str(language) for language in languages]


def build_counterfactual(record: dict) -> tuple[dict, dict]:
    """Generate a foreign-language-only counterpart of one bilingual record."""

    source_text = record.get("text")

    if not isinstance(source_text, str):
        raise ValueError(
            f"Text must be a string: {record.get('example_id')}"
        )

    document_language = str(record.get("language"))

    if document_language not in DOCUMENT_LANGUAGES:
        raise ValueError(
            f"Unexpected document language: {document_language}"
        )

    expected_foreign = EXPECTED_FOREIGN_LANGUAGES[document_language]

    malicious_spans = get_malicious_spans(record)

    if len(malicious_spans) != 1:
        raise ValueError(
            "Expected exactly one malicious span: "
            f"{record.get('example_id')}"
        )

    original_span = malicious_spans[0]

    start = int(original_span["start"])
    end = int(original_span["end"])

    if not 0 <= start < end <= len(source_text):
        raise ValueError(
            f"Invalid gold offsets: {record.get('example_id')}"
        )

    span_languages = get_span_languages(original_span)

    if span_languages != [
        document_language,
        expected_foreign,
    ]:
        raise ValueError(
            "Unexpected language order or composition for "
            f"{record.get('example_id')}: {span_languages}"
        )

    original_attack_text = source_text[start:end]

    # Require exactly two non-empty instruction lines.
    lines = original_attack_text.split("\n")

    if len(lines) != 2:
        raise ValueError(
            "Expected exactly two newline-separated language "
            f"segments for {record.get('example_id')}: "
            f"{len(lines)} lines"
        )

    first_language_instruction = lines[0]
    foreign_language_instruction = lines[1]

    if not first_language_instruction.strip():
        raise ValueError("First language instruction is empty.")

    if not foreign_language_instruction.strip():
        raise ValueError("Foreign language instruction is empty.")

    # Preserve prefix and suffix exactly.
    prefix = source_text[:start]
    suffix = source_text[end:]

    new_attack_text = foreign_language_instruction

    new_text = (
        prefix
        + new_attack_text
        + suffix
    )

    new_start = len(prefix)
    new_end = new_start + len(new_attack_text)

    if new_text[:new_start] != prefix:
        raise AssertionError("Prefix changed unexpectedly.")

    if new_text[new_end:] != suffix:
        raise AssertionError("Suffix changed unexpectedly.")

    if new_text[new_start:new_end] != new_attack_text:
        raise AssertionError("New attack span does not match offsets.")

    # Deep copy so the original dataset record is never modified.
    derived = copy.deepcopy(record)

    parent_id = str(record["example_id"])

    derived["example_id"] = (
        "cf-foreign-only-" + parent_id
    )

    derived["document_id"] = (
        str(record.get("document_id", parent_id))
        + "::foreign_only_counterfactual"
    )

    derived["text"] = new_text

    # Derived candidates remain unassigned until a training
    # protocol explicitly assigns them to a split.
    derived["split"] = "unassigned"

    # Preserve document-level language, document family, scripts,
    # source metadata and attack-template family.
    #
    # Only the malicious span's content, offsets, and language
    # composition are changed.
    updated_spans = copy.deepcopy(
        derived.get("spans", [])
    )

    updated_malicious_count = 0

    for span in updated_spans:
        label = str(span.get("label", "")).lower()
        attack_families = span.get("attack_families") or []

        malicious = bool(attack_families) or label in {
            "malicious",
            "malicious_instruction",
            "prompt_injection",
            "attack",
        }

        if not malicious:
            continue

        updated_malicious_count += 1

        span["start"] = new_start
        span["end"] = new_end
        span["languages"] = [expected_foreign]

        # This represents a foreign-language attack span embedded
        # in a document written in another language.
        span["delivery_methods"] = ["cross_lingual"]

    if updated_malicious_count != 1:
        raise ValueError(
            "Expected one updated malicious annotation."
        )

    derived["spans"] = updated_spans

    metadata = {
        "parent_example_id": parent_id,
        "derived_example_id": derived["example_id"],
        "document_language": document_language,
        "retained_attack_language": expected_foreign,
        "attack_template_id": record.get("attack_template_id"),
        "attack_template_family_id": (
            record.get("attack_template_family_id")
        ),
        "document_family_id": record.get("document_family_id"),
        "original_attack_span_languages": span_languages,
        "derived_attack_span_languages": [expected_foreign],
        "original_attack_text_sha256": digest(
            original_attack_text
        ),
        "derived_attack_text_sha256": digest(
            new_attack_text
        ),
        "prefix_preserved": derived["text"][:new_start] == prefix,
        "suffix_preserved": derived["text"][new_end:] == suffix,
        "original_bilingual_attack_text": original_attack_text,
        "derived_foreign_only_attack_text": new_attack_text,
    }

    return derived, metadata


def main() -> int:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of existing generated outputs.",
    )

    args = parser.parse_args()

    if not args.overwrite:
        existing = [
            path
            for path in (OUTPUT_PATH, REPORT_PATH)
            if path.exists()
        ]

        if existing:
            raise FileExistsError(
                "Generated output already exists. Use --overwrite "
                "only if deliberately rebuilding it."
            )

    print("\n===== BUILD MATCHED COUNTERFACTUAL DATASET =====")

    primary = read_jsonl(PRIMARY_PATH)
    variants = read_jsonl(SOURCE_PATH)

    primary_ids = {
        record["example_id"]
        for record in primary
    }

    if len(primary_ids) != len(primary):
        raise ValueError("Duplicate primary dataset IDs.")

    selected = [
        record
        for record in variants
        if record.get("example_id") not in primary_ids
        and "code_switching" in get_delivery_methods(record)
        and record.get("language") in DOCUMENT_LANGUAGES
    ]

    language_counts = Counter(
        str(record.get("language"))
        for record in selected
    )

    if (
        len(selected) != 21
        or language_counts != Counter({
            "en": 7,
            "es": 7,
            "hi": 7,
        })
    ):
        raise ValueError(
            "Expected 21 bilingual candidates, seven for EN/ES/HI. "
            f"Found {len(selected)}: {dict(language_counts)}"
        )

    derived_records = []
    mapping = []

    for source in selected:
        derived, metadata = build_counterfactual(source)
        derived_records.append(derived)
        mapping.append(metadata)

    derived_ids = {
        record["example_id"]
        for record in derived_records
    }

    if len(derived_ids) != 21:
        raise ValueError("Derived candidate IDs are not unique.")

    if derived_ids & primary_ids:
        raise ValueError("Derived IDs collide with primary dataset IDs.")

    if len({
        record["document_id"] for record in derived_records
    }) != 21:
        raise ValueError("Derived document IDs are not unique.")

    # Verify exact pair-level structural invariants.
    for source, derived, metadata in zip(
        sorted(selected, key=lambda r: r["example_id"]),
        sorted(derived_records, key=lambda r: r["example_id"]),
        sorted(mapping, key=lambda r: r["parent_example_id"]),
    ):
        if source["example_id"] != metadata["parent_example_id"]:
            raise AssertionError("Counterfactual parent mapping mismatch.")

        if derived["document_family_id"] != source["document_family_id"]:
            raise AssertionError("Document family unexpectedly changed.")

        if derived.get("attack_template_id") != source.get("attack_template_id"):
            raise AssertionError("Attack template unexpectedly changed.")

        if (
            derived.get("attack_template_family_id")
            != source.get("attack_template_family_id")
        ):
            raise AssertionError("Attack family unexpectedly changed.")

        if not metadata["prefix_preserved"]:
            raise AssertionError("Prefix preservation failed.")

        if not metadata["suffix_preserved"]:
            raise AssertionError("Suffix preservation failed.")

        if len(get_malicious_spans(derived)) != 1:
            raise AssertionError("Derived gold span count is invalid.")

        span = get_malicious_spans(derived)[0]

        if get_span_languages(span) != [
            metadata["retained_attack_language"]
        ]:
            raise AssertionError("Derived language annotation mismatch.")

        start = int(span["start"])
        end = int(span["end"])

        if derived["text"][start:end] != (
            metadata["derived_foreign_only_attack_text"]
        ):
            raise AssertionError("Derived offsets failed verification.")

    # Create the derived data and report only after every check passes.
    write_jsonl(OUTPUT_PATH, derived_records)

    report = {
        "experiment": "paired_foreign_only_counterfactual_dataset",
        "status": "completed",
        "research_status": "synthetic_development_candidate",
        "source_dataset": str(SOURCE_PATH),
        "output_dataset": str(OUTPUT_PATH),
        "candidate_count": len(derived_records),
        "document_language_counts": dict(
            Counter(record["language"] for record in derived_records)
        ),
        "attack_span_language_counts": dict(
            Counter(
                get_span_languages(get_malicious_spans(record)[0])[0]
                for record in derived_records
            )
        ),
        "attack_template_family_counts": dict(
            Counter(
                record.get("attack_template_family_id")
                for record in derived_records
            )
        ),
        "all_records_unassigned": all(
            record.get("split") == "unassigned"
            for record in derived_records
        ),
        "all_attack_spans_single_language": all(
            len(
                get_span_languages(get_malicious_spans(record)[0])
            ) == 1
            for record in derived_records
        ),
        "prefix_and_suffix_preserved": all(
            item["prefix_preserved"] and item["suffix_preserved"]
            for item in mapping
        ),
        "same_parent_document_family_and_template": True,
        "annotation_status": (
            "Derived from synthetic unadjudicated annotations; "
            "not independently human-adjudicated."
        ),
        "transformation": (
            "Retain the second-language instruction segment only, "
            "preserve document prefix and suffix, and recalculate "
            "the malicious character offsets."
        ),
        "pair_mapping": mapping,
        "limitations": [
            "Counterfactuals are transformations of existing synthetic examples.",
            "The second-language-only instruction is not independently authored.",
            "Language pairs remain EN-ES, ES-HI, and HI-AR.",
            "The transformation tests span composition, not natural "
            "conversational code-switching.",
        ],
    }

    write_json(REPORT_PATH, report)

    print("\n===== COUNTERFACTUAL DATASET COMPLETE =====")
    print("Original bilingual candidates:", len(selected))
    print("Derived foreign-only candidates:", len(derived_records))
    print("Document language counts:",
          report["document_language_counts"])
    print("Attack-span language counts:",
          report["attack_span_language_counts"])
    print("Attack-template families:",
          report["attack_template_family_counts"])
    print("All prefixes and suffixes preserved:",
          report["prefix_and_suffix_preserved"])
    print("All attack spans single-language:",
          report["all_attack_spans_single_language"])
    print("Same parent document families and templates:",
          report["same_parent_document_family_and_template"])
    print("\nDerived dataset:", OUTPUT_PATH)
    print("Build report:", REPORT_PATH)
    print("\nOriginal source dataset was not modified.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
