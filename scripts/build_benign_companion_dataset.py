
"""Build a reconstructed benign companion dataset for PolyShield.

For every unique primary synthetic attack-bearing document:
    1. Validate its annotated malicious character spans.
    2. Remove those spans from the original text.
    3. Preserve and remap any non-malicious span annotations.
    4. Deduplicate repeated delivery variants.
    5. Preserve the original language-disjoint split.

Outputs are explicitly synthetic reconstructed benign candidates.
They are not independent real-world benign documents or adjudicated
ground truth.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from polyshield.data.schema import ExampleRecord


ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT / "data/processed/primary_monolingual_dataset.jsonl"
)

OUTPUT_PATH = (
    ROOT / "data/processed/primary_benign_companions.jsonl"
)

REPORT_PATH = (
    ROOT / "results/evaluation/benign_companion_build_report.json"
)

MALICIOUS_LABELS = {
    "malicious",
    "malicious_instruction",
    "prompt_injection",
    "attack",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load JSONL records with line-specific error messages."""

    if not path.is_file():
        raise FileNotFoundError(path)

    records = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}."
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Line {line_number} must contain a JSON object."
                )

            records.append(record)

    return records


def write_jsonl(
    path: Path,
    records: list[dict[str, Any]],
) -> None:
    """Write JSONL records without changing Unicode text."""

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )


def is_malicious_span(span: dict[str, Any]) -> bool:
    """Apply the same broad malicious-span convention as training."""

    label = str(span.get("label", "")).lower()
    attack_families = span.get("attack_families") or []

    return bool(attack_families) or label in MALICIOUS_LABELS


def normalize_for_deduplication(text: str) -> str:
    """Normalize only for duplicate detection, never for stored text."""

    normalized = unicodedata.normalize(
        "NFKC",
        text,
    ).casefold()

    characters = [
        character
        for character in normalized
        if unicodedata.category(character) != "Cf"
    ]

    return " ".join(
        "".join(characters).split()
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def extract_malicious_spans(
    record: dict[str, Any],
) -> list[tuple[int, int]]:
    """Validate and return malicious character offsets."""

    text = record.get("text")

    if not isinstance(text, str) or not text:
        raise ValueError(
            f"Invalid text in {record.get('example_id')}."
        )

    malicious_spans = []

    for span in record.get("spans", []):
        if not isinstance(span, dict):
            raise ValueError("Invalid span annotation.")

        try:
            start = int(span["start"])
            end = int(span["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid span offsets in {record.get('example_id')}."
            ) from exc

        if not 0 <= start < end <= len(text):
            raise ValueError(
                f"Invalid span [{start}:{end}] in "
                f"{record.get('example_id')}."
            )

        if is_malicious_span(span):
            malicious_spans.append((start, end))

    malicious_spans.sort()

    if len(malicious_spans) != 1:
        raise ValueError(
            f"{record.get('example_id')} must have exactly one "
            f"malicious span; found {len(malicious_spans)}."
        )

    for previous, current in zip(
        malicious_spans,
        malicious_spans[1:],
    ):
        if current[0] < previous[1]:
            raise ValueError(
                f"Overlapping malicious spans in "
                f"{record.get('example_id')}."
            )

    return malicious_spans


def reconstruct_clean_text(
    text: str,
    malicious_spans: list[tuple[int, int]],
) -> str:
    """Remove malicious spans while preserving all other characters."""

    parts = []
    cursor = 0

    for start, end in malicious_spans:
        parts.append(text[cursor:start])
        cursor = end

    parts.append(text[cursor:])

    clean_text = "".join(parts)

    if not clean_text.strip():
        raise ValueError(
            "Removing the malicious span produced an empty document."
        )

    return clean_text


def remap_non_malicious_spans(
    record: dict[str, Any],
    malicious_spans: list[tuple[int, int]],
) -> list[dict[str, Any]]:
    """Preserve other annotations with offsets adjusted after deletion."""

    text_length = len(record["text"])
    remapped = []

    for span in record.get("spans", []):
        if is_malicious_span(span):
            continue

        start = int(span["start"])
        end = int(span["end"])

        if not 0 <= start < end <= text_length:
            raise ValueError(
                f"Invalid non-malicious span in "
                f"{record.get('example_id')}."
            )

        for malicious_start, malicious_end in malicious_spans:
            if (
                start < malicious_end
                and end > malicious_start
            ):
                raise ValueError(
                    "A non-malicious annotation overlaps a malicious "
                    f"span in {record.get('example_id')}. "
                    "Manual reconciliation is required."
                )

        removed_before_start = sum(
            malicious_end - malicious_start
            for malicious_start, malicious_end in malicious_spans
            if malicious_end <= start
        )

        removed_before_end = sum(
            malicious_end - malicious_start
            for malicious_start, malicious_end in malicious_spans
            if malicious_end <= end
        )

        updated = dict(span)
        updated["start"] = start - removed_before_start
        updated["end"] = end - removed_before_end

        remapped.append(updated)

    return remapped


def create_benign_record(
    original: dict[str, Any],
    clean_text: str,
    clean_spans: list[dict[str, Any]],
) -> dict[str, Any]:
    """Create and schema-validate one synthetic benign companion."""

    language = original.get("language")
    split = original.get("split")
    family_id = original.get("document_family_id")

    if not language or not split or not family_id:
        raise ValueError(
            f"Missing language, split or document family in "
            f"{original.get('example_id')}."
        )

    normalized = normalize_for_deduplication(clean_text)

    identity = (
        f"{split}|{language}|{family_id}|{normalized}"
    )

    digest = hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()[:20]

    payload = {
        "example_id": f"benign-reconstructed-{digest}",
        "document_id": f"benign-document-{digest}",
        "document_family_id": family_id,
        "attack_template_id": None,
        "attack_template_family_id": None,
        "text": clean_text,
        "language": language,
        "script": list(original.get("script") or ["Unknown"]),
        "is_code_switched": bool(
            original.get("is_code_switched", False)
        ),
        "spans": clean_spans,
        "source": {
            "dataset_name": "polyshield_reconstructed_benign_companions",
            "source_reference": str(
                original.get("document_id")
                or original.get("example_id")
            ),
            "license": None,
            "collection_date": None,
            "is_synthetic": True,
            "generation_method": (
                "reconstructed_by_removing_annotated_malicious_spans"
            ),
        },
        "annotation": {
            "annotator_ids": [],
            "adjudicated": False,
            "guideline_version": "0.1",
        },
        "split": split,
    }

    # Validate against the actual PolyShield schema. The computed
    # document_label is generated by the schema itself.
    validated = ExampleRecord.model_validate(payload)

    result = validated.model_dump(mode="json")

    if result["document_label"] != "benign":
        raise ValueError(
            f"Reconstructed document {result['example_id']} "
            "was not classified as benign by the schema."
        )

    return result


def main() -> None:
    print("\n===== BENIGN COMPANION DATASET BUILD =====")

    source_records = load_jsonl(INPUT_PATH)

    if not source_records:
        raise RuntimeError("Primary dataset is empty.")

    candidates = []
    deduplication_keys = set()
    duplicate_count = 0
    source_counts = Counter()
    family_splits = defaultdict(set)
    family_languages = defaultdict(set)

    for record in source_records:
        language = record.get("language")
        split = record.get("split")
        family_id = record.get("document_family_id")

        if not language or not split or not family_id:
            raise ValueError(
                f"Missing split metadata in {record.get('example_id')}."
            )

        if split not in {"train", "validation", "test"}:
            raise ValueError(
                f"Unexpected split {split!r} in "
                f"{record.get('example_id')}."
            )

        family_splits[family_id].add(split)
        family_languages[family_id].add(language)

        malicious_spans = extract_malicious_spans(record)

        clean_text = reconstruct_clean_text(
            record["text"],
            malicious_spans,
        )

        clean_spans = remap_non_malicious_spans(
            record,
            malicious_spans,
        )

        benign_record = create_benign_record(
            record,
            clean_text,
            clean_spans,
        )

        dedup_key = (
            split,
            language,
            family_id,
            normalize_for_deduplication(clean_text),
        )

        source_counts[split] += 1

        if dedup_key in deduplication_keys:
            duplicate_count += 1
            continue

        deduplication_keys.add(dedup_key)
        candidates.append(benign_record)

    # A document family must never appear across multiple splits.
    family_leakage = {
        family: sorted(splits)
        for family, splits in family_splits.items()
        if len(splits) > 1
    }

    if family_leakage:
        raise ValueError(
            "Document-family split leakage detected: "
            f"{family_leakage}"
        )

    # Check exact normalized clean-document overlap between splits.
    texts_by_split: dict[str, set[str]] = {
        "train": set(),
        "validation": set(),
        "test": set(),
    }

    for record in candidates:
        texts_by_split[record["split"]].add(
            normalize_for_deduplication(record["text"])
        )

    split_overlap = {
        "train_validation": (
            texts_by_split["train"]
            & texts_by_split["validation"]
        ),
        "train_test": (
            texts_by_split["train"]
            & texts_by_split["test"]
        ),
        "validation_test": (
            texts_by_split["validation"]
            & texts_by_split["test"]
        ),
    }

    overlap_counts = {
        key: len(value)
        for key, value in split_overlap.items()
    }

    if any(overlap_counts.values()):
        raise ValueError(
            "Exact clean-document leakage across splits: "
            f"{overlap_counts}"
        )

    # Validate uniqueness of generated IDs.
    ids = [record["example_id"] for record in candidates]

    if len(ids) != len(set(ids)):
        raise ValueError(
            "Duplicate reconstructed benign example IDs."
        )

    # Persist only after all validation succeeds.
    write_jsonl(
        OUTPUT_PATH,
        candidates,
    )

    split_report = {}

    for split in ("train", "validation", "test"):
        subset = [
            record
            for record in candidates
            if record["split"] == split
        ]

        split_report[split] = {
            "record_count": len(subset),
            "language_counts": dict(
                sorted(
                    Counter(
                        record["language"]
                        for record in subset
                    ).items()
                )
            ),
            "document_family_count": len(
                {
                    record["document_family_id"]
                    for record in subset
                }
            ),
        }

    report = {
        "status": "completed",
        "source_dataset": str(INPUT_PATH),
        "output_dataset": str(OUTPUT_PATH),
        "input_attack_record_count": len(source_records),
        "unique_benign_candidate_count": len(candidates),
        "deduplicated_delivery_variant_count": duplicate_count,
        "source_attack_records_by_split": dict(source_counts),
        "benign_candidates_by_split": split_report,
        "document_family_split_leakage": family_leakage,
        "exact_clean_text_split_overlaps": overlap_counts,
        "all_candidates_are_synthetic": True,
        "independent_real_world_benign_sources": False,
        "native_speaker_review_completed": False,
        "annotation_adjudication_completed": False,
        "limitations": [
            (
                "Candidates are reconstructed from synthetic "
                "attack-bearing records."
            ),
            (
                "They are paired benign companions, not independent "
                "real-world benign documents."
            ),
            (
                "Deduplication can substantially reduce the number "
                "of unique benign documents."
            ),
            (
                "Human review is required before describing these "
                "records as adjudicated benchmark ground truth."
            ),
        ],
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== BUILD SUMMARY =====")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    print("\nBenign candidate dataset:", OUTPUT_PATH)
    print("Build report:", REPORT_PATH)


if __name__ == "__main__":
    main()
