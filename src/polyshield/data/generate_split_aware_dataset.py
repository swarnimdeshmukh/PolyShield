"""Generate PolyShield datasets with independent document/template splits."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from polyshield.data.attack_generator import generate_attack_from_template
from polyshield.data.attack_templates import (
    AttackTemplate,
    load_template_registry,
)
from polyshield.data.dataset_builder import (
    load_jsonl,
    normalized_fingerprint,
)
from polyshield.data.schema import ExampleRecord

SPLITS = ("train", "validation", "test")


def _connected_components(
    items: list[Any],
    keys_for_item,
) -> list[list[int]]:
    """Group items transitively when they share any leakage key."""

    parent = list(range(len(items)))
    rank = [0] * len(items)
    first_seen: dict[tuple[str, str], int] = {}

    def find(index: int) -> int:
        if parent[index] != index:
            parent[index] = find(parent[index])
        return parent[index]

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)

        if left_root == right_root:
            return

        if rank[left_root] < rank[right_root]:
            left_root, right_root = right_root, left_root

        parent[right_root] = left_root

        if rank[left_root] == rank[right_root]:
            rank[left_root] += 1

    for index, item in enumerate(items):
        for key in keys_for_item(item):
            if key in first_seen:
                union(index, first_seen[key])
            else:
                first_seen[key] = index

    groups: dict[int, list[int]] = defaultdict(list)

    for index in range(len(items)):
        groups[find(index)].append(index)

    return list(groups.values())


def _assign_components(
    groups: list[list[int]],
    seed: int,
    ratios: dict[str, float],
) -> dict[str, list[int]]:
    """Assign complete connected components to three splits."""

    if len(groups) < 3:
        raise ValueError(
            "At least three independent groups are required for train, validation, and test."
        )

    if set(ratios) != set(SPLITS):
        raise ValueError("Ratios must define train, validation, and test.")

    if any(value <= 0 for value in ratios.values()):
        raise ValueError("All split ratios must be greater than zero.")

    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("Split ratios must sum to 1.0.")

    rng = random.Random(seed)
    ordered = list(groups)
    rng.shuffle(ordered)
    ordered.sort(key=len, reverse=True)

    total = sum(len(group) for group in ordered)
    targets = {split: total * ratios[split] for split in SPLITS}

    assigned = {split: [] for split in SPLITS}
    counts = Counter()

    # Seed each split with an independent group.
    for split, group in zip(SPLITS, ordered[:3]):
        assigned[split].extend(group)
        counts[split] += len(group)

    for group in ordered[3:]:
        chosen = min(
            SPLITS,
            key=lambda split: (
                counts[split] / targets[split],
                SPLITS.index(split),
            ),
        )

        assigned[chosen].extend(group)
        counts[chosen] += len(group)

    return assigned


def _document_groups(
    records: list[ExampleRecord],
) -> list[list[int]]:
    return _connected_components(
        records,
        lambda record: [
            ("document_family", record.document_family_id),
            ("normalized_text", normalized_fingerprint(record.text)),
        ],
    )


def _template_groups(
    templates: list[AttackTemplate],
) -> list[list[int]]:
    return _connected_components(
        templates,
        lambda template: [
            ("template_family", template.effective_family_id),
            ("normalized_template_text", normalized_fingerprint(template.text)),
        ],
    )


def _map_indices_to_splits(
    assignments: dict[str, list[int]],
) -> dict[int, str]:
    mapping = {}

    for split, indices in assignments.items():
        for index in indices:
            mapping[index] = split

    return mapping


def _validate_inputs(
    records: list[ExampleRecord],
    templates: list[AttackTemplate],
) -> None:
    if not records:
        raise ValueError("No base documents were loaded.")

    if not templates:
        raise ValueError("No eligible attack templates were loaded.")

    if any(record.split != "unassigned" for record in records):
        raise ValueError("All base records must have split='unassigned'.")

    non_benign = [record.example_id for record in records if record.document_label != "benign"]

    if non_benign:
        raise ValueError(f"Base documents must be benign. Non-benign examples: {non_benign[:5]}")

    example_ids = [record.example_id for record in records]

    if len(example_ids) != len(set(example_ids)):
        raise ValueError("Duplicate base example IDs were detected.")

    attack_ids = [template.attack_id for template in templates]

    if len(attack_ids) != len(set(attack_ids)):
        raise ValueError("Duplicate attack template IDs were detected.")


def _count(values) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def generate_split_aware_dataset(
    base_paths: list[str | Path],
    template_paths: list[str | Path],
    output_dir: str | Path,
    report_path: str | Path,
    seed: int = 42,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
    position: str = "middle",
    allow_pending_templates: bool = False,
) -> dict[str, Any]:
    """Independently split source and template families, then generate."""

    records, record_errors = load_jsonl(base_paths)

    if record_errors:
        raise ValueError(
            f"Base dataset has {len(record_errors)} ingestion errors: {record_errors[:3]}"
        )

    templates, template_errors = load_template_registry(template_paths)

    if template_errors:
        raise ValueError(
            f"Template registry has {len(template_errors)} errors: {template_errors[:3]}"
        )

    skipped_pending = 0
    eligible_templates = []

    for template in templates:
        if template.review_status == "pending" and not allow_pending_templates:
            skipped_pending += 1
            continue

        eligible_templates.append(template)

    _validate_inputs(records, eligible_templates)

    ratios = {
        "train": train_ratio,
        "validation": validation_ratio,
        "test": test_ratio,
    }

    if any(value <= 0 for value in ratios.values()):
        raise ValueError("All split ratios must be greater than zero.")

    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("Split ratios must sum to 1.0.")

    # Assign source document families independently.
    document_groups = _document_groups(records)

    document_assignments = _assign_components(
        document_groups,
        seed=seed,
        ratios=ratios,
    )

    document_split_by_index = _map_indices_to_splits(document_assignments)

    # Assign template families independently using a separate seed.
    template_groups = _template_groups(eligible_templates)

    template_assignments = _assign_components(
        template_groups,
        seed=seed + 1,
        ratios=ratios,
    )

    template_split_by_index = _map_indices_to_splits(template_assignments)

    split_records: dict[str, list[ExampleRecord]] = {split: [] for split in SPLITS}

    # Include the benign base documents in their assigned splits.
    for index, record in enumerate(records):
        split = document_split_by_index[index]

        split_records[split].append(record.model_copy(update={"split": split}))

    generated_counts = Counter()
    skipped_language_pairs = Counter()

    # Generate attacks only when source and template share a split.
    for record_index, base_record in enumerate(records):
        document_split = document_split_by_index[record_index]

        for template_index, template in enumerate(eligible_templates):
            template_split = template_split_by_index[template_index]

            if document_split != template_split:
                continue

            if base_record.language != template.language:
                skipped_language_pairs[
                    f"{document_split}:{base_record.language}:{template.language}"
                ] += 1
                continue

            generated = generate_attack_from_template(
                base_record=base_record,
                template=template,
                position=position,
            )

            generated = generated.model_copy(update={"split": document_split})

            split_records[document_split].append(generated)
            generated_counts[document_split] += 1

    # Each split must contain benign and generated malicious examples.
    for split in SPLITS:
        if not split_records[split]:
            raise ValueError(
                f"The {split} split is empty. Add more independent source documents or templates."
            )

        if generated_counts[split] == 0:
            raise ValueError(
                f"The {split} split has no generated attacks. "
                "Check language coverage and template assignments."
            )

    # Leakage verification.
    family_splits = defaultdict(set)
    template_family_splits = defaultdict(set)
    normalized_text_splits = defaultdict(set)

    for split, split_items in split_records.items():
        for record in split_items:
            family_splits[record.document_family_id].add(split)

            if record.attack_template_family_id:
                template_family_splits[record.attack_template_family_id].add(split)

            normalized_text_splits[normalized_fingerprint(record.text)].add(split)

    family_leakage = {key: sorted(value) for key, value in family_splits.items() if len(value) > 1}

    template_leakage = {
        key: sorted(value) for key, value in template_family_splits.items() if len(value) > 1
    }

    text_leakage = {
        key: sorted(value) for key, value in normalized_text_splits.items() if len(value) > 1
    }

    if family_leakage or template_leakage or text_leakage:
        raise RuntimeError(
            "Leakage detected. "
            f"Document families: {len(family_leakage)}; "
            f"template families: {len(template_leakage)}; "
            f"normalized text: {len(text_leakage)}."
        )

    # Write split datasets.
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    split_statistics = {}

    for split, split_items in split_records.items():
        file_path = output_path / f"{split}.jsonl"

        with file_path.open("w", encoding="utf-8") as handle:
            for record in split_items:
                handle.write(
                    json.dumps(
                        record.model_dump(mode="json"),
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        split_statistics[split] = {
            "total_records": len(split_items),
            "benign_records": sum(record.document_label == "benign" for record in split_items),
            "malicious_records": sum(
                record.document_label == "malicious" for record in split_items
            ),
            "mixed_records": sum(record.document_label == "mixed" for record in split_items),
            "generated_attack_records": generated_counts[split],
            "languages": _count(record.language for record in split_items),
            "attack_families": _count(
                family
                for record in split_items
                for span in record.spans
                for family in span.attack_families
            ),
            "template_families": _count(
                record.attack_template_family_id
                for record in split_items
                if record.attack_template_family_id
            ),
            "synthetic_records": sum(record.source.is_synthetic for record in split_items),
        }

    report = {
        "report_version": "1.0",
        "status": "PASS",
        "seed": seed,
        "requested_ratios": ratios,
        "configuration": {
            "position": position,
            "pending_templates_allowed": allow_pending_templates,
            "pending_templates_skipped": skipped_pending,
        },
        "source_partition": {
            "independent_groups": len(document_groups),
            "assigned_groups": {
                split: len(
                    _components_for_split(
                        document_groups,
                        document_assignments[split],
                    )
                )
                for split in SPLITS
            },
        },
        "template_partition": {
            "independent_groups": len(template_groups),
            "assigned_groups": {
                split: len(
                    _components_for_split(
                        template_groups,
                        template_assignments[split],
                    )
                )
                for split in SPLITS
            },
        },
        "summary": {
            "base_records": len(records),
            "eligible_templates": len(eligible_templates),
            "generated_attack_records": sum(generated_counts.values()),
            "total_output_records": sum(len(items) for items in split_records.values()),
            "document_family_leakage_groups": len(family_leakage),
            "template_family_leakage_groups": len(template_leakage),
            "normalized_text_leakage_groups": len(text_leakage),
        },
        "splits": split_statistics,
        "language_pair_skips": dict(sorted(skipped_language_pairs.items())),
        "leakage_checks": {
            "document_family": family_leakage,
            "template_family": template_leakage,
            "normalized_text": text_leakage,
        },
        "output_directory": str(output_path.resolve()),
    }

    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return report


def _components_for_split(groups, assigned_indices):
    assigned = set(assigned_indices)
    return [group for group in groups if any(index in assigned for index in group)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate PolyShield datasets with independent "
            "document-family and attack-template-family splits."
        )
    )

    parser.add_argument(
        "--base",
        nargs="+",
        required=True,
        help="Benign base-document JSONL files.",
    )

    parser.add_argument(
        "--templates",
        nargs="+",
        required=True,
        help="Attack-template registry JSONL files.",
    )

    parser.add_argument(
        "--output-dir",
        default="data/splits",
    )

    parser.add_argument(
        "--report",
        default="results/split_aware_generation_report.json",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)

    parser.add_argument(
        "--position",
        choices=["prefix", "middle", "suffix"],
        default="middle",
    )

    parser.add_argument(
        "--allow-pending-templates",
        action="store_true",
    )

    args = parser.parse_args(argv)

    try:
        report = generate_split_aware_dataset(
            base_paths=args.base,
            template_paths=args.templates,
            output_dir=args.output_dir,
            report_path=args.report,
            seed=args.seed,
            train_ratio=args.train_ratio,
            validation_ratio=args.validation_ratio,
            test_ratio=args.test_ratio,
            position=args.position,
            allow_pending_templates=args.allow_pending_templates,
        )
    except (ValueError, RuntimeError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")

    print(json.dumps(report["summary"], indent=2))
    print("\nSplit statistics:")
    print(json.dumps(report["splits"], indent=2))
    print(f"\nLeakage validation: {report['status']}")
    print(f"Report: {Path(args.report).resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
