"""Leakage-safe, reproducible dataset splitting for PolyShield."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from polyshield.data.dataset_builder import (
    load_jsonl,
    normalized_fingerprint,
)

SPLIT_NAMES = ("train", "validation", "test")


class UnionFind:
    """Disjoint-set structure for connected leakage groups."""

    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)

        if left_root == right_root:
            return

        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root

        self.parent[right_root] = left_root

        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def build_leakage_groups(records) -> list[list[int]]:
    """Connect records sharing a family, template, or normalized text."""

    union_find = UnionFind(len(records))
    first_seen: dict[tuple[str, str], int] = {}

    for index, record in enumerate(records):
        keys = [
            ("family", record.document_family_id),
            ("text", normalized_fingerprint(record.text)),
        ]

        if record.attack_template_id:
            keys.append(("template", record.attack_template_id))

        for key in keys:
            if key in first_seen:
                union_find.union(index, first_seen[key])
            else:
                first_seen[key] = index

    groups: dict[int, list[int]] = defaultdict(list)

    for index in range(len(records)):
        groups[union_find.find(index)].append(index)

    return list(groups.values())


def assign_groups(
    groups: list[list[int]],
    total_records: int,
    ratios: dict[str, float],
    seed: int,
) -> dict[str, list[int]]:
    """Assign complete groups while approximating requested proportions."""

    if len(groups) < 3:
        raise ValueError(
            "At least three independent leakage groups are required "
            "to populate train, validation, and test."
        )

    if set(ratios) != set(SPLIT_NAMES):
        raise ValueError(f"Ratios must contain exactly: {SPLIT_NAMES}")

    if any(value <= 0 for value in ratios.values()):
        raise ValueError("Every split ratio must be greater than zero.")

    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("Split ratios must sum to 1.0.")

    rng = random.Random(seed)

    shuffled_groups = list(groups)
    rng.shuffle(shuffled_groups)
    shuffled_groups.sort(key=len, reverse=True)

    targets = {split: total_records * ratios[split] for split in SPLIT_NAMES}

    assigned = {split: [] for split in SPLIT_NAMES}

    counts = Counter()

    # Seed each split with one independent group.
    for split, group in zip(SPLIT_NAMES, shuffled_groups[:3]):
        assigned[split].extend(group)
        counts[split] += len(group)

    # Assign remaining groups to the most underfilled split.
    for group in shuffled_groups[3:]:
        split = min(
            SPLIT_NAMES,
            key=lambda name: (
                counts[name] / targets[name],
                SPLIT_NAMES.index(name),
            ),
        )

        assigned[split].extend(group)
        counts[split] += len(group)

    return assigned


def _count_values(values) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def split_dataset(
    input_paths: list[str | Path],
    output_dir: str | Path,
    report_path: str | Path,
    seed: int = 42,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> dict[str, Any]:
    """Load, group, split, validate, and write a dataset."""

    records, ingestion_errors = load_jsonl(input_paths)

    if ingestion_errors:
        raise ValueError(
            f"Dataset contains {len(ingestion_errors)} ingestion errors. Fix them before splitting."
        )

    if not records:
        raise ValueError("No valid records were loaded.")

    if any(record.split != "unassigned" for record in records):
        raise ValueError(
            "Input records must all have split='unassigned'. "
            "Do not silently overwrite existing split assignments."
        )

    example_ids = [record.example_id for record in records]

    if len(example_ids) != len(set(example_ids)):
        raise ValueError("Duplicate example IDs prevent safe splitting.")

    missing_template_ids = [
        record.example_id
        for record in records
        if (
            record.source.is_synthetic
            and record.source.generation_method
            and record.source.generation_method.startswith("controlled_attack_insertion:")
            and not record.attack_template_id
        )
    ]

    if missing_template_ids:
        raise ValueError(
            "Controlled attack records are missing attack_template_id. "
            "Regenerate them using the updated generator. "
            f"Examples: {missing_template_ids[:5]}"
        )

    ratios = {
        "train": train_ratio,
        "validation": validation_ratio,
        "test": test_ratio,
    }

    # Validate ratios before creating any output.
    if any(value <= 0 for value in ratios.values()):
        raise ValueError("Every split ratio must be greater than zero.")

    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("Split ratios must sum to 1.0.")

    groups = build_leakage_groups(records)

    assignments = assign_groups(
        groups=groups,
        total_records=len(records),
        ratios=ratios,
        seed=seed,
    )

    split_records = {}

    for split_name, indices in assignments.items():
        split_records[split_name] = []

        for index in indices:
            record = records[index].model_copy(update={"split": split_name})
            split_records[split_name].append(record)

    if any(not split_records[name] for name in SPLIT_NAMES):
        raise RuntimeError("At least one split is empty.")

    # Verify family, template, and normalized-text leakage.
    family_assignments = defaultdict(set)
    template_assignments = defaultdict(set)
    text_assignments = defaultdict(set)

    for split_name, split_items in split_records.items():
        for record in split_items:
            family_assignments[record.document_family_id].add(split_name)

            if record.attack_template_id:
                template_assignments[record.attack_template_id].add(split_name)

            text_assignments[normalized_fingerprint(record.text)].add(split_name)

    family_leakage = {
        key: sorted(value) for key, value in family_assignments.items() if len(value) > 1
    }

    template_leakage = {
        key: sorted(value) for key, value in template_assignments.items() if len(value) > 1
    }

    text_leakage = {key: sorted(value) for key, value in text_assignments.items() if len(value) > 1}

    if family_leakage or template_leakage or text_leakage:
        raise RuntimeError(
            "Leakage detected after splitting. "
            f"Families: {len(family_leakage)}, "
            f"templates: {len(template_leakage)}, "
            f"text groups: {len(text_leakage)}."
        )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    split_statistics = {}

    for split_name, split_items in split_records.items():
        file_path = output_path / f"{split_name}.jsonl"

        with file_path.open("w", encoding="utf-8") as handle:
            for record in split_items:
                handle.write(
                    json.dumps(
                        record.model_dump(mode="json"),
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        attack_families = [
            family
            for record in split_items
            for span in record.spans
            for family in span.attack_families
        ]

        split_statistics[split_name] = {
            "records": len(split_items),
            "actual_ratio": round(
                len(split_items) / len(records),
                4,
            ),
            "languages": _count_values(record.language for record in split_items),
            "document_labels": _count_values(record.document_label for record in split_items),
            "attack_families": _count_values(attack_families),
            "synthetic_records": sum(record.source.is_synthetic for record in split_items),
            "independent_groups": sum(
                1
                for group in groups
                if any(index in set(assignments[split_name]) for index in group)
            ),
        }

    report = {
        "report_version": "1.0",
        "status": "PASS",
        "seed": seed,
        "requested_ratios": ratios,
        "summary": {
            "total_records": len(records),
            "independent_leakage_groups": len(groups),
            "family_leakage_groups": len(family_leakage),
            "template_leakage_groups": len(template_leakage),
            "text_leakage_groups": len(text_leakage),
        },
        "splits": split_statistics,
        "leakage_checks": {
            "document_family": family_leakage,
            "attack_template": template_leakage,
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create leakage-safe PolyShield dataset splits.")

    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="One or more unassigned JSONL datasets.",
    )

    parser.add_argument(
        "--output-dir",
        default="data/splits",
    )

    parser.add_argument(
        "--report",
        default="results/split_quality_report.json",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)

    args = parser.parse_args(argv)

    try:
        report = split_dataset(
            input_paths=args.input,
            output_dir=args.output_dir,
            report_path=args.report,
            seed=args.seed,
            train_ratio=args.train_ratio,
            validation_ratio=args.validation_ratio,
            test_ratio=args.test_ratio,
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
