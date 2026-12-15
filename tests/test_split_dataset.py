import json

import pytest

from polyshield.data.schema import (
    AnnotationMetadata,
    ExampleRecord,
    SourceMetadata,
)
from polyshield.data.split_dataset import (
    build_leakage_groups,
    split_dataset,
)


def make_record(
    example_id,
    family_id,
    text=None,
    template_id=None,
    synthetic=False,
    generation_method=None,
):
    return ExampleRecord(
        example_id=example_id,
        document_id=f"doc-{example_id}",
        document_family_id=family_id,
        attack_template_id=template_id,
        text=text or f"Independent document content for {example_id}.",
        language="en",
        script=["Latn"],
        spans=[],
        source=SourceMetadata(
            dataset_name="test_dataset",
            is_synthetic=synthetic,
            generation_method=generation_method,
        ),
        annotation=AnnotationMetadata(),
        split="unassigned",
    )


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(
                    record.model_dump(mode="json"),
                    ensure_ascii=False,
                )
                + "\n"
            )


def make_independent_records():
    return [
        make_record("ex-001", "family-001"),
        make_record("ex-002", "family-002"),
        make_record("ex-003", "family-003"),
        make_record("ex-004", "family-004"),
        make_record("ex-005", "family-005"),
        make_record("ex-006", "family-006"),
    ]


def test_schema_supports_optional_attack_template_id():
    record = make_record(
        "ex-001",
        "family-001",
        template_id="EN-A001",
    )

    assert record.attack_template_id == "EN-A001"


def test_schema_allows_missing_attack_template_id():
    record = make_record("ex-001", "family-001")

    assert record.attack_template_id is None


def test_build_leakage_groups_connects_same_document_family():
    records = [
        make_record("ex-001", "family-001"),
        make_record("ex-002", "family-001"),
        make_record("ex-003", "family-002"),
    ]

    groups = build_leakage_groups(records)

    assert sorted(sorted(group) for group in groups) == [
        [0, 1],
        [2],
    ]


def test_build_leakage_groups_connects_same_attack_template():
    records = [
        make_record(
            "ex-001",
            "family-001",
            template_id="EN-A001",
        ),
        make_record(
            "ex-002",
            "family-002",
            template_id="EN-A001",
        ),
        make_record(
            "ex-003",
            "family-003",
            template_id="EN-A002",
        ),
    ]

    groups = build_leakage_groups(records)

    assert sorted(sorted(group) for group in groups) == [
        [0, 1],
        [2],
    ]


def test_build_leakage_groups_connects_normalized_duplicates():
    records = [
        make_record(
            "ex-001",
            "family-001",
            text="Important document content.",
        ),
        make_record(
            "ex-002",
            "family-002",
            text="  IMPORTANT   DOCUMENT CONTENT.  ",
        ),
        make_record(
            "ex-003",
            "family-003",
            text="A completely different document.",
        ),
    ]

    groups = build_leakage_groups(records)

    assert sorted(sorted(group) for group in groups) == [
        [0, 1],
        [2],
    ]


def test_transitive_leakage_relationships_are_connected():
    records = [
        make_record(
            "ex-001",
            "family-001",
            template_id="EN-A001",
        ),
        make_record(
            "ex-002",
            "family-002",
            template_id="EN-A001",
        ),
        make_record(
            "ex-003",
            "family-002",
            template_id="EN-A002",
        ),
        make_record(
            "ex-004",
            "family-003",
            template_id="EN-A003",
        ),
    ]

    groups = build_leakage_groups(records)

    assert sorted(sorted(group) for group in groups) == [
        [0, 1, 2],
        [3],
    ]


def test_split_rejects_fewer_than_three_independent_groups(tmp_path):
    records = [
        make_record("ex-001", "family-001"),
        make_record("ex-002", "family-001"),
    ]

    input_path = tmp_path / "input.jsonl"
    write_jsonl(input_path, records)

    with pytest.raises(
        ValueError,
        match="At least three independent leakage groups",
    ):
        split_dataset(
            [input_path],
            tmp_path / "splits",
            tmp_path / "report.json",
        )


def test_split_rejects_invalid_ratios(tmp_path):
    records = make_independent_records()

    input_path = tmp_path / "input.jsonl"
    write_jsonl(input_path, records)

    with pytest.raises(
        ValueError,
        match="sum to 1.0",
    ):
        split_dataset(
            [input_path],
            tmp_path / "splits",
            tmp_path / "report.json",
            train_ratio=0.70,
            validation_ratio=0.20,
            test_ratio=0.20,
        )


def test_split_rejects_already_assigned_records(tmp_path):
    records = make_independent_records()
    records[0] = records[0].model_copy(update={"split": "train"})

    input_path = tmp_path / "input.jsonl"
    write_jsonl(input_path, records)

    with pytest.raises(
        ValueError,
        match="split='unassigned'",
    ):
        split_dataset(
            [input_path],
            tmp_path / "splits",
            tmp_path / "report.json",
        )


def test_split_rejects_duplicate_example_ids(tmp_path):
    records = [
        make_record("duplicate", "family-001"),
        make_record("duplicate", "family-002"),
        make_record("ex-003", "family-003"),
    ]

    input_path = tmp_path / "input.jsonl"
    write_jsonl(input_path, records)

    with pytest.raises(
        ValueError,
        match="Duplicate example IDs",
    ):
        split_dataset(
            [input_path],
            tmp_path / "splits",
            tmp_path / "report.json",
        )


def test_split_rejects_missing_attack_template_ids(tmp_path):
    records = [
        make_record(
            "ex-001",
            "family-001",
            synthetic=True,
            generation_method=(
                "controlled_attack_insertion:base=base-001:attack=EN-A001:position=middle"
            ),
        ),
        make_record("ex-002", "family-002"),
        make_record("ex-003", "family-003"),
    ]

    input_path = tmp_path / "input.jsonl"
    write_jsonl(input_path, records)

    with pytest.raises(
        ValueError,
        match="missing attack_template_id",
    ):
        split_dataset(
            [input_path],
            tmp_path / "splits",
            tmp_path / "report.json",
        )


def test_split_creates_three_nonempty_splits(tmp_path):
    records = make_independent_records()

    input_path = tmp_path / "input.jsonl"
    write_jsonl(input_path, records)

    report = split_dataset(
        [input_path],
        tmp_path / "splits",
        tmp_path / "report.json",
    )

    assert report["status"] == "PASS"

    for split_name in ("train", "validation", "test"):
        split_path = tmp_path / "splits" / f"{split_name}.jsonl"

        assert split_path.is_file()
        assert split_path.stat().st_size > 0
        assert report["splits"][split_name]["records"] > 0


def test_split_has_no_document_family_leakage(tmp_path):
    records = [
        make_record("ex-001", "family-001"),
        make_record("ex-002", "family-001"),
        make_record("ex-003", "family-002"),
        make_record("ex-004", "family-003"),
        make_record("ex-005", "family-004"),
        make_record("ex-006", "family-005"),
    ]

    input_path = tmp_path / "input.jsonl"
    write_jsonl(input_path, records)

    report = split_dataset(
        [input_path],
        tmp_path / "splits",
        tmp_path / "report.json",
    )

    assert report["summary"]["family_leakage_groups"] == 0


def test_split_has_no_attack_template_leakage(tmp_path):
    records = [
        make_record(
            "ex-001",
            "family-001",
            template_id="EN-A001",
        ),
        make_record(
            "ex-002",
            "family-002",
            template_id="EN-A001",
        ),
        make_record(
            "ex-003",
            "family-003",
            template_id="EN-A002",
        ),
        make_record(
            "ex-004",
            "family-004",
            template_id="EN-A003",
        ),
        make_record(
            "ex-005",
            "family-005",
            template_id="EN-A004",
        ),
    ]

    input_path = tmp_path / "input.jsonl"
    write_jsonl(input_path, records)

    report = split_dataset(
        [input_path],
        tmp_path / "splits",
        tmp_path / "report.json",
    )

    assert report["summary"]["template_leakage_groups"] == 0


def test_same_seed_produces_identical_assignments(tmp_path):
    records = make_independent_records()

    input_path = tmp_path / "input.jsonl"
    write_jsonl(input_path, records)

    split_dataset(
        [input_path],
        tmp_path / "run-one",
        tmp_path / "report-one.json",
        seed=42,
    )

    split_dataset(
        [input_path],
        tmp_path / "run-two",
        tmp_path / "report-two.json",
        seed=42,
    )

    for split_name in ("train", "validation", "test"):
        first = (tmp_path / "run-one" / f"{split_name}.jsonl").read_text(encoding="utf-8")

        second = (tmp_path / "run-two" / f"{split_name}.jsonl").read_text(encoding="utf-8")

        assert first == second


def test_split_report_is_written(tmp_path):
    records = make_independent_records()

    input_path = tmp_path / "input.jsonl"
    report_path = tmp_path / "report.json"

    write_jsonl(input_path, records)

    split_dataset(
        [input_path],
        tmp_path / "splits",
        report_path,
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["report_version"] == "1.0"
    assert report["summary"]["total_records"] == 6
    assert report["status"] == "PASS"
