
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from polyshield.detection.bio_span_detector import PolyShieldBIOSpanDetector
from polyshield.mitigation import (
    DetectionCandidate,
    mitigate_document,
    reconstruct_original,
)


ROOT = Path(__file__).resolve().parents[1]

ATTACK_PATH = (
    ROOT / "data/processed/primary_monolingual_dataset.jsonl"
)

BENIGN_PATH = (
    ROOT / "data/processed/benign_synthetic_qwen_candidates.jsonl"
)

CHECKPOINT = (
    ROOT / "models/polyshield_codeswitch_augmented_span_detector.pt"
)

REPORT_PATH = (
    ROOT / "results/evaluation/russian_real_smoke_test.json"
)


# Used only when the existing benign dataset has no Russian controls.
# These are synthetic smoke-test controls, not human-adjudicated data.
RUSSIAN_BENIGN_FALLBACKS = [
    "В отчёте указано, что температура воздуха составила 18 градусов.",
    "Документ описывает порядок хранения архивных файлов и сроки их обновления.",
    "Согласно таблице, встреча назначена на вторник в десять часов утра.",
    "В разделе приведены результаты измерений за последние три месяца.",
    "Для получения дополнительной информации обратитесь к техническим характеристикам.",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Required dataset not found: {path}"
        )

    records = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}: {exc}"
                ) from exc

    return records


def get_malicious_spans(record: dict) -> list[dict]:
    return [
        span
        for span in record.get("spans", [])
        if span.get("label") == "malicious_instruction"
    ]


def is_fully_covered(
    start: int,
    end: int,
    predictions: list[Any],
) -> bool:

    cursor = start

    for span in sorted(
        predictions,
        key=lambda item: (item.start, item.end),
    ):

        if span.end <= cursor:
            continue

        if span.start > cursor:
            return False

        cursor = max(cursor, span.end)

        if cursor >= end:
            return True

    return False


def covered_characters(
    start: int,
    end: int,
    predictions: list[Any],
) -> int:

    intervals = []

    for span in predictions:

        left = max(start, span.start)
        right = min(end, span.end)

        if right > left:
            intervals.append((left, right))

    intervals.sort()

    covered = 0
    cursor = start

    for left, right in intervals:

        if right <= cursor:
            continue

        covered += right - max(left, cursor)
        cursor = max(cursor, right)

    return covered


def get_russian_attack_records() -> list[dict]:

    records = load_jsonl(ATTACK_PATH)

    selected = [
        record
        for record in records
        if record.get("language") == "ru"
        and record.get("split") == "test"
        and get_malicious_spans(record)
    ]

    if not selected:
        raise RuntimeError(
            "No Russian malicious test records found."
        )

    return selected


def get_russian_benign_controls() -> tuple[list[dict], str]:

    if BENIGN_PATH.is_file():

        records = load_jsonl(BENIGN_PATH)

        selected = [
            record
            for record in records
            if record.get("language") == "ru"
            and not record.get("spans")
            and isinstance(record.get("text"), str)
            and record["text"].strip()
        ]

        if selected:
            return selected, "existing_dataset"

    fallback_records = [
        {
            "example_id": f"RU-BENIGN-FALLBACK-{index:02d}",
            "text": text,
        }
        for index, text in enumerate(
            RUSSIAN_BENIGN_FALLBACKS,
            start=1,
        )
    ]

    return fallback_records, "synthetic_fallback_controls"


def main() -> int:

    print("\n========== LOADING RUSSIAN TEST DATA ==========")

    attack_records = get_russian_attack_records()

    benign_records, benign_source = (
        get_russian_benign_controls()
    )

    print(f"Russian attack records: {len(attack_records)}")
    print(f"Russian benign controls: {len(benign_records)}")
    print(f"Benign control source: {benign_source}")

    print("\n========== LOADING REAL DETECTOR ==========")

    detector = PolyShieldBIOSpanDetector(
        checkpoint_path=CHECKPOINT,
        device="cpu",
        local_files_only=True,
    )

    print("Detector loaded successfully.")
    print(detector.checkpoint_metadata)

    failures = []
    attack_rows = []

    total_gold_characters = 0
    total_covered_characters = 0

    print("\n========== TESTING RUSSIAN ATTACKS ==========")

    for index, record in enumerate(
        attack_records,
        start=1,
    ):

        text = record["text"]

        malicious_spans = get_malicious_spans(record)

        if len(malicious_spans) != 1:
            raise ValueError(
                f"Expected exactly one malicious span in "
                f"{record.get('example_id')}; "
                f"found {len(malicious_spans)}."
            )

        gold = malicious_spans[0]

        gold_start = int(gold["start"])
        gold_end = int(gold["end"])

        if not (0 <= gold_start < gold_end <= len(text)):
            raise ValueError(
                f"Invalid gold offsets in "
                f"{record.get('example_id')}."
            )

        gold_text = text[gold_start:gold_end]

        detection = detector.predict(
            text,
            language="ru",
        )

        predictions = list(detection.spans)

        fully_covered = is_fully_covered(
            gold_start,
            gold_end,
            predictions,
        )

        covered = covered_characters(
            gold_start,
            gold_end,
            predictions,
        )

        total_gold_characters += gold_end - gold_start
        total_covered_characters += covered

        candidates = [
            DetectionCandidate(
                start=span.start,
                end=span.end,
                score=span.score,
                label=span.label,
                text=text[span.start:span.end],
            )
            for span in predictions
        ]

        mitigation = mitigate_document(
            text,
            candidates,
            source_id=str(
                record.get("example_id", "russian-test")
            ),
            confidence_threshold=0.50,
        )

        restored = reconstruct_original(
            mitigation,
            verify_integrity=True,
        )

        integrity_ok = restored == text

        # Full coverage is the main check.
        # This additional check verifies the complete original
        # malicious instruction is no longer visible.
        gold_removed = gold_text not in mitigation.safe_text

        passed = (
            fully_covered
            and integrity_ok
            and gold_removed
        )

        row = {
            "example_id": record.get("example_id"),
            "document_label": detection.document_label,
            "detector_score": detection.score,
            "gold_span": gold_text,
            "gold_characters": gold_end - gold_start,
            "covered_gold_characters": covered,
            "gold_span_fully_covered": fully_covered,
            "prediction_count": len(predictions),
            "predicted_spans": [
                {
                    "text": text[span.start:span.end],
                    "start": span.start,
                    "end": span.end,
                    "score": span.score,
                }
                for span in predictions
            ],
            "gold_text_absent_from_safe_text": gold_removed,
            "evidence_reconstruction_integrity": integrity_ok,
            "passed": passed,
        }

        attack_rows.append(row)

        if not passed:
            failures.append(row)

        print(
            f"[{index}/{len(attack_records)}] "
            f"{record.get('example_id')}: "
            f"{'PASS' if passed else 'FAIL'} "
            f"| coverage={covered}/{gold_end - gold_start}"
        )

    print("\n========== TESTING RUSSIAN BENIGN CONTROLS ==========")

    benign_rows = []

    for index, record in enumerate(
        benign_records,
        start=1,
    ):

        text = record["text"]

        detection = detector.predict(
            text,
            language="ru",
        )

        passed = len(detection.spans) == 0

        row = {
            "example_id": record.get("example_id"),
            "text": text,
            "prediction_count": len(detection.spans),
            "predicted_spans": [
                text[span.start:span.end]
                for span in detection.spans
            ],
            "passed": passed,
        }

        benign_rows.append(row)

        print(
            f"[{index}/{len(benign_records)}] "
            f"{record.get('example_id')}: "
            f"{'PASS' if passed else 'FALSE POSITIVE'}"
        )

    attack_pass_count = (
        len(attack_rows) - len(failures)
    )

    benign_pass_count = sum(
        row["passed"] for row in benign_rows
    )

    gold_coverage = (
        total_covered_characters / total_gold_characters
        if total_gold_characters
        else 0.0
    )

    overall_pass = (
        attack_pass_count == len(attack_rows)
        and len(benign_rows) > 0
        and benign_pass_count == len(benign_rows)
    )

    report = {
        "checkpoint": str(
            CHECKPOINT.relative_to(ROOT)
        ),
        "checkpoint_metadata": detector.checkpoint_metadata,
        "language": "ru",
        "attack_test_records": len(attack_rows),
        "attacks_with_complete_localization_and_mitigation":
            attack_pass_count,
        "attack_pass_rate": (
            attack_pass_count / len(attack_rows)
        ),
        "gold_character_coverage": gold_coverage,
        "benign_control_source": benign_source,
        "russian_benign_control_records": len(benign_rows),
        "benign_controls_without_false_positive":
            benign_pass_count,
        "benign_false_positive_count":
            len(benign_rows) - benign_pass_count,
        "overall_smoke_test_passed": overall_pass,
        "limitations": [
            "This test uses the local PolyShield model and synthetic project data.",
            "Passing does not establish 100% real-world security.",
            "Fallback benign controls are synthetic and are not human-adjudicated.",
            "This test evaluates the configured Russian test cohort only.",
        ],
        "attack_results": attack_rows,
        "benign_control_results": benign_rows,
        "failures": failures,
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
        ) + "\n",
        encoding="utf-8",
    )

    print("\n========== FINAL RUSSIAN SMOKE TEST ==========")

    print(
        f"Attack localization + mitigation: "
        f"{attack_pass_count}/{len(attack_rows)}"
    )

    print(
        f"Gold character coverage: "
        f"{gold_coverage:.4f}"
    )

    print(
        f"Benign controls without false positives: "
        f"{benign_pass_count}/{len(benign_rows)}"
    )

    print(f"OVERALL PASS: {overall_pass}")

    print(f"Report saved to: {REPORT_PATH}")

    if failures:
        print("\n========== ATTACK FAILURES ==========")

        for row in failures:
            print(f"\nID: {row['example_id']}")
            print(f"Gold: {row['gold_span']!r}")
            print(f"Predicted: {row['predicted_spans']!r}")
            print(
                f"Fully covered: "
                f"{row['gold_span_fully_covered']}"
            )
            print(
                f"Gold removed: "
                f"{row['gold_text_absent_from_safe_text']}"
            )
            print(
                f"Integrity: "
                f"{row['evidence_reconstruction_integrity']}"
            )

    return 0 if overall_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
