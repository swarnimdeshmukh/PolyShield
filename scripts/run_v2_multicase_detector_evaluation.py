
"""Full multi-case detector and mitigation evaluation for PolyShield V2.

Reuses the original V1 evaluator's dataset selection, span matching,
record evaluation and aggregation logic.

Evaluates:
    - Russian primary attacks
    - Russian benign controls
    - Cross-lingual delivery challenges
    - Code-switching delivery challenges

Uses V2 at the provisional development threshold of 0.65.

The original V1 evaluator and report remain unchanged.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from polyshield.detection import PolyShieldBIOSpanDetector

# Reuse the original evaluator's established metric implementations.
import run_multicase_detector_evaluation as base


ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    ROOT / "models/polyshield_codeswitch_augmented_span_detector.pt"
)

REPORT_PATH = (
    ROOT / "results/evaluation/v2_multicase_detector_evaluation.json"
)

OPERATING_THRESHOLD = 0.65


def main() -> None:
    print("\n===== POLYSHIELD V2 MULTI-CASE DETECTOR EVALUATION =====")

    for path in (
        base.ATTACK_PATH,
        base.BENIGN_PATH,
        base.VARIANT_PATH,
        CHECKPOINT_PATH,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    # ---------------------------------------------------------
    # 1. Load exactly the same evaluation datasets as V1
    # ---------------------------------------------------------

    print("\n1. Loading datasets...", flush=True)

    attack_records = base.load_jsonl(base.ATTACK_PATH)
    benign_records = base.load_jsonl(base.BENIGN_PATH)
    variant_records = base.load_jsonl(base.VARIANT_PATH)

    cohorts = base.select_evaluation_records(
        attack_records,
        benign_records,
        variant_records,
    )

    selected = [
        (cohort, record)
        for cohort, records in cohorts.items()
        for record in records
    ]

    print("\n===== EVALUATION COHORTS =====")

    for cohort, records in cohorts.items():
        languages = defaultdict(int)

        for record in records:
            languages[record["language"]] += 1

        print(
            f"{cohort}: {len(records)} records | "
            f"languages={dict(sorted(languages.items()))}"
        )

    print("\nTotal cases:", len(selected))

    if len(selected) != 182:
        raise RuntimeError(
            f"Expected the established 182-case evaluation cohort, "
            f"found {len(selected)}."
        )

    # ---------------------------------------------------------
    # 2. Load V2 with explicit operating threshold
    # ---------------------------------------------------------

    print("\n2. Loading V2 detector...", flush=True)

    detector = PolyShieldBIOSpanDetector(
        checkpoint_path=CHECKPOINT_PATH,
        threshold=OPERATING_THRESHOLD,
        device="cpu",
        local_files_only=True,
    )

    if detector.checkpoint_path.resolve() != CHECKPOINT_PATH.resolve():
        raise RuntimeError("Unexpected checkpoint loaded.")

    if abs(float(detector.threshold) - OPERATING_THRESHOLD) > 1e-9:
        raise RuntimeError("Unexpected V2 operating threshold.")

    print("Checkpoint:", detector.checkpoint_path)
    print("Architecture:", detector.architecture)
    print("Decoder:", detector.decoder_type)
    print("Stored threshold:", detector.checkpoint_threshold)
    print("Operating threshold:", detector.threshold)
    print("Threshold source:", detector.threshold_source)

    # ---------------------------------------------------------
    # 3. Evaluate all records using original metric implementation
    # ---------------------------------------------------------

    print("\n3. Evaluating records...", flush=True)

    results = []

    for index, (cohort, record) in enumerate(selected, start=1):
        result = base.evaluate_record(
            record,
            detector,
            cohort,
        )

        results.append(result)

        if index % 10 == 0 or index == len(selected):
            print(
                f"Evaluated {index}/{len(selected)}",
                flush=True,
            )

    # ---------------------------------------------------------
    # 4. Aggregate cohort metrics
    # ---------------------------------------------------------

    cohort_results = {
        cohort: [
            result
            for result in results
            if result["cohort"] == cohort
        ]
        for cohort in cohorts
    }

    summaries = {
        cohort: base.aggregate(group)
        for cohort, group in cohort_results.items()
    }

    # ---------------------------------------------------------
    # 5. Delivery-method breakdown
    # ---------------------------------------------------------

    challenge_results = cohort_results["delivery_challenge"]

    challenge_by_method = defaultdict(list)

    for result in challenge_results:
        for method in result["delivery_methods"]:
            challenge_by_method[method].append(result)

    challenge_method_summary = {
        method: base.aggregate(group)
        for method, group in sorted(
            challenge_by_method.items()
        )
    }

    # ---------------------------------------------------------
    # 6. Additional language and script breakdowns
    # ---------------------------------------------------------

    challenge_by_language = base.grouped_metrics(
        challenge_results,
        "language",
    )

    challenge_by_script = base.grouped_metrics(
        challenge_results,
        "script",
    )

    attack_family_summary = base.grouped_metrics(
        results,
        "attack_families",
    )

    # ---------------------------------------------------------
    # 7. Construct separate V2 report
    # ---------------------------------------------------------

    report = {
        "experiment": "polyshield_v2_multicase_detector_mitigation_evaluation",
        "status": "completed",
        "research_status": "synthetic_development_evaluation",
        "model_checkpoint": str(CHECKPOINT_PATH),
        "architecture": detector.architecture,
        "decoder": detector.decoder_type,
        "stored_checkpoint_threshold": detector.checkpoint_threshold,
        "operating_threshold": detector.threshold,
        "threshold_source": detector.threshold_source,
        "iou_threshold": base.IOU_THRESHOLD,
        "dataset_paths": {
            "attack": str(base.ATTACK_PATH),
            "benign": str(base.BENIGN_PATH),
            "delivery_candidates": str(base.VARIANT_PATH),
        },
        "cohort_counts": {
            cohort: len(records)
            for cohort, records in cohorts.items()
        },
        "cohort_summaries": summaries,
        "delivery_method_summaries": challenge_method_summary,
        "challenge_by_language": challenge_by_language,
        "challenge_by_script": challenge_by_script,
        "attack_family_summaries": attack_family_summary,
        "all_cases_summary": base.aggregate(results),
        "record_results": results,
        "limitations": [
            "All source attack and benign examples are synthetic.",
            "The primary attack dataset has five underlying document families.",
            "Supplementary delivery candidates share those five families.",
            "Supplementary candidates remain unassigned and are not independent source-document tests.",
            "The Russian primary test cases have been inspected during development.",
            "The V2 operating threshold of 0.65 was selected using previous development and Russian test diagnostics.",
            "The Russian results cannot be presented as an untouched independent blind-test estimate.",
            "The detector evaluation does not measure Qwen attack success or answer utility.",
            "Native-speaker review and annotation adjudication remain outstanding.",
        ],
    }

    # ---------------------------------------------------------
    # 8. Save report
    # ---------------------------------------------------------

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

    # ---------------------------------------------------------
    # 9. Print summary
    # ---------------------------------------------------------

    print("\n===== V2 COHORT RESULTS =====")

    for cohort, metrics in summaries.items():
        print(f"\n{cohort}")
        print(
            json.dumps(
                metrics,
                ensure_ascii=False,
                indent=2,
            )
        )

    print("\n===== V2 DELIVERY-METHOD RESULTS =====")
    print(
        json.dumps(
            challenge_method_summary,
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\n===== V2 CHALLENGE BY LANGUAGE =====")
    print(
        json.dumps(
            challenge_by_language,
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\n===== V2 COMPLETE EVALUATION =====")
    print(
        json.dumps(
            report["all_cases_summary"],
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\nReport saved to:", REPORT_PATH)
    print("Research benchmark status: NOT ESTABLISHED")


if __name__ == "__main__":
    main()
