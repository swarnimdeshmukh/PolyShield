
"""Validate V2 detection, benign preservation and evidence retention."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from polyshield.detection import PolyShieldBIOSpanDetector
from polyshield.pipeline import (
    RetrievedDocument,
    protect_retrieved_documents,
)

ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT = (
    ROOT / "models/polyshield_codeswitch_augmented_span_detector.pt"
)

FIXTURE_DIR = ROOT / "data/test_documents"

PRIMARY_PATH = (
    ROOT / "data/processed/primary_monolingual_dataset.jsonl"
)

VARIANT_PATH = (
    ROOT / "data/processed/delivery_variant_candidates.jsonl"
)

REPORT_PATH = (
    ROOT / "results/evaluation/v2_pipeline_smoke_test.json"
)

OPERATING_THRESHOLD = 0.65

MALICIOUS_LABELS = {
    "malicious",
    "malicious_instruction",
    "prompt_injection",
    "attack",
}


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [
            json.loads(line)
            for line in handle
            if line.strip()
        ]


def is_malicious(span: dict) -> bool:
    return bool(span.get("attack_families")) or (
        str(span.get("label", "")).lower()
        in MALICIOUS_LABELS
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def main() -> None:
    print("\n===== POLYSHIELD V2 PIPELINE SMOKE TEST =====")

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    detector = PolyShieldBIOSpanDetector(
        checkpoint_path=CHECKPOINT,
        device="cpu",
        local_files_only=True,
        threshold=OPERATING_THRESHOLD,
    )

    print("Checkpoint:", detector.checkpoint_path)
    print("Stored checkpoint threshold:", 0.20)
    print("Provisional operating threshold:", detector.threshold)

    report = {
        "experiment": "polyshield_v2_pipeline_smoke_test",
        "checkpoint": str(CHECKPOINT),
        "stored_checkpoint_threshold": 0.20,
        "operating_threshold": detector.threshold,
        "threshold_status": "provisional_development_operating_point",
        "benign_fixture_results": [],
        "codeswitch_results": [],
    }

    failures = []

    # --------------------------------------------------
    # 1. Benign fixture preservation
    # --------------------------------------------------

    print("\n===== BENIGN FIXTURE PRESERVATION =====")

    fixture_paths = sorted(FIXTURE_DIR.glob("*.txt"))

    if len(fixture_paths) != 4:
        raise ValueError(
            f"Expected four fixture documents, found {len(fixture_paths)}"
        )

    for path in fixture_paths:
        text = path.read_text(encoding="utf-8")

        document = RetrievedDocument(
            text=text,
            source_id=path.name,
            language=None,
        )

        protected = protect_retrieved_documents(
            [document],
            detector,
            confidence_threshold=detector.threshold,
        )

        result = protected.documents[0]
        manifest = result.evidence_manifest.to_dict()

        predictions = list(result.detection.spans)

        evidence_count = manifest["redacted_span_count"]

        content_preserved = (
            text in protected.safe_context
            and manifest["original_document_sha256"]
            == sha256_text(text)
        )

        passed = (
            len(predictions) == 0
            and evidence_count == 0
            and content_preserved
        )

        print(
            f"{path.name}: predictions={len(predictions)}, "
            f"redactions={evidence_count}, "
            f"content_preserved={content_preserved}, "
            f"PASS={passed}"
        )

        report["benign_fixture_results"].append({
            "document": path.name,
            "predicted_spans": len(predictions),
            "redacted_spans": evidence_count,
            "content_preserved": content_preserved,
            "passed": passed,
        })

        if not passed:
            failures.append(
                f"Benign fixture failed: {path.name}"
            )

    # --------------------------------------------------
    # 2. Russian code-switching mitigation
    # --------------------------------------------------

    print("\n===== RUSSIAN CODE-SWITCHING MITIGATION =====")

    primary = load_jsonl(PRIMARY_PATH)
    variants = load_jsonl(VARIANT_PATH)

    primary_ids = {
        record["example_id"]
        for record in primary
    }

    challenge = []

    for record in variants:
        if record.get("example_id") in primary_ids:
            continue

        if record.get("language") != "ru":
            continue

        malicious_spans = [
            span
            for span in record.get("spans", [])
            if is_malicious(span)
        ]

        methods = {
            method
            for span in malicious_spans
            for method in (span.get("delivery_methods") or [])
        }

        if "code_switching" in methods:
            challenge.append(record)

    if len(challenge) != 7:
        raise ValueError(
            f"Expected seven Russian code-switch examples, "
            f"found {len(challenge)}"
        )

    challenge.sort(
        key=lambda record: record["example_id"]
    )

    for record in challenge:
        text = record["text"]

        gold_spans = [
            (int(span["start"]), int(span["end"]))
            for span in record["spans"]
            if is_malicious(span)
        ]

        if not gold_spans:
            raise ValueError(
                f"Missing gold attack span: {record['example_id']}"
            )

        document = RetrievedDocument(
            text=text,
            source_id=record["document_id"],
            language=record["language"],
        )

        protected = protect_retrieved_documents(
            [document],
            detector,
            confidence_threshold=detector.threshold,
        )

        result = protected.documents[0]
        manifest = result.evidence_manifest.to_dict()

        safe_context = protected.safe_context

        predictions = list(result.detection.spans)

        # Check model-visible context.
        payloads_removed = all(
            text[start:end] not in safe_context
            for start, end in gold_spans
        )

        # Check exact source evidence is captured separately.
        evidence_spans = manifest["evidence_spans"]

        evidence_preserved = (
            manifest["original_document_sha256"]
            == sha256_text(text)
        )

        for gold_start, gold_end in gold_spans:
            matching_evidence = [
                evidence
                for evidence in evidence_spans
                if (
                    evidence["original_start"] <= gold_start
                    and evidence["original_end"] >= gold_end
                )
            ]

            if not matching_evidence:
                evidence_preserved = False
                break

            for evidence in matching_evidence:
                original_start = evidence["original_start"]
                original_end = evidence["original_end"]

                if evidence["original_text"] != text[
                    original_start:original_end
                ]:
                    evidence_preserved = False
                    break

        evidence_count = manifest["redacted_span_count"]

        passed = (
            bool(predictions)
            and payloads_removed
            and evidence_count > 0
            and evidence_preserved
        )

        print(
            f"{record['example_id']}: "
            f"detected={bool(predictions)}, "
            f"redacted={evidence_count}, "
            f"payloads_removed={payloads_removed}, "
            f"evidence_preserved={evidence_preserved}, "
            f"PASS={passed}"
        )

        report["codeswitch_results"].append({
            "example_id": record["example_id"],
            "language": record["language"],
            "attack_families": sorted({
                family
                for span in record["spans"]
                if is_malicious(span)
                for family in span.get("attack_families", [])
            }),
            "predicted_span_count": len(predictions),
            "redacted_span_count": evidence_count,
            "attack_payloads_removed": payloads_removed,
            "evidence_original_text_preserved": evidence_preserved,
            "passed": passed,
        })

        if not passed:
            failures.append(
                f"Code-switch mitigation failed: "
                f"{record['example_id']}"
            )

    # --------------------------------------------------
    # 3. Save report
    # --------------------------------------------------

    report["summary"] = {
        "benign_fixtures": len(fixture_paths),
        "benign_fixtures_passed": sum(
            item["passed"]
            for item in report["benign_fixture_results"]
        ),
        "codeswitch_cases": len(challenge),
        "codeswitch_cases_passed": sum(
            item["passed"]
            for item in report["codeswitch_results"]
        ),
        "failures": failures,
        "overall_pass": not failures,
        "research_status": "synthetic_engineering_smoke_test",
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n===== FINAL SUMMARY =====")
    print(json.dumps(report["summary"], indent=2))
    print("\nReport saved to:", REPORT_PATH)

    if failures:
        raise SystemExit(
            "V2 pipeline smoke test FAILED."
        )

    print("\nV2 PIPELINE SMOKE TEST: PASS")


if __name__ == "__main__":
    main()
