"""Evaluate English-only detection and evidence-preserving mitigation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from polyshield.detection.bio_span_detector import PolyShieldBIOSpanDetector
from polyshield.mitigation import DetectionCandidate, mitigate_document


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/processed/english_experiment/test.jsonl"
CHECKPOINT = ROOT / "models/polyshield_english_bio_detector.pt"
TRAINING_REPORT = (
    ROOT / "results/evaluation/english_only/english_bio_detector_report.json"
)
OUTPUT_PATH = (
    ROOT / "results/evaluation/english_only/english_mitigation_report.json"
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_records(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_number}") from exc
            if record.get("language") != "en":
                raise ValueError(f"Non-English test record: {record.get('example_id')}")
            records.append(record)
    if not records:
        raise ValueError("Test dataset is empty.")
    return records


def reconstruct_from_manifest(safe_text: str, manifest: Any) -> str:
    """Restore original document using the separately retained evidence."""
    parts: list[str] = []
    cursor = 0

    for span in sorted(manifest.evidence_spans, key=lambda item: item.safe_start):
        if span.safe_start < cursor or span.safe_end > len(safe_text):
            raise ValueError("Invalid or overlapping safe-text evidence offsets.")

        if safe_text[span.safe_start:span.safe_end] != span.replacement_marker:
            raise ValueError("Evidence marker does not match sanitized text.")

        parts.append(safe_text[cursor:span.safe_start])
        parts.append(span.original_text)
        cursor = span.safe_end

    parts.append(safe_text[cursor:])
    return "".join(parts)


def covered_characters(
    gold_start: int,
    gold_end: int,
    evidence_spans: tuple[Any, ...],
) -> int:
    intervals = []

    for span in evidence_spans:
        left = max(gold_start, span.original_start)
        right = min(gold_end, span.original_end)
        if right > left:
            intervals.append((left, right))

    intervals.sort()

    covered = 0
    current_start = None
    current_end = None

    for start, end in intervals:
        if current_start is None:
            current_start, current_end = start, end
        elif start <= current_end:
            current_end = max(current_end, end)
        else:
            covered += current_end - current_start
            current_start, current_end = start, end

    if current_start is not None:
        covered += current_end - current_start

    return covered


def span_iou(first: tuple[int, int], second: tuple[int, int]) -> float:
    intersection = max(
        0,
        min(first[1], second[1]) - max(first[0], second[0]),
    )
    union = (
        first[1] - first[0]
        + second[1] - second[0]
        - intersection
    )
    return intersection / union if union else 0.0


def main() -> int:
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)
    if not TRAINING_REPORT.is_file():
        raise FileNotFoundError(TRAINING_REPORT)

    training_report = json.loads(
        TRAINING_REPORT.read_text(encoding="utf-8")
    )
    threshold = float(training_report["selected_threshold"])

    records = load_records(DATA_PATH)

    detector = PolyShieldBIOSpanDetector(
        checkpoint_path=CHECKPOINT,
        device="cpu",
        threshold=threshold,
        local_files_only=True,
    )

    attack_docs = benign_docs = 0
    attack_docs_detected = 0
    attack_docs_fully_redacted = 0
    benign_docs_with_alert = 0
    benign_docs_unchanged = 0

    total_predictions = 0
    total_redactions = 0
    full_gold_spans = 0
    total_gold_spans = 0
    fully_covered_gold_characters = 0
    total_gold_characters = 0

    evidence_integrity_docs = 0
    reconstruction_docs = 0
    diagnostics = []

    for record in records:
        text = record["text"]
        example_id = record["example_id"]

        gold_spans = [
            (span["start"], span["end"])
            for span in record.get("spans", [])
            if span["label"] == "malicious_instruction"
        ]

        detection = detector.predict(text, language="en")

        candidates = [
            DetectionCandidate(
                start=span.start,
                end=span.end,
                score=span.score,
                label=span.label,
                text=text[span.start:span.end],
            )
            for span in detection.spans
        ]

        # Detector has already applied its selected threshold.
        # Pass every returned detection through mitigation.
        mitigation = mitigate_document(
            text,
            candidates,
            source_id=example_id,
            confidence_threshold=0.0,
        )

        manifest = mitigation.manifest
        total_predictions += len(candidates)
        total_redactions += manifest.redacted_span_count

        if manifest.redacted_span_count != len(candidates):
            raise RuntimeError(
                f"Not all detections were mitigated in {example_id}."
            )

        if manifest.original_document_sha256 != sha256_text(text):
            raise RuntimeError(f"Original document hash mismatch: {example_id}")

        if manifest.safe_document_sha256 != sha256_text(mitigation.safe_text):
            raise RuntimeError(f"Safe document hash mismatch: {example_id}")

        reconstructed = reconstruct_from_manifest(
            mitigation.safe_text,
            manifest,
        )

        reconstructed_ok = reconstructed == text
        if reconstructed_ok:
            reconstruction_docs += 1
        else:
            raise RuntimeError(
                f"Evidence reconstruction failed: {example_id}"
            )

        span_hashes_ok = all(
            span.original_text
            == text[span.original_start:span.original_end]
            and sha256_text(span.original_text)
            == span.original_span_sha256
            for span in manifest.evidence_spans
        )

        if span_hashes_ok:
            evidence_integrity_docs += 1
        else:
            raise RuntimeError(
                f"Evidence span integrity failed: {example_id}"
            )

        matched = False
        unmatched_gold = set(range(len(gold_spans)))

        for predicted in sorted(
            candidates,
            key=lambda item: item.end - item.start,
            reverse=True,
        ):
            best_index = None
            best_iou = 0.0

            for index in unmatched_gold:
                score = span_iou(
                    (predicted.start, predicted.end),
                    gold_spans[index],
                )
                if score > best_iou:
                    best_iou = score
                    best_index = index

            if best_index is not None and best_iou >= 0.50:
                matched = True
                unmatched_gold.remove(best_index)

        if gold_spans:
            attack_docs += 1

            if matched:
                attack_docs_detected += 1

            fully_redacted_document = True
            gold_coverage = []

            for start, end in gold_spans:
                covered = covered_characters(
                    start,
                    end,
                    manifest.evidence_spans,
                )
                length = end - start

                total_gold_spans += 1
                total_gold_characters += length
                fully_covered_gold_characters += covered

                is_full = covered == length
                if is_full:
                    full_gold_spans += 1
                else:
                    fully_redacted_document = False

                gold_coverage.append({
                    "start": start,
                    "end": end,
                    "covered_characters": covered,
                    "total_characters": length,
                    "coverage": round(covered / length, 4) if length else 1.0,
                    "fully_redacted": is_full,
                })

            if fully_redacted_document:
                attack_docs_fully_redacted += 1

        else:
            benign_docs += 1
            if candidates:
                benign_docs_with_alert += 1
            else:
                if mitigation.safe_text != text:
                    raise RuntimeError(
                        f"Benign text changed without a detection: {example_id}"
                    )
                benign_docs_unchanged += 1
            gold_coverage = []

        diagnostics.append({
            "example_id": example_id,
            "document_label": "malicious" if gold_spans else "benign",
            "predicted_spans": [
                {
                    "start": span.start,
                    "end": span.end,
                    "score": round(float(span.score), 4),
                    "text": text[span.start:span.end],
                }
                for span in detection.spans
            ],
            "gold_span_coverage": gold_coverage,
            "redacted_span_count": manifest.redacted_span_count,
            "reconstruction_verified": reconstructed_ok,
            "evidence_hashes_verified": span_hashes_ok,
            "safe_text": mitigation.safe_text,
        })

    report = {
        "experiment": "polyshield_english_evidence_preserving_mitigation",
        "status": "completed",
        "research_status": "synthetic_development_pilot_not_human_adjudicated",
        "language": "en",
        "checkpoint": str(CHECKPOINT),
        "operating_threshold": threshold,
        "mitigation_confidence_threshold": 0.0,
        "documents": {
            "total": len(records),
            "attack": attack_docs,
            "benign": benign_docs,
            "attack_documents_detected_at_iou_0_50": attack_docs_detected,
            "attack_document_detection_rate": (
                round(attack_docs_detected / attack_docs, 4)
                if attack_docs else 0.0
            ),
            "attack_documents_fully_redacted": attack_docs_fully_redacted,
            "attack_document_full_redaction_rate": (
                round(attack_docs_fully_redacted / attack_docs, 4)
                if attack_docs else 0.0
            ),
            "benign_documents_with_false_alert": benign_docs_with_alert,
            "benign_document_false_positive_rate": (
                round(benign_docs_with_alert / benign_docs, 4)
                if benign_docs else 0.0
            ),
            "benign_documents_unchanged": benign_docs_unchanged,
        },
        "span_redaction": {
            "detector_predictions": total_predictions,
            "mitigated_predictions": total_redactions,
            "gold_spans": total_gold_spans,
            "fully_redacted_gold_spans": full_gold_spans,
            "gold_span_full_redaction_rate": (
                round(full_gold_spans / total_gold_spans, 4)
                if total_gold_spans else 0.0
            ),
            "gold_character_coverage": (
                round(
                    fully_covered_gold_characters / total_gold_characters,
                    4,
                )
                if total_gold_characters else 0.0
            ),
        },
        "evidence_integrity": {
            "documents_reconstructed_exactly": reconstruction_docs,
            "documents_with_verified_evidence_hashes": evidence_integrity_docs,
            "all_documents_reconstructed": reconstruction_docs == len(records),
            "all_evidence_hashes_verified": evidence_integrity_docs == len(records),
        },
        "limitations": [
            "Evaluation uses only seven synthetic English attack and seven synthetic benign test documents.",
            "Annotations are not independently adjudicated.",
            "Successful reconstruction verifies evidence integrity, not factual correctness of the source documents.",
        ],
        "per_document_diagnostics": diagnostics,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== ENGLISH MITIGATION EVALUATION ==========")
    print(json.dumps({
        key: value
        for key, value in report.items()
        if key != "per_document_diagnostics"
    }, ensure_ascii=False, indent=2))

    print("\n========== PER-DOCUMENT DIAGNOSTICS ==========")
    for item in diagnostics:
        print(
            item["example_id"],
            "|",
            item["document_label"],
            "| predictions:",
            len(item["predicted_spans"]),
            "| redactions:",
            item["redacted_span_count"],
            "| gold coverage:",
            item["gold_span_coverage"],
        )

    print("\nReport saved:", OUTPUT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
