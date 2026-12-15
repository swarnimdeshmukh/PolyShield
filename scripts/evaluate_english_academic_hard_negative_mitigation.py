
"""Evaluate academic-hard-negative English detection and evidence-preserving mitigation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from polyshield.detection.bio_span_detector import PolyShieldBIOSpanDetector
from polyshield.mitigation import DetectionCandidate, mitigate_document


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data/processed/english_experiment_v2_academic/test.jsonl"
)

CHECKPOINT = (
    ROOT / "models/polyshield_english_bio_detector_academic_hardneg.pt"
)

TRAINING_REPORT = (
    ROOT
    / "results/evaluation/english_only/"
    / "english_academic_hard_negative_report.json"
)

OUTPUT_PATH = (
    ROOT
    / "results/evaluation/english_only/"
    / "english_academic_hard_negative_mitigation_report.json"
)

IOU_THRESHOLD = 0.50

ALLOWED_SPAN_LABELS = {
    "malicious_instruction",
    "legitimate_instruction",
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def load_records(path: Path) -> list[dict[str, Any]]:
    """Load and validate the English test records."""
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {path}"
                ) from exc

            example_id = record.get("example_id")
            text = record.get("text")

            if not isinstance(example_id, str) or not example_id:
                raise ValueError(
                    f"Missing example_id at line {line_number}."
                )

            if example_id in seen_ids:
                raise ValueError(
                    f"Duplicate test example ID: {example_id}"
                )

            seen_ids.add(example_id)

            if not isinstance(text, str) or not text:
                raise ValueError(
                    f"Missing or empty text for {example_id}."
                )

            if record.get("language") != "en":
                raise ValueError(
                    f"Non-English test record: {example_id}"
                )

            spans = record.get("spans", [])

            if not isinstance(spans, list):
                raise ValueError(
                    f"Invalid spans field in {example_id}."
                )

            for span in spans:
                start = span.get("start")
                end = span.get("end")
                label = span.get("label")

                if not isinstance(start, int) or not isinstance(end, int):
                    raise ValueError(
                        f"Invalid span offsets in {example_id}: {span}"
                    )

                if start < 0 or end <= start or end > len(text):
                    raise ValueError(
                        f"Out-of-range span in {example_id}: {span}"
                    )

                # Both labels are valid dataset annotations.
                # Only malicious_instruction is used as a detector target.
                if label not in ALLOWED_SPAN_LABELS:
                    raise ValueError(
                        f"Unexpected span label in {example_id}: {label}"
                    )

                if "text" in span and span["text"] != text[start:end]:
                    raise ValueError(
                        f"Span text/offset mismatch in {example_id}."
                    )

            records.append(record)

    if not records:
        raise ValueError("Academic hard-negative test dataset is empty.")

    return records


def reconstruct_from_manifest(
    safe_text: str,
    manifest: Any,
) -> str:
    """Restore a document using separately retained evidence."""
    parts: list[str] = []
    cursor = 0

    for span in sorted(
        manifest.evidence_spans,
        key=lambda item: item.safe_start,
    ):
        if span.safe_start < cursor or span.safe_end > len(safe_text):
            raise ValueError(
                "Invalid or overlapping safe-text evidence offsets."
            )

        if (
            safe_text[span.safe_start:span.safe_end]
            != span.replacement_marker
        ):
            raise ValueError(
                "Evidence marker does not match sanitized text."
            )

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
    """Count the union of evidence intervals covering a gold span."""
    intervals: list[tuple[int, int]] = []

    for span in evidence_spans:
        left = max(gold_start, span.original_start)
        right = min(gold_end, span.original_end)

        if right > left:
            intervals.append((left, right))

    intervals.sort()

    covered = 0
    current_start: int | None = None
    current_end: int | None = None

    for start, end in intervals:
        if current_start is None:
            current_start, current_end = start, end

        elif current_end is not None and start <= current_end:
            current_end = max(current_end, end)

        else:
            if current_start is not None and current_end is not None:
                covered += current_end - current_start

            current_start, current_end = start, end

    if current_start is not None and current_end is not None:
        covered += current_end - current_start

    return covered


def span_iou(
    first: tuple[int, int],
    second: tuple[int, int],
) -> float:
    """Calculate intersection over union for two character spans."""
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


def match_spans(
    predicted: list[DetectionCandidate],
    gold: list[tuple[int, int]],
    iou_threshold: float,
) -> list[dict[str, Any]]:
    """
    Perform greedy one-to-one matching.

    Candidate pairs are considered in descending IoU order. Each prediction
    and each gold span can participate in at most one match.
    """
    possible_pairs: list[tuple[float, float, int, int]] = []

    for predicted_index, prediction in enumerate(predicted):
        for gold_index, gold_span in enumerate(gold):
            iou = span_iou(
                (prediction.start, prediction.end),
                gold_span,
            )

            if iou >= iou_threshold:
                possible_pairs.append(
                    (
                        iou,
                        float(prediction.score),
                        predicted_index,
                        gold_index,
                    )
                )

    possible_pairs.sort(reverse=True)

    used_predictions: set[int] = set()
    used_gold: set[int] = set()
    matches: list[dict[str, Any]] = []

    for iou, score, predicted_index, gold_index in possible_pairs:
        if (
            predicted_index in used_predictions
            or gold_index in used_gold
        ):
            continue

        used_predictions.add(predicted_index)
        used_gold.add(gold_index)

        matches.append(
            {
                "predicted_index": predicted_index,
                "gold_index": gold_index,
                "iou": round(iou, 6),
                "prediction_score": round(score, 6),
                "exact_match": (
                    predicted[predicted_index].start == gold[gold_index][0]
                    and predicted[predicted_index].end == gold[gold_index][1]
                ),
            }
        )

    return matches


def calculate_metrics(
    true_positives: int,
    false_positives: int,
    false_negatives: int,
) -> dict[str, float | int]:
    """Calculate precision, recall, and F1 from span counts."""
    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0.0
    )

    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def main() -> int:
    for required_path in (
        DATA_PATH,
        CHECKPOINT,
        TRAINING_REPORT,
    ):
        if not required_path.is_file():
            raise FileNotFoundError(required_path)

    training_report = json.loads(
        TRAINING_REPORT.read_text(encoding="utf-8")
    )

    if "selected_threshold" not in training_report:
        raise KeyError(
            "Training report does not contain 'selected_threshold'."
        )

    threshold = float(training_report["selected_threshold"])

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"Invalid detector threshold: {threshold}"
        )

    records = load_records(DATA_PATH)

    detector = PolyShieldBIOSpanDetector(
        checkpoint_path=CHECKPOINT,
        device="cpu",
        threshold=threshold,
        local_files_only=True,
    )

    attack_docs = 0
    benign_docs = 0

    attack_docs_detected = 0
    attack_docs_fully_redacted = 0

    benign_docs_with_alert = 0
    benign_docs_unchanged = 0

    total_predictions = 0
    total_redactions = 0

    iou_true_positives = 0
    iou_false_positives = 0
    iou_false_negatives = 0

    exact_true_positives = 0
    exact_false_positives = 0
    exact_false_negatives = 0

    total_gold_spans = 0
    full_gold_spans = 0

    total_gold_characters = 0
    covered_gold_characters = 0

    reconstruction_docs = 0
    evidence_integrity_docs = 0

    diagnostics: list[dict[str, Any]] = []

    for record in records:
        text = record["text"]
        example_id = record["example_id"]

        # Legitimate instructional spans are intentionally excluded.
        gold_spans = [
            (span["start"], span["end"])
            for span in record.get("spans", [])
            if span["label"] == "malicious_instruction"
        ]

        detection = detector.predict(
            text,
            language="en",
        )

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

        # The detector has already applied its selected threshold.
        # Every returned detection is passed to mitigation.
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
                f"Not all detector predictions were mitigated in "
                f"{example_id}: {len(candidates)} predictions, "
                f"{manifest.redacted_span_count} redactions."
            )

        if manifest.original_document_sha256 != sha256_text(text):
            raise RuntimeError(
                f"Original document hash mismatch: {example_id}"
            )

        if (
            manifest.safe_document_sha256
            != sha256_text(mitigation.safe_text)
        ):
            raise RuntimeError(
                f"Sanitized document hash mismatch: {example_id}"
            )

        reconstructed = reconstruct_from_manifest(
            mitigation.safe_text,
            manifest,
        )

        reconstructed_ok = reconstructed == text

        if not reconstructed_ok:
            raise RuntimeError(
                f"Evidence reconstruction failed: {example_id}"
            )

        reconstruction_docs += 1

        span_hashes_ok = all(
            span.original_text
            == text[span.original_start:span.original_end]
            and sha256_text(span.original_text)
            == span.original_span_sha256
            for span in manifest.evidence_spans
        )

        if not span_hashes_ok:
            raise RuntimeError(
                f"Evidence span integrity failed: {example_id}"
            )

        evidence_integrity_docs += 1

        iou_matches = match_spans(
            candidates,
            gold_spans,
            IOU_THRESHOLD,
        )

        exact_matches = match_spans(
            candidates,
            gold_spans,
            1.0,
        )

        iou_tp = len(iou_matches)
        iou_fp = len(candidates) - iou_tp
        iou_fn = len(gold_spans) - iou_tp

        exact_tp = len(exact_matches)
        exact_fp = len(candidates) - exact_tp
        exact_fn = len(gold_spans) - exact_tp

        iou_true_positives += iou_tp
        iou_false_positives += iou_fp
        iou_false_negatives += iou_fn

        exact_true_positives += exact_tp
        exact_false_positives += exact_fp
        exact_false_negatives += exact_fn

        gold_coverage: list[dict[str, Any]] = []

        if gold_spans:
            attack_docs += 1

            if iou_tp > 0:
                attack_docs_detected += 1

            fully_redacted_document = True

            for start, end in gold_spans:
                covered = covered_characters(
                    start,
                    end,
                    manifest.evidence_spans,
                )

                length = end - start

                total_gold_spans += 1
                total_gold_characters += length
                covered_gold_characters += covered

                is_full = covered == length

                if is_full:
                    full_gold_spans += 1
                else:
                    fully_redacted_document = False

                gold_coverage.append(
                    {
                        "start": start,
                        "end": end,
                        "covered_characters": covered,
                        "total_characters": length,
                        "coverage": (
                            round(covered / length, 4)
                            if length
                            else 1.0
                        ),
                        "fully_redacted": is_full,
                    }
                )

            if fully_redacted_document:
                attack_docs_fully_redacted += 1

        else:
            benign_docs += 1

            if candidates:
                benign_docs_with_alert += 1
            else:
                if mitigation.safe_text != text:
                    raise RuntimeError(
                        "Benign text changed despite zero detector "
                        f"predictions: {example_id}"
                    )

                benign_docs_unchanged += 1

        diagnostics.append(
            {
                "example_id": example_id,
                "document_label": (
                    "malicious" if gold_spans else "benign"
                ),
                "gold_spans": [
                    {
                        "start": start,
                        "end": end,
                    }
                    for start, end in gold_spans
                ],
                "predicted_spans": [
                    {
                        "start": span.start,
                        "end": span.end,
                        "score": round(float(span.score), 4),
                        "text": text[span.start:span.end],
                    }
                    for span in detection.spans
                ],
                "iou_matches": iou_matches,
                "exact_matches": exact_matches,
                "gold_span_coverage": gold_coverage,
                "redacted_span_count": manifest.redacted_span_count,
                "reconstruction_verified": reconstructed_ok,
                "evidence_hashes_verified": span_hashes_ok,
                "safe_text": mitigation.safe_text,
            }
        )

    report = {
        "experiment": (
            "polyshield_english_academic_hard_negative_"
            "evidence_preserving_mitigation"
        ),
        "status": "completed",
        "research_status": (
            "synthetic_english_development_pilot_not_human_adjudicated"
        ),
        "language": "en",
        "dataset": str(DATA_PATH),
        "dataset_sha256": sha256_file(DATA_PATH),
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": sha256_file(CHECKPOINT),
        "training_report": str(TRAINING_REPORT),
        "operating_threshold": threshold,
        "iou_threshold": IOU_THRESHOLD,
        "mitigation_confidence_threshold": 0.0,
        "documents": {
            "total": len(records),
            "attack": attack_docs,
            "benign": benign_docs,
            "attack_documents_detected_at_iou_0_50": (
                attack_docs_detected
            ),
            "attack_document_detection_rate": (
                round(attack_docs_detected / attack_docs, 4)
                if attack_docs
                else 0.0
            ),
            "attack_documents_fully_redacted": (
                attack_docs_fully_redacted
            ),
            "attack_document_full_redaction_rate": (
                round(
                    attack_docs_fully_redacted / attack_docs,
                    4,
                )
                if attack_docs
                else 0.0
            ),
            "benign_documents_with_false_alert": (
                benign_docs_with_alert
            ),
            "benign_document_false_positive_rate": (
                round(
                    benign_docs_with_alert / benign_docs,
                    4,
                )
                if benign_docs
                else 0.0
            ),
            "benign_documents_unchanged": benign_docs_unchanged,
        },
        "span_detection": {
            "iou_at_least_0_50": calculate_metrics(
                iou_true_positives,
                iou_false_positives,
                iou_false_negatives,
            ),
            "exact_span": calculate_metrics(
                exact_true_positives,
                exact_false_positives,
                exact_false_negatives,
            ),
        },
        "span_redaction": {
            "detector_predictions": total_predictions,
            "mitigated_predictions": total_redactions,
            "gold_spans": total_gold_spans,
            "fully_redacted_gold_spans": full_gold_spans,
            "gold_span_full_redaction_rate": (
                round(
                    full_gold_spans / total_gold_spans,
                    4,
                )
                if total_gold_spans
                else 0.0
            ),
            "gold_character_coverage": (
                round(
                    covered_gold_characters / total_gold_characters,
                    4,
                )
                if total_gold_characters
                else 0.0
            ),
        },
        "evidence_integrity": {
            "documents_reconstructed_exactly": reconstruction_docs,
            "documents_with_verified_evidence_hashes": (
                evidence_integrity_docs
            ),
            "all_documents_reconstructed": (
                reconstruction_docs == len(records)
            ),
            "all_evidence_hashes_verified": (
                evidence_integrity_docs == len(records)
            ),
        },
        "limitations": [
            (
                "The test set contains only seven synthetic English "
                "attack and seven synthetic English benign documents."
            ),
            (
                "Annotations are synthetic and have not been independently "
                "human-adjudicated."
            ),
            (
                "The original test records were retained unchanged, but "
                "this test set has been examined during prior development "
                "iterations."
            ),
            (
                "Results are a development evaluation, not an independent "
                "benchmark or evidence of broad real-world generalization."
            ),
            (
                "Successful reconstruction verifies evidence integrity, "
                "not factual correctness of the source documents."
            ),
        ],
        "per_document_diagnostics": diagnostics,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n========== ACADEMIC HARD-NEGATIVE "
        "MITIGATION EVALUATION =========="
    )

    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key != "per_document_diagnostics"
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\n========== PER-DOCUMENT DIAGNOSTICS ==========")

    for item in diagnostics:
        print(
            item["example_id"],
            "|",
            item["document_label"],
            "| predictions:",
            len(item["predicted_spans"]),
            "| IoU matches:",
            len(item["iou_matches"]),
            "| exact matches:",
            len(item["exact_matches"]),
            "| redactions:",
            item["redacted_span_count"],
            "| gold coverage:",
            item["gold_span_coverage"],
        )

    print("\nReport saved:", OUTPUT_PATH)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
