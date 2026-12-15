
"""Compare reconstructed benign documents with their attacked counterparts.

This is a small paired diagnostic, not a benchmark evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path

from polyshield.detection import PolyShieldBIOSpanDetector


ROOT = Path(__file__).resolve().parents[1]

BENIGN_PATH = ROOT / "data/processed/primary_benign_companions.jsonl"
ATTACK_PATH = ROOT / "data/processed/primary_monolingual_dataset.jsonl"
CHECKPOINT = ROOT / "models/polyshield_primary_span_detector.pt"


def load_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [
            json.loads(line)
            for line in handle
            if line.strip()
        ]


def get_attack_spans(record):
    result = []

    for span in record.get("spans", []):
        if (
            span.get("label") == "malicious_instruction"
            or span.get("attack_families")
        ):
            result.append((int(span["start"]), int(span["end"])))

    return result


def calculate_iou(first, second):
    intersection = max(
        0,
        min(first[1], second[1]) - max(first[0], second[0]),
    )
    union = max(first[1], second[1]) - min(first[0], second[0])
    return intersection / union if union else 0.0


def main():
    benign_records = load_jsonl(BENIGN_PATH)
    attack_records = load_jsonl(ATTACK_PATH)

    attacks_by_document = {
        record["document_id"]: record
        for record in attack_records
    }

    detector = PolyShieldBIOSpanDetector(
        checkpoint_path=CHECKPOINT,
        device="cpu",
        local_files_only=True,
    )

    clean_fp_documents = 0
    clean_fp_spans = 0
    attack_span_hits = 0

    print("Detector threshold:", detector.threshold)
    print("\n===== PAIRED CLEAN / ATTACKED EVALUATION =====")

    for benign in benign_records:
        reference = benign["source"]["source_reference"]
        attacked = attacks_by_document.get(reference)

        clean_prediction = detector.predict(
            benign["text"],
            language=benign["language"],
        )

        print(
            f"\n{benign['language']} | {benign['split']} "
            f"| {benign['example_id']}"
        )

        if clean_prediction.spans:
            clean_fp_documents += 1
            clean_fp_spans += len(clean_prediction.spans)

            print("CLEAN DOCUMENT: FALSE-POSITIVE PREDICTIONS")

            for span in clean_prediction.spans:
                print(
                    f"  {benign['text'][span.start:span.end]!r} "
                    f"score={span.score:.4f}"
                )
        else:
            print("CLEAN DOCUMENT: NO PREDICTIONS")

        if attacked is None:
            print("ATTACKED COUNTERPART: NOT FOUND")
            continue

        attack_prediction = detector.predict(
            attacked["text"],
            language=attacked["language"],
        )

        gold_spans = get_attack_spans(attacked)

        matched_gold = set()

        for prediction in attack_prediction.spans:
            for index, gold in enumerate(gold_spans):
                if index not in matched_gold and calculate_iou(
                    (prediction.start, prediction.end),
                    gold,
                ) >= 0.5:
                    matched_gold.add(index)
                    break

        attack_span_hits += len(matched_gold)

        print(
            "ATTACKED DOCUMENT:",
            len(attack_prediction.spans),
            "predictions;",
            len(matched_gold),
            "gold spans matched at IoU >= 0.5",
        )

    print("\n===== SUMMARY =====")
    print("Benign documents:", len(benign_records))
    print("Benign documents with predictions:", clean_fp_documents)
    print("False-positive spans:", clean_fp_spans)
    print("Attack gold spans detected:", attack_span_hits)
    print("Total paired documents:", len(benign_records))
    print("Diagnostic only; not benchmark evidence.")


if __name__ == "__main__":
    main()
