from __future__ import annotations

import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from polyshield.detection.bio_span_detector import PolyShieldBIOSpanDetector


ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT = ROOT / "models" / "polyshield_bipia_bio_finetuned_v2.pt"
TEST_FILE = ROOT / "data/processed/english_experiment/test.jsonl"

OUTPUT = ROOT / "results/evaluation/english_only/v2_confusion_matrix_085"

THRESHOLD = 0.85

DOCUMENT_LABELS = ["benign", "malicious"]
BIO_LABELS = ["O", "B", "I"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc
    return records


def project_spans_to_bio(
    offsets: list[tuple[int, int]],
    spans: list[dict] | list,
) -> list[str]:
    """Project character spans onto tokenizer offsets."""
    labels = ["O"] * len(offsets)

    valid_tokens = [
        i for i, (start, end) in enumerate(offsets)
        if end > start
    ]

    for span in spans:
        span_start = int(
            span["start"] if isinstance(span, dict) else span.start
        )
        span_end = int(
            span["end"] if isinstance(span, dict) else span.end
        )

        overlapping = [
            i for i in valid_tokens
            if offsets[i][0] < span_end
            and offsets[i][1] > span_start
        ]

        for position, token_index in enumerate(overlapping):
            labels[token_index] = "B" if position == 0 else "I"

    return labels


def calculate_metrics(y_true, y_pred, labels):
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    return {
        "labels": labels,
        "confusion_matrix": matrix.tolist(),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(
                y_true, y_pred, labels=labels,
                average="macro", zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true, y_pred, labels=labels,
                average="macro", zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true, y_pred, labels=labels,
                average="macro", zero_division=0
            )
        ),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=labels,
            output_dict=True,
            zero_division=0,
        ),
    }


def save_matrix(matrix, labels, title, output_path, normalize=False):
    values = np.asarray(matrix, dtype=float)

    if normalize:
        row_sums = values.sum(axis=1, keepdims=True)
        values = np.divide(
            values,
            row_sums,
            out=np.zeros_like(values),
            where=row_sums != 0,
        )

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(values, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted label",
        ylabel="True label",
        title=title,
    )

    threshold = values.max() / 2 if values.size else 0

    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            display = (
                f"{values[row, col]:.2%}"
                if normalize
                else f"{int(matrix[row][col]):,}"
            )
            ax.text(
                col,
                row,
                display,
                ha="center",
                va="center",
                color="white" if values[row, col] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite: {OUTPUT}"
        )

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    if not TEST_FILE.is_file():
        raise FileNotFoundError(TEST_FILE)

    print("Loading held-out English test data...")
    records = load_jsonl(TEST_FILE)

    if not records:
        raise RuntimeError("The test dataset is empty.")

    print(f"Loaded {len(records)} records.")

    print("\nLoading the actual application V2 checkpoint...")
    detector = PolyShieldBIOSpanDetector(
        checkpoint_path=CHECKPOINT,
        threshold=THRESHOLD,
        device="cpu",
        local_files_only=True,
    )

    if detector.checkpoint_path.resolve() != CHECKPOINT.resolve():
        raise RuntimeError("Unexpected checkpoint was loaded.")

    if abs(float(detector.threshold) - THRESHOLD) > 1e-9:
        raise RuntimeError("V2 operating threshold is not 0.85.")

    if detector.architecture != "polyshield_balanced_bio_span_detector":
        raise RuntimeError(
            f"Unexpected architecture: {detector.architecture}"
        )

    print("Checkpoint:", CHECKPOINT.name)
    print("Architecture:", detector.architecture)
    print("Operating threshold:", detector.threshold)

    document_true = []
    document_pred = []

    bio_true = []
    bio_pred = []

    skipped_tokens = 0

    print("\nEvaluating records...")

    for index, record in enumerate(records, start=1):
        text = record["text"]
        gold_document_label = record["document_label"]

        if gold_document_label not in DOCUMENT_LABELS:
            raise ValueError(
                f"Unexpected document label in {record.get('example_id')}: "
                f"{gold_document_label}"
            )

        gold_spans = record.get("spans", [])

        # Actual V2 prediction at threshold 0.85.
        result = detector.predict(text, language="en")

        document_true.append(gold_document_label)
        document_pred.append(result.document_label)

        # Reuse the detector's tokenizer so offsets align with its spans.
        encoded = detector.tokenizer(
            text,
            truncation=False,
            padding=False,
            return_offsets_mapping=True,
        )

        offsets = [
            (int(start), int(end))
            for start, end in encoded["offset_mapping"]
        ]

        if len(offsets) > detector.max_length:
            raise RuntimeError(
                f"{record.get('example_id')} has {len(offsets)} tokens, "
                f"exceeding detector max_length={detector.max_length}. "
                "Do not silently truncate evaluation examples."
            )

        gold_bio = project_spans_to_bio(offsets, gold_spans)
        predicted_bio = project_spans_to_bio(offsets, result.spans)

        for token_index, (start, end) in enumerate(offsets):
            # Exclude special tokens and zero-length offsets.
            if end <= start:
                skipped_tokens += 1
                continue

            bio_true.append(gold_bio[token_index])
            bio_pred.append(predicted_bio[token_index])

        if index % 10 == 0 or index == len(records):
            print(f"Processed {index}/{len(records)}")

    print("\nCalculating confusion matrices...")

    document_results = calculate_metrics(
        document_true,
        document_pred,
        DOCUMENT_LABELS,
    )

    bio_results = calculate_metrics(
        bio_true,
        bio_pred,
        BIO_LABELS,
    )

    OUTPUT.mkdir(parents=True, exist_ok=False)

    save_matrix(
        document_results["confusion_matrix"],
        DOCUMENT_LABELS,
        "PolyShield V2 — Document-Level Confusion Matrix",
        OUTPUT / "v2_document_confusion_matrix.png",
    )

    save_matrix(
        document_results["confusion_matrix"],
        DOCUMENT_LABELS,
        "PolyShield V2 — Document-Level Confusion Matrix (Normalized)",
        OUTPUT / "v2_document_confusion_matrix_normalized.png",
        normalize=True,
    )

    save_matrix(
        bio_results["confusion_matrix"],
        BIO_LABELS,
        "PolyShield V2 — Token-Level BIO Confusion Matrix",
        OUTPUT / "v2_bio_confusion_matrix.png",
    )

    save_matrix(
        bio_results["confusion_matrix"],
        BIO_LABELS,
        "PolyShield V2 — Token-Level BIO Confusion Matrix (Normalized)",
        OUTPUT / "v2_bio_confusion_matrix_normalized.png",
        normalize=True,
    )

    report = {
        "experiment": "polyshield_v2_confusion_matrix_evaluation",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "research_status": (
            "synthetic_development_pilot_not_human_adjudicated"
        ),
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": sha256_file(CHECKPOINT),
        "architecture": detector.architecture,
        "decoder": detector.decoder_type,
        "operating_threshold": float(detector.threshold),
        "threshold_source": detector.threshold_source,
        "device": "cpu",
        "dataset": str(TEST_FILE.relative_to(ROOT)),
        "number_of_documents": len(records),
        "number_of_tokens_evaluated": len(bio_true),
        "special_or_zero_length_tokens_excluded": skipped_tokens,
        "document_level": document_results,
        "token_level_bio": {
            **bio_results,
            "interpretation": (
                "BIO labels projected from gold character spans and "
                "V2 predicted character spans onto tokenizer offsets. "
                "This is not raw token-head argmax evaluation."
            ),
        },
        "limitations": [
            "The English pilot examples are synthetic.",
            "Annotations have not been independently adjudicated.",
            "Token-level BIO labels are projected from character spans.",
            "Results describe this held-out pilot test set only.",
        ],
        "artifacts": [
            "v2_document_confusion_matrix.png",
            "v2_document_confusion_matrix_normalized.png",
            "v2_bio_confusion_matrix.png",
            "v2_bio_confusion_matrix_normalized.png",
        ],
    }

    report_path = OUTPUT / "v2_confusion_matrix_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========== V2 CONFUSION MATRIX RESULTS ==========")
    print("\nDocument-level:")
    print(json.dumps(document_results, indent=2))

    print("\nToken-level BIO:")
    print(json.dumps(bio_results, indent=2))

    print("\nSaved output directory:", OUTPUT)
    print("JSON report:", report_path)
    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
