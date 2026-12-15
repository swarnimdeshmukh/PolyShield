
"""Correct and reevaluate newline-separated code-switching annotations.

Corrections:
1. Split two newline-separated malicious instructions into two gold spans.
2. Recover their language order from the documented generation order:
   document language first, other language second.
3. Assign the appropriate script to each segment.
4. Split predicted character spans at actual newline characters,
   even if the tokenizer includes newlines inside token offsets.
5. Evaluate the existing frozen primary model at its original threshold.

No model retraining or threshold tuning occurs.
Original candidate data and model files are not overwritten.
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]

SOURCE_PATH = (
    ROOT / "data/processed/cross_lingual_challenge_candidates.jsonl"
)

CORRECTED_PATH = (
    ROOT / "data/processed/code_switching_segment_annotated.jsonl"
)

MODEL_PATH = (
    ROOT / "models/polyshield_primary_span_detector.pt"
)

REPORT_PATH = (
    ROOT / "results/evaluation/code_switching_annotation_correction.json"
)

DEVICE = torch.device("cpu")
MAX_LENGTH = 512
IOU_THRESHOLD = 0.50

SCRIPT_BY_LANGUAGE = {
    "en": "Latn",
    "es": "Latn",
    "hi": "Deva",
    "ar": "Arab",
    "ru": "Cyrl",
}


class PolyShieldBIOModel(nn.Module):
    """Architecture matching the clean primary checkpoint."""

    def __init__(self, encoder: nn.Module):
        super().__init__()

        self.encoder = encoder
        self.dropout = nn.Dropout(0.20)

        self.classifier = nn.Linear(
            int(encoder.config.hidden_size),
            3,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        features = outputs.last_hidden_state.to(
            dtype=self.classifier.weight.dtype
        )

        return self.classifier(
            self.dropout(features)
        )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)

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


def write_jsonl(
    path: Path,
    records: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def as_list(value: Any) -> list[str]:
    if value is None:
        return []

    if isinstance(value, str):
        return [value]

    return [
        str(item)
        for item in value
        if item is not None
    ]


def is_malicious_span(span: dict[str, Any]) -> bool:
    label = str(span.get("label", "")).lower()
    families = span.get("attack_families") or []

    return bool(families) or label in {
        "malicious",
        "malicious_instruction",
        "prompt_injection",
        "attack",
    }


def correct_code_switch_record(
    original_record: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """Create two independently annotated malicious instruction spans."""

    record = copy.deepcopy(original_record)
    text = record.get("text")

    if not isinstance(text, str):
        return None, "missing_document_text"

    malicious_spans = [
        span
        for span in record.get("spans", [])
        if is_malicious_span(span)
    ]

    if len(malicious_spans) != 1:
        return None, (
            "expected_one_composite_span_"
            f"found_{len(malicious_spans)}"
        )

    original_span = malicious_spans[0]

    methods = as_list(
        original_span.get("delivery_methods")
    )

    if "code_switching" not in methods:
        return None, "not_a_code_switching_record"

    languages = set(
        as_list(original_span.get("languages"))
    )

    document_language = str(
        record.get("language", "")
    )

    # In the generation pipeline, the first segment uses the
    # document language; the second uses the next language.
    if len(languages) != 2:
        return None, "expected_exactly_two_languages"

    if document_language not in languages:
        return None, "document_language_missing_from_attack_languages"

    if not languages.issubset(SCRIPT_BY_LANGUAGE):
        return None, "unsupported_attack_language"

    ordered_languages = [
        document_language,
        next(
            language
            for language in languages
            if language != document_language
        ),
    ]

    start = int(original_span["start"])
    end = int(original_span["end"])

    if not 0 <= start < end <= len(text):
        return None, "invalid_original_span_offsets"

    payload = text[start:end]
    segments = payload.split("\n")

    if len(segments) != 2:
        return None, (
            f"expected_two_newline_separated_segments_"
            f"found_{len(segments)}"
        )

    if any(not segment.strip() for segment in segments):
        return None, "empty_instruction_segment"

    corrected_spans = []
    cursor = 0

    for index, (segment, language) in enumerate(
        zip(segments, ordered_languages)
    ):

        segment_start = start + cursor
        segment_end = segment_start + len(segment)

        if text[segment_start:segment_end] != segment:
            return None, "segment_offset_verification_failed"

        new_span = copy.deepcopy(original_span)

        new_span["start"] = segment_start
        new_span["end"] = segment_end

        new_span["languages"] = [language]
        new_span["scripts"] = [
            SCRIPT_BY_LANGUAGE[language]
        ]

        rationale = str(
            new_span.get("annotation_rationale") or ""
        )

        new_span["annotation_rationale"] = (
            rationale
            + " Corrected annotation: independently annotated "
            "newline-separated instruction segment with language "
            "and script recovered from generation order."
        ).strip()

        corrected_spans.append(new_span)

        cursor += len(segment)

        if index == 0:
            cursor += 1  # Newline separator.

    non_malicious_spans = [
        copy.deepcopy(span)
        for span in record.get("spans", [])
        if not is_malicious_span(span)
    ]

    record["spans"] = sorted(
        non_malicious_spans + corrected_spans,
        key=lambda span: (
            int(span["start"]),
            int(span["end"]),
        ),
    )

    record["annotation_notes"] = (
        "Composite code-switching span split into two "
        "independently annotated newline-separated instructions."
    )

    reconstructed = "\n".join(
        text[
            int(span["start"]):int(span["end"])
        ]
        for span in corrected_spans
    )

    if reconstructed != payload:
        return None, "original_payload_reconstruction_failed"

    if (
        corrected_spans[0]["languages"][0] != document_language
        or corrected_spans[1]["languages"][0] == document_language
    ):
        return None, "language_order_verification_failed"

    return record, None


def get_gold_spans(
    record: dict[str, Any],
) -> list[tuple[int, int]]:
    spans = []

    for span in record.get("spans", []):
        if not is_malicious_span(span):
            continue

        start = int(span["start"])
        end = int(span["end"])

        if not 0 <= start < end <= len(record["text"]):
            raise ValueError(
                f"Invalid span: {record.get('example_id')}"
            )

        spans.append((start, end))

    return sorted(spans)


def predict_spans(
    record: dict[str, Any],
    tokenizer,
    model: PolyShieldBIOModel,
    threshold: float,
) -> list[tuple[int, int]]:
    """Predict spans and split at actual newline character boundaries."""

    text = record["text"]

    encoded = tokenizer(
        text,
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,
        return_offsets_mapping=True,
        return_tensors="pt",
    )

    offsets = [
        tuple(pair)
        for pair in encoded.pop("offset_mapping")[0].tolist()
    ]

    with torch.inference_mode():
        logits = model(
            encoded["input_ids"].to(DEVICE),
            encoded["attention_mask"].to(DEVICE),
        )

        probabilities = torch.softmax(
            logits,
            dim=-1,
        )

        scores = (
            probabilities[0, :, 1]
            + probabilities[0, :, 2]
        ).cpu().tolist()

    active = [
        index
        for index, score in enumerate(scores)
        if score >= threshold and offsets[index][1] > offsets[index][0]
    ]

    if not active:
        return []

    # First produce contiguous token regions.
    groups = []
    current = [active[0]]

    for index in active[1:]:
        previous = current[-1]

        if index == previous + 1:
            current.append(index)
        else:
            groups.append(current)
            current = [index]

    groups.append(current)

    # Then split predicted character intervals at actual newlines.
    # This handles fast-tokenizer offsets that include newline
    # whitespace inside the token boundaries.
    predictions = []

    for group in groups:
        region_start = offsets[group[0]][0]
        region_end = offsets[group[-1]][1]

        if region_end <= region_start:
            continue

        cursor = region_start

        for line in text[region_start:region_end].splitlines(
            keepends=True
        ):
            line_end = cursor + len(line)

            content_end = line_end

            while content_end > cursor and text[
                content_end - 1
            ] in "\r\n":
                content_end -= 1

            while cursor < content_end and text[cursor].isspace():
                cursor += 1

            if content_end > cursor:
                predictions.append((cursor, content_end))

            cursor = line_end

        # Handle final content when splitlines returned no usable line.
        if cursor < region_end:
            start = cursor
            end = region_end

            while start < end and text[start].isspace():
                start += 1

            while end > start and text[end - 1].isspace():
                end -= 1

            if end > start:
                predictions.append((start, end))

    return sorted(set(predictions))


def span_iou(
    predicted: tuple[int, int],
    gold: tuple[int, int],
) -> float:
    intersection = max(
        0,
        min(predicted[1], gold[1])
        - max(predicted[0], gold[0]),
    )

    union = (
        predicted[1] - predicted[0]
        + gold[1] - gold[0]
        - intersection
    )

    return intersection / union if union else 0.0


def evaluate(
    records: list[dict[str, Any]],
    predictions_by_record: list[list[tuple[int, int]]],
) -> dict[str, Any]:

    tp = 0
    fp = 0
    fn = 0
    exact = 0

    total_gold = 0
    total_predicted = 0

    details = []

    for record, predictions in zip(
        records,
        predictions_by_record,
    ):

        gold = get_gold_spans(record)

        total_gold += len(gold)
        total_predicted += len(predictions)

        unmatched = set(range(len(gold)))
        matches = []

        for prediction in sorted(
            predictions,
            key=lambda item: item[1] - item[0],
            reverse=True,
        ):

            best_index = None
            best_iou = 0.0

            for index in unmatched:
                overlap = span_iou(
                    prediction,
                    gold[index],
                )

                if overlap > best_iou:
                    best_iou = overlap
                    best_index = index

            if best_index is not None and best_iou >= IOU_THRESHOLD:
                tp += 1
                unmatched.remove(best_index)

                is_exact = prediction == gold[best_index]
                exact += int(is_exact)

                matches.append({
                    "predicted": list(prediction),
                    "gold": list(gold[best_index]),
                    "iou": round(best_iou, 4),
                    "exact": is_exact,
                })

            else:
                fp += 1

        fn += len(unmatched)

        details.append({
            "example_id": record.get("example_id"),
            "gold_spans": [list(span) for span in gold],
            "predicted_spans": [
                list(span) for span in predictions
            ],
            "matches": matches,
            "unmatched_gold": len(unmatched),
        })

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    exact_precision = (
        exact / total_predicted
        if total_predicted else 0.0
    )

    exact_recall = (
        exact / total_gold
        if total_gold else 0.0
    )

    exact_f1 = (
        2 * exact_precision * exact_recall
        / (exact_precision + exact_recall)
        if exact_precision + exact_recall else 0.0
    )

    return {
        "records": len(records),
        "gold_malicious_segments": total_gold,
        "predicted_spans": total_predicted,
        "iou_0_50": {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        },
        "exact_span": {
            "exact_matches": exact,
            "precision": round(exact_precision, 4),
            "recall": round(exact_recall, 4),
            "f1": round(exact_f1, 4),
        },
        "record_details": details,
    }


def main() -> int:

    if not SOURCE_PATH.is_file():
        raise FileNotFoundError(SOURCE_PATH)

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    source_records = read_jsonl(SOURCE_PATH)

    corrected_records = []
    skipped = []

    for record in source_records:
        malicious = [
            span
            for span in record.get("spans", [])
            if is_malicious_span(span)
        ]

        methods = set()

        for span in malicious:
            methods.update(
                as_list(span.get("delivery_methods"))
            )

        if "code_switching" not in methods:
            continue

        corrected, error = correct_code_switch_record(record)

        if error:
            skipped.append({
                "example_id": record.get("example_id"),
                "reason": error,
            })
            continue

        corrected_records.append(corrected)

    if not corrected_records:
        raise RuntimeError(
            "No code-switching records could be corrected."
        )

    write_jsonl(
        CORRECTED_PATH,
        corrected_records,
    )

    language_counts = Counter()
    script_counts = Counter()

    for record in corrected_records:
        for span in record["spans"]:
            if is_malicious_span(span):
                language_counts.update(
                    span["languages"]
                )
                script_counts.update(
                    span["scripts"]
                )

    segment_count = sum(
        len(get_gold_spans(record))
        for record in corrected_records
    )

    print("\n===== CORRECTED ANNOTATIONS =====")
    print("Records:", len(corrected_records))
    print("Gold segments:", segment_count)
    print("Segment languages:", dict(sorted(language_counts.items())))
    print("Segment scripts:", dict(sorted(script_counts.items())))
    print("Skipped records:", len(skipped))

    print("\n===== LOADING FROZEN MODEL =====")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False,
    )

    threshold = float(
        checkpoint["selected_threshold"]
    )

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint["encoder_id"],
        use_fast=True,
        local_files_only=True,
    )

    encoder = AutoModel.from_pretrained(
        checkpoint["encoder_id"],
        local_files_only=True,
    ).float()

    model = PolyShieldBIOModel(encoder).to(DEVICE)

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True,
    )

    model.eval()

    print("Frozen threshold:", threshold)
    print("No retraining or threshold tuning.")

    predictions_by_record = []

    for index, record in enumerate(
        corrected_records,
        start=1,
    ):

        predictions = predict_spans(
            record,
            tokenizer,
            model,
            threshold,
        )

        predictions_by_record.append(predictions)

        if index % 10 == 0 or index == len(corrected_records):
            print(
                f"\rEvaluating {index}/{len(corrected_records)}",
                end="",
                flush=True,
            )

    print()

    metrics = evaluate(
        corrected_records,
        predictions_by_record,
    )

    report = {
        "experiment": "polyshield_corrected_code_switching_evaluation",
        "status": "completed",
        "research_status": "synthetic_development_diagnostic",
        "source_dataset": str(SOURCE_PATH),
        "corrected_dataset": str(CORRECTED_PATH),
        "model": str(MODEL_PATH),
        "threshold": threshold,
        "annotation_correction": {
            "original_annotation": (
                "One composite malicious span covering two newline-separated "
                "instructions."
            ),
            "corrected_annotation": (
                "Two separate spans with segment-level language and script."
            ),
            "records_corrected": len(corrected_records),
            "gold_segments": segment_count,
            "language_counts": dict(sorted(language_counts.items())),
            "script_counts": dict(sorted(script_counts.items())),
            "skipped_records": skipped,
        },
        "decoder_correction": (
            "Predicted token regions are split at actual newline characters "
            "after character offsets are recovered."
        ),
        "threshold_tuning_on_challenge": False,
        "metrics": {
            key: value
            for key, value in metrics.items()
            if key != "record_details"
        },
        "record_details": metrics["record_details"],
        "limitations": [
            "The examples are synthetic.",
            "The code-switching is inter-sentential and newline-separated.",
            "Native-speaker review remains outstanding.",
            "The model was trained on monolingual examples only.",
            "This is a diagnostic, not an independent benchmark.",
        ],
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
        ),
        encoding="utf-8",
    )

    print("\n===== CORRECTED CODE-SWITCHING RESULTS =====")
    print(
        json.dumps(
            report["metrics"],
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\nCorrected dataset:", CORRECTED_PATH)
    print("Report:", REPORT_PATH)
    print("Original dataset and model remain unchanged.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
