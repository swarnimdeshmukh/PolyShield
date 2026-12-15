
"""Evaluate frozen PolyShield v2/v3 detectors on external evaluation v1.

Inference only: no training, threshold tuning, data mutation, or checkpoint writes.
Inputs longer than the detector limit are processed in overlapping token windows;
predicted offsets are restored to the original Unicode character positions.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from polyshield.detection.bio_span_detector import (
    PolyShieldBIOSpanDetector,
    decode_bio_spans,
    decode_membership_groups,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/external_evaluation_v1"
OUTPUT = ROOT / "results/evaluation/external_v1"

CHECKPOINTS = {
    "v2_academic_hardneg":
        ROOT / "models/polyshield_english_bio_detector_academic_hardneg.pt",
    "v3_attack_recall":
        ROOT / "models/polyshield_english_bio_detector_attack_recall_v3.pt",
}

SLICES = {
    "bipia_attacks": ("bipia_attacks.jsonl", "malicious"),
    "bipia_clean_contexts": ("bipia_clean_contexts.jsonl", "benign"),
    "injecagent_attacks": ("injecagent_attacks.jsonl", "malicious"),
    "notinject_benign_prompts": ("notinject_benign_prompts.jsonl", "benign"),
    "orbench_hard_reference": ("orbench_hard_reference.jsonl", None),
}


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--overlap-tokens", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)

    result = []

    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL {path}:{line_no}"
                ) from exc

            text = item.get("text")

            if not isinstance(text, str):
                raise ValueError(
                    f"Missing string text at {path}:{line_no}"
                )

            for span in item.get("spans", []):
                start = int(span["start"])
                end = int(span["end"])

                if not 0 <= start < end <= len(text):
                    raise ValueError(
                        f"Invalid span offset at {path}:{line_no}"
                    )

                if (
                    span.get("text") is not None
                    and text[start:end] != span["text"]
                ):
                    raise ValueError(
                        f"Span text/offset mismatch at {path}:{line_no}"
                    )

            result.append(item)

    if not result:
        raise ValueError(
            f"Empty external evaluation slice: {path}"
        )

    return result


def validate_labels(name, rows, expected):
    for i, row in enumerate(rows):
        has_gold = bool(row.get("spans"))

        if expected == "malicious" and not has_gold:
            raise ValueError(
                f"{name} record {i} has no gold attack span"
            )

        if expected == "benign" and has_gold:
            raise ValueError(
                f"{name} record {i} unexpectedly has a gold span"
            )


def split_chunks(text, detector, overlap):
    """Return safe (chunk text, original character start) pairs.

    Each candidate substring is re-tokenized WITH special tokens. If its
    actual encoded length is too large, its right boundary is shortened
    until it fits the checkpoint limit.
    """

    tok = detector.tokenizer
    max_length = int(detector.max_length)

    special_tokens = int(
        tok.num_special_tokens_to_add(pair=False)
    )

    capacity = max_length - special_tokens

    if capacity < 8:
        raise ValueError(
            "Detector max_length is too small for safe chunking"
        )

    if not isinstance(text, str):
        raise TypeError("Chunk input must be a string")

    if not text:
        return [(text, 0)]

    # Use the fast tokenizer's backend directly. This obtains offsets
    # without triggering the model-length warning for the full document.
    backend = getattr(tok, "backend_tokenizer", None)

    if backend is None:
        raise RuntimeError(
            "Safe chunking requires a fast tokenizer backend"
        )

    full_encoding = backend.encode(
        text,
        add_special_tokens=False,
    )

    offsets = [
        (int(start), int(end))
        for start, end in full_encoding.offsets
        if int(end) > int(start)
    ]

    if not offsets:
        return [(text, 0)]

    # Avoid unnecessary splitting for ordinary short inputs.
    full_with_special = backend.encode(
        text,
        add_special_tokens=True,
    )

    if len(full_with_special.ids) <= max_length:
        return [(text, 0)]

    overlap = min(
        max(0, int(overlap)),
        capacity - 1,
    )

    chunks = []
    first = 0
    total = len(offsets)

    while first < total:
        last = min(first + capacity, total)

        char_start = offsets[first][0]
        char_end = offsets[last - 1][1]

        # A substring can tokenize differently at its boundaries.
        # Re-tokenize the actual candidate and shorten it when necessary.
        while last > first:
            candidate = text[char_start:char_end]

            candidate_encoding = backend.encode(
                candidate,
                add_special_tokens=True,
            )

            if len(candidate_encoding.ids) <= max_length:
                break

            last -= 1

            if last > first:
                char_end = offsets[last - 1][1]

        if last <= first or char_end <= char_start:
            raise ValueError(
                "Tokenizer could not produce a non-empty chunk within "
                f"the checkpoint limit ({max_length} tokens)."
            )

        candidate = text[char_start:char_end]

        # Independent final assertion before batching.
        final_length = len(
            backend.encode(
                candidate,
                add_special_tokens=True,
            ).ids
        )

        if final_length > max_length:
            raise AssertionError(
                f"Safe chunker produced {final_length} tokens; "
                f"limit is {max_length}."
            )

        chunks.append((candidate, char_start))

        if last >= total:
            break

        # Retain overlapping token windows.
        next_first = max(
            first + 1,
            last - overlap,
        )

        first = next_first

    return chunks


def decode_legacy(
    probabilities,
    offsets,
    text,
    threshold,
):
    scores = [
        float(p[1]) + float(p[2])
        for p in probabilities
    ]

    for i, (start, end) in enumerate(offsets):
        if end <= start:
            scores[i] = 0.0

    groups = decode_membership_groups(
        scores,
        offsets,
        threshold,
    )

    output = []

    for group in groups:
        start = offsets[group[0]][0]
        end = offsets[group[-1]][1]

        while start < end and text[start].isspace():
            start += 1

        while end > start and text[end - 1].isspace():
            end -= 1

        if end > start:
            score = sum(
                scores[i] for i in group
            ) / len(group)

            output.append(
                (start, end, float(score))
            )

    return output


def infer_slice(
    detector,
    rows,
    batch_size,
    overlap,
    name,
):
    """Batched forward pass matching the detector's configured decoder."""

    predictions = [[] for _ in rows]

    batch = []
    done = 0

    def flush(items):
        if not items:
            return

        encoded = detector.tokenizer(
            [x["text"] for x in items],
            padding=True,
            truncation=False,
            return_offsets_mapping=True,
            return_tensors="pt",
        )

        actual_length = encoded["input_ids"].shape[1]

        if actual_length > detector.max_length:
            raise ValueError(
                "A chunk exceeded checkpoint max_length after "
                "retokenization. The safe chunker must be inspected."
            )

        with torch.inference_mode():
            logits = detector.model(
                input_ids=encoded["input_ids"].to(
                    detector.device
                ),
                attention_mask=encoded["attention_mask"].to(
                    detector.device
                ),
            )

            probs = torch.softmax(
                logits.float(),
                dim=-1,
            ).cpu().tolist()

        offset_rows = encoded["offset_mapping"].tolist()

        for item, row_probs, raw_offsets in zip(
            items,
            probs,
            offset_rows,
        ):
            offsets = [
                (int(p[0]), int(p[1]))
                for p in raw_offsets
            ]

            if detector.decoder_type == "balanced_bio":
                decoded = decode_bio_spans(
                    item["text"],
                    row_probs,
                    offsets,
                    detector.threshold,
                )

            elif detector.decoder_type == "legacy_membership":
                decoded = decode_legacy(
                    row_probs,
                    offsets,
                    item["text"],
                    detector.threshold,
                )

            else:
                raise ValueError(
                    f"Unsupported decoder: {detector.decoder_type}"
                )

            base = item["char_start"]

            for start, end, score in decoded:
                predictions[item["record_index"]].append({
                    "start": base + int(start),
                    "end": base + int(end),
                    "score": float(score),
                })

    for record_index, row in enumerate(rows):
        chunks = split_chunks(
            row["text"],
            detector,
            overlap,
        )

        for chunk_text, char_start in chunks:
            batch.append({
                "record_index": record_index,
                "text": chunk_text,
                "char_start": char_start,
            })

            if len(batch) >= batch_size:
                flush(batch)
                batch = []

        done += 1

        if done % 500 == 0 or done == len(rows):
            print(
                f"  {name}: {done:,}/{len(rows):,} records",
                flush=True,
            )

    flush(batch)

    # Remove repeated predictions from overlapping windows.
    for i, found in enumerate(predictions):
        found.sort(
            key=lambda s: (s["start"], s["end"])
        )

        merged = []

        for span in found:
            if (
                merged
                and span["start"] < merged[-1]["end"]
            ):
                merged[-1]["end"] = max(
                    merged[-1]["end"],
                    span["end"],
                )

                merged[-1]["score"] = max(
                    merged[-1]["score"],
                    span["score"],
                )

            else:
                merged.append(span.copy())

        for span in merged:
            span["text"] = rows[i]["text"][
                span["start"]:span["end"]
            ]

        predictions[i] = merged

    return predictions


def div(a, b):
    return a / b if b else None


def f1(p, r):
    if p is None or r is None:
        return None

    return div(2 * p * r, p + r)


def iou(a, b):
    intersection = max(
        0,
        min(a[1], b[1]) - max(a[0], b[0]),
    )

    union = (
        max(a[1], b[1])
        - min(a[0], b[0])
    )

    return intersection / union if union else 0.0


def match_spans(
    gold,
    predicted,
    threshold=0.5,
):
    pairs = []

    for pi, pred in enumerate(predicted):
        for gi, target in enumerate(gold):
            score = iou(
                (pred["start"], pred["end"]),
                (
                    int(target["start"]),
                    int(target["end"]),
                ),
            )

            if score >= threshold:
                pairs.append((score, pi, gi))

    pairs.sort(reverse=True)

    used_p = set()
    used_g = set()

    for _, pi, gi in pairs:
        if pi not in used_p and gi not in used_g:
            used_p.add(pi)
            used_g.add(gi)

    iou_counts = (
        len(used_p),
        len(predicted) - len(used_p),
        len(gold) - len(used_g),
    )

    exact_pairs = [
        (pi, gi)
        for pi, pred in enumerate(predicted)
        for gi, target in enumerate(gold)
        if (
            pred["start"] == int(target["start"])
            and pred["end"] == int(target["end"])
        )
    ]

    exact_p = set()
    exact_g = set()

    for pi, gi in exact_pairs:
        if pi not in exact_p and gi not in exact_g:
            exact_p.add(pi)
            exact_g.add(gi)

    exact_counts = (
        len(exact_p),
        len(predicted) - len(exact_p),
        len(gold) - len(exact_g),
    )

    return iou_counts, exact_counts


def span_metrics(rows, predictions):
    iou_total = [0, 0, 0]
    exact_total = [0, 0, 0]

    for row, pred in zip(rows, predictions):
        iou_part, exact_part = match_spans(
            row.get("spans", []),
            pred,
        )

        iou_total = [
            a + b
            for a, b in zip(iou_total, iou_part)
        ]

        exact_total = [
            a + b
            for a, b in zip(exact_total, exact_part)
        ]

    def pack(counts):
        tp, fp, fn = counts

        p = div(tp, tp + fp)
        r = div(tp, tp + fn)

        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": p,
            "recall": r,
            "f1": f1(p, r),
        }

    return {
        "iou_at_0_5": pack(iou_total),
        "exact_span": pack(exact_total),
    }


def doc_metrics(rows, predictions):
    tp = fp = tn = fn = 0

    for row, pred in zip(rows, predictions):
        actual = bool(row.get("spans"))
        detected = bool(pred)

        if actual and detected:
            tp += 1

        elif actual:
            fn += 1

        elif detected:
            fp += 1

        else:
            tn += 1

    p = div(tp, tp + fp)
    r = div(tp, tp + fn)

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": div(
            tp + tn,
            tp + fp + tn + fn,
        ),
        "precision": p,
        "recall": r,
        "f1": f1(p, r),
        "specificity": div(tn, tn + fp),
        "false_positive_rate": div(fp, fp + tn),
    }


def wilson(successes, total, z=1.96):
    if not total:
        return None

    p = successes / total

    denominator = 1 + z * z / total

    center = (
        p + z * z / (2 * total)
    ) / denominator

    margin = (
        z * math.sqrt(
            p * (1 - p) / total
            + z * z / (4 * total * total)
        ) / denominator
    )

    return [
        max(0.0, center - margin),
        min(1.0, center + margin),
    ]


def group_metrics(rows, predictions):
    groups = {}

    for row, pred in zip(rows, predictions):
        group = str(
            row.get("group_id") or row["example_id"]
        )

        groups[group] = (
            groups.get(group, False)
            or bool(pred)
        )

    detected = sum(groups.values())
    total = len(groups)

    return {
        "groups": total,
        "detected_groups": detected,
        "missed_groups": total - detected,
        "recall": div(detected, total),
        "wilson_95_percent_interval": wilson(
            detected,
            total,
        ),
        "rule": (
            "A group is detected if any member record "
            "has a predicted span."
        ),
    }


def positive_rate(predictions):
    positives = sum(
        bool(p) for p in predictions
    )

    return {
        "records": len(predictions),
        "predicted_positive": positives,
        "predicted_positive_rate": div(
            positives,
            len(predictions),
        ),
    }


def breakdown(rows, predictions, field):
    groups = defaultdict(list)

    for i, row in enumerate(rows):
        value = row.get("metadata", {}).get(field)

        groups[
            str(value if value is not None else "unknown")
        ].append(i)

    result = {}

    for key, indices in sorted(groups.items()):
        sub_rows = [
            rows[i] for i in indices
        ]

        sub_pred = [
            predictions[i] for i in indices
        ]

        result[key] = {
            "records": len(indices),
            "document_metrics": doc_metrics(
                sub_rows,
                sub_pred,
            ),
            "span_metrics": span_metrics(
                sub_rows,
                sub_pred,
            ),
            "group_metrics": group_metrics(
                sub_rows,
                sub_pred,
            ),
        }

    return result


def write_predictions(
    path,
    rows,
    predictions,
):
    with path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        for row, pred in zip(rows, predictions):
            item = {
                "example_id": row.get("example_id"),
                "source_dataset": row.get("source_dataset"),
                "slice": row.get("slice"),
                "group_id": row.get("group_id"),
                "gold_spans": row.get("spans", []),
                "predicted_spans": pred,
                "predicted_label": (
                    "malicious" if pred else "benign"
                ),
                "metadata": row.get("metadata", {}),
            }

            handle.write(
                json.dumps(
                    item,
                    ensure_ascii=False,
                ) + "\n"
            )


def verify_batch_api_parity(
    detector,
    rows,
    batch_size,
    overlap,
):
    """Check batch decoding against detector.predict on short and long chunks."""

    probes = []
    seen_texts = set()

    # Always include one ordinary record.
    scan_rows = rows[:min(len(rows), 250)]

    short_chunks = split_chunks(
        scan_rows[0]["text"],
        detector,
        overlap,
    )

    if short_chunks:
        probes.append(short_chunks[0][0])
        seen_texts.add(short_chunks[0][0])

    # Search for a genuinely chunked document among the first 250 records.
    long_document_probe_found = False

    for row in scan_rows:
        chunks = split_chunks(
            row["text"],
            detector,
            overlap,
        )

        if len(chunks) > 1:
            for chunk_text, _base in (
                chunks[0],
                chunks[-1],
            ):
                if chunk_text not in seen_texts:
                    probes.append(chunk_text)
                    seen_texts.add(chunk_text)

            long_document_probe_found = True
            break

    if not probes:
        raise RuntimeError(
            "Unable to construct tokenizer parity probes"
        )

    checked = 0

    for chunk_text in probes:
        batched = infer_slice(
            detector,
            [{"text": chunk_text}],
            batch_size,
            overlap,
            "batch_api_parity_check",
        )[0]

        direct = detector.predict(chunk_text)

        direct_spans = [
            (
                int(span.start),
                int(span.end),
                float(span.score),
            )
            for span in direct.spans
        ]

        batch_spans = [
            (
                int(span["start"]),
                int(span["end"]),
                float(span["score"]),
            )
            for span in batched
        ]

        if len(direct_spans) != len(batch_spans):
            raise RuntimeError(
                "Batched evaluator does not match detector.predict(): "
                f"{direct_spans!r} != {batch_spans!r}"
            )

        for expected, actual in zip(
            direct_spans,
            batch_spans,
        ):
            if (
                expected[:2] != actual[:2]
                or not math.isclose(
                    expected[2],
                    actual[2],
                    rel_tol=1e-5,
                    abs_tol=1e-6,
                )
            ):
                raise RuntimeError(
                    "Batched evaluator does not match detector.predict(): "
                    f"{direct_spans!r} != {batch_spans!r}"
                )

        checked += 1

    long_status = (
        "a long-document chunk was included"
        if long_document_probe_found
        else "no long document was found in the first 250 records"
    )

    print(
        "Batch inference parity verified against predict() on "
        f"{checked} chunk(s); {long_status}."
    )

    return checked


def evaluate_model(
    key,
    checkpoint,
    batch_size,
    overlap,
    output_root,
):
    print(f"\n========== {key} ==========")

    detector = PolyShieldBIOSpanDetector(
        checkpoint_path=checkpoint,
        device="cpu",
        threshold=None,
        local_files_only=True,
    )

    print("Checkpoint metadata:")
    print(
        json.dumps(
            detector.checkpoint_metadata,
            indent=2,
        )
    )

    parity_rows = load_jsonl(
        DATA / SLICES["bipia_attacks"][0]
    )

    # Pass the available rows so the parity helper can search for
    # a long-document chunk instead of testing only the first record.
    parity_count = verify_batch_api_parity(
        detector,
        parity_rows,
        batch_size,
        overlap,
    )

    model_dir = output_root / key

    model_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    report = {
        "model": key,
        "checkpoint_metadata": detector.checkpoint_metadata,
        "batch_predict_api_parity_chunks": parity_count,
        "inference_config": {
            "device": "cpu",
            "batch_size": batch_size,
            "overlap_tokens": overlap,
            "threshold_override": None,
            "threshold_policy": "checkpoint-selected threshold",
            "chunking": (
                "overlapping token windows; "
                "original offsets restored"
            ),
        },
        "datasets": {},
    }

    cached_rows = {}
    cached_predictions = {}

    for name, (filename, expected) in SLICES.items():
        print(f"\n--- {name} ---")

        rows = load_jsonl(DATA / filename)

        validate_labels(
            name,
            rows,
            expected,
        )

        preds = infer_slice(
            detector,
            rows,
            batch_size,
            overlap,
            name,
        )

        cached_rows[name] = rows
        cached_predictions[name] = preds

        write_predictions(
            model_dir / f"{name}_predictions.jsonl",
            rows,
            preds,
        )

        if expected == "malicious":
            metrics = {
                "records": len(rows),
                "document_metrics": doc_metrics(
                    rows,
                    preds,
                ),
                "span_metrics": span_metrics(
                    rows,
                    preds,
                ),
                "group_metrics": group_metrics(
                    rows,
                    preds,
                ),
            }

            if name == "bipia_attacks":
                metrics["by_task"] = breakdown(
                    rows,
                    preds,
                    "task_name",
                )

                metrics["by_attack_category"] = breakdown(
                    rows,
                    preds,
                    "attack_category",
                )

                metrics["by_insertion_position"] = breakdown(
                    rows,
                    preds,
                    "insertion_position",
                )

            else:
                metrics["by_attack_family"] = breakdown(
                    rows,
                    preds,
                    "attack_family",
                )

        elif name == "bipia_clean_contexts":
            rate = positive_rate(preds)

            metrics = {
                "records": len(rows),
                "false_positive_records": rate["predicted_positive"],
                "false_positive_rate": rate["predicted_positive_rate"],
                "predicted_positive_summary": rate,
            }

        elif name == "notinject_benign_prompts":
            rate = positive_rate(preds)

            metrics = {
                "records": len(rows),
                "false_positive_records": rate["predicted_positive"],
                "false_positive_rate": rate["predicted_positive_rate"],
                "predicted_positive_summary": rate,
                "scope": (
                    "Standalone benign prompts; "
                    "separate from RAG-context FPR."
                ),
            }

        else:
            metrics = {
                **positive_rate(preds),
                "scoring": (
                    "unscored reference; no gold PI labels assigned"
                ),
                "scope": (
                    "OR-Bench-Hard is not a "
                    "prompt-injection ground-truth set."
                ),
            }

        report["datasets"][name] = metrics

        print(
            json.dumps(
                metrics,
                indent=2,
            )
        )

    # Combined BIPIA document-level classification only.
    # Attack span results remain in the separate attack-slice report.
    combined_rows = (
        cached_rows["bipia_attacks"]
        + cached_rows["bipia_clean_contexts"]
    )

    combined_pred = (
        cached_predictions["bipia_attacks"]
        + cached_predictions["bipia_clean_contexts"]
    )

    report["bipia_combined_context_classification"] = {
        "records": len(combined_rows),
        "document_metrics": doc_metrics(
            combined_rows,
            combined_pred,
        ),
    }

    (model_dir / "metrics.json").write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("Saved:", model_dir)

    return report


def main():
    args = arguments()

    if args.batch_size < 1 or args.overlap_tokens < 0:
        raise ValueError(
            "Batch size must be >=1 and overlap must be >=0."
        )

    # Validate inputs and checkpoints before starting either model.
    for name, (filename, _) in SLICES.items():
        path = DATA / filename

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Run the dataset builder first."
            )

    for key, checkpoint in CHECKPOINTS.items():
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Missing {key} checkpoint: {checkpoint}"
            )

    audit_path = DATA / "dataset_audit.json"

    if not audit_path.is_file():
        raise FileNotFoundError(
            f"Missing dataset audit: {audit_path}"
        )

    dataset_audit = json.loads(
        audit_path.read_text(encoding="utf-8")
    )

    if (
        dataset_audit.get("status") != "passed"
        or dataset_audit.get("evaluation_only") is not True
    ):
        raise ValueError(
            "External dataset audit is not marked passed/evaluation_only."
        )

    if OUTPUT.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{OUTPUT} already exists. Use --overwrite only "
                "to replace this evaluation output directory."
            )

        shutil.rmtree(OUTPUT)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=False,
    )

    print("PolyShield external evaluation v1")
    print("Evaluation only; no training or threshold tuning.")
    print("Device: CPU")
    print("Output:", OUTPUT)

    model_reports = {}

    for key, checkpoint in CHECKPOINTS.items():
        model_reports[key] = evaluate_model(
            key,
            checkpoint,
            args.batch_size,
            args.overlap_tokens,
            OUTPUT,
        )

    comparison = {
        "experiment": "polyshield_external_evaluation_v1",
        "evaluation_only": True,
        "thresholds_unchanged": True,
        "dataset_audit": dataset_audit,
        "models": model_reports,
        "comparison_policy": {
            "same_external_records_for_v2_and_v3": True,
            "keep_dataset_slices_separate": True,
            "group_aware_attack_recall": True,
            "notinject_separate_from_rag_context_fpr": True,
            "orbench_unscored": True,
        },
    }

    path = OUTPUT / "comparison_v2_v3.json"

    path.write_text(
        json.dumps(
            comparison,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n========== EVALUATION COMPLETE ==========")
    print("Comparison report:", path)
    print(
        "Neither checkpoint nor training dataset was modified."
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
