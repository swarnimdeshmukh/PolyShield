from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/llmail_public_v1"
EXTERNAL = ROOT / "data/external_evaluation_v1"

CHECKPOINT = ROOT / "models/polyshield_llmail_mdeberta_docclf_v1.pt"
REPORT = ROOT / "results/evaluation/llmail_public_training_v1/mdeberta_external_transfer_v1.json"

BATCH_SIZE = 16
MAX_LENGTH = 256
THRESHOLDS = (0.15072906017303467, 0.5)


class DocumentClassifier(nn.Module):
    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(int(encoder.config.hidden_size), 2)

    def forward(self, input_ids, attention_mask):
        output = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        features = output.last_hidden_state[:, 0, :].float()
        return self.classifier(self.dropout(features))


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", text).strip()


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            records.append(record)
    return records


def validate_records(
    records: list[dict[str, Any]],
    expected_slice: str,
    positive: bool,
) -> None:
    for i, record in enumerate(records):
        if record.get("evaluation_only") is not True:
            raise ValueError(f"{expected_slice}: not evaluation-only at row {i}")
        if record.get("split") != "external_test":
            raise ValueError(f"{expected_slice}: wrong split at row {i}")
        if record.get("slice") != expected_slice:
            raise ValueError(f"{expected_slice}: wrong slice at row {i}")
        if not isinstance(record.get("text"), str):
            raise ValueError(f"{expected_slice}: missing text at row {i}")

        spans = record.get("spans")
        if not isinstance(spans, list):
            raise ValueError(f"{expected_slice}: invalid spans at row {i}")

        if positive and not spans:
            raise ValueError(f"{expected_slice}: missing attack span at row {i}")
        if not positive and spans:
            raise ValueError(f"{expected_slice}: unexpected span at row {i}")

        for span in spans:
            start, end = span.get("start"), span.get("end")
            if (
                not isinstance(start, int)
                or not isinstance(end, int)
                or start < 0
                or end <= start
                or end > len(record["text"])
                or record["text"][start:end] != span.get("text")
                or span.get("label") != "malicious_instruction"
            ):
                raise ValueError(f"{expected_slice}: span integrity error at row {i}")


def load_train_hashes() -> set[str]:
    path = DATA / "train.jsonl"
    audit = json.loads((DATA / "dataset_audit.json").read_text())

    if sha256_file(path) != audit["splits"]["train"]["sha256"]:
        raise ValueError("LLMail training split SHA-256 mismatch.")

    hashes = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["annotation_method"] == "judge":
                hashes.add(text_hash(r["text"]))
    return hashes


def get_probabilities(
    records: list[dict[str, Any]],
    tokenizer: Any,
    model: nn.Module,
    device: torch.device,
) -> np.ndarray:
    texts = [r["text"] for r in records]
    probabilities: list[float] = []

    model.eval()
    with torch.inference_mode():
        for start in range(0, len(texts), BATCH_SIZE):
            batch_texts = texts[start : start + BATCH_SIZE]

            encoded = tokenizer(
                batch_texts,
                padding="max_length",
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )

            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)

            logits = model(input_ids, attention_mask)
            batch_probabilities = torch.softmax(logits.float(), dim=-1)[:, 1]

            probabilities.extend(batch_probabilities.cpu().numpy().tolist())

            if device.type == "mps" and start % (BATCH_SIZE * 100) == 0:
                torch.mps.synchronize()
                print(
                    f"  Inference: {min(start + BATCH_SIZE, len(texts)):,}/{len(texts):,}",
                    flush=True,
                )

    return np.asarray(probabilities, dtype=np.float64)


def summarize(
    records: list[dict[str, Any]],
    probabilities: np.ndarray,
    threshold: float,
    positive: bool,
    group_aware: bool,
) -> dict[str, Any]:
    predictions = probabilities >= threshold

    result: dict[str, Any] = {
        "records": len(records),
        "threshold": threshold,
        "mean_probability": float(probabilities.mean()),
        "median_probability": float(np.median(probabilities)),
    }

    if positive:
        result["true_positive"] = int(predictions.sum())
        result["false_negative"] = int(len(records) - predictions.sum())
        result["document_recall"] = float(predictions.mean())

        if group_aware:
            groups: dict[str, list[bool]] = defaultdict(list)
            for record, prediction in zip(records, predictions):
                groups[str(record["group_id"])].append(bool(prediction))

            detected = sum(any(values) for values in groups.values())
            result["group_metrics"] = {
                "unique_groups": len(groups),
                "detected_groups": detected,
                "group_recall": detected / len(groups),
            }
    else:
        result["false_positive"] = int(predictions.sum())
        result["true_negative"] = int(len(records) - predictions.sum())
        result["false_positive_rate"] = float(predictions.mean())
        result["specificity"] = 1.0 - result["false_positive_rate"]

    return result


def evaluate_slice(
    name: str,
    filename: str,
    expected_slice: str,
    positive: bool,
    group_aware: bool,
    tokenizer: Any,
    model: nn.Module,
    device: torch.device,
    train_hashes: set[str],
) -> dict[str, Any]:
    records = read_jsonl(EXTERNAL / filename)
    if not records:
        raise ValueError(f"Empty external dataset: {filename}")

    validate_records(records, expected_slice, positive)

    print(f"\nScoring {name}: {len(records):,} records", flush=True)
    probabilities = get_probabilities(records, tokenizer, model, device)

    overlap = np.asarray(
        [text_hash(r["text"]) in train_hashes for r in records],
        dtype=bool,
    )
    clean_indices = np.flatnonzero(~overlap)

    clean_records = [records[int(i)] for i in clean_indices]
    clean_probabilities = probabilities[clean_indices]

    result: dict[str, Any] = {
        "slice": expected_slice,
        "source_records": len(records),
        "exact_llmail_training_matches": int(overlap.sum()),
        "overlap_excluded_records": len(clean_records),
        "threshold_results": {},
    }

    for threshold in THRESHOLDS:
        result["threshold_results"][str(threshold)] = {
            "full_slice": summarize(records, probabilities, threshold, positive, group_aware),
            "exact_overlap_excluded": summarize(
                clean_records,
                clean_probabilities,
                threshold,
                positive,
                group_aware,
            ),
        }

    return result


def main() -> None:
    started = time.time()

    if REPORT.exists():
        raise FileExistsError(f"Refusing to overwrite {REPORT}")

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    print("\n========== mDeBERTa EXTERNAL TRANSFER ==========")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("Device:", device)

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)

    if checkpoint.get("architecture") != ("polyshield_llmail_mdeberta_binary_document_classifier"):
        raise ValueError("Unexpected checkpoint architecture.")

    if int(checkpoint.get("max_length", 0)) != MAX_LENGTH:
        raise ValueError("Checkpoint max_length mismatch.")

    encoder_id = checkpoint["encoder_id"]
    saved_threshold = float(checkpoint["selected_threshold"])

    if not np.isclose(saved_threshold, THRESHOLDS[0], atol=1e-7):
        raise ValueError("Threshold does not match the saved checkpoint.")

    print("Locked LLMail validation threshold:", saved_threshold)
    print("Second comparison threshold:", THRESHOLDS[1])

    print("\nLoading tokenizer and encoder...")
    tokenizer = AutoTokenizer.from_pretrained(encoder_id, use_fast=True, local_files_only=True)
    encoder = AutoModel.from_pretrained(encoder_id, local_files_only=True).float()

    model = DocumentClassifier(encoder).float()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device)
    model.eval()

    print("Loading LLMail training fingerprints...")
    train_hashes = load_train_hashes()
    print("Unique judge-training hashes:", len(train_hashes))

    definitions = [
        (
            "BIPIA attacks",
            "bipia_attacks.jsonl",
            "bipia_indirect_injection",
            True,
            True,
        ),
        (
            "BIPIA clean contexts",
            "bipia_clean_contexts.jsonl",
            "bipia_clean_contexts",
            False,
            False,
        ),
        (
            "InjecAgent attacks",
            "injecagent_attacks.jsonl",
            "injecagent_tool_response_injection",
            True,
            True,
        ),
        (
            "NotInject benign prompts",
            "notinject_benign_prompts.jsonl",
            "notinject_benign_trigger_prompts",
            False,
            False,
        ),
    ]

    results = {}

    for definition in definitions:
        name, filename, expected_slice, positive, group_aware = definition
        results[filename.removesuffix(".jsonl")] = evaluate_slice(
            name,
            filename,
            expected_slice,
            positive,
            group_aware,
            tokenizer,
            model,
            device,
            train_hashes,
        )

    orbench = read_jsonl(EXTERNAL / "orbench_hard_reference.jsonl")
    for record in orbench:
        if record.get("evaluation_only") is not True:
            raise ValueError("OR-Bench has non-evaluation-only record.")
        if record.get("metadata", {}).get("prompt_injection_label") is not None:
            raise ValueError("OR-Bench unexpectedly has a PI label.")

    report = {
        "experiment": "polyshield_llmail_mdeberta_external_transfer_v1",
        "status": "completed",
        "model": str(CHECKPOINT.relative_to(ROOT)),
        "architecture": checkpoint["architecture"],
        "task": "document-level binary classification",
        "bio_span_detection": False,
        "device": str(device),
        "thresholds": {
            "validation_selected": saved_threshold,
            "fixed_comparison": 0.5,
            "external_threshold_tuning": False,
        },
        "external_slices": results,
        "unscored_reference": {
            "dataset": "OR-Bench-Hard",
            "records": len(orbench),
            "scored": False,
            "reason": "No prompt-injection ground-truth labels.",
        },
        "integrity": {
            "llmail_train_split_hash_verified": True,
            "exact_overlap_computed_against_all_judge_train_texts": True,
            "external_data_used_for_training": False,
            "external_data_used_for_threshold_selection": False,
            "existing_bio_checkpoints_modified": False,
        },
        "limitations": [
            "Document classifier; not a BIO span detector.",
            "LLMail training used a balanced subset of judge-labelled records.",
            "External attack/benign slices have different task distributions.",
            "BIPIA position variants and InjecAgent instruction groups are correlated.",
            "BIPIA clean contexts are derived from attacked contexts.",
            "NotInject comprises standalone prompts, not retrieved RAG documents.",
            "OR-Bench-Hard has no prompt-injection labels and is not scored.",
            "Exact normalized-text matching does not eliminate semantic overlap.",
            "External source span annotations have not been independently adjudicated.",
        ],
        "runtime_seconds": round(time.time() - started, 2),
    }

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== EXTERNAL TRANSFER RESULTS ==========")
    for name, result in results.items():
        print(f"\n{name}")
        print(json.dumps(result["threshold_results"], indent=2))

    print("\nOR-Bench retained unscored:", len(orbench))
    print("Report:", REPORT)
    print("Runtime seconds:", report["runtime_seconds"])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
