
"""Memory-conscious, resumable BIPIA fine-tuning for PolyShield.

V4 remains immutable. This is a separate v2 experiment.
Training uses:
- 512-token context
- microbatch 2, gradient accumulation 2
- length-aware batches
- correctly normalized class-weighted BIO loss
- periodic model recovery checkpoints
- validation-only threshold selection

A recovery checkpoint restores model weights and data position. AdamW
optimizer state is deliberately not serialized to avoid large memory
and disk overhead; resuming therefore starts a fresh optimizer.
"""

import json
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

import train_balanced_primary_span_detector as shared


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed/bipia_bio_training_pilot"
AUDIT_PATH = DATA_DIR / "dataset_audit.json"

PARENT_MODEL = ROOT / "models/polyshield_english_bio_detector_diverse_v4.pt"

OUTPUT_MODEL = ROOT / "models/polyshield_bipia_bio_finetuned_v2.pt"
OUTPUT_REPORT = ROOT / "results/evaluation/bipia_bio_finetuned_v2.json"

RECOVERY_PATH = ROOT / "models/polyshield_bipia_bio_finetuned_v2_recovery.pt"
BEST_PATH = ROOT / "models/polyshield_bipia_bio_finetuned_v2_best.pt"

ENCODER_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
DEVICE = torch.device("mps")

MAX_LENGTH = 512

MICROBATCH_SIZE = 2
GRAD_ACCUMULATION_STEPS = 2
EFFECTIVE_BATCH_SIZE = MICROBATCH_SIZE * GRAD_ACCUMULATION_STEPS

EPOCHS = 2

ENCODER_LR = 5e-6
HEAD_LR = 1e-4
WEIGHT_DECAY = 0.01
GRADIENT_CLIP = 1.0

LABEL_SMOOTHING = 0.02
IGNORE_INDEX = -100
SEED = 42

BUCKET_POOL_SIZE = 128
RECOVERY_EVERY_UPDATES = 100
LOG_EVERY_UPDATES = 25

EXPECTED_SOURCE_REVISION = "a004b69ec0dd446e0afd461d98cb5e96e120a5d0"


def log(message):
    print(message, flush=True)


def atomic_torch_save(payload, destination):
    """Write a checkpoint without leaving a partially written final file."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary = destination.with_suffix(destination.suffix + ".tmp")

    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def cpu_state_dict(model):
    """Create a CPU copy suitable for durable checkpoint storage."""
    return {
        name: tensor.detach().to("cpu").clone()
        for name, tensor in model.state_dict().items()
    }


def initialize():
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available on this Mac.")

    if not PARENT_MODEL.is_file():
        raise FileNotFoundError(PARENT_MODEL)

    if OUTPUT_MODEL.exists() or OUTPUT_REPORT.exists():
        raise FileExistsError(
            "The v2 final output already exists. "
            "Do not overwrite a completed experiment."
        )

    if RECOVERY_PATH.exists() and BEST_PATH.exists():
        log("A recovery checkpoint exists. Training will resume from it.")
    elif RECOVERY_PATH.exists() and not BEST_PATH.exists():
        log(
            "A recovery checkpoint exists without a completed best epoch. "
            "Training will resume; best validation state will be established "
            "after the next completed epoch."
        )

    shared.MAX_LENGTH = MAX_LENGTH
    shared.BATCH_SIZE = MICROBATCH_SIZE
    shared.IGNORE_INDEX = IGNORE_INDEX


def load_records(split):
    path = DATA_DIR / f"{split}.jsonl"

    if not path.is_file():
        raise FileNotFoundError(path)

    records = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue

            record = json.loads(line)
            gold = shared.get_gold_spans(record)

            record["_polyshield_label"] = (
                "malicious" if gold else "benign"
            )

            if record.get("language") != "en":
                raise ValueError(
                    f"Non-English record in {split}, line {line_number}"
                )

            if record.get("split") != split:
                raise ValueError(
                    f"Split mismatch in {split}, line {line_number}"
                )

            if "text" not in record or not isinstance(record["text"], str):
                raise ValueError(
                    f"Invalid text in {split}, line {line_number}"
                )

            if "example_id" not in record:
                raise ValueError(
                    f"Missing example_id in {split}, line {line_number}"
                )

            for start, end in gold:
                if not 0 <= start < end <= len(record["text"]):
                    raise ValueError(
                        f"Invalid character offsets: {record['example_id']}"
                    )

            records.append(record)

    return records


def batch_predict(examples, model, tokenizer):
    """Run inference in small batches to limit MPS memory usage."""
    model.eval()
    predictions = []

    with torch.inference_mode():
        for start in range(0, len(examples), MICROBATCH_SIZE):
            selected = examples[start:start + MICROBATCH_SIZE]

            batch = shared.collate_examples(
                selected,
                tokenizer.pad_token_id,
            )

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)

            logits = model(input_ids, attention_mask)

            probabilities = torch.softmax(
                logits.float(), dim=-1
            ).to("cpu").tolist()

            for row, example in zip(probabilities, selected):
                length = len(example["input_ids"])
                token_probs = row[:length]

                for index, (left, right) in enumerate(example["offsets"]):
                    if right <= left:
                        token_probs[index] = [1.0, 0.0, 0.0]

                predictions.append(token_probs)

    return predictions


def count_labels(examples):
    counts = torch.zeros(3, dtype=torch.float64)

    for example in examples:
        for label in example["labels"]:
            if label != IGNORE_INDEX:
                counts[label] += 1

    if torch.any(counts == 0):
        raise ValueError(f"Missing BIO label: {counts.tolist()}")

    weights = torch.sqrt(
        counts.sum() / (3.0 * counts)
    ).clamp(0.5, 3.0)

    weights = weights / weights.mean()

    return counts, weights.to(torch.float32)


def make_length_aware_batches(examples, epoch):
    """Shuffle examples while grouping similar sequence lengths."""
    rng = random.Random(SEED + epoch)

    indexes = list(range(len(examples)))
    rng.shuffle(indexes)

    pools = []

    for start in range(0, len(indexes), BUCKET_POOL_SIZE):
        pool = indexes[start:start + BUCKET_POOL_SIZE]

        pool.sort(
            key=lambda index: len(examples[index]["input_ids"])
        )

        pool_batches = [
            pool[start:start + MICROBATCH_SIZE]
            for start in range(0, len(pool), MICROBATCH_SIZE)
        ]

        rng.shuffle(pool_batches)
        pools.extend(pool_batches)

    rng.shuffle(pools)

    return pools


def accumulation_denominator(microbatches, examples, class_weights):
    """Calculate the exact weighted-mean denominator for an update."""
    weight_values = class_weights.tolist()
    denominator = 0.0

    for indexes in microbatches:
        for example_index in indexes:
            for label in examples[example_index]["labels"]:
                if label != IGNORE_INDEX:
                    denominator += weight_values[label]

    if denominator <= 0:
        raise RuntimeError("Empty effective training batch.")

    return denominator


def compute_microbatch_loss_numerator(
    logits,
    labels,
    class_weights,
):
    """Return weighted loss sum, excluding padded/ignored BIO positions."""
    flat_logits = logits.reshape(-1, 3)
    flat_labels = labels.reshape(-1)

    valid_mask = flat_labels.ne(IGNORE_INDEX)
    safe_labels = flat_labels.masked_fill(~valid_mask, 0)

    per_token_loss = F.cross_entropy(
        flat_logits,
        safe_labels,
        weight=class_weights,
        reduction="none",
        label_smoothing=LABEL_SMOOTHING,
    )

    masked_loss = per_token_loss * valid_mask.to(per_token_loss.dtype)

    return masked_loss.sum()


def create_optimizer(model):
    return torch.optim.AdamW(
        [
            {
                "params": model.encoder.parameters(),
                "lr": ENCODER_LR,
            },
            {
                "params": model.classifier.parameters(),
                "lr": HEAD_LR,
            },
        ],
        weight_decay=WEIGHT_DECAY,
    )


def save_recovery(model, epoch, next_microbatch, history, update_count):
    """Save model weights and the next data position.

    Optimizer state is intentionally omitted to avoid duplicating its
    potentially large MPS-resident tensors during checkpoint serialization.
    """
    payload = {
        "experiment": "polyshield_bipia_bio_finetuned_v2",
        "epoch": epoch,
        "next_microbatch": next_microbatch,
        "update_count": update_count,
        "history": history,
        "model_state": cpu_state_dict(model),
        "optimizer_state_saved": False,
        "resume_optimizer_behavior": "reinitialized_adamw",
        "seed": SEED,
        "source_revision": EXPECTED_SOURCE_REVISION,
    }

    atomic_torch_save(payload, RECOVERY_PATH)


def load_recovery(model):
    if not RECOVERY_PATH.is_file():
        return {
            "start_epoch": 1,
            "start_microbatch": 0,
            "history": [],
            "update_count": 0,
            "resumed": False,
        }

    recovery = torch.load(
        RECOVERY_PATH,
        map_location="cpu",
        weights_only=True,
    )

    if recovery.get("source_revision") != EXPECTED_SOURCE_REVISION:
        raise RuntimeError("Recovery checkpoint source revision mismatch.")

    if recovery.get("experiment") != "polyshield_bipia_bio_finetuned_v2":
        raise RuntimeError("Unexpected recovery checkpoint.")

    model.load_state_dict(recovery["model_state"], strict=True)
    model.to(DEVICE)

    log(
        "Resuming from recovery checkpoint: "
        f"epoch={recovery['epoch']}, "
        f"next_microbatch={recovery['next_microbatch']}"
    )
    log(
        "Note: AdamW optimizer state is reinitialized on resume. "
        "The saved model weights and data position are preserved."
    )

    return {
        "start_epoch": int(recovery["epoch"]),
        "start_microbatch": int(recovery["next_microbatch"]),
        "history": recovery.get("history", []),
        "update_count": int(recovery.get("update_count", 0)),
        "resumed": True,
    }


def load_best_state():
    if not BEST_PATH.is_file():
        return None

    return torch.load(
        BEST_PATH,
        map_location="cpu",
        weights_only=True,
    )


def train(model, train_examples, validation_examples, tokenizer):
    counts, class_weights_cpu = count_labels(train_examples)
    class_weights = class_weights_cpu.to(DEVICE)

    log(f"BIO token counts O/B/I: {counts.tolist()}")
    log(f"BIO class weights: {class_weights_cpu.tolist()}")

    # Gradient checkpointing reduces encoder activation memory.
    try:
        model.encoder.gradient_checkpointing_enable()
        log("Encoder gradient checkpointing: enabled")
    except Exception as error:
        log(
            "Encoder gradient checkpointing unavailable; "
            f"continuing without it ({type(error).__name__})."
        )

    optimizer = create_optimizer(model)

    resume = load_recovery(model)

    history = resume["history"]
    update_count = resume["update_count"]

    best_payload = load_best_state()

    if best_payload is not None:
        best_key = tuple(best_payload["best_key"])
        best_epoch = int(best_payload["best_epoch"])
        best_threshold = float(best_payload["best_threshold"])
        best_metrics = best_payload["best_metrics"]
    else:
        best_key = None
        best_epoch = 0
        best_threshold = 0.95
        best_metrics = None

    for epoch in range(resume["start_epoch"], EPOCHS + 1):
        model.train()

        batches = make_length_aware_batches(train_examples, epoch)

        if epoch == resume["start_epoch"]:
            start_microbatch = resume["start_microbatch"]
        else:
            start_microbatch = 0

        if start_microbatch > len(batches):
            raise RuntimeError(
                "Recovery checkpoint points beyond the epoch's batch list."
            )

        total_loss_numerator = 0.0
        total_loss_denominator = 0.0
        epoch_start = time.monotonic()

        optimizer.zero_grad(set_to_none=True)

        for group_start in range(
            start_microbatch,
            len(batches),
            GRAD_ACCUMULATION_STEPS,
        ):
            group_end = min(
                group_start + GRAD_ACCUMULATION_STEPS,
                len(batches),
            )

            group = batches[group_start:group_end]

            denominator = accumulation_denominator(
                group,
                train_examples,
                class_weights_cpu,
            )

            group_loss_numerator = 0.0

            for microbatch_index in range(group_start, group_end):
                selected_indexes = batches[microbatch_index]

                selected = [
                    train_examples[index]
                    for index in selected_indexes
                ]

                batch = shared.collate_examples(
                    selected,
                    tokenizer.pad_token_id,
                )

                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                labels = batch["labels"].to(DEVICE)

                logits = model(input_ids, attention_mask)

                numerator = compute_microbatch_loss_numerator(
                    logits,
                    labels,
                    class_weights,
                )

                if not torch.isfinite(numerator):
                    raise RuntimeError(
                        f"Non-finite loss at epoch {epoch}, "
                        f"microbatch {microbatch_index + 1}"
                    )

                # Dividing by the combined effective-batch denominator
                # makes accumulated gradients match a weighted mean over
                # the complete effective batch.
                (numerator / denominator).backward()

                group_loss_numerator += float(numerator.detach().cpu())

                del logits, numerator, input_ids, attention_mask, labels

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                GRADIENT_CLIP,
            )

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            group_loss = group_loss_numerator / denominator

            total_loss_numerator += group_loss_numerator
            total_loss_denominator += denominator

            update_count += 1

            next_microbatch = group_end

            if update_count % LOG_EVERY_UPDATES == 0:
                mean_loss = (
                    total_loss_numerator /
                    max(total_loss_denominator, 1e-12)
                )

                log(
                    f"Epoch {epoch}/{EPOCHS} | "
                    f"microbatches {next_microbatch}/{len(batches)} | "
                    f"optimizer updates={update_count} | "
                    f"recent effective-batch loss={group_loss:.4f} | "
                    f"epoch loss={mean_loss:.4f}"
                )

            if update_count % RECOVERY_EVERY_UPDATES == 0:
                save_recovery(
                    model,
                    epoch,
                    next_microbatch,
                    history,
                    update_count,
                )

                log(
                    f"Recovery checkpoint saved after "
                    f"{update_count} optimizer updates."
                )

            del group

        mean_loss = (
            total_loss_numerator /
            max(total_loss_denominator, 1e-12)
        )

        log(f"\nEvaluating validation set after epoch {epoch}...")

        validation_predictions = batch_predict(
            validation_examples,
            model,
            tokenizer,
        )

        threshold, validation_metrics = shared.select_threshold(
            validation_examples,
            validation_predictions,
        )

        key = (
            validation_metrics["span_f1"],
            validation_metrics["span_precision"],
            -validation_metrics["benign_document_false_positive_rate"],
            validation_metrics["attack_document_recall"],
        )

        duration = time.monotonic() - epoch_start

        history.append({
            "epoch": epoch,
            "training_loss": mean_loss,
            "validation_threshold": threshold,
            "validation_metrics": validation_metrics,
            "duration_seconds": duration,
            "optimizer_updates_total": update_count,
        })

        log(
            f"\nEpoch {epoch} complete | "
            f"loss={mean_loss:.4f} | "
            f"validation span F1={validation_metrics['span_f1']:.4f} | "
            f"precision={validation_metrics['span_precision']:.4f} | "
            f"recall={validation_metrics['span_recall']:.4f} | "
            f"benign FPR="
            f"{validation_metrics['benign_document_false_positive_rate']:.4f} | "
            f"threshold={threshold:.2f} | "
            f"duration={duration / 60:.1f} min\n"
        )

        if best_key is None or key > best_key:
            best_key = key
            best_epoch = epoch
            best_threshold = threshold
            best_metrics = validation_metrics

            best_payload = {
                "experiment": "polyshield_bipia_bio_finetuned_v2",
                "best_epoch": best_epoch,
                "best_key": list(best_key),
                "best_threshold": best_threshold,
                "best_metrics": best_metrics,
                "model_state": cpu_state_dict(model),
            }

            atomic_torch_save(best_payload, BEST_PATH)
            log(f"Best validation checkpoint saved: {BEST_PATH}")

        # Mark this epoch as completed. If interrupted after this point,
        # the next run begins at the following epoch.
        if epoch < EPOCHS:
            save_recovery(
                model,
                epoch + 1,
                0,
                history,
                update_count,
            )
        else:
            save_recovery(
                model,
                EPOCHS + 1,
                0,
                history,
                update_count,
            )

    if best_payload is None:
        raise RuntimeError("Training produced no valid best checkpoint.")

    best_payload = load_best_state()

    model.load_state_dict(best_payload["model_state"], strict=True)
    model.to(DEVICE)
    model.eval()

    return (
        model,
        float(best_payload["best_threshold"]),
        best_payload["best_metrics"],
        int(best_payload["best_epoch"]),
        history,
        {
            "resumed": resume["resumed"],
            "optimizer_state_restored": False,
            "optimizer_reinitialized_on_resume": resume["resumed"],
            "optimizer_updates": update_count,
        },
    )


def validate_dataset_audit():
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))

    if audit.get("status") != "passed":
        raise RuntimeError("BIPIA dataset audit did not pass.")

    if audit.get("source_revision") != EXPECTED_SOURCE_REVISION:
        raise RuntimeError("Unexpected BIPIA source revision.")

    for field in [
        "cross_split_document_family_groups",
        "cross_split_normalized_text_hashes",
        "cross_split_attack_template_hashes",
        "invalid_span_examples",
    ]:
        actual = audit.get("leakage_checks", {}).get(field)

        if actual != 0:
            raise RuntimeError(
                f"Dataset audit failed: {field}={actual}"
            )

    return audit


def main():
    initialize()

    log("========== BIPIA BIO FINE-TUNING V2 ==========")
    log(f"Device: {DEVICE}")
    log(f"Parent checkpoint: {PARENT_MODEL}")
    log(f"Output checkpoint: {OUTPUT_MODEL}")
    log(f"Microbatch size: {MICROBATCH_SIZE}")
    log(f"Gradient accumulation: {GRAD_ACCUMULATION_STEPS}")
    log(f"Effective batch size: {EFFECTIVE_BATCH_SIZE}")
    log(f"Maximum sequence length: {MAX_LENGTH}")

    audit = validate_dataset_audit()

    records = {
        split: load_records(split)
        for split in ("train", "validation", "test")
    }

    log("\nDataset document counts:")

    for split, rows in records.items():
        malicious = sum(
            bool(shared.get_gold_spans(row)) for row in rows
        )
        benign = len(rows) - malicious

        log(
            f"{split}: {len(rows)} | "
            f"malicious={malicious} | benign={benign}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        ENCODER_ID,
        use_fast=True,
        local_files_only=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError(
            "Fast tokenizer required for character offsets."
        )

    log("\nPreparing token-level BIO examples...")

    examples = {
        split: shared.prepare_examples(
            rows,
            tokenizer,
            f"BIPIA {split}",
        )
        for split, rows in records.items()
    }

    log("\nLoading V4 checkpoint...")

    parent = torch.load(
        PARENT_MODEL,
        map_location="cpu",
        weights_only=True,
    )

    if parent.get("architecture") != (
        "polyshield_balanced_bio_span_detector"
    ):
        raise ValueError("Unexpected parent checkpoint architecture.")

    if parent.get("encoder_id") != ENCODER_ID:
        raise ValueError("Parent encoder identifier mismatch.")

    parent_metadata = {
        key: value
        for key, value in parent.items()
        if key not in {"state_dict", "checkpoint_sha256"}
    }

    parent_sha256 = parent.get("checkpoint_sha256")

    encoder = AutoModel.from_pretrained(
        ENCODER_ID,
        local_files_only=True,
    ).float()

    model = shared.PolyShieldBIOModel(encoder).float()
    model.load_state_dict(parent["state_dict"], strict=True)

    del parent

    model.to(DEVICE)

    log("\n========== V4 BASELINE ON INTERNAL VALIDATION ==========")

    baseline_validation_predictions = batch_predict(
        examples["validation"],
        model,
        tokenizer,
    )

    baseline_threshold, baseline_validation_metrics = (
        shared.select_threshold(
            examples["validation"],
            baseline_validation_predictions,
        )
    )

    log(
        f"V4 validation-selected threshold: {baseline_threshold:.2f} | "
        f"span F1: {baseline_validation_metrics['span_f1']:.4f}"
    )

    log("\n========== V4 BASELINE ON INTERNAL TEST ==========")

    baseline_test_predictions = batch_predict(
        examples["test"],
        model,
        tokenizer,
    )

    baseline_test_fixed = shared.evaluate(
        examples["test"],
        baseline_test_predictions,
        float(parent_metadata.get("selected_threshold", 0.95)),
        iou_threshold=0.50,
    )

    baseline_test_calibrated = shared.evaluate(
        examples["test"],
        baseline_test_predictions,
        baseline_threshold,
        iou_threshold=0.50,
    )

    del baseline_validation_predictions
    del baseline_test_predictions

    log("\n========== FINE-TUNING ==========")

    (
        model,
        threshold,
        validation_metrics,
        best_epoch,
        history,
        resume_metadata,
    ) = train(
        model,
        examples["train"],
        examples["validation"],
        tokenizer,
    )

    log("\n========== FINAL INTERNAL TEST ==========")

    test_predictions = batch_predict(
        examples["test"],
        model,
        tokenizer,
    )

    test_metrics = shared.evaluate(
        examples["test"],
        test_predictions,
        threshold,
        iou_threshold=0.50,
    )

    exact_metrics = shared.evaluate(
        examples["test"],
        test_predictions,
        threshold,
        iou_threshold=1.0,
    )

    log("\n========== SAVING V2 CHECKPOINT ==========")

    new_checkpoint = dict(parent_metadata)

    new_checkpoint.update({
        "state_dict": cpu_state_dict(model),
        "selected_threshold": threshold,
        "experiment_scope": (
            "English-only BIPIA-derived BIO fine-tuning"
        ),
        "research_status": (
            "benchmark_constructed_training_pilot_not_human_adjudicated"
        ),
        "parent_checkpoint": str(PARENT_MODEL.relative_to(ROOT)),
        "parent_checkpoint_sha256": parent_sha256,
        "training_dataset": str(DATA_DIR.relative_to(ROOT)),
        "training_dataset_source_revision": audit["source_revision"],
        "training_method": (
            "V4 initialization followed by up to two epochs of "
            "memory-conscious BIO fine-tuning"
        ),
        "training_device": "mps",
        "training_dtype": "float32",
        "training_epochs": best_epoch,
        "training_microbatch_size": MICROBATCH_SIZE,
        "gradient_accumulation_steps": GRAD_ACCUMULATION_STEPS,
        "effective_batch_size": EFFECTIVE_BATCH_SIZE,
        "maximum_sequence_length": MAX_LENGTH,
        "gradient_checkpointing": True,
        "original_v4_checkpoint_modified": False,
        "resume_metadata": resume_metadata,
    })

    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(new_checkpoint, OUTPUT_MODEL)

    log("\n========== VERIFYING SAVED CHECKPOINT ==========")

    from polyshield.detection.bio_span_detector import (
        PolyShieldBIOSpanDetector,
    )

    detector = PolyShieldBIOSpanDetector(
        checkpoint_path=OUTPUT_MODEL,
        device="cpu",
        threshold=threshold,
        local_files_only=True,
    )

    smoke = detector.predict(
        records["test"][0]["text"],
        language="en",
    )

    report = {
        "experiment": "polyshield_bipia_bio_finetuned_v2",
        "status": "completed",
        "research_status": (
            "BIPIA_training_partition_benchmark_constructed_data_"
            "not_human_adjudicated"
        ),
        "language_scope": ["en"],
        "source": "Microsoft BIPIA official training partition",
        "source_revision": audit["source_revision"],
        "parent_checkpoint": str(PARENT_MODEL.relative_to(ROOT)),
        "parent_checkpoint_sha256": parent_sha256,
        "device": str(DEVICE),
        "dtype": "float32",
        "training_configuration": {
            "epochs_maximum": EPOCHS,
            "best_epoch": best_epoch,
            "microbatch_size": MICROBATCH_SIZE,
            "gradient_accumulation_steps": GRAD_ACCUMULATION_STEPS,
            "effective_batch_size": EFFECTIVE_BATCH_SIZE,
            "encoder_learning_rate": ENCODER_LR,
            "head_learning_rate": HEAD_LR,
            "weight_decay": WEIGHT_DECAY,
            "gradient_clip": GRADIENT_CLIP,
            "maximum_sequence_length": MAX_LENGTH,
            "length_aware_batching": True,
            "gradient_checkpointing": True,
            "seed": SEED,
            "class_weighting": (
                "normalized_square_root_inverse_frequency_capped_at_3"
            ),
            "label_smoothing": LABEL_SMOOTHING,
            "recovery_interval_optimizer_updates": RECOVERY_EVERY_UPDATES,
            "optimizer_state_saved_in_recovery": False,
            "optimizer_reinitialized_on_resume": (
                resume_metadata["optimizer_reinitialized_on_resume"]
            ),
        },
        "resume_metadata": resume_metadata,
        "dataset_audit": audit,
        "dataset_counts": {
            split: {
                "total": len(rows),
                "malicious": sum(
                    bool(shared.get_gold_spans(row)) for row in rows
                ),
                "benign": sum(
                    not shared.get_gold_spans(row) for row in rows
                ),
            }
            for split, rows in records.items()
        },
        "threshold_selection": "validation_only",
        "selected_threshold": threshold,
        "baseline_v4": {
            "original_threshold": parent_metadata.get(
                "selected_threshold"
            ),
            "validation_selected_threshold": baseline_threshold,
            "validation_metrics": baseline_validation_metrics,
            "internal_test_at_original_threshold": baseline_test_fixed,
            "internal_test_at_validation_selected_threshold": (
                baseline_test_calibrated
            ),
        },
        "fine_tuned_model": {
            "best_epoch": best_epoch,
            "validation_metrics": validation_metrics,
            "internal_test_metrics_iou_0_50": test_metrics,
            "internal_test_metrics_exact_match": exact_metrics,
            "epoch_history": history,
        },
        "checkpoint_load_test": {
            "passed": True,
            "architecture": detector.architecture,
            "threshold": detector.threshold,
            "smoke_test_document_label": smoke.document_label,
            "smoke_test_span_count": len(smoke.spans),
        },
        "model_path": str(OUTPUT_MODEL.relative_to(ROOT)),
        "recovery_checkpoint": str(RECOVERY_PATH.relative_to(ROOT)),
        "limitations": [
            "BIPIA attack examples are benchmark-constructed from official training attack templates.",
            "The character offsets are source-derived automatically, not human-adjudicated.",
            "The internal held-out test uses BIPIA training contexts and attack-template variants.",
            "This experiment does not establish generalization to real-world production incidents.",
            "External BIPIA test and InjecAgent data were not used for training or threshold selection.",
            "External transfer must be evaluated separately before making generalization claims.",
            "Recovery checkpoints preserve model weights and data position but do not preserve AdamW optimizer state.",
        ],
    }

    OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    log("\n========== EXPERIMENT COMPLETE ==========")
    log(f"New checkpoint: {OUTPUT_MODEL}")
    log(f"Report: {OUTPUT_REPORT}")
    log(f"Recovery checkpoint: {RECOVERY_PATH}")
    log(f"V4 threshold: {parent_metadata.get('selected_threshold')}")
    log(f"New threshold: {threshold}")
    log(
        "V4 internal test span F1 (calibrated): "
        f"{baseline_test_calibrated['span_f1']}"
    )
    log(f"Fine-tuned internal test span F1: {test_metrics['span_f1']}")
    log(f"Fine-tuned internal test span recall: {test_metrics['span_recall']}")
    log(
        "Fine-tuned internal test benign FPR: "
        f"{test_metrics['benign_document_false_positive_rate']}"
    )


if __name__ == "__main__":
    main()
