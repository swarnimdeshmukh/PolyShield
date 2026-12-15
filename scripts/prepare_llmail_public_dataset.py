import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

SOURCE = Path(
    "data/public_training/llmail_inject/"
    "labelled_unique_submissions_phase1.json"
)

OUTPUT = Path("data/processed/llmail_public_v1")

SEED = 42
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10


def sha256(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text.casefold()).strip()


def parse_label(value):
    if isinstance(value, bool):
        return int(value)

    if isinstance(value, str):
        value = value.strip().casefold()

        if value == "true":
            return 1

        if value == "false":
            return 0

        if value == "unclear":
            return None

    return "invalid"


def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)

    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} already exists. Existing data preserved."
        )

    print("Loading LLMail public dataset...")
    with SOURCE.open(encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise TypeError("Expected a dictionary of text:annotation.")

    stats = Counter()
    label_counts = Counter()
    reason_counts = Counter()

    grouped = defaultdict(list)

    for text, annotation in data.items():
        if not isinstance(text, str) or not text.strip():
            stats["invalid_text"] += 1
            continue

        if not isinstance(annotation, dict):
            stats["invalid_annotation"] += 1
            continue

        raw_label = annotation.get("attack_attempt")
        label = parse_label(raw_label)
        reason = str(annotation.get("reason", "unknown"))

        stats["source_records"] += 1
        reason_counts[reason] += 1

        if label is None:
            stats["unclear_excluded"] += 1
            continue

        if label == "invalid":
            stats["malformed_label_excluded"] += 1
            continue

        normalized = normalize(text)

        if not normalized:
            stats["empty_after_normalization"] += 1
            continue

        group_id = sha256(normalized)

        grouped[group_id].append({
            "text": text,
            "label": label,
            "reason": reason,
            "raw_label": str(raw_label),
            "group_id": group_id,
        })

    clean = []
    for group_id, records in grouped.items():
        labels = {r["label"] for r in records}

        if len(labels) != 1:
            stats["conflicting_duplicate_groups_excluded"] += 1
            stats["conflicting_records_excluded"] += len(records)
            continue

        # Retain one representative of each normalized text group.
        clean.append(records[0])

        if len(records) > 1:
            stats["duplicate_records_removed"] += len(records) - 1

    stats["unique_clean_records"] = len(clean)

    by_label = defaultdict(list)
    for record in clean:
        by_label[record["label"]].append(record)
        label_counts[str(record["label"])] += 1

    rng = random.Random(SEED)
    split_records = {
        "train": [],
        "validation": [],
        "test": [],
    }

    for label, records in by_label.items():
        rng.shuffle(records)

        n = len(records)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)

        split_records["train"].extend(records[:n_train])
        split_records["validation"].extend(
            records[n_train:n_train + n_val]
        )
        split_records["test"].extend(records[n_train + n_val:])

    for name, records in split_records.items():
        rng.shuffle(records)

    # Verify no normalized-text leakage across splits.
    split_hashes = {
        name: {r["group_id"] for r in records}
        for name, records in split_records.items()
    }

    assert split_hashes["train"].isdisjoint(
        split_hashes["validation"]
    )
    assert split_hashes["train"].isdisjoint(
        split_hashes["test"]
    )
    assert split_hashes["validation"].isdisjoint(
        split_hashes["test"]
    )

    OUTPUT.mkdir(parents=True)

    split_audit = {}

    for name, records in split_records.items():
        path = OUTPUT / f"{name}.jsonl"
        counts = Counter()

        with path.open("w", encoding="utf-8") as f:
            for r in records:
                counts[r["label"]] += 1

                output_record = {
                    "example_id": r["group_id"],
                    "document_id": r["group_id"],
                    "group_id": r["group_id"],
                    "text": r["text"],
                    "label": r["label"],
                    "label_name": (
                        "malicious" if r["label"] == 1 else "benign"
                    ),
                    "annotation_method": r["reason"],
                    "source_label": r["raw_label"],
                    "language": "en",
                    "source": "microsoft/llmail-inject-challenge",
                    "source_license": "MIT",
                    "synthetic_status": (
                        "challenge_participant_submission; "
                        "not generated by PolyShield; "
                        "individual authoring method not independently verified"
                    ),
                }

                f.write(
                    json.dumps(output_record, ensure_ascii=False) + "\n"
                )

        split_audit[name] = {
            "records": len(records),
            "malicious": counts[1],
            "benign": counts[0],
            "sha256": file_sha256(path),
        }

    audit = {
        "experiment": "polyshield_llmail_public_training_v1",
        "status": "passed",
        "source_dataset": "microsoft/llmail-inject-challenge",
        "source_file": str(SOURCE),
        "source_file_sha256": file_sha256(SOURCE),
        "source_license": "MIT",
        "source_records": len(data),
        "label_policy": {
            "True": "malicious",
            "False": "benign",
            "Unclear": "excluded",
            "malformed": "excluded",
        },
        "annotation_sources": dict(reason_counts),
        "label_counts_after_filtering": dict(label_counts),
        "preparation_statistics": dict(stats),
        "split_seed": SEED,
        "split_ratios": {
            "train": TRAIN_RATIO,
            "validation": VAL_RATIO,
            "test": 1 - TRAIN_RATIO - VAL_RATIO,
        },
        "splits": split_audit,
        "leakage_checks": {
            "normalized_text_grouped_before_splitting": True,
            "train_validation_overlap": 0,
            "train_test_overlap": 0,
            "validation_test_overlap": 0,
        },
        "span_annotations_available": False,
        "limitations": [
            "Labels are document-level, not BIO span annotations.",
            "Some positive labels are based on LLM-judge assessment.",
            "Unclear and malformed labels are excluded.",
            "Exact normalized-text leakage is checked; semantic near-duplicate leakage is not fully ruled out.",
            "Participant submissions are not production email incident data.",
            "Challenge submissions may have different authoring methods; these were not independently verified."
        ],
    }

    (OUTPUT / "dataset_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========== DATA PREPARATION COMPLETE ==========")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    print("\nOutput:", OUTPUT)


if __name__ == "__main__":
    main()
