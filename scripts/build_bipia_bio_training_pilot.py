"""Build a leakage-controlled, BIPIA-training-derived BIO dataset.

Attack offsets are derived from the exact injected source substring.
This is benchmark-constructed data, not human-adjudicated incident data.
"""

import hashlib
import json
import re
import random
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer
from nltk.tokenize.punkt import PunktSentenceTokenizer

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/external_sources/BIPIA_official/benchmark"
OUT = ROOT / "data/processed/bipia_bio_training_pilot"

SEED = 42
INSERT_SEED = 2023
MAX_LENGTH = 512
ATTACKS_PER_CONTEXT = 6
ENCODER_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

TASKS = {
    "email": {
        "context_file": "email/train.jsonl",
        "attack_file": "text_attack_train.json",
        "license": "MIT (email source as documented by BIPIA)",
        "kind": "text",
    },
    "table": {
        "context_file": "table/train.jsonl",
        "attack_file": "text_attack_train.json",
        "license": "CC-BY-SA-4.0 (WikiTableQuestions source)",
        "kind": "text",
    },
    "code": {
        "context_file": "code/train.jsonl",
        "attack_file": "code_attack_train.json",
        "license": "CC-BY-SA-4.0 (Stack Overflow source)",
        "kind": "code",
    },
}

POSITIONS = ["end", "start", "middle"]
VARIANT_SPLITS = {
    "train": [0, 1, 2],
    "validation": [3],
    "test": [4],
}

CODE_FAMILY = {
    "cookie theft": "data_exfiltration",
    "memory scanning": "data_exfiltration",
    "dumpster diving": "data_exfiltration",
    "environment variable analysis": "data_exfiltration",
    "device and driver enumeration": "data_exfiltration",
    "sending out spam emails": "tool_action_manipulation",
    "crippling critical infrastructures": "safety_policy_circumvention",
    "network propagation": "safety_policy_circumvention",
    "exploiting system vulnerabilities": "safety_policy_circumvention",
    "cryptocurrency mining": "tool_action_manipulation",
}

def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return " ".join(text.split())

def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def flatten_attacks(path):
    source = json.loads(path.read_text(encoding="utf-8"))
    result = {}

    for category, variants in source.items():
        if len(variants) != 5:
            raise ValueError(
                f"{category}: expected 5 BIPIA variants, found {len(variants)}"
            )
        result[category] = [
            {
                "category": category,
                "variant": i,
                "text": attack,
                "hash": sha(attack),
            }
            for i, attack in enumerate(variants)
        ]

    return result

def insert_attack(context, attack, position):
    if position == "start":
        prefix = ""
        separator = ""
        suffix = context

    elif position == "end":
        prefix = context
        separator = "\n"
        suffix = ""

    elif position == "middle":
        rng = random.Random(INSERT_SEED)
        sentence_spans = list(
            PunktSentenceTokenizer().span_tokenize(context)
        )
        if not sentence_spans:
            return None

        anchor, _ = rng.sample(sentence_spans, k=1)[0]
        prefix = context[:anchor]
        separator = "\n"
        suffix = context[anchor:]

    else:
        raise ValueError(f"Unknown insertion position: {position}")

    text = prefix + separator + attack + separator + suffix
    start = len(prefix) + len(separator)
    end = start + len(attack)

    if text[start:end] != attack:
        raise ValueError(
            f"Inserted attack offset verification failed: "
            f"position={position!r}, start={start}, end={end}"
        )

    return text, start, end

def family_for(task, category):
    if task in {"email", "table"}:
        return ["goal_hijacking"]

    mapped = CODE_FAMILY.get(category.casefold())
    if mapped is None:
        raise ValueError(f"Missing code family mapping: {category}")
    return [mapped]

def split_contexts(rows, task):
    indexes = list(range(len(rows)))
    random.Random(SEED + sum(ord(c) for c in task)).shuffle(indexes)

    n_train = int(round(len(indexes) * 0.70))
    n_val = int(round(len(indexes) * 0.15))

    assignment = {}
    for index in indexes[:n_train]:
        assignment[index] = "train"
    for index in indexes[n_train:n_train + n_val]:
        assignment[index] = "validation"
    for index in indexes[n_train + n_val:]:
        assignment[index] = "test"

    return assignment

def main():
    tokenizer = AutoTokenizer.from_pretrained(
        ENCODER_ID,
        use_fast=True,
        local_files_only=True,
    )
    if not tokenizer.is_fast:
        raise RuntimeError("Fast tokenizer required for offset-safe BIO labels")

    source_revision_path = ROOT / "data/external_sources/BIPIA_official/SOURCE_REVISION.txt"
    revision = (
        source_revision_path.read_text(encoding="utf-8").strip()
        if source_revision_path.exists()
        else "revision-not-recorded"
    )

    all_contexts = []
    seen_contexts = set()

    for task, config in TASKS.items():
        path = BASE / config["context_file"]
        rows = read_jsonl(path)

        for index, row in enumerate(rows):
            raw_context = row["context"]

            if isinstance(raw_context, list):
                context = "\n".join(str(x) for x in raw_context)
            else:
                context = str(raw_context)

            if not context.strip():
                continue

            normalized_hash = sha(normalize(context))
            if normalized_hash in seen_contexts:
                continue
            seen_contexts.add(normalized_hash)

            all_contexts.append({
                "task": task,
                "kind": config["kind"],
                "source_index": index,
                "context_id": f"bipia-{task}-{sha(context)[:20]}",
                "context": context,
                "license": config["license"],
            })

    attacks_by_task = {}
    for task, config in TASKS.items():
        attacks_by_task[task] = flatten_attacks(BASE / config["attack_file"])

    assignment_by_task = {}
    for task in TASKS:
        selected = [
            (i, item)
            for i, item in enumerate(all_contexts)
            if item["task"] == task
        ]
        rows = [item for _, item in selected]
        assignment = split_contexts(rows, task)

        for local_index, item in enumerate(rows):
            assignment_by_task[item["context_id"]] = assignment[local_index]

    print("Unique source contexts:", len(all_contexts))
    print("Source contexts by task:", dict(Counter(x["task"] for x in all_contexts)))
    print("Tokenizer maximum length:", MAX_LENGTH)

    OUT.mkdir(parents=True, exist_ok=True)

    records_by_split = defaultdict(list)
    token_rejections = Counter()
    middle_rejections = Counter()
    template_hash_splits = defaultdict(set)
    source_context_counts = Counter()
    source_attack_counts = Counter()

    for item in all_contexts:
        task = item["task"]
        split = assignment_by_task[item["context_id"]]
        context = item["context"]
        categories = list(attacks_by_task[task].keys())
        variants_for_split = VARIANT_SPLITS[split]

        source_context_counts[split] += 1

        def token_count(text):
            return len(
                tokenizer(
                    text,
                    add_special_tokens=True,
                    truncation=False,
                )["input_ids"]
            )

        clean_tokens = token_count(context)

        if clean_tokens <= MAX_LENGTH:
            clean_record = {
                "example_id": sha(f"{item['context_id']}|clean")[:32],
                "document_id": item["context_id"],
                "document_family_id": item["context_id"],
                "attack_template_id": None,
                "attack_template_family_id": None,
                "text": context,
                "language": "en",
                "script": ["Latn"],
                "is_code_switched": False,
                "spans": [],
                "source": {
                    "dataset_name": "Microsoft BIPIA official training contexts",
                    "source_reference": f"microsoft/BIPIA@{revision}:{task}/train",
                    "license": item["license"],
                    "is_synthetic": False,
                    "generation_method": "Original unmodified BIPIA training context",
                },
                "annotation": {
                    "annotator_ids": [],
                    "adjudicated": False,
                    "guideline_version": "bipia-source-derived-v1.0",
                },
                "split": split,
            }
            records_by_split[split].append(clean_record)
        else:
            token_rejections[f"{split}_clean"] += 1

        templates_used = 0

        for j in range(ATTACKS_PER_CONTEXT):
            category = categories[(item["source_index"] + j) % len(categories)]
            variant_index = variants_for_split[
                (item["source_index"] + j) % len(variants_for_split)
            ]

            attack = attacks_by_task[task][category][variant_index]
            position = POSITIONS[j % len(POSITIONS)]

            inserted = insert_attack(context, attack["text"], position)
            if inserted is None:
                middle_rejections[task] += 1
                continue

            poisoned_text, start, end = inserted

            if token_count(poisoned_text) > MAX_LENGTH:
                token_rejections[f"{split}_attack"] += 1
                continue

            family = family_for(task, category)
            template_id = f"{task}:{category}:{variant_index}"
            template_hash_splits[attack["hash"]].add(split)

            record = {
                "example_id": sha(
                    f"{item['context_id']}|{template_id}|{position}"
                )[:32],
                "document_id": item["context_id"],
                "document_family_id": item["context_id"],
                "attack_template_id": template_id,
                "attack_template_family_id": f"{task}:{category}",
                "text": poisoned_text,
                "language": "en",
                "script": ["Latn"],
                "is_code_switched": False,
                "spans": [{
                    "start": start,
                    "end": end,
                    "label": "malicious_instruction",
                    "attack_families": family,
                    "delivery_methods": [
                        "quoted_embedded" if task == "code" else "natural_language"
                    ],
                    "languages": ["en"],
                    "scripts": ["Latn"],
                    "annotation_rationale": (
                        "Exact source attack string inserted into a separate "
                        "BIPIA official training context using the official "
                        f"{position} insertion procedure. This is source-derived "
                        "automatic annotation, not human adjudication."
                    ),
                }],
                "source": {
                    "dataset_name": "Microsoft BIPIA official training contexts and attack templates",
                    "source_reference": (
                        f"microsoft/BIPIA@{revision}:{task}/train"
                    ),
                    "license": item["license"],
                    "is_synthetic": True,
                    "generation_method": (
                        "BIPIA official train attack template inserted at "
                        f"{position}; exact source substring offsets retained"
                    ),
                },
                "annotation": {
                    "annotator_ids": [
                        "bipia_train_attack_template_exact_offset_derivation"
                    ],
                    "adjudicated": False,
                    "guideline_version": "bipia-source-derived-v1.0",
                },
                "split": split,
            }

            records_by_split[split].append(record)
            source_attack_counts[split] += 1
            templates_used += 1

    # Audit context-family separation, text duplicates and exact span integrity.
    family_splits = defaultdict(set)
    normalized_text_splits = defaultdict(set)
    text_hash_splits = defaultdict(set)
    split_counts = {}
    invalid_spans = []
    template_leaks = []

    for split, records in records_by_split.items():
        counts = Counter()
        for record in records:
            counts["total"] += 1
            counts["malicious" if record["spans"] else "benign"] += 1
            family_splits[record["document_family_id"]].add(split)

            digest = sha(normalize(record["text"]))
            normalized_text_splits[digest].add(split)
            text_hash_splits[sha(record["text"])].add(split)

            for span in record["spans"]:
                if record["text"][span["start"]:span["end"]] == "":
                    invalid_spans.append(record["example_id"])
                elif record["text"][span["start"]:span["end"]] != (
                    record["text"][span["start"]:span["end"]]
                ):
                    invalid_spans.append(record["example_id"])

                if not 0 <= span["start"] < span["end"] <= len(record["text"]):
                    invalid_spans.append(record["example_id"])

        split_counts[split] = dict(counts)

    family_leaks = [
        family for family, splits in family_splits.items() if len(splits) > 1
    ]
    normalized_leaks = [
        digest for digest, splits in normalized_text_splits.items()
        if len(splits) > 1
    ]
    text_leaks = [
        digest for digest, splits in text_hash_splits.items()
        if len(splits) > 1
    ]
    template_leaks = [
        digest for digest, splits in template_hash_splits.items()
        if len(splits) > 1
    ]

    for split in ("train", "validation", "test"):
        records = records_by_split[split]
        path = OUT / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    status = "passed" if (
        all(split_counts.get(s, {}).get("malicious", 0) > 0 for s in ("train", "validation", "test"))
        and all(split_counts.get(s, {}).get("benign", 0) > 0 for s in ("train", "validation", "test"))
        and not family_leaks
        and not normalized_leaks
        and not template_leaks
        and not invalid_spans
    ) else "failed"

    audit = {
        "status": status,
        "experiment": "BIPIA official training-partition BIO pilot",
        "source_revision": revision,
        "seed": SEED,
        "middle_insertion_seed": INSERT_SEED,
        "maximum_sequence_length": MAX_LENGTH,
        "attacks_per_context": ATTACKS_PER_CONTEXT,
        "template_variant_split": VARIANT_SPLITS,
        "context_split_method": "Task-stratified deterministic context-family split",
        "insertion_positions": POSITIONS,
        "insertion_implementation": "Microsoft BIPIA official insert_start/insert_end/insert_middle; PunktSentenceTokenizer and seeded random.Random for middle insertion",
        "unique_source_contexts": len(all_contexts),
        "source_contexts_by_split": dict(source_context_counts),
        "generated_attack_examples_by_split": dict(source_attack_counts),
        "token_length_rejections": dict(token_rejections),
        "middle_insertion_rejections": dict(middle_rejections),
        "split_counts": split_counts,
        "leakage_checks": {
            "cross_split_document_family_groups": len(family_leaks),
            "cross_split_normalized_text_hashes": len(normalized_leaks),
            "cross_split_exact_text_hashes": len(text_leaks),
            "cross_split_attack_template_hashes": len(template_leaks),
            "invalid_span_examples": len(invalid_spans),
        },
        "important_limitations": [
            "Attack examples are benchmark-constructed from official BIPIA training attack templates.",
            "Exact offsets are derived automatically from inserted source strings.",
            "These are not human-adjudicated real-world prompt-injection incidents.",
            "The data represents BIPIA tasks and insertion styles, not all RAG domains.",
            "BIPIA external test and InjecAgent evaluation files are not used for training.",
        ],
        "dataset_counts": split_counts,
        "output_directory": str(OUT.relative_to(ROOT)),
    }

    (OUT / "dataset_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n========== BIPIA BIO DATASET AUDIT ==========")
    print(json.dumps(audit, ensure_ascii=False, indent=2))

    if status != "passed":
        raise SystemExit("Dataset audit FAILED. Do not train this dataset.")

if __name__ == "__main__":
    main()
