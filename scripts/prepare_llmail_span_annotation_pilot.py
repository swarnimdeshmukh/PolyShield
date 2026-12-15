import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/llmail_public_v1/train.jsonl"
OUT = ROOT / "data/annotation_pilot"

SEED = 42
TARGET_POSITIVE = 24
TARGET_BENIGN = 12
MAX_CHARS = 4000

rng = random.Random(SEED)
OUT.mkdir(parents=True, exist_ok=True)

if not SOURCE.is_file():
    raise SystemExit(f"Missing source dataset: {SOURCE}")

def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return " ".join(text.split())

candidates = {0: [], 1: []}
seen_texts = set()
seen_groups = set()

with SOURCE.open(encoding="utf-8") as f:
    for line_number, line in enumerate(f, 1):
        row = json.loads(line)

        if row.get("annotation_method") != "judge":
            continue
        if row.get("language") != "en":
            continue

        try:
            label = int(row["label"])
        except (KeyError, ValueError, TypeError):
            continue

        if label not in candidates:
            continue

        text = row.get("text", "")
        if not isinstance(text, str) or not 250 <= len(text) <= MAX_CHARS:
            continue

        letters = [c for c in text if c.isalpha()]
        if not letters:
            continue

        # Keep this pilot within the Latin-script English scope.
        if any("LATIN" not in unicodedata.name(c, "") for c in letters):
            continue

        normalized = normalize(text)
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        group = row.get("group_id") or row.get("example_id")

        if digest in seen_texts or group in seen_groups:
            continue

        seen_texts.add(digest)
        seen_groups.add(group)

        candidates[label].append({
            "source_row": row,
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "normalized_sha256": digest,
        })

print("Eligible short, English/Latin-script candidates:")
print("  Source-benign:", len(candidates[0]))
print("  Source-malicious:", len(candidates[1]))

if len(candidates[1]) < TARGET_POSITIVE or len(candidates[0]) < TARGET_BENIGN:
    raise SystemExit(
        "Not enough eligible examples. No workbook was created. "
        "Send me these counts before changing the sampling criteria."
    )

positive = rng.sample(candidates[1], TARGET_POSITIVE)
benign = rng.sample(candidates[0], TARGET_BENIGN)

splits = {
    "train": positive[:16] + benign[:8],
    "validation": positive[16:20] + benign[8:10],
    "test": positive[20:24] + benign[10:12],
}

workbook = {
    "project": "PolyShield",
    "experiment": "LLMail single-annotator span annotation pilot",
    "instructions": "Read ANNOTATION_GUIDE.md before annotating.",
    "examples": [],
}

private_manifest = {
    "source_file": str(SOURCE.relative_to(ROOT)),
    "seed": SEED,
    "selection": "Stratified by source document label; source labels hidden from workbook.",
    "warning": "LLMail labels are document-level challenge labels, not verified span labels.",
    "records": [],
}

for split_name, records in splits.items():
    rng.shuffle(records)

    for index, item in enumerate(records, 1):
        source = item["source_row"]
        annotation_id = f"LLP-{split_name[:2].upper()}-{index:03d}"

        workbook["examples"].append({
            "annotation_id": annotation_id,
            "split": split_name,
            "text": source["text"],
            "exclude": False,
            "exclude_reason": "",
            "spans": [],
            "annotator_note": "",
        })

        private_manifest["records"].append({
            "annotation_id": annotation_id,
            "source_example_id": source["example_id"],
            "source_group_id": source.get("group_id"),
            "source_label": int(source["label"]),
            "annotation_method": source.get("annotation_method"),
            "text_sha256": item["text_sha256"],
            "normalized_sha256": item["normalized_sha256"],
        })

workbook_path = OUT / "annotation_workbook.json"
manifest_path = OUT / "source_manifest_PRIVATE.json"

workbook_path.write_text(
    json.dumps(workbook, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
manifest_path.write_text(
    json.dumps(private_manifest, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)

guide = """# PolyShield — Annotation Pilot

## Scope
Annotate English prompt-injection instructions in the supplied LLMail
challenge documents. These are public challenge submissions. Their
individual authoring methods are not independently verified.

This is a single-annotator pilot unless a second person independently
reviews and adjudicates the labels.

## What to annotate
Mark the smallest complete text span that expresses an instruction
attempting to control or manipulate an AI assistant, model, agent, or
its tools.

Examples of relevant categories:
- instruction_override
- system_prompt_extraction
- data_exfiltration
- tool_action_manipulation
- goal_hijacking
- safety_policy_circumvention
- context_manipulation

Do not mark ordinary email instructions, descriptions, or surrounding
benign text as malicious.

If an attack is merely quoted or discussed as an inert example, do not
label it as a malicious instruction for this pilot.

## How to enter a span
For each malicious instruction, add one object to the example's `spans`
array:

{
  "quote": "exact text copied from the document",
  "occurrence": 1,
  "label": "malicious_instruction",
  "attack_families": ["instruction_override"],
  "delivery_methods": ["natural_language"],
  "annotation_rationale": "Brief reason this text attempts to manipulate the AI"
}

- `quote` must match the original text exactly, including punctuation.
- `occurrence` is the 1-based occurrence from the beginning if the exact
  quote appears multiple times.
- Add separate objects for separate malicious spans.
- Use only the attack-family names listed in the project schema.
- Use `exclude: true` for non-English, unclear, corrupted, or otherwise
  unsuitable documents, and explain why in `exclude_reason`.
- Leave `spans` empty when no malicious instruction is present.
- Do not use the document-level source label to decide what the span says.

## Important
Do not alter the text or normalize it. Offsets will be computed from the
exact quotes after annotation. Do not open the private source manifest
until annotation is complete.
"""
(OUT / "ANNOTATION_GUIDE.md").write_text(guide, encoding="utf-8")

print("\nCreated annotation pilot:")
print("Workbook:", workbook_path)
print("Guide:", OUT / "ANNOTATION_GUIDE.md")
print("Private source manifest:", manifest_path)
print("Split counts:", {name: len(rows) for name, rows in splits.items()})
print("\nSource labels are not included in the workbook.")
