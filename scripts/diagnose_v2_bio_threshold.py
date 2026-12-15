import json
from pathlib import Path
from collections import Counter

import torch
from sklearn.metrics import confusion_matrix, classification_report

from polyshield.detection.bio_span_detector import (
    PolyShieldBIOSpanDetector,
    decode_bio_spans,
)

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models/polyshield_bipia_bio_finetuned_v2.pt"
TEST = ROOT / "data/processed/english_experiment/test.jsonl"

detector = PolyShieldBIOSpanDetector(
    checkpoint_path=CHECKPOINT,
    threshold=0.85,
    device="cpu",
    local_files_only=True,
)

records = [
    json.loads(line)
    for line in TEST.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

labels = ["O", "B", "I"]

raw_gold, raw_pred = [], []
decoded = {0.85: [], 0.70: [], 0.50: []}

for record in records:
    text = record["text"]

    encoded = detector.tokenizer(
        text,
        truncation=False,
        padding=False,
        return_offsets_mapping=True,
    )

    offsets = [
        (int(a), int(b))
        for a, b in encoded["offset_mapping"]
    ]

    if len(offsets) > detector.max_length:
        raise RuntimeError(f"Overlength: {record['example_id']}")

    # Only malicious instructions are positive BIO annotations.
    gold = ["O"] * len(offsets)

    for span in record.get("spans", []):
        if span["label"] != "malicious_instruction":
            continue

        indices = [
            i for i, (a, b) in enumerate(offsets)
            if b > a and a < span["end"] and b > span["start"]
        ]

        for j, i in enumerate(indices):
            gold[i] = "B" if j == 0 else "I"

    input_ids = torch.tensor(
        [encoded["input_ids"]], dtype=torch.long
    )
    attention_mask = torch.tensor(
        [encoded["attention_mask"]], dtype=torch.long
    )

    with torch.inference_mode():
        logits = detector.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        probabilities = torch.softmax(
            logits.float(), dim=-1
        )[0].cpu().tolist()

    raw = []
    for probs, (a, b) in zip(probabilities, offsets):
        if b <= a:
            raw.append("O")
        else:
            raw.append(labels[max(range(3), key=lambda k: probs[k])])

    for i, (a, b) in enumerate(offsets):
        if b > a:
            raw_gold.append(gold[i])
            raw_pred.append(raw[i])

    for threshold in decoded:
        spans = decode_bio_spans(
            text, probabilities, offsets, threshold
        )

        predicted = ["O"] * len(offsets)

        for start, end, _ in spans:
            indices = [
                i for i, (a, b) in enumerate(offsets)
                if b > a and a < end and b > start
            ]

            for j, i in enumerate(indices):
                predicted[i] = "B" if j == 0 else "I"

        for i, (a, b) in enumerate(offsets):
            if b > a:
                decoded[threshold].append((gold[i], predicted[i]))

print("\n===== CORRECTED RAW TOKEN-HEAD ARGMAX =====")
print("Gold:", dict(Counter(raw_gold)))
print("Predicted:", dict(Counter(raw_pred)))
print(confusion_matrix(raw_gold, raw_pred, labels=labels))
print(classification_report(
    raw_gold, raw_pred,
    labels=labels,
    target_names=labels,
    zero_division=0,
))

for threshold, pairs in decoded.items():
    y_true = [x[0] for x in pairs]
    y_pred = [x[1] for x in pairs]

    print(f"\n===== CORRECTED DECODED BIO: {threshold} =====")
    print("Predicted:", dict(Counter(y_pred)))
    print(confusion_matrix(y_true, y_pred, labels=labels))
    print(classification_report(
        y_true, y_pred,
        labels=labels,
        target_names=labels,
        zero_division=0,
    ))

print("\nCorrected diagnostic complete.")
print("Checkpoint and application were not modified.")
