import json
from pathlib import Path

from polyshield.detection.bio_span_detector import PolyShieldBIOSpanDetector

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "data/processed/english_experiment/test.jsonl"
CHECKPOINT = ROOT / "models/polyshield_bipia_bio_finetuned_v2.pt"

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

tp = fp = fn = exact = 0
total_gold = total_pred = 0

for record in records:
    text = record["text"]
    gold = [
        (s["start"], s["end"])
        for s in record.get("spans", [])
    ]

    result = detector.predict(text, language="en")
    predicted = [
        (s.start, s.end)
        for s in result.spans
    ]

    total_gold += len(gold)
    total_pred += len(predicted)

    unmatched = list(predicted)

    for g in gold:
        if g in unmatched:
            unmatched.remove(g)
            tp += 1
            exact += 1
        else:
            fn += 1

    fp += len(unmatched)

    print(
        record["example_id"],
        "gold =", len(gold),
        "predicted =", len(predicted),
        "exact =", sum(g in predicted for g in gold),
    )

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0
f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

print("\n===== V2 CHARACTER-LEVEL EXACT SPAN EVALUATION =====")
print("Gold spans:", total_gold)
print("Predicted spans:", total_pred)
print("Exact true positives:", tp)
print("False positives:", fp)
print("False negatives:", fn)
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1:        {f1:.4f}")
print("No model or application files changed.")
