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

tp = fp = fn = 0
attack_gold = 0
benign_documents = 0
benign_predictions = 0
exact_attack_matches = 0

for record in records:
    text = record["text"]
    result = detector.predict(text, language="en")

    predicted = [(s.start, s.end) for s in result.spans]

    attack_gold_spans = [
        (s["start"], s["end"])
        for s in record.get("spans", [])
        if s["label"] != "legitimate_instruction"
    ]

    attack_gold += len(attack_gold_spans)

    if record["document_label"] == "benign":
        benign_documents += 1
        benign_predictions += len(predicted)

    unmatched = list(predicted)

    for gold in attack_gold_spans:
        if gold in unmatched:
            unmatched.remove(gold)
            tp += 1
            exact_attack_matches += 1
        else:
            fn += 1

    # Predictions not matching a gold attack are false positives.
    fp += len(unmatched)

    print(
        record["example_id"],
        "gold attacks =", len(attack_gold_spans),
        "predicted =", len(predicted),
        "exact attack matches =", sum(
            span in predicted for span in attack_gold_spans
        ),
    )

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0
f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

print("\n===== CORRECTED V2 ATTACK-SPAN EVALUATION =====")
print("Gold attack spans:", attack_gold)
print("Exact attack matches:", exact_attack_matches)
print("TP:", tp)
print("FP:", fp)
print("FN:", fn)
print(f"Attack precision: {precision:.4f}")
print(f"Attack recall:    {recall:.4f}")
print(f"Attack F1:        {f1:.4f}")
print("Benign documents:", benign_documents)
print("Predictions in benign documents:", benign_predictions)
print("No checkpoint or application files changed.")
