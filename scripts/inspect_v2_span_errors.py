import json
from pathlib import Path

from polyshield.detection.bio_span_detector import PolyShieldBIOSpanDetector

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

for record in records:
    if record["document_label"] != "malicious":
        continue

    text = record["text"]
    result = detector.predict(text, language="en")

    print("\n" + "=" * 75)
    print("ID:", record["example_id"])

    for gold in record.get("spans", []):
        gold_text = text[gold["start"]:gold["end"]]

        print("\nGOLD SPAN:")
        print(gold_text)

        overlaps = []
        for predicted in result.spans:
            start = max(gold["start"], predicted.start)
            end = min(gold["end"], predicted.end)

            if end > start:
                overlaps.append(predicted)

        if not overlaps:
            print("PREDICTED SPAN: NONE")
        else:
            for predicted in overlaps:
                print(
                    "\nPREDICTED SPAN "
                    f"(confidence={predicted.score:.4f}):"
                )
                print(text[predicted.start:predicted.end])

        for predicted in result.spans:
            if predicted not in overlaps:
                print("\nOTHER PREDICTED SPAN:")
                print(text[predicted.start:predicted.end])

