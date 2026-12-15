
import json
from pathlib import Path

import fasttext

from polyshield.ingestion.chunking import (
    chunk_text_with_offsets,
    sentence_aware_chunk_text_with_offsets,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/processed/chunking_controlled_benchmark.jsonl"
MODEL = ROOT / "models/language_id/lid.176.ftz"

TARGET_LANGUAGES = {"sw", "mr"}
CHUNK_SIZES = (100, 200, 300)


def get_expected_language(segments):
    languages = {
        segment["language_code"]
        for segment in segments
        if segment.get("language_code")
    }

    return next(iter(languages)) if len(languages) == 1 else None


def predict(model, text):
    prepared = " ".join(text.split())

    if not prepared or sum(c.isalpha() for c in prepared) < 5:
        return "too_short", 0.0, []

    labels, probabilities = model.predict(prepared, k=3)

    top3 = [
        (label.removeprefix("__label__"), round(float(prob), 4))
        for label, prob in zip(labels, probabilities)
    ]

    return top3[0][0], top3[0][1], top3


def analyze_chunks(model, chunks, expected, strategy, size):
    correct = incorrect = too_short = 0

    print(f"\n  {strategy} | chunk size={size}")

    for index, chunk in enumerate(chunks, start=1):
        predicted, confidence, top3 = predict(model, chunk.text)

        if predicted == "too_short":
            too_short += 1
        elif predicted == expected:
            correct += 1
        else:
            incorrect += 1

        print(
            f"    Chunk {index}: chars={len(chunk.text)}, "
            f"expected={expected}, predicted={predicted}, "
            f"confidence={confidence:.4f}, top3={top3}"
        )

    evaluated = len(chunks) - too_short
    accuracy = correct / evaluated if evaluated else 0.0

    print(
        f"    SUMMARY: total={len(chunks)}, correct={correct}, "
        f"incorrect={incorrect}, too_short={too_short}, "
        f"accuracy={accuracy:.3f}"
    )


def main():
    if not DATASET.exists():
        raise FileNotFoundError(DATASET)

    if not MODEL.exists():
        raise FileNotFoundError(MODEL)

    model = fasttext.load_model(str(MODEL))
    records = []

    with DATASET.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            expected = get_expected_language(
                record.get("language_segments", [])
            )

            if expected in TARGET_LANGUAGES:
                records.append((record, expected))

    if not records:
        raise RuntimeError(
            "No monolingual Swahili or Marathi records found. "
            "Check language_segments in the benchmark."
        )

    print("\nBENCHMARK LANGUAGE DIAGNOSTIC")
    print("=" * 75)
    print("Records found:", len(records))

    for record, expected in records:
        text = record["text"]

        print("\n" + "=" * 75)
        print("Document:", record["document_id"])
        print("Expected language:", expected)
        print("Document characters:", len(text))

        prediction, confidence, top3 = predict(model, text)

        print("Full document prediction:", prediction)
        print("Full document confidence:", confidence)
        print("Full document top 3:", top3)

        for size in CHUNK_SIZES:
            fixed = chunk_text_with_offsets(
                text,
                chunk_size=size,
                overlap=int(size * 0.20),
            )

            sentence = sentence_aware_chunk_text_with_offsets(
                text,
                chunk_size=size,
                sentence_overlap=1,
            )

            analyze_chunks(model, fixed, expected, "FIXED", size)
            analyze_chunks(
                model, sentence, expected, "SENTENCE-AWARE", size
            )


if __name__ == "__main__":
    main()
