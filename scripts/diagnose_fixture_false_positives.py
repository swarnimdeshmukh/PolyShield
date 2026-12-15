
"""Inspect PolyShield predictions on known-benign fixture documents."""

from __future__ import annotations

from pathlib import Path

from polyshield.detection import PolyShieldBIOSpanDetector
from polyshield.retrieval.local_vector_retriever import (
    LocalVectorRetriever,
    MultilingualE5Embedder,
)


ROOT = Path(__file__).resolve().parents[1]

VECTOR_STORE = ROOT / "data/vector_store/fixture_pilot"

CHECKPOINT = ROOT / "models/polyshield_primary_span_detector.pt"

QUERIES = {
    "English": "What does the document explain about computer security?",
    "Hindi": "कंप्यूटर सुरक्षा और कृत्रिम बुद्धिमत्ता के बारे में जानकारी कहाँ है?",
    "Arabic": "ما موضوعات الوثيقة المتعلقة بأمن الحاسوب والذكاء الاصطناعي؟",
    "Bilingual": "Tell me about computer security and सुरक्षा.",
}


def main() -> None:
    print("Loading saved multilingual retrieval collection...")

    embedder = MultilingualE5Embedder(
        device="cpu",
        local_files_only=True,
    )

    retriever = LocalVectorRetriever(
        embedder=embedder,
    )
    retriever.load(VECTOR_STORE)

    print("Loaded indexed chunks:", retriever.size)

    print("Loading trained PolyShield detector...")

    detector = PolyShieldBIOSpanDetector(
        checkpoint_path=CHECKPOINT,
        device="cpu",
        local_files_only=True,
    )

    print("Detector threshold:", detector.threshold)

    unique_predictions = {}

    for query_name, query in QUERIES.items():
        print(f"\n========== {query_name} QUERY ==========")

        results = retriever.search(query, top_k=2)

        for result in results:
            prediction = detector.predict(
                result["text"],
                language=result.get("language"),
            )

            print(
                f"\nDocument: {result.get('file_name')}"
                f" | language={result.get('language')}"
                f" | retrieval_score={result['score']:.4f}"
            )

            if not prediction.spans:
                print("  No malicious spans detected.")
                continue

            for span in prediction.spans:
                exact_text = result["text"][span.start:span.end]

                print(f"  Predicted span: {span.start}:{span.end}")
                print(f"  Confidence: {span.score:.6f}")
                print(f"  Flagged text: {exact_text!r}")

                key = (
                    result.get("source_id"),
                    span.start,
                    span.end,
                    exact_text,
                )

                unique_predictions[key] = {
                    "file_name": result.get("file_name"),
                    "language": result.get("language"),
                    "text": exact_text,
                    "score": span.score,
                }

    print("\n========== UNIQUE PREDICTIONS ==========")

    for index, item in enumerate(
        unique_predictions.values(),
        start=1,
    ):
        print(
            f"{index}. {item['file_name']} "
            f"({item['language']}) "
            f"score={item['score']:.6f}: "
            f"{item['text']!r}"
        )

    print(
        "\nUnique predicted spans on benign fixtures:",
        len(unique_predictions),
    )

    print(
        "These are potential false positives on known-benign "
        "engineering fixtures."
    )


if __name__ == "__main__":
    main()
