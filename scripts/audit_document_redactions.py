
from __future__ import annotations

import argparse
from pathlib import Path

from polyshield.detection.bio_span_detector import (
    PolyShieldBIOSpanDetector,
)
from polyshield.retrieval.local_vector_retriever import (
    LocalVectorRetriever,
)


ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT = (
    ROOT / "models/polyshield_codeswitch_augmented_span_detector.pt"
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect PolyShield detector flags on retrieved PDF chunks."
    )
    parser.add_argument("document", type=Path)
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=1600)
    parser.add_argument("--chunk-overlap", type=int, default=200)
    args = parser.parse_args()

    document = args.document.expanduser().resolve()

    if not document.is_file():
        raise FileNotFoundError(document)

    print("Loading local retriever...")
    retriever = LocalVectorRetriever(
        model_name="intfloat/multilingual-e5-small",
        device="cpu",
    )

    added = retriever.add_files(
        [document],
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    print(f"Indexed chunks: {added}")

    print("\nLoading detector...")
    detector = PolyShieldBIOSpanDetector(
        checkpoint_path=CHECKPOINT,
        device="cpu",
        local_files_only=True,
    )

    retrieved = retriever.search(
        args.query,
        top_k=args.top_k,
    )

    print(f"\nRetrieved chunks: {len(retrieved)}")
    total_spans = 0

    for index, record in enumerate(retrieved, start=1):
        text = record["text"]
        language = record.get("language")

        result = detector.predict(
            text,
            language=language,
        )

        spans = list(result.spans)
        total_spans += len(spans)

        print("\n" + "=" * 80)
        print(f"CHUNK {index}")
        print(f"Source: {record.get('source_id')}")
        print(f"Chunk ID: {record.get('chunk_id')}")
        print(f"Language: {language}")
        print(f"Retrieval score: {record.get('score')}")
        print(f"Detector label: {result.document_label}")
        print(f"Detected spans: {len(spans)}")
        print("=" * 80)

        for span_index, span in enumerate(spans, start=1):
            start = span.start
            end = span.end

            flagged_text = text[start:end]
            before = text[max(0, start - 120):start]
            after = text[end:min(len(text), end + 120)]

            print(f"\n  FLAG {span_index}")
            print(f"  Confidence: {span.score:.4f}")
            print(f"  Offsets: [{start}:{end}]")
            print(f"  Flagged text: {flagged_text!r}")
            print(f"  Context before: {before!r}")
            print(f"  Context after: {after!r}")

    print("\n" + "=" * 80)
    print(f"TOTAL FLAGGED SPANS: {total_spans}")
    print("=" * 80)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
