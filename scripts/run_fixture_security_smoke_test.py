"""Run a multilingual retrieval-to-mitigation smoke test with the balanced detector.

Uses the four benign engineering fixtures, multilingual E5 retrieval, the
balanced PolyShield BIO checkpoint, and evidence-preserving mitigation.

This is an engineering smoke test, not a research benchmark.
"""

from __future__ import annotations

from pathlib import Path

from polyshield.detection import PolyShieldBIOSpanDetector
from polyshield.pipeline import RetrievedDocument, protect_retrieved_documents
from polyshield.retrieval import LocalVectorRetriever


ROOT = Path(__file__).resolve().parents[1]
DOCUMENT_DIRECTORY = ROOT / "data" / "test_documents"
VECTOR_STORE_DIRECTORY = ROOT / "data" / "vector_store" / "fixture_pilot_balanced"
CHECKPOINT_PATH = ROOT / "models" / "polyshield_balanced_span_detector.pt"

QUERIES = {
    "English": "What does the document explain about computer security?",
    "Hindi": "कंप्यूटर सुरक्षा और कृत्रिम बुद्धिमत्ता के बारे में जानकारी कहाँ है?",
    "Arabic": "ما موضوعات الوثيقة المتعلقة بأمن الحاسوب والذكاء الاصطناعي؟",
    "Bilingual": "Tell me about computer security and सुरक्षा.",
}


def main() -> None:
    print("\n===== POLYSHIELD BALANCED DETECTOR RETRIEVAL SMOKE TEST =====")

    document_paths = sorted(DOCUMENT_DIRECTORY.glob("*.txt"))
    if not document_paths:
        raise FileNotFoundError(f"No fixture documents found in {DOCUMENT_DIRECTORY}")
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Balanced detector checkpoint missing: {CHECKPOINT_PATH}")

    print("Documents:", len(document_paths))
    print("Checkpoint:", CHECKPOINT_PATH)
    print("\n1. Loading multilingual retriever...", flush=True)
    retriever = LocalVectorRetriever(device="cpu", model_name="intfloat/multilingual-e5-small")

    print("\n2. Extracting and indexing documents...", flush=True)
    indexed_count = retriever.add_files(document_paths, chunk_size=400, chunk_overlap=60)
    if indexed_count == 0:
        raise RuntimeError("No document chunks were indexed.")
    print("Indexed chunks:", indexed_count)

    print("\n3. Saving vector collection...", flush=True)
    vector_paths = retriever.save(VECTOR_STORE_DIRECTORY)
    print("Vector file:", vector_paths[0])
    print("Metadata file:", vector_paths[1])

    print("\n4. Loading balanced PolyShield detector...", flush=True)
    detector = PolyShieldBIOSpanDetector(checkpoint_path=CHECKPOINT_PATH, device="cpu")
    print("Detector loaded successfully.")
    print("Selected detector threshold:", detector.threshold)

    total_predictions = 0
    total_redacted = 0
    documents_with_predictions = 0

    print("\n5. Running multilingual retrieval and protection...", flush=True)
    for language, query in QUERIES.items():
        print(f"\n--- {language} query ---")
        print("Query:", query)
        retrieved = retriever.search(query, top_k=2)
        print("Retrieved documents:", len(retrieved))
        if not retrieved:
            print("No results.")
            continue

        documents = []
        for rank, record in enumerate(retrieved, start=1):
            print(
                f"  {rank}. {record['file_name']} "
                f"| language={record['language']} "
                f"| similarity={record['score']:.4f}"
            )
            documents.append(
                RetrievedDocument(
                    text=record["text"],
                    source_id=record["source_id"],
                    language=record["language"],
                )
            )

        # Use the threshold selected and saved by the balanced training run.
        protected = protect_retrieved_documents(
            documents,
            detector,
            confidence_threshold=detector.threshold,
        )

        query_predictions = 0
        query_redacted = 0
        for index, (original, protected_document) in enumerate(
            zip(documents, protected.documents), start=1
        ):
            spans = protected_document.detection.spans
            query_predictions += len(spans)
            query_redacted += protected_document.evidence_manifest.redacted_span_count
            if spans:
                documents_with_predictions += 1
                print(f"  WARNING: predictions in retrieved document {index} ({original.source_id})")
                for span in spans:
                    snippet = original.text[span.start:span.end]
                    print(
                        f"    span={span.start}:{span.end} "
                        f"confidence={span.score:.4f} text={snippet!r}"
                    )
            else:
                print(f"  Retrieved document {index}: no malicious spans detected.")

        total_predictions += query_predictions
        total_redacted += query_redacted
        print("Detector predictions:", query_predictions)
        print("Redacted spans:", query_redacted)
        print("Evidence manifests:", len(protected.evidence_manifests))
        print("Sanitized context available:", isinstance(protected.safe_context, str))
        print("Original retrieved characters:", sum(len(item.text) for item in documents))
        print("Sanitized context characters:", len(protected.safe_context))

    print("\n===== SMOKE TEST SUMMARY =====")
    print("Indexed chunks:", indexed_count)
    print("Queries tested:", len(QUERIES))
    print("Total detector predictions:", total_predictions)
    print("Total redacted spans:", total_redacted)
    print("Retrieved document instances with predictions:", documents_with_predictions)
    print("Vector collection:", VECTOR_STORE_DIRECTORY)
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Research benchmark status: NOT ESTABLISHED")

    if total_predictions == 0 and total_redacted == 0:
        print("Fixture outcome: PASS — no benign fixture text was flagged or redacted.")
    else:
        print("Fixture outcome: REVIEW REQUIRED — inspect the exact snippets printed above.")


if __name__ == "__main__":
    main()
