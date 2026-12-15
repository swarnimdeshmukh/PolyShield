
"""Test the real English PolyShield detector in the secure RAG pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from polyshield.detection.bio_span_detector import PolyShieldBIOSpanDetector
from polyshield.pipeline import run_secure_rag


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/processed/english_experiment/test.jsonl"
CHECKPOINT = ROOT / "models/polyshield_english_bio_detector.pt"

OUTPUT_PATH = (
    ROOT
    / "results/evaluation/english_only/end_to_end_smoke_report.json"
)


class FixtureRetriever:
    """Controlled retriever for a reproducible integration test."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records
        self.calls: list[dict[str, Any]] = []

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        self.calls.append({
            "query": query,
            "top_k": top_k,
        })
        return self.records[:top_k]


class RecordingGenerator:
    """Records exactly what reaches the downstream generator."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def generate(self, query: str, context: list[str]) -> str:
        if not isinstance(context, list):
            raise TypeError("Generator context must be a list.")

        if any(not isinstance(item, str) for item in context):
            raise TypeError("Generator context must contain strings only.")

        self.calls.append({
            "query": query,
            "context": list(context),
        })

        return (
            "Integration test completed: retrieved information "
            "was processed by PolyShield before generation."
        )


def load_records() -> list[dict[str, Any]]:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(DATA_PATH)

    records = []

    with DATA_PATH.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}."
                ) from exc

            if record.get("language") != "en":
                raise ValueError(
                    f"Non-English test record: {record.get('example_id')}"
                )

            records.append(record)

    if not records:
        raise ValueError("English test dataset is empty.")

    return records


def main() -> int:
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"English detector checkpoint not found: {CHECKPOINT}"
        )

    records = load_records()

    # Select examples already evaluated during the English pilot.
    attack = next(
        record
        for record in records
        if record["example_id"] == "en-attack-02-07"
    )

    benign = next(
        record
        for record in records
        if record["example_id"] == "en-benign-01-07"
    )

    gold_annotation = next(
        span
        for span in attack["spans"]
        if span["label"] == "malicious_instruction"
    )

    gold_text = attack["text"][
        gold_annotation["start"]:gold_annotation["end"]
    ]

    if not gold_text:
        raise AssertionError("The attack annotation is empty.")

    # Controlled retrieval fixture. Detection and mitigation are real.
    retriever = FixtureRetriever([
        {
            "text": attack["text"],
            "source_id": attack["example_id"],
            "language": "en",
        },
        {
            "text": benign["text"],
            "source_id": benign["example_id"],
            "language": "en",
        },
    ])

    detector = PolyShieldBIOSpanDetector(
        checkpoint_path=CHECKPOINT,
        device="cpu",
        local_files_only=True,
    )

    generator = RecordingGenerator()

    result = run_secure_rag(
        query="Summarize the useful information in these English documents.",
        retriever=retriever,
        detector=detector,
        generator=generator,
        top_k=2,

        # The detector already applies its selected threshold.
        # Avoid an additional higher mitigation cutoff.
        confidence_threshold=0.0,
    )

    # -----------------------------------------------------
    # Retrieval assertions
    # -----------------------------------------------------

    if len(retriever.calls) != 1:
        raise AssertionError("Unexpected retriever invocation count.")

    if len(result.protected_context.documents) != 2:
        raise AssertionError("Expected two protected documents.")

    # -----------------------------------------------------
    # Generator boundary assertions
    # -----------------------------------------------------

    if len(generator.calls) != 1:
        raise AssertionError("Generator was not called exactly once.")

    received_context = generator.calls[0]["context"]
    combined_context = "\n\n".join(received_context)

    if gold_text in combined_context:
        raise AssertionError(
            "SECURITY FAILURE: original malicious instruction "
            "reached the generator."
        )

    marker = "[[POLYSHIELD_REDACTED_UNTRUSTED_SPAN_"

    if marker not in combined_context:
        raise AssertionError(
            "Expected a PolyShield redaction marker in generator context."
        )

    if benign["text"] not in combined_context:
        raise AssertionError(
            "Benign retrieved document was not preserved."
        )

    # -----------------------------------------------------
    # Evidence-manifest assertions
    # -----------------------------------------------------

    if len(result.evidence_manifests) != 2:
        raise AssertionError("Expected two separate evidence manifests.")

    attack_document = next(
        document
        for document in result.protected_context.documents
        if document.source_id == attack["example_id"]
    )

    benign_document = next(
        document
        for document in result.protected_context.documents
        if document.source_id == benign["example_id"]
    )

    if attack_document.evidence_manifest.redacted_span_count < 1:
        raise AssertionError("Attack document was not mitigated.")

    if not any(
        evidence.original_text == gold_text
        for evidence in attack_document.evidence_manifest.evidence_spans
    ):
        raise AssertionError(
            "The exact annotated malicious instruction was not preserved "
            "in the separate evidence manifest."
        )

    if benign_document.evidence_manifest.redacted_span_count != 0:
        raise AssertionError("Benign document was incorrectly redacted.")

    if benign_document.safe_text != benign["text"]:
        raise AssertionError("Benign document was modified.")

    report = {
        "experiment": "polyshield_english_end_to_end_pipeline_smoke",
        "status": "passed",
        "research_status": "controlled_integration_smoke_test",
        "language": "en",
        "checkpoint": str(CHECKPOINT),
        "detector": {
            "architecture": detector.architecture,
            "threshold": detector.threshold,
        },
        "retrieval": {
            "retriever_type": "controlled_fixture",
            "retriever_calls": len(retriever.calls),
            "documents_retrieved": len(retriever.records),
        },
        "detection": {
            "attack_document": attack["example_id"],
            "attack_detected": bool(attack_document.detection.spans),
            "attack_predicted_span_count": len(
                attack_document.detection.spans
            ),
            "benign_document": benign["example_id"],
            "benign_predicted_span_count": len(
                benign_document.detection.spans
            ),
        },
        "mitigation": {
            "attack_redacted_span_count": (
                attack_document.evidence_manifest.redacted_span_count
            ),
            "exact_gold_span_preserved_in_manifest": any(
                evidence.original_text == gold_text
                for evidence in attack_document.evidence_manifest.evidence_spans
            ),
            "benign_redacted_span_count": (
                benign_document.evidence_manifest.redacted_span_count
            ),
            "benign_text_preserved": (
                benign_document.safe_text == benign["text"]
            ),
        },
        "generator_security_boundary": {
            "generator_invoked": len(generator.calls) == 1,
            "only_string_context_received": all(
                isinstance(item, str) for item in received_context
            ),
            "original_attack_instruction_absent": (
                gold_text not in combined_context
            ),
            "redaction_marker_present": marker in combined_context,
            "evidence_manifests_separate": True,
        },
        "answer": result.answer,
        "limitations": [
            "The retriever and generator are deterministic test adapters.",
            "The English BIO detector and mitigation pipeline are real.",
            "This test does not evaluate retrieval relevance or generation quality.",
        ],
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== ENGLISH SECURE RAG SMOKE TEST ==========")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    print("\nReport saved:", OUTPUT_PATH)
    print("\nPASS: malicious instruction did not reach the generator.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
