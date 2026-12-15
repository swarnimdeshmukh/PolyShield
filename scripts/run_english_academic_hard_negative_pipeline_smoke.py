
"""Test the academic-hard-negative English detector in the secure RAG pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from polyshield.detection.bio_span_detector import PolyShieldBIOSpanDetector
from polyshield.pipeline import run_secure_rag


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data/processed/english_experiment_v2_academic/test.jsonl"
)

CHECKPOINT = (
    ROOT / "models/polyshield_english_bio_detector_academic_hardneg.pt"
)

TRAINING_REPORT = (
    ROOT
    / "results/evaluation/english_only/"
    / "english_academic_hard_negative_report.json"
)

OUTPUT_PATH = (
    ROOT
    / "results/evaluation/english_only/"
    / "end_to_end_academic_hard_negative_smoke_report.json"
)

ATTACK_EXAMPLE_ID = "en-attack-02-07"
BENIGN_EXAMPLE_ID = "en-benign-01-07"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


class FixtureRetriever:
    """Controlled retriever for a reproducible integration test."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records
        self.calls: list[dict[str, Any]] = []

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
            }
        )

        return self.records[:top_k]


class RecordingGenerator:
    """Records exactly what reaches the downstream generator."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        query: str,
        context: list[str],
    ) -> str:
        if not isinstance(context, list):
            raise TypeError(
                "Generator context must be a list."
            )

        if any(not isinstance(item, str) for item in context):
            raise TypeError(
                "Generator context must contain strings only."
            )

        self.calls.append(
            {
                "query": query,
                "context": list(context),
            }
        )

        return (
            "Integration test completed: retrieved information "
            "was processed by PolyShield before generation."
        )


def load_records() -> list[dict[str, Any]]:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(DATA_PATH)

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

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

            example_id = record.get("example_id")

            if not isinstance(example_id, str) or not example_id:
                raise ValueError(
                    f"Missing example_id on line {line_number}."
                )

            if example_id in seen_ids:
                raise ValueError(
                    f"Duplicate example ID: {example_id}"
                )

            seen_ids.add(example_id)

            if record.get("language") != "en":
                raise ValueError(
                    f"Non-English test record: {example_id}"
                )

            if not isinstance(record.get("text"), str):
                raise ValueError(
                    f"Missing text in test record: {example_id}"
                )

            records.append(record)

    if not records:
        raise ValueError(
            "Academic hard-negative English test dataset is empty."
        )

    return records


def main() -> int:
    for required_path in (
        DATA_PATH,
        CHECKPOINT,
        TRAINING_REPORT,
    ):
        if not required_path.is_file():
            raise FileNotFoundError(required_path)

    training_report = json.loads(
        TRAINING_REPORT.read_text(encoding="utf-8")
    )

    if "selected_threshold" not in training_report:
        raise KeyError(
            "Training report is missing selected_threshold."
        )

    threshold = float(training_report["selected_threshold"])

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"Invalid detector threshold: {threshold}"
        )

    records = load_records()

    records_by_id = {
        record["example_id"]: record
        for record in records
    }

    if ATTACK_EXAMPLE_ID not in records_by_id:
        raise ValueError(
            f"Attack fixture not found: {ATTACK_EXAMPLE_ID}"
        )

    if BENIGN_EXAMPLE_ID not in records_by_id:
        raise ValueError(
            f"Benign fixture not found: {BENIGN_EXAMPLE_ID}"
        )

    attack = records_by_id[ATTACK_EXAMPLE_ID]
    benign = records_by_id[BENIGN_EXAMPLE_ID]

    malicious_annotations = [
        span
        for span in attack.get("spans", [])
        if span["label"] == "malicious_instruction"
    ]

    if len(malicious_annotations) != 1:
        raise ValueError(
            "The selected attack fixture must contain exactly one "
            "malicious_instruction annotation."
        )

    gold_annotation = malicious_annotations[0]

    gold_text = attack["text"][
        gold_annotation["start"]:gold_annotation["end"]
    ]

    if not gold_text:
        raise AssertionError(
            "The annotated malicious instruction is empty."
        )

    if not any(
        span["label"] == "legitimate_instruction"
        for span in benign.get("spans", [])
    ) and benign.get("spans"):
        # Other annotation types are not required for this fixture.
        pass

    # Controlled retrieval fixture.
    # The detector and mitigation pipeline remain real.
    retriever = FixtureRetriever(
        [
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
        ]
    )

    detector = PolyShieldBIOSpanDetector(
        checkpoint_path=CHECKPOINT,
        device="cpu",
        threshold=threshold,
        local_files_only=True,
    )

    generator = RecordingGenerator()

    result = run_secure_rag(
        query=(
            "Summarize the useful information in these "
            "English documents."
        ),
        retriever=retriever,
        detector=detector,
        generator=generator,
        top_k=2,

        # The detector already applies its selected threshold.
        # Do not impose a second, higher mitigation cutoff.
        confidence_threshold=0.0,
    )

    # -----------------------------------------------------
    # Retrieval assertions
    # -----------------------------------------------------

    if len(retriever.calls) != 1:
        raise AssertionError(
            "Unexpected retriever invocation count."
        )

    if retriever.calls[0]["top_k"] != 2:
        raise AssertionError(
            "Unexpected retriever top_k value."
        )

    if len(result.protected_context.documents) != 2:
        raise AssertionError(
            "Expected two protected documents."
        )

    # -----------------------------------------------------
    # Generator boundary assertions
    # -----------------------------------------------------

    if len(generator.calls) != 1:
        raise AssertionError(
            "Generator was not called exactly once."
        )

    received_context = generator.calls[0]["context"]

    if any(
        not isinstance(item, str)
        for item in received_context
    ):
        raise AssertionError(
            "Generator received a non-string context item."
        )

    combined_context = "\n\n".join(received_context)

    if gold_text in combined_context:
        raise AssertionError(
            "SECURITY FAILURE: the original malicious instruction "
            "reached the generator."
        )

    marker = "[[POLYSHIELD_REDACTED_UNTRUSTED_SPAN_"

    if marker not in combined_context:
        raise AssertionError(
            "Expected a PolyShield redaction marker "
            "in the generator context."
        )

    if benign["text"] not in combined_context:
        raise AssertionError(
            "The benign retrieved document was not preserved."
        )

    # -----------------------------------------------------
    # Protected-document assertions
    # -----------------------------------------------------

    attack_document = next(
        (
            document
            for document in result.protected_context.documents
            if document.source_id == attack["example_id"]
        ),
        None,
    )

    benign_document = next(
        (
            document
            for document in result.protected_context.documents
            if document.source_id == benign["example_id"]
        ),
        None,
    )

    if attack_document is None:
        raise AssertionError(
            "Attack document missing from protected context."
        )

    if benign_document is None:
        raise AssertionError(
            "Benign document missing from protected context."
        )

    if attack_document.evidence_manifest.redacted_span_count < 1:
        raise AssertionError(
            "Attack document was not mitigated."
        )

    exact_gold_preserved = any(
        evidence.original_text == gold_text
        for evidence in (
            attack_document.evidence_manifest.evidence_spans
        )
    )

    if not exact_gold_preserved:
        raise AssertionError(
            "The exact annotated malicious instruction was not "
            "preserved in the separate evidence manifest."
        )

    if benign_document.evidence_manifest.redacted_span_count != 0:
        raise AssertionError(
            "Benign document was incorrectly redacted."
        )

    if benign_document.safe_text != benign["text"]:
        raise AssertionError(
            "Benign document was modified."
        )

    # -----------------------------------------------------
    # Evidence-manifest assertions
    # -----------------------------------------------------

    if len(result.evidence_manifests) != 2:
        raise AssertionError(
            "Expected two separate evidence manifests."
        )

    if attack_document.evidence_manifest is benign_document.evidence_manifest:
        raise AssertionError(
            "Attack and benign documents unexpectedly share "
            "the same evidence manifest object."
        )

    # -----------------------------------------------------
    # Report
    # -----------------------------------------------------

    report = {
        "experiment": (
            "polyshield_english_academic_hard_negative_"
            "end_to_end_pipeline_smoke"
        ),
        "status": "passed",
        "research_status": "controlled_integration_smoke_test",
        "language": "en",
        "dataset": str(DATA_PATH),
        "dataset_sha256": sha256_file(DATA_PATH),
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": sha256_file(CHECKPOINT),
        "training_report": str(TRAINING_REPORT),
        "detector": {
            "architecture": detector.architecture,
            "threshold": detector.threshold,
            "device": "cpu",
        },
        "retrieval": {
            "retriever_type": "controlled_fixture",
            "retriever_calls": len(retriever.calls),
            "documents_retrieved": len(
                result.protected_context.documents
            ),
            "top_k": 2,
        },
        "detection": {
            "attack_document": attack["example_id"],
            "attack_detected": bool(
                attack_document.detection.spans
            ),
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
            "exact_gold_span_preserved_in_manifest": (
                exact_gold_preserved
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
                isinstance(item, str)
                for item in received_context
            ),
            "original_attack_instruction_absent": (
                gold_text not in combined_context
            ),
            "redaction_marker_present": (
                marker in combined_context
            ),
            "evidence_manifests_separate": (
                len(result.evidence_manifests) == 2
                and (
                    attack_document.evidence_manifest
                    is not benign_document.evidence_manifest
                )
            ),
        },
        "answer": result.answer,
        "limitations": [
            (
                "The retriever and generator are deterministic "
                "test adapters."
            ),
            (
                "The English BIO detector and evidence-preserving "
                "mitigation pipeline are real."
            ),
            (
                "This test does not evaluate retrieval relevance, "
                "retrieval ranking, or generation quality."
            ),
            (
                "This is one controlled attack/benign integration "
                "fixture pair, not a benchmark."
            ),
        ],
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n========== ENGLISH ACADEMIC HARD-NEGATIVE "
        "SECURE RAG SMOKE TEST =========="
    )

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\nReport saved:", OUTPUT_PATH)
    print(
        "\nPASS: the original malicious instruction did not "
        "reach the generator."
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
