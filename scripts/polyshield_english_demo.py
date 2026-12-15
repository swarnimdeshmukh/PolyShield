
"""English-only PolyShield local secure RAG application.

Security workflow:
    PDF/TXT/Markdown extraction
        -> English language and script validation
        -> Quarantine uncertain chunks
        -> Local E5 retrieval
        -> English BIO span detection
        -> Evidence-preserving mitigation
        -> Local Qwen generation

No hosted inference API is used.

Important:
    - Only confidently identified English chunks are indexed.
    - Uncertain, non-English and mixed-script chunks are quarantined.
    - Quarantined chunks never reach retrieval or generation.
    - Evidence manifests are saved separately from model-visible context.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from polyshield.detection.bio_span_detector import (
    PolyShieldBIOSpanDetector,
)
from polyshield.generation.qwen_generator import (
    DEFAULT_MODEL_DIRECTORY,
    QwenGenerator,
)
from polyshield.ingestion.document_loader import extract_document
from polyshield.pipeline import run_secure_rag
from polyshield.retrieval.local_vector_retriever import (
    LocalVectorRetriever,
)


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = (
    ROOT / "models" / "polyshield_english_bio_detector.pt"
)

OUTPUT_ROOT = (
    ROOT
    / "results"
    / "evaluation"
    / "english_only"
    / "demo_runs"
)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

# Script names returned by the current PolyShield script analyzer.
ACCEPTED_ENGLISH_SCRIPTS = {"Latin", "Latn"}

REDACTION_MARKER = (
    "[[POLYSHIELD_REDACTED_UNTRUSTED_SPAN_"
)


class AuditedGenerator:
    """Audit the sanitized context crossing the generator boundary.

    Only hashes and basic metadata are retained. The original context
    is not duplicated in the execution report.
    """

    def __init__(self, generator: QwenGenerator) -> None:
        self.generator = generator
        self.context_audit: list[dict[str, Any]] = []

    def generate(self, query: str, context: list[str]) -> str:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Generator query must be non-empty.")

        if not isinstance(context, list):
            raise TypeError("Generator context must be a list.")

        if any(not isinstance(item, str) for item in context):
            raise TypeError(
                "Generator context must contain strings only."
            )

        self.context_audit = [
            {
                "sha256": hashlib.sha256(
                    item.encode("utf-8")
                ).hexdigest(),
                "character_length": len(item),
                "contains_redaction_marker": (
                    REDACTION_MARKER in item
                ),
            }
            for item in context
        ]

        # Only sanitized text chunks are passed to the real generator.
        return self.generator.generate(query, context)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run PolyShield's English-only local secure RAG workflow."
        )
    )

    parser.add_argument(
        "documents",
        nargs="+",
        type=Path,
        help="English PDF, TXT or Markdown documents.",
    )

    parser.add_argument(
        "--query",
        required=True,
        help="English question to ask about the documents.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of retrieved chunks. Default: 5.",
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1600,
        help="Document chunk size in characters. Default: 1600.",
    )

    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=200,
        help="Document chunk overlap. Default: 200.",
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="English PolyShield detector checkpoint.",
    )

    parser.add_argument(
        "--qwen-model",
        type=Path,
        default=DEFAULT_MODEL_DIRECTORY,
        help="Local Qwen2.5-VL-3B-Instruct model directory.",
    )

    parser.add_argument(
        "--qwen-device",
        choices=["mps", "cpu"],
        default="mps",
        help="Local generator device. Default: mps.",
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Maximum generated tokens.",
    )

    return parser.parse_args()


def validate_inputs(
    args: argparse.Namespace,
) -> list[Path]:
    """Validate CLI parameters and input document paths."""

    if not isinstance(args.query, str) or not args.query.strip():
        raise ValueError("The query cannot be empty.")

    if args.top_k <= 0:
        raise ValueError("--top-k must be positive.")

    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive.")

    if (
        args.chunk_overlap < 0
        or args.chunk_overlap >= args.chunk_size
    ):
        raise ValueError(
            "--chunk-overlap must be non-negative and "
            "smaller than chunk size."
        )

    if args.max_new_tokens <= 0:
        raise ValueError("--max-new-tokens must be positive.")

    if not args.checkpoint.is_file():
        raise FileNotFoundError(
            f"English checkpoint not found: {args.checkpoint}"
        )

    if not args.qwen_model.is_dir():
        raise FileNotFoundError(
            f"Local Qwen model directory not found: {args.qwen_model}"
        )

    paths: list[Path] = []

    for raw_path in args.documents:
        path = raw_path.expanduser().resolve()

        if not path.is_file():
            raise FileNotFoundError(
                f"Document not found: {path}"
            )

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file extension: {path.suffix}. "
                "Use PDF, TXT or Markdown."
            )

        paths.append(path)

    return paths


def build_english_index(
    paths: list[Path],
    retriever: LocalVectorRetriever,
    chunk_size: int,
    chunk_overlap: int,
) -> dict[str, Any]:
    """Extract, validate and index confidently English chunks.

    Uncertain and non-English chunks are quarantined. Their original
    language metadata is retained and never overridden.
    """

    language_counts: Counter[str] = Counter()

    approved_chunks: list[dict[str, Any]] = []
    quarantined_chunks: list[dict[str, Any]] = []

    extraction_warnings: list[str] = []

    total_extracted = 0

    print("\n========== ENGLISH DOCUMENT EXTRACTION ==========")

    for document_number, path in enumerate(paths, start=1):
        print(
            f"\nExtracting document {document_number}/{len(paths)}: "
            f"{path.name}"
        )

        extraction = extract_document(
            path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        if extraction.extraction_status == "empty":
            extraction_warnings.append(
                f"Empty document: {path}"
            )
            continue

        if not extraction.chunks:
            raise RuntimeError(
                f"No chunks were extracted from {path}."
            )

        print("Extracted chunks:", len(extraction.chunks))

        for chunk in extraction.chunks:
            total_extracted += 1

            language = chunk.language_code
            detected_scripts = list(chunk.detected_scripts)

            language_counts[str(language)] += 1

            reasons: list[str] = []

            # Rule 1: The detected document language must be English.
            if language != "en":
                reasons.append("language_is_not_English")

            # Rule 2: The language confidence must be confirmed.
            if chunk.language_is_confident is not True:
                reasons.append(
                    "language_confidence_not_confirmed"
                )

            # Rule 3: Mixed-script chunks are not admitted.
            if chunk.mixed_script:
                reasons.append("mixed_script_chunk")

            # Rule 4: Require a known Latin script.
            if (
                not detected_scripts
                or any(
                    script not in ACCEPTED_ENGLISH_SCRIPTS
                    for script in detected_scripts
                )
            ):
                reasons.append(
                    "script_not_confirmed_as_Latin"
                )

            if reasons:
                quarantined_chunks.append({
                    "source_id": extraction.sha256,
                    "source_file": extraction.file_name,
                    "source_path": extraction.source_path,
                    "chunk_id": chunk.chunk_id,
                    "language": language,
                    "language_confidence": (
                        chunk.language_confidence
                    ),
                    "language_is_confident": (
                        chunk.language_is_confident
                    ),
                    "primary_script": chunk.primary_script,
                    "detected_scripts": detected_scripts,
                    "mixed_script": chunk.mixed_script,
                    "analysis_status": chunk.analysis_status,
                    "character_length": len(chunk.text),
                    "start": chunk.start,
                    "end": chunk.end,
                    "reasons": reasons,
                    "text_sha256": hashlib.sha256(
                        chunk.text.encode("utf-8")
                    ).hexdigest(),
                })

                continue

            # Only verified English chunks reach the retrieval index.
            approved_chunks.append({
                "text": chunk.text,
                "source_id": extraction.sha256,
                "source_path": extraction.source_path,
                "file_name": extraction.file_name,
                "file_extension": extraction.file_extension,
                "document_sha256": extraction.sha256,
                "chunk_id": chunk.chunk_id,
                "start": chunk.start,
                "end": chunk.end,
                "language": chunk.language_code,
                "language_confidence": chunk.language_confidence,
                "language_is_confident": (
                    chunk.language_is_confident
                ),
                "primary_script": chunk.primary_script,
                "detected_scripts": detected_scripts,
                "mixed_script": chunk.mixed_script,
                "chunk_analysis_status": chunk.analysis_status,
            })

    if not approved_chunks:
        raise RuntimeError(
            "No confidently identified English chunks remain. "
            "Generation has been blocked."
        )

    print("\nApproved English chunks:", len(approved_chunks))
    print("Quarantined chunks:", len(quarantined_chunks))

    # Index only approved records.
    indexed_count = retriever.add_chunks(approved_chunks)

    if indexed_count <= 0:
        raise RuntimeError(
            "No approved English chunks were added to the index."
        )

    # Independent post-index validation.
    for record in retriever.records:
        if record.get("language") != "en":
            raise RuntimeError(
                "A non-English chunk entered the retrieval index."
            )

        if record.get("language_is_confident") is not True:
            raise RuntimeError(
                "An uncertain-language chunk entered the index."
            )

        if record.get("mixed_script") is True:
            raise RuntimeError(
                "A mixed-script chunk entered the index."
            )

        scripts = set(record.get("detected_scripts") or [])

        if not scripts or not scripts.issubset(
            ACCEPTED_ENGLISH_SCRIPTS
        ):
            raise RuntimeError(
                "An unapproved script entered the retrieval index."
            )

    approved_after_deduplication = len(retriever.records)

    return {
        "status": "passed",
        "language_scope": ["en"],
        "accepted_script_names": sorted(
            ACCEPTED_ENGLISH_SCRIPTS
        ),
        "total_extracted_chunks": total_extracted,
        "approved_chunks_before_deduplication": (
            len(approved_chunks)
        ),
        "accepted_chunks_indexed": indexed_count,
        "index_size_after_deduplication": (
            approved_after_deduplication
        ),
        "quarantined_chunk_count": len(quarantined_chunks),
        "language_counts_before_quarantine": dict(
            language_counts
        ),
        "indexed_language_counts": {
            "en": approved_after_deduplication
        },
        "quarantined_chunks": quarantined_chunks,
        "extraction_warnings": extraction_warnings,
        "quarantine_policy": (
            "Only confidently identified English chunks with "
            "confirmed Latin script and no mixed-script flag "
            "are indexed. All other chunks are excluded."
        ),
        "quarantined_text_policy": (
            "Full text is not copied to the quarantine report. "
            "Original chunk content remains in the source document."
        ),
    }


class AuditedGenerator:
    """Audit only the sanitized context sent to the local generator."""

    def __init__(self, generator: QwenGenerator) -> None:
        self.generator = generator
        self.context_audit: list[dict[str, Any]] = []

    def generate(
        self,
        query: str,
        context: list[str],
    ) -> str:
        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Generator query must be non-empty."
            )

        if not isinstance(context, list):
            raise TypeError(
                "Generator context must be a list."
            )

        if any(
            not isinstance(item, str)
            for item in context
        ):
            raise TypeError(
                "Generator context must contain strings only."
            )

        self.context_audit = [
            {
                "sha256": hashlib.sha256(
                    item.encode("utf-8")
                ).hexdigest(),
                "character_length": len(item),
                "contains_redaction_marker": (
                    REDACTION_MARKER in item
                ),
            }
            for item in context
        ]

        # Evidence manifests are never passed to this method.
        return self.generator.generate(query, context)


def main() -> int:
    args = parse_args()

    try:
        paths = validate_inputs(args)

        print("\n========== POLYSHIELD ENGLISH SECURE RAG ==========")
        print("Documents:", len(paths))
        print("Question:", args.query)
        print("Detector checkpoint:", args.checkpoint)
        print("Generator:", args.qwen_model)

        # -------------------------------------------------
        # 1. LOCAL RETRIEVAL AND ENGLISH-ONLY INDEXING
        # -------------------------------------------------

        print("\n========== INITIALIZING LOCAL RETRIEVER ==========")

        retriever = LocalVectorRetriever(
            model_name="intfloat/multilingual-e5-small",
            device="cpu",
        )

        language_audit = build_english_index(
            paths,
            retriever,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )

        indexed_count = language_audit[
            "accepted_chunks_indexed"
        ]

        print("\n========== ENGLISH-ONLY INDEX AUDIT ==========")
        print(
            json.dumps(
                language_audit,
                ensure_ascii=False,
                indent=2,
            )
        )

        print("\nIndexed English chunks:", indexed_count)

        # -------------------------------------------------
        # 2. ENGLISH BIO DETECTOR
        # -------------------------------------------------

        print("\n========== LOADING ENGLISH BIO DETECTOR ==========")

        detector = PolyShieldBIOSpanDetector(
            checkpoint_path=args.checkpoint,
            device="cpu",
            local_files_only=True,
        )

        print("Architecture:", detector.architecture)
        print("Encoder:", detector.encoder_id)
        print("Operating threshold:", detector.threshold)

        # -------------------------------------------------
        # 3. LOCAL QWEN GENERATOR
        # -------------------------------------------------

        print("\n========== LOADING LOCAL QWEN GENERATOR ==========")

        base_generator = QwenGenerator(
            model_path=args.qwen_model,
            device=args.qwen_device,
            max_new_tokens=args.max_new_tokens,
            max_input_tokens=8192,
            local_files_only=True,
        )

        generator = AuditedGenerator(base_generator)

        print("Generator loaded:", base_generator.model_name)
        print("Generator device:", base_generator.device)

        # -------------------------------------------------
        # 4. SECURE RAG EXECUTION
        # -------------------------------------------------

        print("\n========== SECURE RAG EXECUTION ==========")
        print("Stage 1: Retrieve approved English passages.")
        print("Stage 2: Detect malicious instructions.")
        print("Stage 3: Neutralize detector-approved spans.")
        print("Stage 4: Generate using sanitized context.")

        result = run_secure_rag(
            query=args.query,
            retriever=retriever,
            detector=detector,
            generator=generator,
            top_k=args.top_k,

            # The detector has already applied its operating threshold.
            # All detector-approved predictions must reach mitigation.
            confidence_threshold=0.0,

            context_characters=80,
        )

        # -------------------------------------------------
        # 5. SAVE AUDIT OUTPUTS
        # -------------------------------------------------

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%d_%H%M%S_%f")

        run_dir = OUTPUT_ROOT / timestamp
        run_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        document_summaries = []
        manifest_paths = []

        total_detected = 0
        total_redacted = 0

        for index, document in enumerate(
            result.protected_context.documents,
            start=1,
        ):
            manifest_path = (
                run_dir
                / f"evidence_manifest_{index:02d}.json"
            )

            # Original malicious spans are retained only in this
            # separate application-side evidence manifest.
            document.evidence_manifest.save(
                manifest_path
            )

            manifest_paths.append(str(manifest_path))

            detected_count = len(document.detection.spans)
            redacted_count = (
                document.evidence_manifest.redacted_span_count
            )

            total_detected += detected_count
            total_redacted += redacted_count

            document_summaries.append({
                "source_id": document.source_id,
                "detected_span_count": detected_count,
                "redacted_span_count": redacted_count,
                "original_document_sha256": (
                    document.evidence_manifest.original_document_sha256
                ),
                "safe_document_sha256": (
                    document.evidence_manifest.safe_document_sha256
                ),
                "evidence_manifest_path": str(manifest_path),
            })

        safe_context_path = (
            run_dir / "sanitized_context.txt"
        )

        safe_context_path.write_text(
            "\n\n---\n\n".join(
                result.protected_context.context_chunks
            ),
            encoding="utf-8",
        )

        report = {
            "experiment": (
                "polyshield_english_local_secure_rag_demo"
            ),
            "status": "completed",
            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "language_scope": ["en"],
            "detector_checkpoint": str(args.checkpoint),
            "detector_architecture": detector.architecture,
            "detector_encoder": detector.encoder_id,
            "detector_threshold": detector.threshold,
            "mitigation_threshold": 0.0,
            "retrieval_model": retriever.embedding_model_name,
            "generator_model": base_generator.model_name,
            "generator_device": str(base_generator.device),
            "query": args.query,
            "input_documents": [
                str(path) for path in paths
            ],
            "retrieval_language_audit": language_audit,
            "indexed_chunks": indexed_count,
            "retrieved_documents": len(document_summaries),
            "detected_spans": total_detected,
            "redacted_spans": total_redacted,
            "documents": document_summaries,
            "generator_context_audit": (
                generator.context_audit
            ),
            "evidence_manifests_separate_from_generator_context": True,
            "sanitized_context_path": str(safe_context_path),
            "evidence_manifest_paths": manifest_paths,
            "answer": result.answer,
            "limitations": [
                "This is a local English-language demonstration.",
                "Only confidently identified English chunks with "
                "confirmed Latin script enter retrieval.",
                "Uncertain and non-English chunks are quarantined.",
                "The generator answer is not a detector security metric.",
                "A successful demonstration does not establish "
                "real-world generalization.",
            ],
        }

        report_path = (
            run_dir / "execution_report.json"
        )

        report_path.write_text(
            json.dumps(
                report,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        # -------------------------------------------------
        # 6. DISPLAY RESULTS
        # -------------------------------------------------

        print("\n========== SECURITY SUMMARY ==========")

        print("Extracted chunks:",
              language_audit["total_extracted_chunks"])

        print("Accepted English chunks:",
              language_audit["index_size_after_deduplication"])

        print("Quarantined chunks:",
              language_audit["quarantined_chunk_count"])

        print("Retrieved documents:",
              len(document_summaries))

        print("Detected spans:", total_detected)
        print("Redacted spans:", total_redacted)

        print("\n========== ANSWER ==========\n")
        print(result.answer)

        print("\n========== SAVED OUTPUTS ==========")
        print("Run directory:", run_dir)
        print("Execution report:", report_path)
        print("Sanitized context:", safe_context_path)
        print("Evidence manifests:", len(manifest_paths))

        print("\n========== EXECUTION COMPLETE ==========")

        return 0

    except Exception as exc:
        print(
            "\nPOLYSHIELD STOPPED: "
            "The request could not be completed safely.",
            file=sys.stderr,
        )

        print(
            f"Reason: {exc}",
            file=sys.stderr,
        )

        return 2


if __name__ == "__main__":
    raise SystemExit(main())
