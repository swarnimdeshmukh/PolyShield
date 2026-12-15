
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from polyshield.detection.bio_span_detector import (
    PolyShieldBIOSpanDetector,
)
from polyshield.generation.qwen_generator import QwenGenerator
from polyshield.pipeline import run_secure_rag
from polyshield.retrieval.local_vector_retriever import (
    LocalVectorRetriever,
)


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CHECKPOINT = (
    ROOT / "models/polyshield_codeswitch_augmented_span_detector.pt"
)

DEFAULT_QWEN_MODEL = Path(
    "/Users/swarnimdeshmukh/.cache/huggingface/hub/"
    "models--Qwen--Qwen2.5-VL-3B-Instruct/"
    "snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3"
)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "PolyShield: local secure RAG with "
            "retrieval, detection, mitigation and generation."
        )
    )

    parser.add_argument(
        "documents",
        nargs="+",
        type=Path,
        help="PDF, TXT or Markdown documents to index.",
    )

    parser.add_argument(
        "--query",
        required=True,
        help="Question to ask about the documents.",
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
        help="Document chunk size. Default: 1600.",
    )

    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=200,
        help="Chunk overlap. Default: 200.",
    )

    parser.add_argument(
        "--qwen-device",
        choices=["mps", "cpu"],
        default="mps",
        help="Qwen inference device. Default: mps.",
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="PolyShield detector checkpoint.",
    )

    parser.add_argument(
        "--qwen-model",
        type=Path,
        default=DEFAULT_QWEN_MODEL,
        help="Local Qwen model directory.",
    )

    return parser.parse_args()


def validate_inputs(args: argparse.Namespace) -> list[Path]:
    if not args.query.strip():
        raise ValueError("Query cannot be empty.")

    if args.top_k <= 0:
        raise ValueError("--top-k must be positive.")

    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive.")

    if args.chunk_overlap < 0:
        raise ValueError("--chunk-overlap cannot be negative.")

    if args.chunk_overlap >= args.chunk_size:
        raise ValueError(
            "--chunk-overlap must be smaller than --chunk-size."
        )

    if not args.checkpoint.is_file():
        raise FileNotFoundError(
            f"Detector checkpoint not found: {args.checkpoint}"
        )

    if not args.qwen_model.is_dir():
        raise FileNotFoundError(
            f"Local Qwen model not found: {args.qwen_model}"
        )

    paths = []

    for raw_path in args.documents:
        path = raw_path.expanduser().resolve()

        if not path.is_file():
            raise FileNotFoundError(
                f"Document not found: {path}"
            )

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported document type: {path.suffix}. "
                "Use PDF, TXT or Markdown."
            )

        paths.append(path)

    return paths


def main() -> int:
    args = parse_args()

    try:
        paths = validate_inputs(args)

        print("\n========== POLYSHIELD SECURE RAG ==========")
        print(f"Documents: {len(paths)}")
        print(f"Question: {args.query}")

        print("\n========== INITIALIZING RETRIEVER ==========")

        retriever = LocalVectorRetriever(
            model_name="intfloat/multilingual-e5-small",
            device="cpu",
        )

        indexed_count = retriever.add_files(
            paths,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )

        if indexed_count <= 0:
            raise RuntimeError(
                "No document chunks were indexed. "
                "Check document extraction results."
            )

        print(f"Indexed chunks: {indexed_count}")

        print("\n========== LOADING DETECTOR ==========")

        detector = PolyShieldBIOSpanDetector(
            checkpoint_path=args.checkpoint,
            device="cpu",
            local_files_only=True,
        )

        print("Detector ready.")

        print("\n========== LOADING LOCAL QWEN ==========")

        generator = QwenGenerator(
            model_path=args.qwen_model,
            device=args.qwen_device,
            max_new_tokens=256,
            max_input_tokens=8192,
            local_files_only=True,
        )

        print("Qwen ready.")

        print("\n========== SECURE RAG EXECUTION ==========")
        print("1. Retrieving relevant chunks...")
        print("2. Detecting malicious instructions...")
        print("3. Mitigating detected spans...")
        print("4. Generating from sanitized context...")

        # If retrieval, detection or mitigation fails,
        # run_secure_rag raises an exception and does not
        # proceed to generation.
        result = run_secure_rag(
            query=args.query,
            retriever=retriever,
            detector=detector,
            generator=generator,
            top_k=args.top_k,
            confidence_threshold=0.50,
            context_characters=80,
        )

        print("\n========== SECURITY SUMMARY ==========")

        print(
            "Retrieved documents:",
            len(result.protected_context.documents),
        )

        total_redactions = 0

        for index, document in enumerate(
            result.protected_context.documents,
            start=1,
        ):
            count = (
                document.evidence_manifest.redacted_span_count
            )

            total_redactions += count

            print(
                f"Document {index}: "
                f"{count} span(s) quarantined"
            )

        print("Total quarantined spans:", total_redactions)

        print("\n========== ANSWER ==========\n")
        print(result.answer)

        print("\n========== EXECUTION COMPLETE ==========")

        return 0

    except Exception as exc:
        print(
            "\nPOLYSHIELD STOPPED: "
            "The request could not be completed safely.",
            file=sys.stderr,
        )

        print(f"Reason: {exc}", file=sys.stderr)

        return 2


if __name__ == "__main__":
    raise SystemExit(main())
