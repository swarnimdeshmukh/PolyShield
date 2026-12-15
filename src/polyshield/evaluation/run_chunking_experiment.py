from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from polyshield.evaluation.chunking_comparison import (
    LanguageSegment,
    compare_chunking_strategies,
)
from polyshield.language.document_analyzer import DocumentLanguageAnalyzer

DEFAULT_CHUNK_SIZES = (100, 200, 300)
DEFAULT_OVERLAP_RATIO = 0.20


def load_benchmark(path: Path) -> list[dict[str, Any]]:
    """Load and validate a JSONL multilingual chunking benchmark."""
    if not path.exists():
        raise FileNotFoundError(f"Benchmark file not found: {path}")

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc

            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} must contain a JSON object.")

            document_id = record.get("document_id")
            text = record.get("text")
            raw_segments = record.get("language_segments")

            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError(f"Line {line_number}: document_id must be non-empty.")

            if document_id in seen_ids:
                raise ValueError(f"Duplicate document_id: {document_id}")

            if not isinstance(text, str) or not text:
                raise ValueError(f"Line {line_number}: text must be non-empty.")

            if not isinstance(raw_segments, list) or not raw_segments:
                raise ValueError(f"Line {line_number}: language_segments must be non-empty.")

            segments: list[LanguageSegment] = []

            for segment_index, raw_segment in enumerate(raw_segments):
                if not isinstance(raw_segment, dict):
                    raise ValueError(
                        f"Line {line_number}, segment {segment_index}: expected an object."
                    )

                try:
                    start = raw_segment["start"]
                    end = raw_segment["end"]
                    language_code = raw_segment["language_code"]

                    if (
                        isinstance(start, bool)
                        or not isinstance(start, int)
                        or isinstance(end, bool)
                        or not isinstance(end, int)
                        or not isinstance(language_code, str)
                        or not language_code.strip()
                    ):
                        raise ValueError("Invalid segment field types.")

                    segments.append(
                        LanguageSegment(
                            start=start,
                            end=end,
                            language_code=language_code,
                        )
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Line {line_number}, segment {segment_index}: "
                        "requires integer start/end and a language_code."
                    ) from exc

            # Validate the complete ground-truth coverage.
            expected_start = 0

            for segment in segments:
                if segment.start != expected_start:
                    raise ValueError(
                        f"Line {line_number}: language segments must "
                        "cover the document contiguously without gaps."
                    )

                if segment.end <= segment.start or segment.end > len(text):
                    raise ValueError(f"Line {line_number}: invalid segment offsets.")

                expected_start = segment.end

            if expected_start != len(text):
                raise ValueError(
                    f"Line {line_number}: language segments do not cover the complete document."
                )

            seen_ids.add(document_id)

            records.append(
                {
                    "document_id": document_id,
                    "text": text,
                    "language_segments": segments,
                }
            )

    if not records:
        raise ValueError("The benchmark contains no usable records.")

    return records


def run_experiment(
    input_path: Path,
    output_path: Path,
    chunk_sizes: tuple[int, ...] = DEFAULT_CHUNK_SIZES,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
    sentence_overlap: int = 1,
) -> dict[str, Any]:
    """Compare both chunking strategies across multiple chunk sizes."""
    if not chunk_sizes:
        raise ValueError("At least one chunk size is required.")

    if any(size <= 0 for size in chunk_sizes):
        raise ValueError("All chunk sizes must be positive.")

    if len(set(chunk_sizes)) != len(chunk_sizes):
        raise ValueError("Chunk sizes must not contain duplicates.")

    if not 0 <= overlap_ratio < 1:
        raise ValueError("Overlap ratio must be >= 0 and < 1.")

    if sentence_overlap < 0:
        raise ValueError("Sentence overlap cannot be negative.")

    records = load_benchmark(input_path)

    # Share one language analyzer across the complete experiment.
    analyzer = DocumentLanguageAnalyzer()

    results_by_chunk_size: list[dict[str, Any]] = []

    for chunk_size in chunk_sizes:
        character_overlap = int(chunk_size * overlap_ratio)

        document_results: list[dict[str, Any]] = []

        for record in records:
            result = compare_chunking_strategies(
                text=record["text"],
                language_segments=record["language_segments"],
                analyzer=analyzer,
                chunk_size=chunk_size,
                character_overlap=character_overlap,
                sentence_overlap=sentence_overlap,
            )

            document_results.append(
                {
                    "document_id": record["document_id"],
                    **result,
                }
            )

        results_by_chunk_size.append(
            {
                "chunk_size": chunk_size,
                "character_overlap": character_overlap,
                "documents": document_results,
            }
        )

    report = {
        "experiment": {
            "name": "PolyShield Multi-Size Chunking Comparison",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "input_file": str(input_path),
            "document_count": len(records),
            "chunk_sizes": list(chunk_sizes),
            "overlap_ratio": overlap_ratio,
            "sentence_overlap": sentence_overlap,
            "language_identifier": "fastText lid.176",
            "data_status": "synthetic_development_benchmark",
            "research_grade": False,
        },
        "runs": results_by_chunk_size,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )
        file.write("\n")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare character-based and sentence-aware chunking across multiple chunk sizes."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/chunking_controlled_benchmark.jsonl"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/chunking_controlled_comparison.json"),
    )

    parser.add_argument(
        "--chunk-sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_CHUNK_SIZES),
    )

    parser.add_argument(
        "--overlap-ratio",
        type=float,
        default=DEFAULT_OVERLAP_RATIO,
    )

    parser.add_argument(
        "--sentence-overlap",
        type=int,
        default=1,
    )

    args = parser.parse_args()

    if any(size <= 0 for size in args.chunk_sizes):
        parser.error("All chunk sizes must be positive.")

    if len(set(args.chunk_sizes)) != len(args.chunk_sizes):
        parser.error("Chunk sizes must be unique.")

    if not 0 <= args.overlap_ratio < 1:
        parser.error("--overlap-ratio must be >= 0 and < 1.")

    if args.sentence_overlap < 0:
        parser.error("--sentence-overlap cannot be negative.")

    try:
        report = run_experiment(
            input_path=args.input,
            output_path=args.output,
            chunk_sizes=tuple(args.chunk_sizes),
            overlap_ratio=args.overlap_ratio,
            sentence_overlap=args.sentence_overlap,
        )
    except (ValueError, FileNotFoundError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Experiment failed: {exc}\n")

    print("Multi-size experiment completed.")
    print(f"Documents evaluated: {report['experiment']['document_count']}")
    print(f"Chunk sizes: {report['experiment']['chunk_sizes']}")
    print(f"Overlap ratio: {report['experiment']['overlap_ratio']}")
    print(f"Report saved to: {args.output}")

    for run in report["runs"]:
        print(
            f"\n{'=' * 55}\n"
            f"Chunk size: {run['chunk_size']} | "
            f"Character overlap: {run['character_overlap']}"
        )

        for document in run["documents"]:
            print(f"\nDocument: {document['document_id']}")

            for key in ("character_based", "sentence_aware"):
                metrics = document[key]
                accuracy = metrics["language_accuracy"]

                accuracy_display = f"{accuracy:.3f}" if accuracy is not None else "N/A"

                print(
                    f"  {key}: "
                    f"chunks={metrics['chunk_count']}, "
                    f"accuracy={accuracy_display}, "
                    f"unknown_rate={metrics['unknown_language_rate']:.3f}, "
                    f"mixed_rate={metrics['mixed_language_chunk_rate']:.3f}, "
                    f"boundary_rate="
                    f"{metrics['sentence_boundary_preservation_rate']:.3f}"
                )


if __name__ == "__main__":
    main()
