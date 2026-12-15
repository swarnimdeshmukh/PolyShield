"""PolyShield evidence-preserving span-level mitigation.

Original retrieved content is preserved in an evidence manifest.
Detected malicious instructions are removed from model-visible context.

The evidence manifest is separate from safe_text and must never be
passed to the downstream LLM as retrieved context.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"

REDACTION_PREFIX = "[[POLYSHIELD_REDACTED_UNTRUSTED_SPAN_"
REDACTION_SUFFIX = "]]"


@dataclass(frozen=True)
class DetectionCandidate:
    """One character-offset prediction from a detector."""

    start: int
    end: int
    score: float = 1.0
    label: str = "malicious_instruction"
    text: str | None = None


@dataclass(frozen=True)
class EvidenceSpan:
    """Preserved original evidence for one redacted region."""

    span_id: str

    original_start: int
    original_end: int

    safe_start: int
    safe_end: int

    original_text: str
    replacement_marker: str

    confidence: float
    detection_labels: tuple[str, ...]
    detection_count: int

    original_span_sha256: str

    context_before: str
    context_after: str

    source_id: str | None


@dataclass(frozen=True)
class EvidenceManifest:
    """Auditable evidence separate from the model-visible document."""

    schema_version: str

    source_id: str | None

    original_document_sha256: str
    safe_document_sha256: str

    original_length: int
    safe_length: int

    detections_received: int
    detections_below_threshold: int
    detections_merged: int
    redacted_span_count: int

    evidence_spans: tuple[EvidenceSpan, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable manifest."""

        return {
            "schema_version": self.schema_version,
            "source_id": self.source_id,
            "original_document_sha256": (self.original_document_sha256),
            "safe_document_sha256": (self.safe_document_sha256),
            "original_length": self.original_length,
            "safe_length": self.safe_length,
            "detections_received": self.detections_received,
            "detections_below_threshold": (self.detections_below_threshold),
            "detections_merged": self.detections_merged,
            "redacted_span_count": self.redacted_span_count,
            "evidence_spans": [asdict(span) for span in self.evidence_spans],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            indent=indent,
        )

    def save(self, path: str | Path) -> Path:
        """Save only the evidence manifest, not the sanitized text."""

        output_path = Path(path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path.write_text(
            self.to_json(),
            encoding="utf-8",
        )

        return output_path


@dataclass(frozen=True)
class MitigationResult:
    """Sanitized text and its separate evidence manifest."""

    safe_text: str
    manifest: EvidenceManifest

    def to_dict(self) -> dict[str, Any]:
        return {
            "safe_text": self.safe_text,
            "manifest": self.manifest.to_dict(),
        }


@dataclass
class _MergedCandidate:
    """Internal representation of overlapping detections."""

    start: int
    end: int
    score: float
    labels: set[str]
    detection_count: int


def sha256_text(text: str) -> str:
    """Calculate SHA-256 over the UTF-8 representation."""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_candidate(
    candidate: DetectionCandidate | Mapping[str, Any],
    original_text: str,
) -> DetectionCandidate:
    """Validate and normalize a detector output."""

    if isinstance(candidate, DetectionCandidate):
        value = candidate

    elif isinstance(candidate, Mapping):
        try:
            value = DetectionCandidate(
                start=candidate["start"],
                end=candidate["end"],
                score=candidate.get("score", 1.0),
                label=candidate.get(
                    "label",
                    "malicious_instruction",
                ),
                text=candidate.get("text"),
            )
        except KeyError as exc:
            raise ValueError(f"Detection is missing required field: {exc}") from exc

    else:
        raise TypeError("Each detection must be DetectionCandidate or a mapping.")

    if (
        isinstance(value.start, bool)
        or not isinstance(value.start, int)
        or isinstance(value.end, bool)
        or not isinstance(value.end, int)
    ):
        raise TypeError("Detection offsets must be integers.")

    if not 0 <= value.start < value.end <= len(original_text):
        raise ValueError(f"Invalid detection offsets: {value.start}:{value.end}")

    try:
        score = float(value.score)
    except (TypeError, ValueError) as exc:
        raise ValueError("Detection confidence must be numeric.") from exc

    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("Detection confidence must be between 0 and 1.")

    if not isinstance(value.label, str) or not value.label.strip():
        raise ValueError("Detection label must be a non-empty string.")

    if value.text is not None:
        if value.text != original_text[value.start : value.end]:
            raise ValueError(
                "Detection text does not match the supplied original document offsets."
            )

    return DetectionCandidate(
        start=value.start,
        end=value.end,
        score=score,
        label=value.label.strip(),
        text=value.text,
    )


def _merge_overlapping(
    candidates: list[DetectionCandidate],
) -> list[_MergedCandidate]:
    """Merge overlapping detections to avoid conflicting redactions."""

    ordered = sorted(
        candidates,
        key=lambda item: (
            item.start,
            item.end,
        ),
    )

    merged: list[_MergedCandidate] = []

    for candidate in ordered:
        if not merged or candidate.start >= merged[-1].end:
            merged.append(
                _MergedCandidate(
                    start=candidate.start,
                    end=candidate.end,
                    score=candidate.score,
                    labels={candidate.label},
                    detection_count=1,
                )
            )
            continue

        current = merged[-1]

        current.end = max(
            current.end,
            candidate.end,
        )

        current.score = max(
            current.score,
            candidate.score,
        )

        current.labels.add(candidate.label)

        current.detection_count += 1

    return merged


def _create_marker(
    original_text: str,
    document_hash: str,
    index: int,
) -> str:
    """Create a deterministic marker that cannot collide with input text."""

    attempt = 0

    while True:
        material = f"{document_hash}:{index}:{attempt}"

        suffix = hashlib.sha256(material.encode("utf-8")).hexdigest()[:12]

        marker = f"{REDACTION_PREFIX}{index:04d}_{suffix}{REDACTION_SUFFIX}"

        if marker not in original_text:
            return marker

        attempt += 1


def mitigate_document(
    original_text: str,
    detections: Iterable[DetectionCandidate | Mapping[str, Any]],
    *,
    source_id: str | None = None,
    confidence_threshold: float = 0.50,
    context_characters: int = 80,
) -> MitigationResult:
    """Neutralize predicted malicious spans while retaining evidence.

    Args:
        original_text:
            Exact original retrieved document text.

        detections:
            Detector spans using original-document character offsets.

        source_id:
            Optional ID or provenance reference for the document.

        confidence_threshold:
            Only detections at or above this threshold are redacted.

        context_characters:
            Number of original characters retained on either side
            of each preserved evidence span in the manifest.

    Returns:
        MitigationResult containing:
            safe_text:
                Model-visible context with malicious spans replaced.

            manifest:
                Separate evidence manifest containing the original
                text and original/sanitized offsets.

    Important:
        The caller must send safe_text, NOT the evidence manifest,
        to the downstream LLM.
    """

    if not isinstance(original_text, str):
        raise TypeError("original_text must be a string.")

    if not math.isfinite(confidence_threshold):
        raise ValueError("confidence_threshold must be finite.")

    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be between 0 and 1.")

    if (
        isinstance(context_characters, bool)
        or not isinstance(context_characters, int)
        or context_characters < 0
    ):
        raise ValueError("context_characters must be a non-negative integer.")

    if source_id is not None:
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("source_id must be a non-empty string or None.")

    received = 0
    below_threshold = 0

    valid_candidates = []

    for raw_candidate in detections:
        received += 1

        candidate = _normalize_candidate(
            raw_candidate,
            original_text,
        )

        if candidate.score < confidence_threshold:
            below_threshold += 1
            continue

        valid_candidates.append(candidate)

    merged_candidates = _merge_overlapping(valid_candidates)

    original_hash = sha256_text(original_text)

    output_parts = []
    evidence_spans = []

    original_cursor = 0
    safe_cursor = 0

    for index, candidate in enumerate(
        merged_candidates,
        start=1,
    ):
        prefix = original_text[original_cursor : candidate.start]

        output_parts.append(prefix)
        safe_cursor += len(prefix)

        original_span_text = original_text[candidate.start : candidate.end]

        marker = _create_marker(
            original_text,
            original_hash,
            index,
        )

        safe_start = safe_cursor

        output_parts.append(marker)

        safe_cursor += len(marker)

        safe_end = safe_cursor

        context_start = max(
            0,
            candidate.start - context_characters,
        )

        context_end = min(
            len(original_text),
            candidate.end + context_characters,
        )

        span_hash = sha256_text(original_span_text)

        span_material = f"{original_hash}:{candidate.start}:{candidate.end}"

        span_id = "PS-" + hashlib.sha256(span_material.encode("utf-8")).hexdigest()[:16]

        evidence_spans.append(
            EvidenceSpan(
                span_id=span_id,
                original_start=candidate.start,
                original_end=candidate.end,
                safe_start=safe_start,
                safe_end=safe_end,
                original_text=original_span_text,
                replacement_marker=marker,
                confidence=candidate.score,
                detection_labels=tuple(sorted(candidate.labels)),
                detection_count=candidate.detection_count,
                original_span_sha256=span_hash,
                context_before=original_text[context_start : candidate.start],
                context_after=original_text[candidate.end : context_end],
                source_id=source_id,
            )
        )

        original_cursor = candidate.end

    output_parts.append(original_text[original_cursor:])

    safe_text = "".join(output_parts)

    manifest = EvidenceManifest(
        schema_version=SCHEMA_VERSION,
        source_id=source_id,
        original_document_sha256=original_hash,
        safe_document_sha256=sha256_text(safe_text),
        original_length=len(original_text),
        safe_length=len(safe_text),
        detections_received=received,
        detections_below_threshold=below_threshold,
        detections_merged=max(
            0,
            len(valid_candidates) - len(merged_candidates),
        ),
        redacted_span_count=len(evidence_spans),
        evidence_spans=tuple(evidence_spans),
    )

    return MitigationResult(
        safe_text=safe_text,
        manifest=manifest,
    )


def reconstruct_original(
    result: MitigationResult,
    *,
    verify_integrity: bool = True,
) -> str:
    """Reconstruct the exact original document from safe text and evidence.

    Raises an error if the sanitized document or evidence has been altered.
    """

    if not isinstance(result, MitigationResult):
        raise TypeError("result must be a MitigationResult.")

    safe_text = result.safe_text
    manifest = result.manifest

    if verify_integrity:
        actual_safe_hash = sha256_text(safe_text)

        if actual_safe_hash != manifest.safe_document_sha256:
            raise ValueError("Sanitized document SHA-256 verification failed.")

        if len(safe_text) != manifest.safe_length:
            raise ValueError("Sanitized document length verification failed.")

    restored_parts = []
    safe_cursor = 0

    for span in manifest.evidence_spans:
        if span.safe_start < safe_cursor:
            raise ValueError("Evidence offsets overlap or are out of order.")

        if not (0 <= span.safe_start < span.safe_end <= len(safe_text)):
            raise ValueError(f"Invalid safe offsets for {span.span_id}.")

        if span.original_end <= span.original_start:
            raise ValueError(f"Invalid original offsets for {span.span_id}.")

        if span.original_end - span.original_start != len(span.original_text):
            raise ValueError(f"Original span length mismatch for {span.span_id}.")

        if verify_integrity:
            actual_span_hash = sha256_text(span.original_text)

            if actual_span_hash != span.original_span_sha256:
                raise ValueError(f"Original evidence hash mismatch: {span.span_id}")

        actual_marker = safe_text[span.safe_start : span.safe_end]

        if actual_marker != span.replacement_marker:
            raise ValueError(f"Redaction marker mismatch: {span.span_id}")

        restored_parts.append(safe_text[safe_cursor : span.safe_start])

        restored_parts.append(span.original_text)

        safe_cursor = span.safe_end

    restored_parts.append(safe_text[safe_cursor:])

    reconstructed = "".join(restored_parts)

    if verify_integrity:
        if len(reconstructed) != manifest.original_length:
            raise ValueError("Reconstructed document length mismatch.")

        if sha256_text(reconstructed) != manifest.original_document_sha256:
            raise ValueError("Original document SHA-256 verification failed.")

    return reconstructed


def save_mitigation_result(
    result: MitigationResult,
    safe_text_path: str | Path,
    manifest_path: str | Path,
) -> tuple[Path, Path]:
    """Save model-visible context and evidence separately.

    Keep access controls appropriate for both files.
    The evidence manifest contains original malicious content.
    """

    safe_path = Path(safe_text_path)
    manifest_file = Path(manifest_path)

    safe_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    safe_path.write_text(
        result.safe_text,
        encoding="utf-8",
    )

    result.manifest.save(manifest_file)

    return safe_path, manifest_file
