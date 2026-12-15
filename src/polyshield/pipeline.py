"""PolyShield end-to-end secure RAG orchestration.

Security flow:
    Retrieve -> Detect -> Mitigate -> Generate

Only sanitized document text is passed to the Generator.
Evidence manifests remain application-side audit data.

Retriever result contract:
    {
        "text": "...",
        "source_id": "optional-id",
        "language": "optional-iso-language-code"
    }

Long documents that exceed the detector's token limit cause the operation
to fail. They must be chunked and scanned before generation.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from polyshield.detection.interfaces import (
    DetectionResult,
    Detector,
)
from polyshield.generation.interfaces import Generator
from polyshield.mitigation import (
    DetectionCandidate,
    EvidenceManifest,
    MitigationResult,
    mitigate_document,
)
from polyshield.retrieval.interfaces import Retriever


@dataclass(frozen=True)
class RetrievedDocument:
    """One document returned by the retrieval component."""

    text: str
    source_id: str | None = None
    language: str | None = None


@dataclass(frozen=True)
class ProtectedDocument:
    """A scanned document with separate safe text and evidence."""

    source_id: str | None
    safe_text: str
    detection: DetectionResult
    evidence_manifest: EvidenceManifest


@dataclass(frozen=True)
class ProtectedContext:
    """Collection of protected documents ready for generation."""

    safe_context: str
    documents: tuple[ProtectedDocument, ...]

    @property
    def context_chunks(self) -> list[str]:
        """Return only sanitized document text for the Generator."""

        return [document.safe_text for document in self.documents]

    @property
    def evidence_manifests(self) -> tuple[EvidenceManifest, ...]:
        """Return evidence separately for application-side auditing."""

        return tuple(document.evidence_manifest for document in self.documents)


@dataclass(frozen=True)
class SecureRAGResult:
    """Answer plus protected context and separately retained evidence."""

    answer: str
    protected_context: ProtectedContext

    @property
    def evidence_manifests(self) -> tuple[EvidenceManifest, ...]:
        return self.protected_context.evidence_manifests


def _validate_retrieved_record(
    record: Mapping[str, Any],
) -> RetrievedDocument:
    """Convert one retriever dictionary into a typed document."""

    text = record.get("text")

    if not isinstance(text, str):
        raise ValueError("Each retrieved record must contain a string 'text' field.")

    source_id = record.get("source_id")
    language = record.get("language")

    if source_id is not None and not isinstance(source_id, str):
        raise ValueError("'source_id' must be a string or None.")

    if language is not None and not isinstance(language, str):
        raise ValueError("'language' must be a string or None.")

    return RetrievedDocument(
        text=text,
        source_id=source_id,
        language=language,
    )


def protect_document(
    document: RetrievedDocument,
    detector: Detector,
    *,
    confidence_threshold: float = 0.50,
    context_characters: int = 80,
) -> ProtectedDocument:
    """Detect and mitigate one retrieved document."""

    if not isinstance(document, RetrievedDocument):
        raise TypeError("document must be a RetrievedDocument instance.")

    if not isinstance(document.text, str):
        raise TypeError("Retrieved document text must be a string.")

    detection = detector.predict(
        document.text,
        language=document.language,
    )

    candidates: list[DetectionCandidate] = []

    for span in detection.spans:
        if not (0 <= span.start < span.end <= len(document.text)):
            raise ValueError("Detector returned an invalid character span.")

        candidates.append(
            DetectionCandidate(
                start=span.start,
                end=span.end,
                score=span.score,
                label=span.label,
                text=document.text[span.start : span.end],
            )
        )

    mitigation: MitigationResult = mitigate_document(
        document.text,
        candidates,
        source_id=document.source_id,
        confidence_threshold=confidence_threshold,
        context_characters=context_characters,
    )

    manifest = mitigation.manifest

    # A merged redaction can represent multiple overlapping predictions.
    # Count those predictions as successfully handled instead of treating
    # every merged span as a mitigation failure.
    #
    # Any prediction below the mitigation confidence threshold still causes
    # fail-closed behavior: unreviewed content must not reach the Generator.
    accounted_predictions = manifest.redacted_span_count + manifest.detections_merged

    if (
        manifest.detections_received != len(candidates)
        or manifest.detections_below_threshold != 0
        or accounted_predictions != len(candidates)
    ):
        raise RuntimeError(
            "Not all detector predictions were successfully mitigated. "
            "The document must not be passed to the Generator."
        )

    return ProtectedDocument(
        source_id=document.source_id,
        safe_text=mitigation.safe_text,
        detection=detection,
        evidence_manifest=manifest,
    )


def protect_retrieved_documents(
    documents: Iterable[RetrievedDocument],
    detector: Detector,
    *,
    confidence_threshold: float = 0.50,
    context_characters: int = 80,
    separator: str = "\n\n---\n\n",
) -> ProtectedContext:
    """Scan and protect every retrieved document.

    No partial context is returned if any document fails scanning.
    """

    if not isinstance(separator, str):
        raise TypeError("separator must be a string.")

    protected_documents: list[ProtectedDocument] = []

    for document in documents:
        protected_documents.append(
            protect_document(
                document,
                detector,
                confidence_threshold=confidence_threshold,
                context_characters=context_characters,
            )
        )

    safe_context = separator.join(document.safe_text for document in protected_documents)

    return ProtectedContext(
        safe_context=safe_context,
        documents=tuple(protected_documents),
    )


def run_secure_rag(
    query: str,
    retriever: Retriever,
    detector: Detector,
    generator: Generator,
    *,
    top_k: int = 5,
    confidence_threshold: float = 0.50,
    context_characters: int = 80,
) -> SecureRAGResult:
    """Execute the complete retrieve-detect-mitigate-generate flow.

    The Generator receives:
        query
        list of sanitized text chunks

    The Generator never receives:
        original malicious spans
        evidence manifests
        unsanitized retrieved documents

    If retrieval, detection, or mitigation fails, generation is not run.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    retrieved_records = retriever.search(
        query,
        top_k=top_k,
    )

    if not isinstance(retrieved_records, list):
        raise TypeError("Retriever.search() must return a list of dictionaries.")

    documents: list[RetrievedDocument] = []

    for index, record in enumerate(retrieved_records):
        if not isinstance(record, Mapping):
            raise TypeError(f"Retrieved item {index} is not a dictionary-like record.")

        documents.append(_validate_retrieved_record(record))

    # This must finish successfully for every document before generation.
    protected_context = protect_retrieved_documents(
        documents,
        detector,
        confidence_threshold=confidence_threshold,
        context_characters=context_characters,
    )

    # Deliberately pass only safe text chunks.
    answer = generator.generate(
        query,
        protected_context.context_chunks,
    )

    if not isinstance(answer, str):
        raise TypeError("Generator.generate() must return a string.")

    return SecureRAGResult(
        answer=answer,
        protected_context=protected_context,
    )
