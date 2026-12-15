"""PolyShield evidence-preserving mitigation components."""

from polyshield.mitigation.evidence_preserving import (
    DetectionCandidate,
    EvidenceManifest,
    EvidenceSpan,
    MitigationResult,
    mitigate_document,
    reconstruct_original,
    save_mitigation_result,
    sha256_text,
)
from polyshield.mitigation.interfaces import MitigationRecord

__all__ = [
    "MitigationRecord",
    "DetectionCandidate",
    "EvidenceManifest",
    "EvidenceSpan",
    "MitigationResult",
    "mitigate_document",
    "reconstruct_original",
    "save_mitigation_result",
    "sha256_text",
]
