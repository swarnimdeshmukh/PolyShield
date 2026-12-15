"""Mitigation interfaces.

Do not treat string deletion as a safe default. The implementation must retain
the original text, record every transformation, and be evaluated for evidence
retention and answer utility.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class MitigationRecord:
    original_text: str
    mitigated_text: str
    actions: tuple[dict, ...]
    requires_review: bool
