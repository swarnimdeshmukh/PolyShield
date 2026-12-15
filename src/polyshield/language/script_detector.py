"""Unicode-based writing-system detection.

This module identifies scripts from Unicode character names. It does not
identify languages: multiple languages can use the same writing system.
Original input text is never normalized or modified.
"""

import unicodedata
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class ScriptDetectionResult:
    """Summary of the writing systems found in a text."""

    primary_script: str
    scripts: tuple[str, ...]
    character_counts: dict[str, int]
    total_script_characters: int
    mixed_script: bool


class ScriptDetector:
    """Detect writing systems using Unicode character metadata."""

    _SCRIPT_MARKERS = {
        "LATIN": "Latin",
        "DEVANAGARI": "Devanagari",
        "BENGALI": "Bengali",
        "GURMUKHI": "Gurmukhi",
        "GUJARATI": "Gujarati",
        "ORIYA": "Odia",
        "TAMIL": "Tamil",
        "TELUGU": "Telugu",
        "KANNADA": "Kannada",
        "MALAYALAM": "Malayalam",
        "SINHALA": "Sinhala",
        "ARABIC": "Arabic",
        "HEBREW": "Hebrew",
        "CYRILLIC": "Cyrillic",
        "GREEK": "Greek",
        "ARMENIAN": "Armenian",
        "GEORGIAN": "Georgian",
        "ETHIOPIC": "Ethiopic",
        "THAI": "Thai",
        "LAO": "Lao",
        "KHMER": "Khmer",
        "MYANMAR": "Myanmar",
        "HIRAGANA": "Hiragana",
        "KATAKANA": "Katakana",
        "HANGUL": "Hangul",
        "CHEROKEE": "Cherokee",
        "CANADIAN SYLLABICS": "Canadian Aboriginal",
        "TIBETAN": "Tibetan",
        "MONGOLIAN": "Mongolian",
        "SYRIAC": "Syriac",
        "THAANA": "Thaana",
        "NKO": "Nko",
        "ADLAM": "Adlam",
        "TIFINAGH": "Tifinagh",
        "YI": "Yi",
        "OSMANYA": "Osmanya",
        "BRAILLE": "Braille",
    }

    @classmethod
    def _classify_character(cls, character: str) -> str | None:
        """Return the script name for one character, if identifiable."""

        category = unicodedata.category(character)

        # Only letters and combining marks contribute to script detection.
        # Numbers, punctuation, spaces and symbols are not counted.
        if not category.startswith(("L", "M")):
            return None

        name = unicodedata.name(character, "")

        if not name:
            return None

        # Han ideographs are shared by Chinese and Japanese.
        if "CJK UNIFIED IDEOGRAPH" in name or "CJK COMPATIBILITY IDEOGRAPH" in name:
            return "Han"

        # Unicode names for Japanese kana and Hangul are explicit.
        if "HIRAGANA" in name:
            return "Hiragana"
        if "KATAKANA" in name:
            return "Katakana"
        if "HANGUL" in name:
            return "Hangul"

        # Some scripts have multi-word names, so check longest markers first.
        for marker, script in sorted(
            cls._SCRIPT_MARKERS.items(),
            key=lambda item: len(item[0]),
            reverse=True,
        ):
            if marker in name:
                return script

        return None

    def detect(self, text: str) -> ScriptDetectionResult:
        """Detect scripts present in text.

        Characters with Common or Inherited script properties, whitespace,
        punctuation, numbers and symbols are excluded from the counts.
        """

        if not isinstance(text, str):
            raise TypeError("text must be a string")

        counts: Counter[str] = Counter()

        for character in text:
            script = self._classify_character(character)
            if script is not None:
                counts[script] += 1

        ordered_counts = dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

        total = sum(ordered_counts.values())
        scripts = tuple(ordered_counts.keys())

        primary_script = scripts[0] if scripts else "Unknown"

        return ScriptDetectionResult(
            primary_script=primary_script,
            scripts=scripts,
            character_counts=ordered_counts,
            total_script_characters=total,
            mixed_script=len(scripts) > 1,
        )
