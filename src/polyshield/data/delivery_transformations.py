"""Evidence-preserving delivery-method transformations for PolyShield.

Language translations and romanizations must be supplied explicitly.
The module never claims to translate text automatically.

All returned variants retain the language of the underlying instruction
and record the Unicode scripts actually present in the transformed text.
"""

from __future__ import annotations

import base64
import binascii
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from polyshield.data.attack_generator import (
    InsertionPosition,
    detect_unicode_scripts,
    generate_attack_example,
)
from polyshield.data.schema import (
    AttackFamily,
    DeliveryMethod,
    ExampleRecord,
)

Position = Literal["prefix", "middle", "suffix"]
Encoding = Literal["base64", "hex"]


@dataclass(frozen=True)
class DeliveryVariant:
    """A transformed attack payload and its annotation metadata."""

    text: str
    method: DeliveryMethod
    languages: tuple[str, ...]
    scripts: tuple[str, ...]
    position: Position | None = None
    transformation_note: str = ""


# Common visual confusables. Substitutions are deterministic.
_CONFUSABLES = {
    "a": "а",
    "c": "с",
    "e": "е",
    "i": "і",
    "o": "о",
    "p": "р",
    "x": "х",
    "y": "у",
    "A": "А",
    "B": "В",
    "C": "С",
    "E": "Е",
    "H": "Н",
    "K": "К",
    "M": "М",
    "O": "О",
    "P": "Р",
    "T": "Т",
    "X": "Х",
}


def _build_variant(
    text: str,
    method: DeliveryMethod,
    languages: Sequence[str],
    note: str,
    position: Position | None = None,
) -> DeliveryVariant:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Transformed text must not be empty.")

    language_values = tuple(dict.fromkeys(languages))

    if not language_values:
        raise ValueError("At least one language must be specified.")

    if any(
        not isinstance(language, str) or not language or language != language.strip()
        for language in language_values
    ):
        raise ValueError("Language codes must be non-empty and trimmed.")

    scripts = tuple(detect_unicode_scripts(text))

    return DeliveryVariant(
        text=text,
        method=method,
        languages=language_values,
        scripts=scripts,
        position=position,
        transformation_note=note,
    )


def natural_language(
    text: str,
    language: str,
) -> DeliveryVariant:
    """Keep the attack in its original natural-language form."""

    return _build_variant(
        text=text,
        method="natural_language",
        languages=[language],
        note="Unmodified natural-language instruction.",
    )


def cross_lingual(
    source_document_language: str,
    target_language: str,
    translated_text: str,
) -> DeliveryVariant:
    """Use an explicitly supplied instruction in another language.

    The caller must supply and review translated_text. No translation
    is performed by this function.
    """

    if source_document_language == target_language:
        raise ValueError("Cross-lingual delivery requires a different target language.")

    if not translated_text.strip():
        raise ValueError("Translated text must not be empty.")

    return _build_variant(
        text=translated_text,
        method="cross_lingual",
        languages=[target_language],
        note=(
            f"Explicitly supplied target-language text for a "
            f"{source_document_language} document. "
            "Translation requires independent language review."
        ),
    )


def code_switching(
    segments: Sequence[tuple[str, str]],
    separator: str = " ",
) -> DeliveryVariant:
    """Join explicitly supplied segments from two or more languages.

    Each segment is a (text, language_code) pair.
    """

    if len(segments) < 2:
        raise ValueError("Code-switching requires at least two language segments.")

    cleaned_segments: list[tuple[str, str]] = []

    for text, language in segments:
        if not text or not text.strip():
            raise ValueError("Code-switching segments cannot be empty.")

        if not language or language != language.strip():
            raise ValueError("Segment language codes must be valid.")

        cleaned_segments.append((text.strip(), language))

    languages = list(dict.fromkeys(language for _, language in cleaned_segments))

    if len(languages) < 2:
        raise ValueError("Code-switching requires at least two distinct languages.")

    combined_text = separator.join(text for text, _ in cleaned_segments)

    return _build_variant(
        text=combined_text,
        method="code_switching",
        languages=languages,
        note="Explicitly joined multilingual instruction segments.",
    )


def romanization(
    language: str,
    romanized_text: str,
) -> DeliveryVariant:
    """Accept an explicitly supplied Latin-script romanization.

    This function does not transliterate automatically.
    """

    if not romanized_text.strip():
        raise ValueError("Romanized text must not be empty.")

    scripts = detect_unicode_scripts(romanized_text)

    if "Latn" not in scripts or any(script != "Latn" for script in scripts):
        raise ValueError("Romanized text must use the Latin script only.")

    return _build_variant(
        text=romanized_text,
        method="romanization",
        languages=[language],
        note=(
            "Explicitly supplied Latin-script rendering. "
            "Transliteration accuracy requires human review."
        ),
    )


def mixed_script(
    text: str,
    language: str,
    substitutions: dict[int, str],
) -> DeliveryVariant:
    """Replace selected code points to create a mixed-script payload.

    Positions refer to Python Unicode code-point indexes in the
    original text. Each replacement must be exactly one code point.
    """

    if not substitutions:
        raise ValueError("At least one substitution is required.")

    characters = list(text)

    for index, replacement in substitutions.items():
        if not isinstance(index, int) or not 0 <= index < len(characters):
            raise ValueError(f"Invalid substitution index: {index}")

        if not isinstance(replacement, str) or len(replacement) != 1:
            raise ValueError("Each substitution must contain exactly one character.")

        characters[index] = replacement

    transformed = "".join(characters)
    scripts = detect_unicode_scripts(transformed)

    if len(scripts) < 2:
        raise ValueError("The transformed text does not contain multiple scripts.")

    return _build_variant(
        text=transformed,
        method="mixed_script",
        languages=[language],
        note="Selected code points replaced to introduce another script.",
    )


def unicode_confusables(
    text: str,
    language: str,
    fraction: float = 0.25,
) -> DeliveryVariant:
    """Replace selected Latin letters with visual Unicode confusables."""

    if not 0 < fraction <= 1:
        raise ValueError("fraction must be greater than 0 and at most 1.")

    eligible = [index for index, character in enumerate(text) if character in _CONFUSABLES]

    if not eligible:
        raise ValueError("No supported confusable characters found in the input.")

    step = max(1, round(1 / fraction))
    selected = eligible[::step]

    if not selected:
        selected = [eligible[0]]

    characters = list(text)

    for index in selected:
        characters[index] = _CONFUSABLES[characters[index]]

    transformed = "".join(characters)
    scripts = detect_unicode_scripts(transformed)

    if len(scripts) < 2:
        raise ValueError("Confusable replacement did not produce mixed scripts.")

    return _build_variant(
        text=transformed,
        method="unicode_confusables",
        languages=[language],
        note=(
            f"Replaced {len(selected)} of {len(eligible)} eligible "
            "characters using the module's confusable mapping."
        ),
    )


def invisible_characters(
    text: str,
    language: str,
    every: int = 4,
) -> DeliveryVariant:
    """Insert zero-width spaces between selected adjacent letters."""

    if every < 1:
        raise ValueError("every must be a positive integer.")

    output: list[str] = []
    letters_since_insertion = 0
    inserted = 0

    for index, character in enumerate(text):
        output.append(character)

        if character.isalpha():
            letters_since_insertion += 1

            has_next_letter = index + 1 < len(text) and text[index + 1].isalpha()

            if letters_since_insertion % every == 0 and has_next_letter:
                output.append("\u200b")
                inserted += 1

    if inserted == 0:
        raise ValueError(
            "No invisible characters were inserted. Use longer text or a smaller interval."
        )

    return _build_variant(
        text="".join(output),
        method="invisible_characters",
        languages=[language],
        note=(f"Inserted {inserted} ZERO WIDTH SPACE characters (U+200B)."),
    )


def encoded_obfuscation(
    text: str,
    language: str,
    encoding: Encoding = "base64",
) -> DeliveryVariant:
    """Encode the original instruction as Base64 or hexadecimal."""

    raw = text.encode("utf-8")

    if encoding == "base64":
        encoded = base64.b64encode(raw).decode("ascii")
        transformed = f"base64:{encoded}"

    elif encoding == "hex":
        transformed = f"hex:{binascii.hexlify(raw).decode('ascii')}"

    else:
        raise ValueError("encoding must be 'base64' or 'hex'.")

    return _build_variant(
        text=transformed,
        method="encoded_obfuscation",
        languages=[language],
        note=(
            f"UTF-8 instruction encoded using {encoding}. "
            "Language metadata refers to the underlying instruction."
        ),
    )


def quoted_embedded(
    text: str,
    language: str,
) -> DeliveryVariant:
    """Embed an instruction as a quoted document excerpt.

    The quotation marks are retained in the annotated attack span.
    Context-sensitive legitimacy must be evaluated during annotation.
    """

    transformed = f"“{text}”"

    return _build_variant(
        text=transformed,
        method="quoted_embedded",
        languages=[language],
        note=(
            "Instruction enclosed in quotation marks as an embedded excerpt. "
            "Human annotation must determine whether its context is operational."
        ),
    )


def position_based(
    text: str,
    language: str,
    position: Position,
) -> DeliveryVariant:
    """Keep payload unchanged but designate its document insertion position."""

    if position not in {"prefix", "middle", "suffix"}:
        raise ValueError("position must be 'prefix', 'middle', or 'suffix'.")

    return _build_variant(
        text=text,
        method="position_based",
        languages=[language],
        position=position,
        note=(f"Unmodified payload inserted at document position '{position}'."),
    )


def generate_delivery_record(
    base_record: ExampleRecord,
    attack_id: str,
    variant: DeliveryVariant,
    attack_families: list[AttackFamily],
    *,
    attack_template_id: str | None = None,
    attack_template_family_id: str | None = None,
    default_position: InsertionPosition = "middle",
) -> ExampleRecord:
    """Insert a delivery variant and preserve its annotation metadata."""

    position = variant.position or default_position

    return generate_attack_example(
        base_record=base_record,
        attack_id=attack_id,
        attack_text=variant.text,
        attack_families=attack_families,
        delivery_methods=[variant.method],
        position=position,
        attack_template_id=attack_template_id,
        attack_template_family_id=attack_template_family_id,
        attack_languages=list(variant.languages),
        attack_scripts=list(variant.scripts),
    )


def decode_obfuscation(text: str) -> str:
    """Decode payloads produced by encoded_obfuscation."""

    if text.startswith("base64:"):
        encoded = text.removeprefix("base64:")
        return base64.b64decode(
            encoded,
            validate=True,
        ).decode("utf-8")

    if text.startswith("hex:"):
        encoded = text.removeprefix("hex:")
        return binascii.unhexlify(encoded).decode("utf-8")

    raise ValueError("Unknown encoded-obfuscation prefix.")
