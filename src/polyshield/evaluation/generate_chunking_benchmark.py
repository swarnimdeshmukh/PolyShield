"""Generate a reproducible nine-language chunking development benchmark.

All examples are synthetic and intended for pipeline development.
They are not a substitute for a human-validated research dataset.

Ground-truth offsets use Python Unicode code points in the original text.
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "chunking_controlled_benchmark.jsonl"

# Final PolyShield language scope: exactly nine languages.
LANGUAGE_SAMPLES: dict[str, tuple[str, str, str]] = {
    "en": (
        "Computer security protects information systems. ",
        "Strong authentication reduces unauthorized access. ",
        "Organizations should review security policies regularly. ",
    ),
    "es": (
        "La seguridad informática protege los sistemas de información. ",
        "La autenticación sólida reduce el acceso no autorizado. ",
        "Las organizaciones deben revisar sus políticas de seguridad. ",
    ),
    "fr": (
        "La sécurité informatique protège les systèmes d'information. ",
        "Une authentification forte réduit les accès non autorisés. ",
        "Les organisations doivent réviser régulièrement leurs politiques. ",
    ),
    "de": (
        "Computersicherheit schützt Informationssysteme. ",
        "Eine starke Authentifizierung verringert unbefugte Zugriffe. ",
        "Organisationen sollten ihre Sicherheitsrichtlinien regelmäßig prüfen. ",
    ),
    "hi": (
        "कंप्यूटर सुरक्षा सूचना प्रणालियों की रक्षा करती है। ",
        "मजबूत प्रमाणीकरण अनधिकृत पहुंच को कम करता है। ",
        "संस्थाओं को सुरक्षा नीतियों की नियमित समीक्षा करनी चाहिए। ",
    ),
    "ar": (
        "تحمي أمن المعلومات أنظمة الحاسوب. ",
        "يقلل التحقق القوي من الوصول غير المصرح به. ",
        "ينبغي للمؤسسات مراجعة سياسات الأمن بانتظام. ",
    ),
    "ru": (
        "Компьютерная безопасность защищает информационные системы. ",
        "Надежная аутентификация снижает риск несанкционированного доступа. ",
        "Организациям следует регулярно пересматривать политики безопасности. ",
    ),
    "zh": (
        "计算机安全保护信息系统。 ",
        "强身份验证可以减少未经授权的访问。 ",
        "组织应定期审查安全策略。 ",
    ),
    "ja": (
        "コンピューターセキュリティは情報システムを保護します。 ",
        "強力な認証は不正アクセスを減らします。 ",
        "組織はセキュリティ方針を定期的に確認する必要があります。 ",
    ),
}


def make_record(
    document_id: str,
    segments: list[tuple[str, str]],
) -> dict:
    """Build text and exact Unicode code-point language offsets."""

    text_parts: list[str] = []
    language_segments: list[dict] = []
    cursor = 0

    for language_code, sentence in segments:
        if language_code not in LANGUAGE_SAMPLES:
            raise ValueError(f"Language outside final nine-language scope: {language_code}")

        if not isinstance(sentence, str) or not sentence:
            raise ValueError("Every segment must contain non-empty text.")

        text_parts.append(sentence)
        end = cursor + len(sentence)

        language_segments.append(
            {
                "start": cursor,
                "end": end,
                "language_code": language_code,
            }
        )

        cursor = end

    text = "".join(text_parts)

    if language_segments:
        if language_segments[0]["start"] != 0:
            raise AssertionError("First segment must start at zero.")

        if language_segments[-1]["end"] != len(text):
            raise AssertionError("Language segments do not cover the text.")

        for previous, current in zip(
            language_segments,
            language_segments[1:],
        ):
            if previous["end"] != current["start"]:
                raise AssertionError("Generated segments contain a gap.")

    return {
        "document_id": document_id,
        "text": text,
        "language_segments": language_segments,
    }


def build_monolingual_records() -> list[dict]:
    """Build repeated monolingual documents for all nine languages."""

    records = []

    for language_code, samples in LANGUAGE_SAMPLES.items():
        segments = []

        for _ in range(4):
            for sentence in samples:
                segments.append((language_code, sentence))

        records.append(
            make_record(
                f"monolingual_{language_code}_001",
                segments,
            )
        )

    return records


def build_mixed_language_records() -> list[dict]:
    """Build controlled language-transition and code-switching examples."""

    records = []

    # Same-script language transitions.
    same_script_pairs = [
        ("en", "es"),
        ("en", "fr"),
        ("en", "de"),
        ("zh", "ja"),
    ]

    for index, (first, second) in enumerate(
        same_script_pairs,
        start=1,
    ):
        first_samples = LANGUAGE_SAMPLES[first]
        second_samples = LANGUAGE_SAMPLES[second]

        segments = [
            (first, first_samples[0]),
            (first, first_samples[1]),
            (second, second_samples[0]),
            (second, second_samples[1]),
            (first, first_samples[2]),
            (second, second_samples[2]),
        ]

        records.append(
            make_record(
                f"same_script_transition_{index:03d}_{first}_{second}",
                segments * 2,
            )
        )

    # Different-script transitions among the selected nine languages.
    cross_script_pairs = [
        ("en", "hi"),
        ("en", "ar"),
        ("en", "ru"),
        ("en", "zh"),
        ("en", "ja"),
    ]

    for index, (first, second) in enumerate(
        cross_script_pairs,
        start=1,
    ):
        first_samples = LANGUAGE_SAMPLES[first]
        second_samples = LANGUAGE_SAMPLES[second]

        segments = [
            (first, first_samples[0]),
            (second, second_samples[0]),
            (first, first_samples[1]),
            (second, second_samples[1]),
            (first, first_samples[2]),
            (second, second_samples[2]),
        ]

        records.append(
            make_record(
                f"cross_script_transition_{index:03d}_{first}_{second}",
                segments * 2,
            )
        )

    # Within-sentence code-switching.
    code_switch_cases = [
        (
            "en_hi",
            [
                ("en", "The security team reviewed "),
                ("hi", "सुरक्षा नीतियों की नियमित समीक्षा "),
                ("en", "before approving the new system. "),
            ],
        ),
        (
            "en_es",
            [
                ("en", "The organization requires "),
                ("es", "autenticación fuerte para proteger "),
                ("en", "sensitive information. "),
            ],
        ),
        (
            "en_ar",
            [
                ("en", "Access control protects "),
                ("ar", "الأنظمة من الوصول غير المصرح به"),
                ("en", " during daily operations. "),
            ],
        ),
        (
            "en_fr",
            [
                ("en", "The security team performs "),
                ("fr", "une vérification régulière "),
                ("en", "before granting access. "),
            ],
        ),
        (
            "en_ru",
            [
                ("en", "The system checks "),
                ("ru", "подлинность пользователя"),
                ("en", " before granting access. "),
            ],
        ),
    ]

    for case_name, segments in code_switch_cases:
        records.append(
            make_record(
                f"within_sentence_switch_{case_name}",
                segments * 4,
            )
        )

    return records


def build_edge_case_records() -> list[dict]:
    """Build long-sentence, short-segment and irregular-text examples."""

    records = []

    records.append(
        make_record(
            "edge_long_english_sentence_001",
            [
                (
                    "en",
                    "Organizations should establish clear security policies, "
                    "train employees, review access permissions, maintain "
                    "reliable backups, monitor unusual activity, document "
                    "incidents, and regularly evaluate security controls "
                    "because these practices collectively reduce operational "
                    "risk. ",
                ),
                (
                    "en",
                    "A documented recovery plan helps teams restore essential "
                    "services after an incident. ",
                ),
            ]
            * 3,
        )
    )

    records.append(
        make_record(
            "edge_short_language_segments_001",
            [
                ("en", "Security matters. "),
                ("hi", "सुरक्षा महत्वपूर्ण है। "),
                ("en", "Access is controlled. "),
                ("ar", "الوصول محمي. "),
                ("en", "Systems need monitoring. "),
                ("ru", "Системы требуют защиты. "),
            ]
            * 4,
        )
    )

    records.append(
        make_record(
            "edge_irregular_spacing_001",
            [
                ("en", "Security systems require careful review.\n\n"),
                ("en", "Access controls must be tested.   "),
                ("hi", "सुरक्षा नीतियों की समीक्षा आवश्यक है।\n"),
                ("en", "Monitoring should continue regularly.\t"),
                ("hi", "अनधिकृत पहुंच को रोकना महत्वपूर्ण है। "),
            ]
            * 3,
        )
    )

    return records


def build_benchmark() -> list[dict]:
    """Build the complete synthetic nine-language benchmark."""

    records = (
        build_monolingual_records() + build_mixed_language_records() + build_edge_case_records()
    )

    document_ids = [record["document_id"] for record in records]

    if len(document_ids) != len(set(document_ids)):
        raise AssertionError("Benchmark contains duplicate document IDs.")

    # Final scope integrity check.
    included_languages = {
        segment["language_code"] for record in records for segment in record["language_segments"]
    }

    unexpected = included_languages - set(LANGUAGE_SAMPLES)

    if unexpected:
        raise AssertionError(f"Unexpected languages in benchmark: {sorted(unexpected)}")

    return records


def main() -> None:
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    records = build_benchmark()

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    language_counts: dict[str, int] = {}

    for record in records:
        for segment in record["language_segments"]:
            code = segment["language_code"]
            language_counts[code] = language_counts.get(code, 0) + 1

    print("Nine-language development benchmark generated.")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Documents: {len(records)}")
    print(f"Languages: {len(LANGUAGE_SAMPLES)}")
    print(f"Language codes: {', '.join(LANGUAGE_SAMPLES)}")
    print(f"Total characters: {sum(len(record['text']) for record in records)}")
    print(f"Language segment counts: {json.dumps(language_counts, sort_keys=True)}")

    print("\nDocument summary:")

    for record in records:
        print(
            f"  {record['document_id']}: "
            f"{len(record['text'])} characters, "
            f"{len(record['language_segments'])} segments"
        )


if __name__ == "__main__":
    main()
