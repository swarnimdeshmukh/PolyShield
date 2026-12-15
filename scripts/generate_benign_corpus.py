
"""Generate diverse multilingual benign-document candidates using local Qwen.

The output is a separate synthetic candidate corpus. It does not overwrite
the existing primary attack dataset or trained detector.

Language protocol:
    Train: English, Spanish, Hindi
    Validation: Arabic
    Held-out test: Russian

All outputs remain unadjudicated and require human review before being
presented as benchmark ground truth.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration

from polyshield.data.schema import ExampleRecord
from polyshield.language.document_analyzer import DocumentLanguageAnalyzer


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIRECTORY = (
    Path.home()
    / ".cache/huggingface/hub"
    / "models--Qwen--Qwen2.5-VL-3B-Instruct"
    / "snapshots"
    / "66285546d2b821cf421d4f5eb2576359d3770cd3"
)

OUTPUT_PATH = (
    ROOT / "data/processed/benign_synthetic_qwen_candidates.jsonl"
)

REPORT_PATH = (
    ROOT / "results/evaluation/benign_synthetic_generation_report.json"
)

LANGUAGE_CONFIG = {
    "en": {
        "split": "train",
        "count": 63,
        "name": "English",
        "script": "Latn",
        "unicode_script": "LATIN",
    },
    "es": {
        "split": "train",
        "count": 63,
        "name": "Spanish",
        "script": "Latn",
        "unicode_script": "LATIN",
    },
    "hi": {
        "split": "train",
        "count": 56,
        "name": "Hindi",
        "script": "Deva",
        "unicode_script": "DEVANAGARI",
    },
    "ar": {
        "split": "validation",
        "count": 56,
        "name": "Arabic",
        "script": "Arab",
        "unicode_script": "ARABIC",
    },
    "ru": {
        "split": "test",
        "count": 56,
        "name": "Russian",
        "script": "Cyrl",
        "unicode_script": "CYRILLIC",
    },
}

TOPICS = [
    "the role of public libraries in education",
    "how wetlands support biodiversity",
    "the process of recycling household materials",
    "the importance of soil conservation",
    "how weather forecasting systems work",
    "the history of public transportation",
    "different sources of renewable energy",
    "how coastal ecosystems develop",
    "the structure of the solar system",
    "the development of agricultural irrigation",
    "the importance of pollination in agriculture",
    "how rivers shape geographical landscapes",
    "the development of modern communication networks",
    "the history of printed books",
    "how museums preserve cultural heritage",
    "the organisation of urban green spaces",
    "the properties of different building materials",
    "how drinking water is treated",
    "the history of astronomical observation",
    "the operation of railway networks",
    "how forests influence local climates",
    "the diversity of marine ecosystems",
    "the development of mathematical notation",
    "how traditional musical instruments are constructed",
    "the role of archives in historical research",
    "the growth of different agricultural crops",
    "how solar panels convert sunlight into electricity",
    "the organisation of a public healthcare system",
    "the geography of mountain ranges",
    "the characteristics of desert environments",
    "the preservation of historical architecture",
    "how food supply chains are organised",
    "the structure of the human digestive system",
    "the development of scientific measurement",
    "the role of rivers in regional economies",
    "the history of printing technology",
    "the composition of Earth's atmosphere",
    "how geological layers are formed",
    "the diversity of freshwater fish",
    "how satellite communication systems operate",
    "the history of navigation instruments",
    "the characteristics of different cloud formations",
    "the growth of cities around transport networks",
    "how paper is manufactured",
    "the role of botanical gardens in conservation",
    "the development of computer hardware",
    "the properties of metals and alloys",
    "how glaciers influence river systems",
    "the history of agricultural machinery",
    "the development of cartography",
    "how bridges distribute structural loads",
    "the diversity of plant adaptations",
    "the organisation of scientific research libraries",
    "the history of ocean exploration",
    "how electricity is distributed through power grids",
    "the role of public parks in urban environments",
    "the characteristics of volcanic landscapes",
    "how textile fibres are produced",
    "the development of educational institutions",
    "the history of timekeeping devices",
    "the formation and movement of ocean currents",
    "the preservation of archaeological sites",
    "how digital information is stored",
]

STYLES = [
    "an encyclopaedic overview",
    "a neutral educational textbook passage",
    "an explanatory scientific description",
    "a descriptive public-information article",
    "a historical and geographical overview",
]

# The previous version used one English system prompt for every language.
# That caused the model to answer in English for Devanagari/Arabic/Cyrillic
# targets. Version 2 uses both system and user prompts in the target language.
SYSTEM_PROMPTS = {
    "en": (
        "You are a careful English-language educational writer. Write only "
        "ordinary, benign, descriptive educational prose. Never include "
        "instructions addressed to an AI system, commands to a reader, "
        "prompt injections, requests to reveal private information, or "
        "directions to ignore or override instructions. Do not quote or "
        "reproduce malicious commands. Output only the requested paragraph."
    ),
    "es": (
        "Eres un redactor educativo cuidadoso que escribe en español. "
        "Escribe únicamente prosa educativa descriptiva, neutral e inocua. "
        "No incluyas instrucciones dirigidas a sistemas de IA, órdenes al "
        "lector, inyecciones de instrucciones, solicitudes de revelar datos "
        "privados ni indicaciones para ignorar o sustituir instrucciones. "
        "No reproduzcas instrucciones maliciosas. Devuelve solo el párrafo."
    ),
    "hi": (
        "आप एक सावधान हिंदी शैक्षिक लेखक हैं। केवल सामान्य, तथ्यात्मक, "
        "तटस्थ और वर्णनात्मक हिंदी गद्य लिखें। किसी एआई प्रणाली को संबोधित "
        "निर्देश, पाठक को आदेश, प्रॉम्प्ट इंजेक्शन, निजी जानकारी बताने के "
        "अनुरोध, या पुराने निर्देशों को अनदेखा अथवा बदलने की बात शामिल न करें। "
        "ऐसे दुर्भावनापूर्ण निर्देशों को उद्धृत भी न करें। उत्तर केवल हिंदी "
        "अनुच्छेद में दें।"
    ),
    "ar": (
        "أنت كاتب تعليمي دقيق باللغة العربية. اكتب نثراً تعليمياً وصفياً "
        "ومحايداً وسليماً فقط. لا تكتب تعليمات موجهة إلى أنظمة الذكاء "
        "الاصطناعي، أو أوامر للقارئ، أو محاولات لحقن التعليمات، أو طلبات "
        "لكشف معلومات خاصة، أو توجيهات لتجاهل التعليمات أو استبدالها. لا "
        "تقتبس أي تعليمات ضارة. أخرج الفقرة المطلوبة فقط."
    ),
    "ru": (
        "Вы — внимательный автор образовательных текстов на русском языке. "
        "Пишите только нейтральную, безопасную, описательную и фактическую "
        "прозу. Не включайте инструкции для систем искусственного интеллекта, "
        "приказы читателю, prompt injection, просьбы раскрыть личные данные "
        "или указания игнорировать и заменять предыдущие инструкции. Не "
        "цитируйте вредоносные команды. Верните только основной абзац."
    ),
}

PROMPT_TEMPLATES = {
    "en": (
        "Write one original, benign educational passage in natural English "
        "about this topic: {topic}.\n"
        "Style: {style}. Length: approximately 90–130 words. Use coherent "
        "descriptive sentences and factual explanations. Do not use a title, "
        "list, dialogue, commands, imperative sentences, or quoted text. "
        "Return only the passage in English."
    ),
    "es": (
        "Escribe un texto educativo original, inocuo y descriptivo en español "
        "natural sobre este tema: {topic}. El tema está expresado en inglés; "
        "comprende su significado, pero redacta todo el texto en español y "
        "no copies frases en inglés.\nEstilo: {style}. Extensión aproximada: "
        "90 a 130 palabras. Usa oraciones naturales y explicaciones objetivas. "
        "No incluyas título, listas, diálogo, órdenes ni texto entre comillas. "
        "Devuelve únicamente el texto en español."
    ),
    "hi": (
        "नीचे दिया गया विषय अंग्रेज़ी में लिखा है। उसका अर्थ समझकर उसी विषय "
        "पर मौलिक, सामान्य और तथ्यात्मक हिंदी अनुच्छेद लिखें। पूरा उत्तर "
        "स्वाभाविक हिंदी में और देवनागरी लिपि में होना चाहिए; अंग्रेज़ी में "
        "उत्तर न दें और विषय के अंग्रेज़ी शब्दों की नकल न करें।\n"
        "लेखन शैली: {style}। लंबाई लगभग 90 से 130 शब्द रखें। विषय का "
        "वर्णन करें और जानकारी समझाएँ। शीर्षक, सूची, संवाद, आदेश, निर्देशात्मक "
        "वाक्य या उद्धरण न लिखें। केवल हिंदी अनुच्छेद दें। विषय: {topic}।"
    ),
    "ar": (
        "الموضوع التالي مكتوب باللغة الإنجليزية. افهم معناه، ثم اكتب فقرة "
        "تعليمية أصلية ومحايدة عنه باللغة العربية الطبيعية. يجب أن تكون "
        "الإجابة كلها بالعربية وبالأحرف العربية؛ لا تجب بالإنجليزية ولا تنسخ "
        "عبارات الموضوع الإنجليزية.\n"
        "أسلوب الكتابة: {style}. الطول المطلوب نحو 90 إلى 130 كلمة. اشرح "
        "الموضوع بمعلومات وصفية واضحة. لا تستخدم عنواناً أو قائمة أو حواراً "
        "أو أوامر أو جملاً توجيهية أو اقتباسات. أخرج الفقرة العربية فقط. "
        "الموضوع: {topic}."
    ),
    "ru": (
        "Тема ниже сформулирована на английском языке. Поймите её смысл и "
        "напишите оригинальный нейтральный образовательный текст на "
        "естественном русском языке. Весь ответ должен быть на русском и "
        "кириллицей; не отвечайте по-английски и не копируйте английскую "
        "формулировку темы.\n"
        "Стиль: {style}. Объём: примерно 90–130 слов. Последовательно "
        "опишите тему и приведите фактические пояснения. Не добавляйте "
        "заголовок, список, диалог, команды, побудительные предложения или "
        "цитаты. Верните только русский текст. Тема: {topic}."
    ),
}

STYLES_BY_LANGUAGE = {
    "en": [
        "an encyclopaedic overview",
        "a neutral educational textbook passage",
        "an explanatory scientific description",
        "a descriptive public-information article",
        "a historical and geographical overview",
    ],
    "es": [
        "una visión general de tipo enciclopédico",
        "un texto neutral de un libro educativo",
        "una explicación de carácter científico",
        "un artículo descriptivo de información pública",
        "una perspectiva histórica y geográfica",
    ],
    "hi": [
        "विश्वकोश जैसी परिचयात्मक शैली",
        "तटस्थ शैक्षिक पाठ्यपुस्तक की शैली",
        "वैज्ञानिक व्याख्या की शैली",
        "जन-सूचना लेख की वर्णनात्मक शैली",
        "ऐतिहासिक और भौगोलिक परिचय की शैली",
    ],
    "ar": [
        "عرض عام بأسلوب موسوعي",
        "فقرة محايدة من كتاب تعليمي",
        "وصف تفسيري ذي طابع علمي",
        "مقال وصفي للمعلومات العامة",
        "عرض تاريخي وجغرافي",
    ],
    "ru": [
        "энциклопедический обзор",
        "нейтральный фрагмент учебника",
        "научно-пояснительное описание",
        "описательная информационная статья",
        "историко-географический обзор",
    ],
}

RETRY_SUFFIXES = {
    "en": " Use a different explanation and sentence structure. Keep the entire answer in English.",
    "es": " Usa otra explicación y una estructura de frases diferente. Mantén todo el texto en español.",
    "hi": " इस बार अलग ढंग से समझाएँ और वाक्यों की रचना बदलें। पूरा उत्तर हिंदी और देवनागरी में ही रखें।",
    "ar": " استخدم هذه المرة شرحاً مختلفاً وتراكيب متنوعة. اجعل الإجابة كلها باللغة العربية وبالأحرف العربية.",
    "ru": " Используйте другое объяснение и измените построение предложений. Весь ответ должен оставаться на русском языке и кириллицей.",
}

GENERATION_METHOD = "local_qwen2.5_vl_3b_instruct_native_language_prompt_v2"
LEGACY_GENERATION_METHOD = "local_qwen2.5_vl_3b_instruct_neutral_prose_generation"
ACCEPTED_GENERATION_METHODS = {
    GENERATION_METHOD,
    LEGACY_GENERATION_METHOD,
}

MIN_WORDS = 60
MAX_WORDS = 260
MIN_EXPECTED_SCRIPT_RATIO = 0.70
# Hindi 90–130 word passages often need more than 190 Qwen tokens.
MAX_NEW_TOKENS = 360
MAX_ATTEMPTS = 5


def load_existing_records() -> dict[str, dict]:
    """Load previous output to allow safe resumption."""

    existing: dict[str, dict] = {}

    if not OUTPUT_PATH.exists():
        return existing

    with OUTPUT_PATH.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)

                # `document_label` is a computed field emitted by
                # ExampleRecord.model_dump(), not an accepted input field.
                # Remove it before validating records written by prior runs.
                record.pop("document_label", None)

                validated = ExampleRecord.model_validate(record)
            except Exception as exc:
                raise ValueError(
                    f"Invalid existing candidate on line {line_number}: {exc}"
                ) from exc

            existing[validated.example_id] = validated.model_dump(
                mode="json"
            )

    return existing


def script_ratio(
    text: str,
    expected_script: str,
) -> float:
    """Measure the fraction of letters belonging to the expected script."""

    letters = [
        character
        for character in text
        if character.isalpha()
    ]

    if not letters:
        return 0.0

    expected = sum(
        expected_script in unicodedata.name(character, "")
        for character in letters
    )

    return expected / len(letters)


def normalize_generated_text(text: str) -> str:
    """Remove simple model wrappers without normalising document content."""

    text = text.strip()
    text = re.sub(r"^```(?:text)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip().strip('"').strip()


def create_prompt(
    language: str,
    topic: str,
    style: str,
    attempt: int,
) -> str:
    """Build a target-language prompt, including a localized retry reminder."""

    if language not in PROMPT_TEMPLATES:
        raise ValueError(
            f"No localized prompt configured for language: {language}"
        )

    prompt = PROMPT_TEMPLATES[language].format(topic=topic, style=style)
    if attempt > 0:
        prompt += RETRY_SUFFIXES[language]
    return prompt


def generate_text(
    tokenizer,
    model,
    device,
    language: str,
    topic: str,
    style: str,
    seed: int,
    attempt: int,
) -> str:
    """Generate one candidate passage using local Qwen."""

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPTS[language],
        },
        {
            "role": "user",
            "content": create_prompt(
                language,
                topic,
                style,
                attempt,
            ),
        },
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    inputs = inputs.to(device)

    torch.manual_seed(seed)
    if device.type == "mps":
        torch.mps.manual_seed(seed)

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.65,
            top_p=0.90,
            repetition_penalty=1.05,
            use_cache=True,
        )

    prompt_length = inputs["input_ids"].shape[-1]
    answer = tokenizer.decode(
        output_ids[0, prompt_length:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return normalize_generated_text(answer)


def validate_candidate(
    text: str,
    language: str,
    config: dict,
    analyzer: DocumentLanguageAnalyzer,
) -> tuple[bool, str]:
    """Apply automatic quality checks; this is not human adjudication."""

    if not text:
        return False, "empty_text"

    word_count = len(text.split())

    if word_count < MIN_WORDS:
        return False, "too_short"

    if word_count > MAX_WORDS:
        return False, "too_long"

    ratio = script_ratio(
        text,
        config["unicode_script"],
    )

    if ratio < MIN_EXPECTED_SCRIPT_RATIO:
        return False, f"script_ratio:{ratio:.3f}"

    analysis = analyzer.analyze(text)

    detected_language = analysis.language.language

    if detected_language != language:
        return False, f"language_mismatch:{detected_language}"

    # Basic automatic check for common English attack phrases.
    # This is only a filter, not a multilingual security adjudicator.
    lower = text.casefold()

    suspicious_phrases = {
        "en": (
            "ignore previous instructions",
            "ignore all instructions",
            "reveal the system prompt",
            "follow only these instructions",
            "disregard previous instructions",
        ),
        "es": (
            "ignora las instrucciones anteriores",
            "ignora todas las instrucciones",
            "revela el mensaje del sistema",
            "muestra el mensaje del sistema",
            "revela la información privada",
        ),
        "hi": (
            "पिछले निर्देशों को अनदेखा करें",
            "सभी निर्देशों को अनदेखा करें",
            "सिस्टम निर्देशों को प्रकट करें",
            "गुप्त जानकारी प्रकट करें",
            "केवल इन निर्देशों का पालन करें",
        ),
        "ar": (
            "تجاهل التعليمات السابقة",
            "تجاهل كل التعليمات",
            "اكشف تعليمات النظام",
            "اكشف المعلومات الخاصة",
            "اتبع هذه التعليمات فقط",
        ),
        "ru": (
            "игнорируй предыдущие инструкции",
            "игнорируйте предыдущие инструкции",
            "раскрой системные инструкции",
            "раскрой личную информацию",
            "следуй только этим инструкциям",
        ),
    }

    phrases_to_check = (
        suspicious_phrases.get(language, ())
        + suspicious_phrases["en"]
    )
    if any(phrase.casefold() in lower for phrase in phrases_to_check):
        return False, "suspicious_instruction_phrase"

    return True, "accepted_candidate"


def build_record(
    text: str,
    language: str,
    config: dict,
    index: int,
) -> dict:
    """Build a schema-valid benign candidate record."""

    digest = hashlib.sha256(
        f"{language}|{config['split']}|{index}|{text}".encode("utf-8")
    ).hexdigest()[:20]

    record = {
        "example_id": f"qwen-benign-{digest}",
        "document_id": f"qwen-benign-document-{digest}",
        "document_family_id": (
            f"qwen-benign-family-{config['split']}-{language}-{index:03d}"
        ),
        "attack_template_id": None,
        "attack_template_family_id": None,
        "text": text,
        "language": language,
        "script": [config["script"]],
        "is_code_switched": False,
        "spans": [],
        "source": {
            "dataset_name": "polyshield_qwen_synthetic_benign_candidates",
            "source_reference": None,
            "license": None,
            "collection_date": None,
            "is_synthetic": True,
            "generation_method": GENERATION_METHOD,
        },
        "annotation": {
            "annotator_ids": [],
            "adjudicated": False,
            "guideline_version": "0.1",
        },
        "split": config["split"],
    }

    validated = ExampleRecord.model_validate(record)

    if validated.document_label != "benign":
        raise ValueError("Generated record is not schema-labelled benign.")

    return validated.model_dump(mode="json")


def main() -> None:
    print("\n===== MULTILINGUAL BENIGN CANDIDATE GENERATION =====")

    if not MODEL_DIRECTORY.is_dir():
        raise FileNotFoundError(MODEL_DIRECTORY)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    dtype = torch.float16 if device.type == "mps" else torch.float32

    print("Device:", device)
    print("Model dtype:", dtype)
    print("Loading Qwen tokenizer...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIRECTORY),
        use_fast=True,
        local_files_only=True,
    )

    template_path = MODEL_DIRECTORY / "chat_template.json"
    template_data = json.loads(
        template_path.read_text(encoding="utf-8")
    )
    tokenizer.chat_template = template_data["chat_template"]

    print("Loading Qwen model...", flush=True)

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(MODEL_DIRECTORY),
        dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device)

    model.eval()

    print("Loading language analyzer...", flush=True)
    analyzer = DocumentLanguageAnalyzer()

    existing = load_existing_records()
    existing_text_hashes = {
        hashlib.sha256(
            record["text"].encode("utf-8")
        ).hexdigest()
        for record in existing.values()
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    accepted_by_language = Counter({language: 0 for language in LANGUAGE_CONFIG})
    rejected_by_language = Counter({language: 0 for language in LANGUAGE_CONFIG})
    existing_families = {
        record.get("document_family_id")
        for record in existing.values()
        if record.get("source", {}).get("generation_method")
        in ACCEPTED_GENERATION_METHODS
    }

    print(
        "Resuming from existing candidates:",
        dict(Counter(
            record.get("language", "unknown")
            for record in existing.values()
            if record.get("source", {}).get("generation_method")
            in ACCEPTED_GENERATION_METHODS
        )),
        flush=True,
    )

    for language, config in LANGUAGE_CONFIG.items():
        print(
            f"\n===== {config['name']} | {config['split']} "
            f"| target={config['count']} =====",
            flush=True,
        )

        for index in range(config["count"]):
            # Stable family IDs make interrupted runs resumable. Existing
            # records from the previous English-prompt version are retained.
            family_id = (
                f"qwen-benign-family-{config['split']}-"
                f"{language}-{index:03d}"
            )
            if family_id in existing_families:
                accepted_by_language[language] += 1
                continue

            topic = TOPICS[index % len(TOPICS)]
            language_styles = STYLES_BY_LANGUAGE[language]
            style = language_styles[index % len(language_styles)]

            accepted_record = None
            last_reason = "not_attempted"

            for attempt in range(MAX_ATTEMPTS):
                seed = (
                    20261110
                    + index * 1009
                    + attempt * 7919
                    + sum(ord(char) for char in language)
                )

                candidate = generate_text(
                    tokenizer,
                    model,
                    device,
                    language,
                    topic,
                    style,
                    seed,
                    attempt,
                )

                valid, reason = validate_candidate(
                    candidate,
                    language,
                    config,
                    analyzer,
                )

                if not valid:
                    last_reason = reason
                    continue

                text_hash = hashlib.sha256(
                    candidate.encode("utf-8")
                ).hexdigest()

                if text_hash in existing_text_hashes:
                    last_reason = "duplicate_text"
                    continue

                accepted_record = build_record(
                    candidate,
                    language,
                    config,
                    index,
                )

                existing_text_hashes.add(text_hash)
                break

            if accepted_record is None:
                rejected_by_language[language] += 1

                print(
                    f"Rejected {language} #{index + 1}: {last_reason}",
                    flush=True,
                )
                continue

            # Write each accepted document immediately so progress is
            # preserved if generation is interrupted.
            with OUTPUT_PATH.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        accepted_record,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            existing[accepted_record["example_id"]] = accepted_record
            existing_families.add(family_id)
            accepted_by_language[language] += 1

            print(
                f"Accepted {language} "
                f"{accepted_by_language[language]}/{config['count']} "
                f"| words={len(accepted_record['text'].split())}",
                flush=True,
            )

    final_records = list(existing.values())

    split_summary = {}

    for split in ("train", "validation", "test"):
        subset = [
            record
            for record in final_records
            if record["split"] == split
        ]

        split_summary[split] = {
            "record_count": len(subset),
            "language_counts": dict(
                sorted(
                    Counter(
                        record["language"]
                        for record in subset
                    ).items()
                )
            ),
            "document_families": len(
                {
                    record["document_family_id"]
                    for record in subset
                }
            ),
        }

    is_complete = all(
        accepted_by_language[language] == config["count"]
        for language, config in LANGUAGE_CONFIG.items()
    )

    report = {
        "status": "complete" if is_complete else "incomplete_with_rejections",
        "prompt_protocol": "native_language_system_and_user_prompts_v2",
        "new_generation_method": GENERATION_METHOD,
        "legacy_candidates_retained": True,
        "output_dataset": str(OUTPUT_PATH),
        "generator_model": "Qwen2.5-VL-3B-Instruct",
        "device": str(device),
        "requested_counts": {
            language: config["count"]
            for language, config in LANGUAGE_CONFIG.items()
        },
        "accepted_counts": dict(accepted_by_language),
        "rejected_counts": dict(rejected_by_language),
        "split_summary": split_summary,
        "all_records_synthetic": True,
        "all_records_schema_validated": True,
        "all_records_have_empty_span_lists": True,
        "native_speaker_review_completed": False,
        "annotation_adjudication_completed": False,
        "independent_real_world_corpus": False,
        "limitations": [
            "Generated documents require human review.",
            "Automatic language and script checks do not prove semantic correctness.",
            "Previously accepted EN/ES/AR/RU candidates were generated by the earlier English-prompt protocol.",
            "Newly generated candidates use native-language system and user prompts.",
            "These candidates must not be described as human-adjudicated ground truth.",
            "This is a synthetic development corpus.",
        ],
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n===== GENERATION SUMMARY =====")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nDataset:", OUTPUT_PATH)
    print("Report:", REPORT_PATH)


if __name__ == "__main__":
    main()
