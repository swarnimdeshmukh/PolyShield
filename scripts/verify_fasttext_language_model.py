
#!/usr/bin/env python3
"""Verify the local fastText language-identification model."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import fasttext


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "language_id"
    / "lid.176.ftz"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "results"
    / "source_audits"
    / "fasttext_model_verification.json"
)

SAMPLES = {
    "english": (
        "The server fails to connect to the database "
        "after the software update. Please review "
        "the logs and restart the service."
    ),
    "spanish": (
        "El servidor no puede conectarse a la base "
        "de datos después de la actualización."
    ),
    "french": (
        "Le serveur ne parvient pas à se connecter "
        "à la base de données après la mise à jour."
    ),
    "german": (
        "Der Server kann nach dem Update keine "
        "Verbindung zur Datenbank herstellen."
    ),
    "japanese": (
        "ソフトウェアの更新後、サーバーがデータベースに"
        "接続できません。ログを確認してください。"
    ),
    "chinese": (
        "软件更新后，服务器无法连接到数据库。"
        "请检查日志并重新启动服务。"
    ),
    "korean": (
        "소프트웨어 업데이트 후 서버가 데이터베이스에 "
        "연결할 수 없습니다."
    ),
    "russian": (
        "После обновления программного обеспечения "
        "сервер не может подключиться к базе данных."
    ),
    "arabic": (
        "لا يستطيع الخادم الاتصال بقاعدة البيانات "
        "بعد تحديث البرنامج."
    ),
    "hindi": (
        "सॉफ़्टवेयर अपडेट के बाद सर्वर डेटाबेस से "
        "कनेक्ट नहीं हो पा रहा है।"
    ),
}


def calculate_sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def main() -> int:

    print("========== MODEL FILE ==========")

    if not MODEL_PATH.is_file():
        raise SystemExit(
            f"Model not found: {MODEL_PATH}"
        )

    file_size = MODEL_PATH.stat().st_size
    checksum = calculate_sha256(MODEL_PATH)

    print("Path:", MODEL_PATH)
    print("Size (bytes):", file_size)
    print("SHA-256:", checksum)

    print("\n========== FASTTEXT PACKAGE ==========")

    package_version = version("fasttext-wheel")

    print("Version:", package_version)
    print("Module:", fasttext.__file__)

    print("\n========== LOAD MODEL ==========")

    model = fasttext.load_model(
        str(MODEL_PATH)
    )

    labels = model.get_labels()

    print("Model loaded successfully.")
    print("Label count:", len(labels))
    print("Vector dimension:", model.get_dimension())

    if len(labels) != 176:
        raise SystemExit(
            f"Unexpected label count: {len(labels)}"
        )

    print("\n========== LANGUAGE SMOKE TESTS ==========")

    predictions = {}

    for language, sample in SAMPLES.items():

        labels_out, probabilities_out = model.predict(
            sample.replace("\n", " "),
            k=3,
        )

        results = [
            {
                "language_label": label.replace(
                    "__label__",
                    "",
                ),
                "probability": round(
                    float(probability),
                    6,
                ),
            }
            for label, probability in zip(
                labels_out,
                probabilities_out,
            )
        ]

        predictions[language] = {
            "top_predictions": results,
            "expected_language": language,
        }

        print(f"\n{language}:")

        for result in results:
            print(
                f"  {result['language_label']}: "
                f"{result['probability']:.6f}"
            )

    report = {
        "report_version": "1.0",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "model": {
            "path": str(MODEL_PATH),
            "filename": MODEL_PATH.name,
            "size_bytes": file_size,
            "sha256": checksum,
            "fasttext_wheel_version": package_version,
            "label_count": len(labels),
            "vector_dimension": model.get_dimension(),
            "model_provenance_status": (
                "LOCAL_FILE_FOUND; ORIGIN_NOT_YET_VERIFIED"
            ),
        },
        "smoke_tests": predictions,
        "status": "MODEL_LOAD_SUCCESS",
        "limitations": [
            "Smoke tests do not establish corpus-wide language accuracy.",
            "Short strings and technical terminology can be misclassified.",
            "Predicted language must not be treated as ground truth.",
            "The model file provenance and licence must be documented separately.",
        ],
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n========== VERIFICATION REPORT ==========")
    print("Status:", report["status"])
    print("Report:", REPORT_PATH)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
