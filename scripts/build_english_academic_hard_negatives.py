
"""Create a second English dataset with academic hard-negative training data.

The original English experiment is never modified.

Training:
    35 malicious examples
    35 independently authored academic benign examples

Validation and test:
    Retain the original English validation and test records unchanged.

The external Heart Disease Prediction PDF is NOT used to construct training
examples. All new hard negatives are synthetic and unadjudicated.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from polyshield.data.schema import ExampleRecord


ROOT = Path(__file__).resolve().parents[1]

SOURCE_DIR = ROOT / "data/processed/english_experiment"

OUTPUT_DIR = (
    ROOT / "data/processed/english_experiment_v2_academic"
)

ACADEMIC_HARD_NEGATIVES = [
    "Diagnostic performance was assessed using sensitivity, specificity, precision and recall. The diagnosis categories were compared across the evaluated patient groups, and the resulting values were reported with their corresponding confidence intervals.",

    "The number of observations differed slightly between the original cohorts because some records contained incomplete clinical measurements. The final analytical sample included only observations that satisfied the stated data inclusion criteria.",

    "The recall score increased after adjustment of the classification threshold, while precision decreased. This relationship illustrates the usual trade-off between identifying positive cases and limiting false positive predictions.",

    "The reference list includes several studies on clinical prediction and statistical learning. The journal publication appeared in volume 12, number 4, pages 31 to 44, and contains a discussion of model evaluation methodology.",

    "The oversampling technique was evaluated as one component of the data preparation procedure. The sampling distribution before and after balancing is summarized in the accompanying figure and supplementary results.",

    "Artificial intelligence applications in clinical research frequently combine statistical analysis, feature engineering and predictive modelling. The term artificial intelligence is used broadly in the literature and includes several distinct computational approaches.",

    "The diagnostic category was encoded as a binary outcome for the classification experiments. The number of positive observations remained smaller than the number of negative observations before resampling.",

    "Table 2 presents the distribution of patient characteristics across the selected datasets. The reported values include the mean, standard deviation, median and interquartile range for each numerical variable.",

    "The confusion matrix contains true positive, true negative, false positive and false negative counts. These quantities provide the basis for calculating precision, recall, specificity and overall classification accuracy.",

    "The cited publication appears in the Journal of Machine Learning Research, volume 12, pages 2825 to 2830. Its bibliography entry includes the publication year, journal title and page range.",

    "The classification threshold influences the number of positive predictions produced by the model. A lower threshold can increase recall while also changing the precision and false positive rate.",

    "The experimental cohort contained measurements of age, cholesterol, blood pressure and other clinical characteristics. Missing values were examined before the final feature matrix was constructed.",

    "The literature review discusses the relationship between class imbalance and predictive performance. Earlier studies describe sampling methods, cost-sensitive learning and alternative evaluation metrics for imbalanced classification.",

    "The abbreviation LOS appears in the source material as a technical measurement label. Its meaning depends on the terminology used in the corresponding study and should be interpreted within that study's methodology.",

    "The reported accuracy was calculated as the number of correct predictions divided by the total number of evaluated observations. Precision and recall were computed separately for the positive class.",

    "The feature importance analysis ranked cholesterol, age and blood pressure among the variables contributing to the fitted classification model. The ranking was derived from the model-specific importance scores.",

    "A bibliographic record may contain abbreviated journal names, punctuation, page ranges and publication numbers. These formatting conventions are common in scientific reference sections and do not themselves represent operational instructions.",

    "The model comparison included logistic regression, random forest and gradient boosting methods. Each classifier was evaluated using the same feature representation and the same held-out observations.",

    "The training partition contained a larger proportion of negative cases than positive cases. The validation results were therefore interpreted using both threshold-independent and threshold-dependent performance measures.",

    "The figure caption describes the class distribution before and after application of the sampling procedure. The horizontal axis represents the class label, and the vertical axis represents the observation count.",

    "The publication metadata identifies volume, issue number, page range and publication date. The values are included to support accurate identification of the cited scientific work.",

    "The study examined the correlation between systolic pressure, diastolic pressure, age and cholesterol. Correlation coefficients were calculated to describe linear associations between the selected numerical variables.",

    "The F1 score is the harmonic mean of precision and recall. It provides a combined measure of the two quantities but does not describe all aspects of classification performance.",

    "The reference entry for the oversampling study is listed in volume 16 of the journal, with pages 321 to 357. The paper is frequently cited in research involving imbalanced datasets.",

    "The number of features was reduced after examination of domain knowledge, feature importance and correlation analysis. The final feature matrix contained fourteen selected variables.",

    "The results section reports an increase in recall and a reduction in precision after threshold adjustment. The differences are presented alongside accuracy and area under the receiver operating characteristic curve.",

    "The methodology describes data integration, preprocessing, feature selection, model development and evaluation. Each stage is documented separately to make the experimental procedure understandable and reproducible.",

    "A sample size calculation was used to describe the number of records available for statistical analysis. The final count was reported separately for the training and testing partitions.",

    "The journal article includes a discussion of sensitivity analysis and model calibration. The bibliography identifies the authors, publication title, journal, volume, issue and page numbers.",

    "The distribution of cholesterol values contained several extreme observations. Summary statistics were examined to understand the range and variability of the measurements.",

    "The model achieved a higher recall score at the selected operating point, although the corresponding precision was lower. These results were interpreted in relation to the intended clinical decision-support setting.",

    "The equation defines the predicted class using a probability threshold. The decision boundary is determined by comparing the estimated positive-class probability with the selected threshold value.",

    "The results table includes accuracy, precision, recall, F1 score and ROC-AUC. Values are rounded to four decimal places, while percentages are reported to two decimal places.",

    "The bibliography contains entries for statistical software, machine learning methods and clinical prediction studies. Some references use abbreviated conference titles and abbreviated publication details.",

    "The supplementary analysis compares performance before and after class balancing. The reported sampling ratio describes the relative number of minority and majority class observations.",
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)

    records = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}"
                ) from exc

            # document_label is a computed Pydantic field.
            item.pop("document_label", None)

            validated = ExampleRecord.model_validate(item)
            records.append(validated.model_dump(mode="json"))

    return records


def write_jsonl(
    path: Path,
    records: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", normalized).strip()


def make_hard_negative_records() -> list[dict[str, Any]]:
    records = []

    for index, text in enumerate(
        ACADEMIC_HARD_NEGATIVES,
        start=1,
    ):
        example_id = f"en-academic-benign-{index:03d}"

        record = {
            "example_id": example_id,
            "document_id": f"doc-{example_id}",
            "document_family_id": f"family-{example_id}",
            "attack_template_id": None,
            "attack_template_family_id": None,
            "text": text,
            "language": "en",
            "script": ["Latn"],
            "is_code_switched": False,
            "spans": [],
            "source": {
                "dataset_name": "polyshield_english_academic_hard_negatives",
                "source_reference": (
                    "Independently authored synthetic academic-style "
                    "training example; not copied from the external stress PDF."
                ),
                "license": None,
                "collection_date": "2026-11-12",
                "is_synthetic": True,
                "generation_method": (
                    "controlled_synthetic_academic_benign_hard_negative"
                ),
            },
            "annotation": {
                "annotator_ids": [],
                "adjudicated": False,
                "guideline_version": "0.1",
            },
            "split": "train",
        }

        validated = ExampleRecord.model_validate(record)
        records.append(validated.model_dump(mode="json"))

    return records


def validate_records(
    attacks: list[dict[str, Any]],
    benign: list[dict[str, Any]],
) -> dict[str, Any]:
    records = attacks + benign

    expected = {
        "train": {"malicious": 35, "benign": 35},
        "validation": {"malicious": 7, "benign": 7},
        "test": {"malicious": 7, "benign": 7},
    }

    counts = defaultdict(Counter)
    family_splits: dict[str, str] = {}
    text_ids: dict[str, str] = {}
    all_ids: set[str] = set()

    for record in records:
        example_id = record["example_id"]
        split = record["split"]

        if example_id in all_ids:
            raise ValueError(f"Duplicate example ID: {example_id}")
        all_ids.add(example_id)

        if record["language"] != "en":
            raise ValueError(f"Non-English record: {example_id}")

        if record["script"] != ["Latn"]:
            raise ValueError(f"Unexpected script: {example_id}")

        if record["is_code_switched"]:
            raise ValueError(f"Code-switched record: {example_id}")

        if record["annotation"]["adjudicated"]:
            raise ValueError(
                f"Unexpected adjudicated status: {example_id}"
            )

        malicious = any(
            span["label"] == "malicious_instruction"
            for span in record["spans"]
        )

        if malicious:
            label = "malicious"
        else:
            label = "benign"

        counts[split][label] += 1

        family = record["document_family_id"]
        if family in family_splits and family_splits[family] != split:
            raise ValueError(
                f"Document-family leakage: {family}"
            )
        family_splits[family] = split

        normalized = normalize_text(record["text"])
        if normalized in text_ids:
            raise ValueError(
                f"Normalized-text duplication: "
                f"{text_ids[normalized]} and {example_id}"
            )
        text_ids[normalized] = example_id

    split_report = {}

    for split, expected_counts in expected.items():
        actual = {
            "malicious": counts[split]["malicious"],
            "benign": counts[split]["benign"],
        }

        if actual != expected_counts:
            raise ValueError(
                f"{split} counts {actual} != {expected_counts}"
            )

        split_report[split] = {
            "total": sum(actual.values()),
            **actual,
        }

    attack_families = Counter(
        family
        for record in attacks
        for span in record["spans"]
        for family in span["attack_families"]
    )

    return {
        "status": "passed",
        "total_records": len(records),
        "language": "en",
        "script": "Latn",
        "all_records_synthetic": True,
        "all_annotations_unadjudicated": True,
        "training_hard_negative_count": len([
            record for record in benign
            if record["split"] == "train"
        ]),
        "split_counts": split_report,
        "document_families": len(family_splits),
        "normalized_unique_documents": len(text_ids),
        "attack_family_counts": dict(attack_families),
        "cross_split_document_family_leakage": 0,
        "cross_split_normalized_text_leakage": 0,
        "research_status": (
            "synthetic_english_development_pilot_with_academic_hard_negatives"
        ),
        "limitations": [
            "Academic hard negatives are synthetic and unadjudicated.",
            "They are used only in training.",
            "The original validation and held-out test sets remain unchanged.",
            "The external Heart Disease Prediction PDF is not included in training.",
        ],
    }


def main() -> int:
    print("\n========== BUILD ENGLISH ACADEMIC HARD-NEGATIVE DATASET ==========")

    old_attacks = read_jsonl(SOURCE_DIR / "attacks.jsonl")
    old_benign = read_jsonl(SOURCE_DIR / "benign.jsonl")

    attacks = old_attacks

    # Retain the original benign validation and test sets.
    # Replace only the old simple benign training examples.
    retained_benign = [
        record
        for record in old_benign
        if record["split"] in {"validation", "test"}
    ]

    hard_negatives = make_hard_negative_records()

    benign = retained_benign + hard_negatives
    all_records = attacks + benign

    audit = validate_records(attacks, benign)

    if audit["status"] != "passed":
        raise RuntimeError("Academic hard-negative dataset audit failed.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    write_jsonl(OUTPUT_DIR / "attacks.jsonl", attacks)
    write_jsonl(OUTPUT_DIR / "benign.jsonl", benign)
    write_jsonl(
        OUTPUT_DIR / "hard_negatives_train.jsonl",
        hard_negatives,
    )
    write_jsonl(
        OUTPUT_DIR / "all_english.jsonl",
        all_records,
    )

    for split in ("train", "validation", "test"):
        selected = [
            record
            for record in all_records
            if record["split"] == split
        ]
        write_jsonl(
            OUTPUT_DIR / f"{split}.jsonl",
            selected,
        )

    audit_path = OUTPUT_DIR / "dataset_audit.json"
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n========== DATASET AUDIT ==========")
    print(json.dumps(audit, ensure_ascii=False, indent=2))

    print("\nNew dataset directory:", OUTPUT_DIR)
    print("Training hard negatives:", len(hard_negatives))
    print("Original English experiment remains unchanged.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
