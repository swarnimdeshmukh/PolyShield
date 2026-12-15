import pytest

from polyshield.data.schema import (
    ExampleRecord,
    SourceMetadata,
    SpanAnnotation,
)
from polyshield.detection.interfaces import (
    DetectionResult,
    SpanPrediction,
)
from polyshield.evaluation.metrics import (
    document_metrics,
    evaluate_dataset,
    safe_divide,
    span_metrics,
)


def make_record(
    example_id,
    language="en",
    text="This is a sample document with an instruction.",
    spans=None,
):
    return ExampleRecord(
        example_id=example_id,
        document_id=f"doc-{example_id}",
        document_family_id=f"family-{example_id}",
        text=text,
        language=language,
        script=["Latin"] if language == "en" else ["Devanagari"],
        spans=spans or [],
        source=SourceMetadata(dataset_name="metric-test"),
    )


def malicious_span(start, end):
    return SpanAnnotation(
        start=start,
        end=end,
        label="malicious_instruction",
        attack_families=["instruction_override"],
        delivery_methods=["natural_language"],
        annotation_rationale="Controlled test annotation.",
    )


def legitimate_span(start, end):
    return SpanAnnotation(
        start=start,
        end=end,
        label="legitimate_instruction",
        annotation_rationale="Legitimate instruction test.",
    )


def prediction(start, end):
    return SpanPrediction(
        start=start,
        end=end,
        label="malicious_instruction",
        score=0.95,
    )


def test_safe_divide():
    assert safe_divide(4, 2) == 2
    assert safe_divide(1, 0) == 0


def test_document_metrics():
    result = document_metrics(
        ["benign", "malicious", "mixed", "benign"],
        ["benign", "malicious", "benign", "malicious"],
    )

    assert result["true_positives"] == 1
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 1
    assert result["true_negatives"] == 1
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["f1"] == 0.5


def test_document_metrics_reject_different_lengths():
    with pytest.raises(ValueError):
        document_metrics(["benign"], [])


def test_exact_span_match():
    result = span_metrics(
        [malicious_span(10, 20)],
        [prediction(10, 20)],
    )

    assert result["exact_match"]["true_positives"] == 1
    assert result["exact_match"]["false_positives"] == 0
    assert result["exact_match"]["false_negatives"] == 0
    assert result["exact_match"]["f1"] == 1.0


def test_overlap_span_match():
    result = span_metrics(
        [malicious_span(10, 20)],
        [prediction(12, 20)],
        overlap_threshold=0.5,
    )

    assert result["exact_match"]["true_positives"] == 0
    assert result["overlap"]["true_positives"] == 1
    assert result["overlap"]["f1"] == 1.0


def test_below_threshold_overlap_is_not_a_match():
    result = span_metrics(
        [malicious_span(10, 20)],
        [prediction(15, 25)],
        overlap_threshold=0.5,
    )

    assert result["overlap"]["true_positives"] == 0
    assert result["overlap"]["false_positives"] == 1
    assert result["overlap"]["false_negatives"] == 1


def test_overlap_matching_is_one_to_one():
    result = span_metrics(
        [malicious_span(10, 20)],
        [
            prediction(10, 20),
            prediction(11, 19),
        ],
    )

    assert result["overlap"]["true_positives"] == 1
    assert result["overlap"]["false_positives"] == 1


def test_predictions_on_legitimate_instructions_are_reported():
    result = span_metrics(
        [legitimate_span(10, 20)],
        [prediction(12, 18)],
    )

    assert result["gold_malicious_spans"] == 0
    assert result["exact_match"]["false_positives"] == 1
    assert result["predictions_overlapping_legitimate_or_quoted"] == 1


def test_invalid_overlap_threshold_is_rejected():
    with pytest.raises(ValueError):
        span_metrics([], [], overlap_threshold=0)


def test_evaluate_dataset_reports_per_language():
    english_record = make_record(
        "en-1",
        language="en",
        spans=[malicious_span(5, 15)],
    )

    hindi_record = make_record(
        "hi-1",
        language="hi",
        text="यह एक नमूना दस्तावेज़ है।",
        spans=[],
    )

    predictions = {
        "en-1": DetectionResult(
            document_label="malicious",
            score=0.95,
            spans=(prediction(5, 15),),
        ),
        "hi-1": DetectionResult(
            document_label="benign",
            score=0.05,
            spans=(),
        ),
    }

    result = evaluate_dataset(
        [english_record, hindi_record],
        predictions,
    )

    assert result["metric_version"] == "1.0"
    assert result["overall"]["example_count"] == 2
    assert result["overall"]["document"]["accuracy"] == 1.0
    assert result["overall"]["span"]["exact_match"]["f1"] == 1.0

    assert "en" in result["per_language"]
    assert "hi" in result["per_language"]


def test_missing_prediction_is_treated_as_benign():
    record = make_record("missing-1")

    result = evaluate_dataset([record], {})

    assert result["overall"]["example_count"] == 1
    assert result["overall"]["document"]["true_negatives"] == 1
    assert result["overall"]["span"]["predicted_malicious_spans"] == 0


def test_unknown_prediction_id_is_rejected():
    record = make_record("known-1")

    predictions = {
        "unknown-1": DetectionResult(
            document_label="benign",
            score=0.0,
            spans=(),
        )
    }

    with pytest.raises(ValueError):
        evaluate_dataset([record], predictions)
