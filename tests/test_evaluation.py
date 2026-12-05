"""Tests for ground-truth validation and FP/FN evaluation metrics."""

from __future__ import annotations

from config import GROUND_TRUTH_PATH, SYNTHETIC_CSV_PATH
from services.analyzer import PIIDetectionService
from services.evaluation import (
    GroundTruthEntity,
    GroundTruthRecord,
    evaluate_detector,
    load_and_validate_ground_truth,
)


def test_synthetic_dataset_and_ground_truth_offsets_are_valid() -> None:
    assert SYNTHETIC_CSV_PATH.exists()
    assert GROUND_TRUTH_PATH.exists()
    records = load_and_validate_ground_truth(GROUND_TRUTH_PATH)
    assert len(records) >= 100
    for rec in records:
        for ent in rec.entities:
            assert rec.text[ent.start : ent.end] == ent.expected_value


def test_evaluation_computes_tp_fp_fn_accurately(
    detector: PIIDetectionService,
) -> None:
    # Construct controlled records producing known TP, FP, and FN outcomes
    records = [
        GroundTruthRecord(
            record_id="EVAL-1",
            text="Email rahul@example.com and visit Goa.",
            entities=(
                GroundTruthEntity("EMAIL_ADDRESS", 6, 23, "rahul@example.com"),
                # Intentionally omit LOCATION for "Goa" or test missed lowercase:
            ),
        ),
        GroundTruthRecord(
            record_id="EVAL-2",
            text="hi rahul sent ticket about ACC-2026-001",
            entities=(
                GroundTruthEntity("PERSON", 3, 8, "rahul"),  # lowercase FN
                GroundTruthEntity("ACCOUNT_ID", 27, 39, "ACC-2026-001"),  # TP
            ),
        ),
    ]

    report = evaluate_detector(
        detector=detector,
        records=records,
        entities=["EMAIL_ADDRESS", "PERSON", "ACCOUNT_ID", "LOCATION"],
        confidence_threshold=0.40,
    )

    assert report.per_entity_exact["EMAIL_ADDRESS"].true_positives == 1
    assert report.per_entity_exact["ACCOUNT_ID"].true_positives == 1
    assert report.per_entity_exact["PERSON"].false_negatives == 1
    assert report.per_entity_exact["LOCATION"].false_positives >= 1
    assert len(report.fn_examples) >= 1
    assert len(report.fp_examples) >= 1
    assert 0.0 <= report.overall_exact.f1_score <= 1.0
