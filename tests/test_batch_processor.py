"""Tests for batch CSV processing, invalid row handling, and sanitized exports."""

from __future__ import annotations

import pandas as pd

from services.analyzer import PIIDetectionService
from services.anonymizer import PIIAnonymizationService
from services.batch_processor import process_dataframe
from utils.export_utils import prepare_redacted_export_df


def test_batch_processing_handles_valid_and_invalid_rows_without_dropping(
    detector: PIIDetectionService,
    anonymizer: PIIAnonymizationService,
) -> None:
    df = pd.DataFrame(
        [
            {"ticket_id": "R1", "body": "Rahul Sharma emailed rahul@example.com from Pune."},
            {"ticket_id": "R2", "body": None},
            {"ticket_id": "R3", "body": "   "},
            {"ticket_id": "R4", "body": "My account is ACC-2026-001 and phone +91 9876543210."},
            {"ticket_id": "R5", "body": "How do I reset my password?"},
        ]
    )

    summary = process_dataframe(
        df=df,
        text_column="body",
        id_column="ticket_id",
        detector=detector,
        anonymizer=anonymizer,
        redaction_method="replace",
    )

    assert summary.total_records == 5
    assert summary.succeeded_records == 3
    assert summary.failed_records == 2
    assert summary.records_with_pii == 2
    assert len(summary.results_df) == 5

    r1 = summary.results_df.loc[summary.results_df["record_id"] == "R1"].iloc[0]
    assert r1["status"] == "processed"
    assert "Rahul Sharma" not in r1["redacted_text"]
    assert "rahul@example.com" not in r1["redacted_text"]
    assert r1["detected_entity_count"] >= 3

    r2 = summary.results_df.loc[summary.results_df["record_id"] == "R2"].iloc[0]
    assert r2["status"] == "failed"
    assert "Missing text" in r2["error"]

    r3 = summary.results_df.loc[summary.results_df["record_id"] == "R3"].iloc[0]
    assert r3["status"] == "failed"
    assert "Empty" in r3["error"]

    export_df = prepare_redacted_export_df(summary.results_df)
    assert "body" not in export_df.columns
    assert "redacted_text" in export_df.columns
    assert "Rahul Sharma" not in export_df.to_csv(index=False)
