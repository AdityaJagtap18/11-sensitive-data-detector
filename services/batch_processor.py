"""Batch CSV processing service for PII detection and anonymization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from config import DEFAULT_ANONYMIZATION_METHOD, DEFAULT_CONFIDENCE_THRESHOLD, SUPPORTED_ENTITIES
from services.analyzer import DetectedEntity, PIIDetectionService
from services.anonymizer import PIIAnonymizationService
from utils.text_utils import safe_error_summary


@dataclass
class BatchProcessingSummary:
    """Structured summary and outputs of a batch CSV processing run."""

    results_df: pd.DataFrame
    detections_records: list[dict[str, object]]
    total_records: int
    succeeded_records: int
    failed_records: int
    records_with_pii: int
    total_entities_detected: int
    total_redactions_performed: int
    entity_counts_by_type: dict[str, int]


def process_dataframe(
    df: pd.DataFrame,
    text_column: str,
    detector: PIIDetectionService,
    anonymizer: PIIAnonymizationService,
    id_column: str | None = None,
    entities: Iterable[str] | None = None,
    anonymize_entities: Iterable[str] | None = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    redaction_method: str = DEFAULT_ANONYMIZATION_METHOD,
    partial_mask: bool = False,
) -> BatchProcessingSummary:
    """Detect and redact PII across all rows of a DataFrame.

    Invalid or empty rows are recorded with ``status='failed'`` rather than
    aborting the batch or silently dropping records.
    """
    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' was not found in the uploaded CSV.")

    selected_entities = tuple(entities or SUPPORTED_ENTITIES)
    selected_anonymize = tuple(anonymize_entities or selected_entities)

    rows_out: list[dict[str, object]] = []
    detections_records: list[dict[str, object]] = []
    entity_counts_by_type: dict[str, int] = {e: 0 for e in SUPPORTED_ENTITIES}

    succeeded = 0
    failed = 0
    records_with_pii = 0
    total_entities = 0
    total_redactions = 0

    for idx, row in df.iterrows():
        if id_column and id_column in df.columns and not pd.isna(row[id_column]):
            record_id = str(row[id_column])
        else:
            record_id = str(idx)

        raw_val = row[text_column]
        if pd.isna(raw_val):
            failed += 1
            rows_out.append(
                {
                    "record_id": record_id,
                    "redacted_text": "",
                    "detected_entity_count": 0,
                    "detected_entity_types": "",
                    "detected_entities_detail": "",
                    "redactions_performed": 0,
                    "status": "failed",
                    "error": "Missing text value (NaN/null)",
                }
            )
            continue

        if not isinstance(raw_val, str):
            raw_text = str(raw_val)
        else:
            raw_text = raw_val

        if not raw_text.strip():
            failed += 1
            rows_out.append(
                {
                    "record_id": record_id,
                    "redacted_text": "",
                    "detected_entity_count": 0,
                    "detected_entity_types": "",
                    "detected_entities_detail": "",
                    "redactions_performed": 0,
                    "status": "failed",
                    "error": "Empty or whitespace-only text",
                }
            )
            continue

        try:
            detection = detector.detect(
                text=raw_text,
                entities=selected_entities,
                confidence_threshold=confidence_threshold,
            )
            anon = anonymizer.anonymize(
                text=raw_text,
                detected_entities=detection.entities,
                method=redaction_method,
                entities_to_anonymize=selected_anonymize,
                partial_mask=partial_mask,
            )
            succeeded += 1

            if detection.has_pii:
                records_with_pii += 1
            total_entities += detection.entity_count
            total_redactions += anon.redactions_performed

            for ent in detection.entities:
                entity_counts_by_type[ent.entity_type] = (
                    entity_counts_by_type.get(ent.entity_type, 0) + 1
                )
                detections_records.append(
                    {
                        "record_id": record_id,
                        "entity_type": ent.entity_type,
                        "score": ent.score,
                        "start": ent.start,
                        "end": ent.end,
                        "span_length": ent.end - ent.start,
                        "recognizer": ent.recognizer_name,
                    }
                )

            entity_types_str = ", ".join(
                sorted({ent.entity_type for ent in detection.entities})
            )
            detail_str = "; ".join(
                _format_entity_detail(ent) for ent in detection.entities
            )

            rows_out.append(
                {
                    "record_id": record_id,
                    "redacted_text": anon.redacted_text,
                    "detected_entity_count": detection.entity_count,
                    "detected_entity_types": entity_types_str,
                    "detected_entities_detail": detail_str,
                    "redactions_performed": anon.redactions_performed,
                    "status": "processed",
                    "error": "",
                }
            )
        except Exception as exc:  # noqa: BLE001
            failed += 1
            rows_out.append(
                {
                    "record_id": record_id,
                    "redacted_text": "",
                    "detected_entity_count": 0,
                    "detected_entity_types": "",
                    "detected_entities_detail": "",
                    "redactions_performed": 0,
                    "status": "failed",
                    "error": f"Processing error: {safe_error_summary(exc)}",
                }
            )

    results_df = pd.DataFrame(rows_out)
    return BatchProcessingSummary(
        results_df=results_df,
        detections_records=detections_records,
        total_records=len(df),
        succeeded_records=succeeded,
        failed_records=failed,
        records_with_pii=records_with_pii,
        total_entities_detected=total_entities,
        total_redactions_performed=total_redactions,
        entity_counts_by_type=entity_counts_by_type,
    )


def _format_entity_detail(entity: DetectedEntity) -> str:
    """Format entity metadata without duplicating raw PII values into exports."""
    return f"{entity.entity_type}({entity.start}:{entity.end}, score={entity.score:.2f})"
