"""Reusable PII anonymization service backed by Microsoft Presidio Anonymizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import ConflictResolutionStrategy, OperatorConfig

from config import DEFAULT_ANONYMIZATION_METHOD, REDACTION_METHODS, SUPPORTED_ENTITIES
from services.analyzer import DetectedEntity


@dataclass(frozen=True)
class AnonymizationResult:
    """Result of anonymizing a message while preserving the original text."""

    original_text: str
    redacted_text: str
    method: str
    anonymized_entity_types: tuple[str, ...]
    redactions_performed: int
    unredacted_selected_spans: tuple[str, ...]


class PIIAnonymizationService:
    """Applies Presidio AnonymizerEngine operators to detected PII spans."""

    def __init__(self) -> None:
        self.engine = AnonymizerEngine()

    @staticmethod
    def build_operators(
        method: str,
        entity_types: Iterable[str],
        partial_mask: bool = False,
    ) -> dict[str, OperatorConfig]:
        """Build Presidio ``OperatorConfig`` map for the selected redaction method."""
        if method not in REDACTION_METHODS:
            raise ValueError(
                f"Unsupported anonymization method '{method}'. "
                f"Expected one of {tuple(REDACTION_METHODS.keys())}."
            )

        operators: dict[str, OperatorConfig] = {}
        for entity_type in entity_types:
            if method == "replace":
                operators[entity_type] = OperatorConfig(
                    "replace", {"new_value": f"[{entity_type}]"}
                )
            elif method == "redact":
                operators[entity_type] = OperatorConfig(
                    "replace", {"new_value": "[REDACTED]"}
                )
            elif method == "mask":
                if partial_mask and entity_type == "PHONE_NUMBER":
                    # Mask leading characters while leaving at most the last 4 digits on +91 numbers
                    operators[entity_type] = OperatorConfig(
                        "mask",
                        {
                            "masking_char": "*",
                            "chars_to_mask": 10,
                            "from_end": False,
                        },
                    )
                elif partial_mask and entity_type == "ACCOUNT_ID":
                    operators[entity_type] = OperatorConfig(
                        "mask",
                        {
                            "masking_char": "*",
                            "chars_to_mask": 8,
                            "from_end": False,
                        },
                    )
                else:
                    operators[entity_type] = OperatorConfig(
                        "mask",
                        {
                            "masking_char": "*",
                            "chars_to_mask": 256,
                            "from_end": False,
                        },
                    )
        return operators

    def anonymize(
        self,
        text: str,
        detected_entities: Sequence[DetectedEntity],
        method: str = DEFAULT_ANONYMIZATION_METHOD,
        entities_to_anonymize: Iterable[str] | None = None,
        partial_mask: bool = False,
    ) -> AnonymizationResult:
        """Anonymize selected detected entities while preserving ``text`` untouched."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        allowed_types = tuple(
            e for e in (entities_to_anonymize or SUPPORTED_ENTITIES)
            if e in SUPPORTED_ENTITIES
        )
        selected_detections = [
            ent for ent in detected_entities if ent.entity_type in allowed_types
        ]

        if not text or not selected_detections:
            return AnonymizationResult(
                original_text=text,
                redacted_text=text,
                method=method,
                anonymized_entity_types=allowed_types,
                redactions_performed=0,
                unredacted_selected_spans=(),
            )

        presidio_results = [ent.to_recognizer_result() for ent in selected_detections]
        operators = self.build_operators(
            method=method,
            entity_types=allowed_types,
            partial_mask=partial_mask,
        )

        engine_result = self.engine.anonymize(
            text=text,
            analyzer_results=presidio_results,
            operators=operators,
            conflict_resolution=ConflictResolutionStrategy.MERGE_SIMILAR_OR_CONTAINED,
        )

        redacted_text = engine_result.text
        # Verify whether any selected detected span still appears verbatim in output
        # (only flagged for spans >= 4 chars when full replacement/redaction/full-mask is used)
        unredacted_spans: list[str] = []
        if not (method == "mask" and partial_mask):
            for ent in selected_detections:
                span_val = text[ent.start : ent.end]
                if len(span_val.strip()) >= 4 and span_val in redacted_text:
                    unredacted_spans.append(span_val)

        return AnonymizationResult(
            original_text=text,
            redacted_text=redacted_text,
            method=method,
            anonymized_entity_types=allowed_types,
            redactions_performed=len(engine_result.items),
            unredacted_selected_spans=tuple(unredacted_spans),
        )
