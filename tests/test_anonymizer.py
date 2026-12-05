"""Integration tests for PIIAnonymizationService using real Presidio AnonymizerEngine."""

from __future__ import annotations

from services.analyzer import PIIDetectionService
from services.anonymizer import PIIAnonymizationService


def test_replace_anonymization_preserves_original_and_non_sensitive_text(
    detector: PIIDetectionService,
    anonymizer: PIIAnonymizationService,
) -> None:
    original = (
        "Ticket for Rahul Sharma (ACC-2026-001): email rahul@example.com, "
        "phone +91 9876543210, city Pune. Please refund Rs 450."
    )
    snapshot = str(original)
    det = detector.detect(original)
    anon = anonymizer.anonymize(original, det.entities, method="replace")

    assert original == snapshot
    assert anon.original_text == snapshot
    assert "[PERSON]" in anon.redacted_text
    assert "[ACCOUNT_ID]" in anon.redacted_text
    assert "[EMAIL_ADDRESS]" in anon.redacted_text
    assert "[PHONE_NUMBER]" in anon.redacted_text
    assert "[LOCATION]" in anon.redacted_text
    assert "Please refund Rs 450." in anon.redacted_text
    assert "Rahul Sharma" not in anon.redacted_text
    assert "rahul@example.com" not in anon.redacted_text
    assert anon.unredacted_selected_spans == ()


def test_mask_anonymization_full_and_partial(
    detector: PIIDetectionService,
    anonymizer: PIIAnonymizationService,
) -> None:
    text = "Call +91 9876543210 or check ACC-2026-001 for rahul@example.com."
    det = detector.detect(text)

    full_masked = anonymizer.anonymize(text, det.entities, method="mask", partial_mask=False)
    assert "9876543210" not in full_masked.redacted_text
    assert "ACC-2026-001" not in full_masked.redacted_text
    assert "rahul@example.com" not in full_masked.redacted_text
    assert "*" * 10 in full_masked.redacted_text

    partial_masked = anonymizer.anonymize(text, det.entities, method="mask", partial_mask=True)
    assert "**********3210" in partial_masked.redacted_text
    assert "********-001" in partial_masked.redacted_text
    assert "rahul@example.com" not in partial_masked.redacted_text


def test_redact_method_replaces_with_redacted_tag(
    detector: PIIDetectionService,
    anonymizer: PIIAnonymizationService,
) -> None:
    text = "Contact Priya Nair at priya@example.in."
    det = detector.detect(text)
    anon = anonymizer.anonymize(text, det.entities, method="redact")
    assert "[REDACTED]" in anon.redacted_text
    assert "Priya Nair" not in anon.redacted_text
    assert "priya@example.in" not in anon.redacted_text


def test_selective_entity_anonymization_leaves_unselected_entities_intact(
    detector: PIIDetectionService,
    anonymizer: PIIAnonymizationService,
) -> None:
    text = "Rahul Sharma in Pune emailed rahul@example.com about ACC-2026-001."
    det = detector.detect(text)
    anon = anonymizer.anonymize(
        text,
        det.entities,
        method="replace",
        entities_to_anonymize=["EMAIL_ADDRESS", "ACCOUNT_ID"],
    )
    assert "[EMAIL_ADDRESS]" in anon.redacted_text
    assert "[ACCOUNT_ID]" in anon.redacted_text
    assert "Rahul Sharma" in anon.redacted_text
    assert "Pune" in anon.redacted_text


def test_anonymize_multiple_occurrences_of_same_entity(
    detector: PIIDetectionService,
    anonymizer: PIIAnonymizationService,
) -> None:
    text = "Notify rahul@example.com and priya@example.in immediately."
    det = detector.detect(text)
    anon = anonymizer.anonymize(text, det.entities, method="replace")
    assert anon.redacted_text == "Notify [EMAIL_ADDRESS] and [EMAIL_ADDRESS] immediately."
    assert anon.redactions_performed == 2
