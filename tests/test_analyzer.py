"""Integration tests for PIIDetectionService using real Presidio AnalyzerEngine."""

from __future__ import annotations

from services.analyzer import PIIDetectionService


def test_email_detection(detector: PIIDetectionService) -> None:
    text = "Please send the receipt to rahul@example.com today."
    res = detector.detect(text)
    emails = [e for e in res.entities if e.entity_type == "EMAIL_ADDRESS"]
    assert len(emails) == 1
    assert emails[0].text == "rahul@example.com"
    assert text[emails[0].start : emails[0].end] == "rahul@example.com"


def test_indian_phone_detection(detector: PIIDetectionService) -> None:
    text = "My callback mobile is +91 9876543210."
    res = detector.detect(text)
    phones = [e for e in res.entities if e.entity_type == "PHONE_NUMBER"]
    assert len(phones) == 1
    assert phones[0].text == "+91 9876543210"


def test_person_and_location_detection(detector: PIIDetectionService) -> None:
    text = "Rahul Sharma lives in Pune and works in Bengaluru."
    res = detector.detect(text)
    persons = [e.text for e in res.entities if e.entity_type == "PERSON"]
    locations = [e.text for e in res.entities if e.entity_type == "LOCATION"]
    assert "Rahul Sharma" in persons
    assert "Pune" in locations
    assert "Bengaluru" in locations


def test_account_id_detection(detector: PIIDetectionService) -> None:
    text = "Reset MFA for ACC-2026-001 and CUST-102938."
    res = detector.detect(text)
    accounts = [e.text for e in res.entities if e.entity_type == "ACCOUNT_ID"]
    assert accounts == ["ACC-2026-001", "CUST-102938"]


def test_multiple_entities_and_multiple_occurrences_of_same_type(
    detector: PIIDetectionService,
) -> None:
    text = (
        "Transfer ACC-2026-001 from Rahul Sharma (rahul@example.com, +91 9876543210) "
        "to Priya Nair (priya.nair@sample.in, +91 9845011223) in Pune."
    )
    res = detector.detect(text)
    counts = res.counts_by_type()
    assert counts.get("PERSON", 0) == 2
    assert counts.get("EMAIL_ADDRESS", 0) == 2
    assert counts.get("PHONE_NUMBER", 0) == 2
    assert counts.get("ACCOUNT_ID", 0) == 1
    assert counts.get("LOCATION", 0) == 1


def test_no_pii_message_returns_empty(detector: PIIDetectionService) -> None:
    text = "The export CSV button returns a 504 gateway timeout after 30 seconds."
    res = detector.detect(text)
    assert res.entities == []
    assert not res.has_pii


def test_category_filtering_and_confidence_threshold(
    detector: PIIDetectionService,
) -> None:
    text = "Contact Rahul Sharma at rahul@example.com for ACC-2026-001."
    res = detector.detect(text, entities=["EMAIL_ADDRESS"], confidence_threshold=0.5)
    assert [e.entity_type for e in res.entities] == ["EMAIL_ADDRESS"]
