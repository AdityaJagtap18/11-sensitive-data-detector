"""Tests for custom Presidio recognizers (IndianPhoneRecognizer and AccountIdRecognizer)."""

from __future__ import annotations

from presidio_analyzer import AnalyzerEngine, RecognizerRegistry

from services.recognizers import AccountIdRecognizer, IndianPhoneRecognizer


def _standalone_analyzer() -> AnalyzerEngine:
    registry = RecognizerRegistry(supported_languages=["en"])
    registry.add_recognizer(IndianPhoneRecognizer())
    registry.add_recognizer(AccountIdRecognizer())
    return AnalyzerEngine(registry=registry, supported_languages=["en"])


def test_indian_phone_prefixed_and_trunk_formats() -> None:
    analyzer = _standalone_analyzer()
    text = "Reach me at +91 9876543210, +91-98450-11223, or 09823012345 and landline 020-25678901."
    results = analyzer.analyze(text=text, entities=["PHONE_NUMBER"], language="en")
    matched = [text[r.start : r.end] for r in sorted(results, key=lambda x: x.start)]
    assert "+91 9876543210" in matched
    assert "+91-98450-11223" in matched
    assert "09823012345" in matched
    assert "020-25678901" in matched


def test_indian_phone_bare_requires_context_above_threshold() -> None:
    analyzer = _standalone_analyzer()
    no_context = "Tracking identifier 9876500112 arrived yesterday."
    no_context_number_word = "Tracking number 9876500112 arrived yesterday."
    with_context = "Please call my mobile 9876500112 after 5pm."

    res_no_ctx = analyzer.analyze(
        text=no_context, entities=["PHONE_NUMBER"], language="en", score_threshold=0.45
    )
    res_tracking_num = analyzer.analyze(
        text=no_context_number_word, entities=["PHONE_NUMBER"], language="en", score_threshold=0.45
    )
    res_with_ctx = analyzer.analyze(
        text=with_context, entities=["PHONE_NUMBER"], language="en", score_threshold=0.45
    )

    assert len(res_no_ctx) == 0
    assert len(res_tracking_num) == 0
    assert any(with_context[r.start : r.end] == "9876500112" for r in res_with_ctx)


def test_account_id_recognizer_matches_structured_ids_and_ignores_plain_numbers() -> None:
    analyzer = _standalone_analyzer()
    text = (
        "Check ACC-2026-001 and CUST-102938. "
        "Do not flag Order ORD-99812, Ticket #44512, PIN 411001, or amount 450000."
    )
    results = analyzer.analyze(
        text=text, entities=["ACCOUNT_ID"], language="en", score_threshold=0.40
    )
    matched = [text[r.start : r.end] for r in sorted(results, key=lambda x: x.start)]
    assert matched == ["ACC-2026-001", "CUST-102938"]
