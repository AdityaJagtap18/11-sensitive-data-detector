"""Custom Presidio recognizers for Indian phone numbers and account identifiers.

These recognizers extend Presidio's ``PatternRecognizer`` to supplement built-in
recognizers where domain-specific patterns and context rules are needed.
"""

from __future__ import annotations

from presidio_analyzer import Pattern, PatternRecognizer

from config import AccountIdConfig, IndianPhoneConfig


class IndianPhoneRecognizer(PatternRecognizer):
    """Detects Indian mobile and STD landline phone numbers.

    Built-in phone recognition can miss unprefixed 10-digit Indian mobile numbers,
    trunk-prefixed ``0XXXXXXXXXX`` numbers, or grouped formats like ``98765 43210``.
    This recognizer combines explicit prefix patterns (high confidence) with a
    context-boosted bare 10-digit mobile pattern (low base score unless phone
    context words appear nearby) to reduce false positives on tracking or order IDs.
    """

    def __init__(self, config: IndianPhoneConfig | None = None) -> None:
        cfg = config or IndianPhoneConfig()
        patterns = [
            Pattern(
                name="indian_mobile_prefixed",
                regex=cfg.prefixed_mobile_regex,
                score=0.85,
            ),
            Pattern(
                name="indian_mobile_trunk",
                regex=cfg.trunk_mobile_regex,
                score=0.75,
            ),
            Pattern(
                name="indian_landline_std",
                regex=cfg.landline_regex,
                score=0.70,
            ),
            Pattern(
                name="indian_mobile_bare",
                regex=cfg.bare_mobile_regex,
                score=0.35,
            ),
        ]
        super().__init__(
            supported_entity="PHONE_NUMBER",
            patterns=patterns,
            context=list(cfg.context_words),
            supported_language="en",
            name="IndianPhoneRecognizer",
        )


class AccountIdRecognizer(PatternRecognizer):
    """Detects structured customer and account identifiers (``ACCOUNT_ID``).

    Matches prefixed account identifiers such as ``ACC-2026-001``, ``CUST-102938``,
    ``ACCT-449201``, and ``CID-88210``. Intentionally avoids matching bare numeric
    sequences, currency amounts, PIN codes, or unrelated ticket/order codes like
    ``ORD-99812`` or ``Ticket #44512``.
    """

    def __init__(self, config: AccountIdConfig | None = None) -> None:
        cfg = config or AccountIdConfig()
        patterns = [
            Pattern(
                name="structured_account_id",
                regex=cfg.structured_regex,
                score=0.85,
            ),
            Pattern(
                name="alphanumeric_account_id",
                regex=cfg.alphanumeric_regex,
                score=0.75,
            ),
        ]
        super().__init__(
            supported_entity="ACCOUNT_ID",
            patterns=patterns,
            context=list(cfg.context_words),
            supported_language="en",
            name="AccountIdRecognizer",
        )


def build_custom_recognizers(
    phone_config: IndianPhoneConfig | None = None,
    account_config: AccountIdConfig | None = None,
) -> list[PatternRecognizer]:
    """Instantiate all custom Presidio recognizers for the application."""
    return [
        IndianPhoneRecognizer(config=phone_config),
        AccountIdRecognizer(config=account_config),
    ]
