"""Central configuration for the Sensitive Data Detector application."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
SYNTHETIC_CSV_PATH = DATA_DIR / "synthetic_tickets.csv"
GROUND_TRUTH_PATH = DATA_DIR / "ground_truth.json"

SUPPORTED_ENTITIES: tuple[str, ...] = (
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "LOCATION",
    "ACCOUNT_ID",
)

ENTITY_LABELS: dict[str, str] = {
    "PERSON": "Person Name",
    "EMAIL_ADDRESS": "Email Address",
    "PHONE_NUMBER": "Phone Number",
    "LOCATION": "Location",
    "ACCOUNT_ID": "Account ID",
}

ENTITY_COLORS: dict[str, str] = {
    "PERSON": "#DBEAFE",
    "EMAIL_ADDRESS": "#DCFCE7",
    "PHONE_NUMBER": "#FEF3C7",
    "LOCATION": "#E0F2FE",
    "ACCOUNT_ID": "#FCE7F3",
}

ENTITY_BORDER_COLORS: dict[str, str] = {
    "PERSON": "#2563EB",
    "EMAIL_ADDRESS": "#16A34A",
    "PHONE_NUMBER": "#D97706",
    "LOCATION": "#0284C7",
    "ACCOUNT_ID": "#DB2777",
}

DEFAULT_SPACY_MODEL = "en_core_web_lg"
FALLBACK_SPACY_MODELS: tuple[str, ...] = ("en_core_web_md", "en_core_web_sm")
DEFAULT_CONFIDENCE_THRESHOLD = 0.40
DEFAULT_ANONYMIZATION_METHOD = "replace"  # "replace" | "mask" | "redact"

REDACTION_METHODS: dict[str, str] = {
    "replace": "Replace with Entity Tag (e.g. [PERSON])",
    "mask": "Mask Characters (e.g. ********)",
    "redact": "Redact with [REDACTED]",
}


@dataclass(frozen=True)
class IndianPhoneConfig:
    """Configuration for custom Indian phone number recognizer patterns."""

    context_words: tuple[str, ...] = (
        "phone",
        "mobile",
        "mob",
        "cell",
        "call",
        "contact",
        "whatsapp",
        "tel",
        "telephone",
        "ph",
        "reach",
        "helpline",
        "callback",
        "sms",
    )
    # Country-code prefixed Indian mobile numbers (+91 / 91 / 0091)
    prefixed_mobile_regex: str = (
        r"(?<!\w)(?:\+91|0091|91)[\s\-]?[6-9]\d{4}[\s\-]?\d{5}(?!\w)"
    )
    # Trunk-prefixed Indian mobile numbers (e.g. 09876543210 or 098765 43210)
    trunk_mobile_regex: str = r"(?<!\w)0[6-9]\d{4}[\s\-]?\d{5}(?!\w)"
    # Bare 10-digit Indian mobile numbers (requires context boost or medium score)
    bare_mobile_regex: str = r"(?<!\d)[6-9]\d{4}[\s\-]?\d{5}(?!\d)"
    # Indian STD landline numbers (+91-20-25678901 or 022-26543210)
    landline_regex: str = (
        r"(?<!\w)(?:\+91[\s\-]?|0)(?:11|20|22|33|40|44|79|80)[\s\-]\d{7,8}(?!\d)"
    )


@dataclass(frozen=True)
class AccountIdConfig:
    """Configuration for custom structured Account/Customer ID recognizer."""

    prefixes: tuple[str, ...] = (
        "ACC",
        "ACCT",
        "CUST",
        "CID",
        "UID",
        "MEM",
        "SUB",
        "CLI",
    )
    context_words: tuple[str, ...] = (
        "account",
        "acct",
        "customer",
        "client",
        "member",
        "profile",
        "subscriber",
        "id",
        "number",
        "ref",
        "reference",
    )
    # Structured format: PREFIX-YYYY-NNNN or PREFIX-NNNNNN or PREFIX_YYYY_NNNN
    structured_regex: str = (
        r"\b(?:ACC|ACCT|CUST|CID|UID|MEM|SUB|CLI)[-_](?:\d{4}[-_]\d{3,6}|\d{4,10})\b"
    )
    # Contextual alphanumeric ID only when explicitly prefixed by ACC/CUST style marker
    alphanumeric_regex: str = (
        r"\b(?:ACC|ACCT|CUST)[-_][A-Z0-9]{2,4}[-_]\d{3,6}\b"
    )


@dataclass(frozen=True)
class AppConfig:
    """Runtime settings container."""

    spacy_model: str = DEFAULT_SPACY_MODEL
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    supported_entities: tuple[str, ...] = field(
        default_factory=lambda: SUPPORTED_ENTITIES
    )
    indian_phone: IndianPhoneConfig = field(default_factory=IndianPhoneConfig)
    account_id: AccountIdConfig = field(default_factory=AccountIdConfig)
