"""Reusable PII detection service backed by Microsoft Presidio Analyzer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import spacy
from presidio_analyzer import AnalyzerEngine, RecognizerRegistry, RecognizerResult
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers import (
    EmailRecognizer,
    PhoneRecognizer,
    SpacyRecognizer,
)

from config import (
    AppConfig,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_SPACY_MODEL,
    FALLBACK_SPACY_MODELS,
    SUPPORTED_ENTITIES,
)
from services.recognizers import build_custom_recognizers


@dataclass(frozen=True)
class DetectedEntity:
    """Structured representation of a single detected PII entity span."""

    entity_type: str
    start: int
    end: int
    score: float
    text: str
    recognizer_name: str = ""

    def to_dict(self) -> dict[str, object]:
        """Convert to a plain serializable dictionary."""
        return asdict(self)

    def to_recognizer_result(self) -> RecognizerResult:
        """Convert back to a Presidio ``RecognizerResult``."""
        return RecognizerResult(
            entity_type=self.entity_type,
            start=self.start,
            end=self.end,
            score=self.score,
        )


@dataclass(frozen=True)
class DetectionResult:
    """Complete detection output for a single input message."""

    original_text: str
    entities: list[DetectedEntity]
    confidence_threshold: float
    selected_entities: tuple[str, ...]

    @property
    def entity_count(self) -> int:
        return len(self.entities)

    @property
    def has_pii(self) -> bool:
        return len(self.entities) > 0

    def counts_by_type(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entity in self.entities:
            counts[entity.entity_type] = counts.get(entity.entity_type, 0) + 1
        return counts


def resolve_spacy_model(preferred_model: str = DEFAULT_SPACY_MODEL) -> str:
    """Return the first installed spaCy English model from preferred + fallbacks."""
    candidates = [preferred_model, *[m for m in FALLBACK_SPACY_MODELS if m != preferred_model]]
    for model_name in candidates:
        if spacy.util.is_package(model_name):
            return model_name
    raise RuntimeError(
        "No compatible spaCy English model found. Install one with: "
        f"python -m spacy download {preferred_model}"
    )


def resolve_overlapping_results(
    results: Sequence[RecognizerResult],
) -> list[RecognizerResult]:
    """Resolve overlapping Presidio results deterministically.

    When multiple recognizers match overlapping spans (for example both Presidio's
    built-in ``PhoneRecognizer`` and ``IndianPhoneRecognizer``, or ``PERSON`` inside
    an ``EMAIL_ADDRESS``), keep the higher-scoring match; break ties by longer span.
    """
    ordered = sorted(
        results,
        key=lambda r: (-round(r.score, 6), -(r.end - r.start), r.start, r.entity_type),
    )
    accepted: list[RecognizerResult] = []
    for candidate in ordered:
        overlaps = any(
            not (candidate.end <= existing.start or candidate.start >= existing.end)
            for existing in accepted
        )
        if not overlaps:
            accepted.append(candidate)
    accepted.sort(key=lambda r: (r.start, r.end))
    return accepted


class PIIDetectionService:
    """Local Presidio-based PII detection service."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self.model_name = resolve_spacy_model(self.config.spacy_model)

        nlp_configuration = {
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": self.model_name}],
        }
        nlp_engine = NlpEngineProvider(
            nlp_configuration=nlp_configuration
        ).create_engine()

        registry = RecognizerRegistry(supported_languages=["en"])
        # Built-in NLP recognizer (PERSON via spaCy PERSON, LOCATION via spaCy GPE/LOC)
        registry.add_recognizer(
            SpacyRecognizer(
                supported_language="en",
                supported_entities=["PERSON", "LOCATION"],
            )
        )
        # Built-in pattern/validator recognizers
        registry.add_recognizer(EmailRecognizer(supported_language="en"))
        registry.add_recognizer(
            PhoneRecognizer(
                supported_language="en",
                supported_regions=("IN", "US", "GB"),
            )
        )
        # Custom domain recognizers
        for custom_recognizer in build_custom_recognizers(
            phone_config=self.config.indian_phone,
            account_config=self.config.account_id,
        ):
            registry.add_recognizer(custom_recognizer)

        self.analyzer = AnalyzerEngine(
            nlp_engine=nlp_engine,
            registry=registry,
            supported_languages=["en"],
        )

    def detect(
        self,
        text: str,
        entities: Iterable[str] | None = None,
        confidence_threshold: float | None = None,
        resolve_overlaps: bool = True,
    ) -> DetectionResult:
        """Analyze a message for configured PII categories.

        Args:
            text: Input message to analyze. Preserved untouched.
            entities: Subset of entity types to detect. Defaults to all supported.
            confidence_threshold: Minimum confidence score in ``[0.0, 1.0]``.
            resolve_overlaps: Whether to deduplicate overlapping spans across recognizers.
        """
        threshold = (
            DEFAULT_CONFIDENCE_THRESHOLD
            if confidence_threshold is None
            else float(confidence_threshold)
        )
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0")

        selected = tuple(
            e for e in (entities or self.config.supported_entities)
            if e in SUPPORTED_ENTITIES
        )
        if not text or not text.strip() or not selected:
            return DetectionResult(
                original_text=text if isinstance(text, str) else "",
                entities=[],
                confidence_threshold=threshold,
                selected_entities=selected,
            )

        raw_results = self.analyzer.analyze(
            text=text,
            entities=list(selected),
            language="en",
            score_threshold=threshold,
        )

        final_results = (
            resolve_overlapping_results(raw_results) if resolve_overlaps else sorted(
                raw_results, key=lambda r: (r.start, r.end)
            )
        )

        detected: list[DetectedEntity] = []
        for res in final_results:
            recognizer_name = ""
            if res.recognition_metadata and "recognizer_name" in res.recognition_metadata:
                recognizer_name = str(res.recognition_metadata["recognizer_name"])
            detected.append(
                DetectedEntity(
                    entity_type=res.entity_type,
                    start=res.start,
                    end=res.end,
                    score=round(float(res.score), 4),
                    text=text[res.start : res.end],
                    recognizer_name=recognizer_name,
                )
            )

        return DetectionResult(
            original_text=text,
            entities=detected,
            confidence_threshold=threshold,
            selected_entities=selected,
        )
