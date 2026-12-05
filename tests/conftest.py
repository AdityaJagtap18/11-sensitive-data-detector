"""Shared pytest fixtures for real Presidio Analyzer and Anonymizer integration tests."""

from __future__ import annotations

import pytest

from services.analyzer import PIIDetectionService
from services.anonymizer import PIIAnonymizationService


@pytest.fixture(scope="session")
def detector() -> PIIDetectionService:
    """Real Presidio detection service backed by local spaCy NER."""
    return PIIDetectionService()


@pytest.fixture(scope="session")
def anonymizer() -> PIIAnonymizationService:
    """Real Presidio anonymization service."""
    return PIIAnonymizationService()
