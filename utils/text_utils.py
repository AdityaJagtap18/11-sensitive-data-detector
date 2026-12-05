"""Utilities for safe span highlighting and privacy-preserving logging."""

from __future__ import annotations

import html
import re
from typing import Sequence

from config import ENTITY_BORDER_COLORS, ENTITY_COLORS
from services.analyzer import DetectedEntity


def render_highlighted_text_html(
    text: str,
    entities: Sequence[DetectedEntity],
) -> str:
    """Render text as clean, escaped HTML with color-coded entity badges."""
    if not text:
        return "<div class='sdd-text-box'><em>Empty input</em></div>"

    sorted_entities = sorted(entities, key=lambda e: (e.start, e.end))
    parts: list[str] = []
    cursor = 0

    for ent in sorted_entities:
        if ent.start < cursor or ent.start >= ent.end:
            continue
        if ent.start > cursor:
            parts.append(html.escape(text[cursor : ent.start]))

        bg = ENTITY_COLORS.get(ent.entity_type, "#F3F4F6")
        border = ENTITY_BORDER_COLORS.get(ent.entity_type, "#6B7280")
        span_text = html.escape(text[ent.start : ent.end])
        label = html.escape(ent.entity_type)
        score_str = f"{ent.score:.2f}"
        parts.append(
            f"<mark style='background:{bg};border-bottom:2px solid {border};"
            f"padding:1px 4px;border-radius:4px;color:#111827;' "
            f"title='{label} ({score_str})'>"
            f"{span_text}"
            f"<span style='font-size:0.70em;font-weight:600;color:{border};"
            f"margin-left:4px;'>[{label}]</span>"
            f"</mark>"
        )
        cursor = ent.end

    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))

    rendered = "".join(parts).replace("\n", "<br>")
    return (
        "<div style='background:#FFFFFF;border:1px solid #E5E7EB;border-radius:8px;"
        "padding:14px 16px;line-height:1.75;font-size:0.95rem;color:#111827;"
        "font-family:system-ui,-apple-system,sans-serif;'>"
        f"{rendered}</div>"
    )


def render_redacted_text_html(redacted_text: str) -> str:
    """Render redacted text as escaped HTML with subtle tag highlighting."""
    if not redacted_text:
        return "<div class='sdd-text-box'><em>Empty output</em></div>"

    escaped = html.escape(redacted_text)
    tag_pattern = re.compile(
        r"(\[(?:PERSON|EMAIL_ADDRESS|PHONE_NUMBER|LOCATION|ACCOUNT_ID|REDACTED)\])"
    )
    styled = tag_pattern.sub(
        r"<span style='background:#F3F4F6;border:1px solid #D1D5DB;"
        r"padding:1px 5px;border-radius:4px;font-weight:600;color:#1F2937;"
        r"font-family:ui-monospace,SFMono-Regular,monospace;font-size:0.88em;'>\1</span>",
        escaped,
    ).replace("\n", "<br>")

    return (
        "<div style='background:#F9FAFB;border:1px solid #E5E7EB;border-radius:8px;"
        "padding:14px 16px;line-height:1.75;font-size:0.95rem;color:#111827;"
        "font-family:system-ui,-apple-system,sans-serif;'>"
        f"{styled}</div>"
    )


def safe_error_summary(exc: Exception) -> str:
    """Return a concise exception summary without leaking raw message payloads."""
    return f"{type(exc).__name__}"
