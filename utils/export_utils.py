"""Export helpers that keep redacted outputs strictly separate from raw inputs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from config import OUTPUTS_DIR

REDACTED_EXPORT_COLUMNS: tuple[str, ...] = (
    "record_id",
    "redacted_text",
    "detected_entity_count",
    "detected_entity_types",
    "detected_entities_detail",
    "redactions_performed",
    "status",
    "error",
)


def prepare_redacted_export_df(batch_df: pd.DataFrame) -> pd.DataFrame:
    """Return a sanitized export DataFrame excluding raw unredacted text."""
    available = [col for col in REDACTED_EXPORT_COLUMNS if col in batch_df.columns]
    return batch_df[available].copy()


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize an export DataFrame to UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


def save_redacted_csv(
    batch_df: pd.DataFrame,
    output_dir: Path = OUTPUTS_DIR,
    prefix: str = "redacted_export",
) -> Path:
    """Explicitly save redacted batch results to the outputs directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = output_dir / f"{prefix}_{timestamp}.csv"
    export_df = prepare_redacted_export_df(batch_df)
    export_df.to_csv(destination, index=False)
    return destination
