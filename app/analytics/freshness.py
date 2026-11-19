"""Freshness and Data Quality Validation.

Validates observation age, checks against the 20-minute staleness threshold,
evaluates time window coverage, and formats provenance source timestamps.
Does not confuse observation time with ingestion time.
Does not introduce custom Pydantic schemas.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document

from app.observability.logging import get_logger

logger = get_logger(__name__)

# Staleness threshold in minutes as specified in prompt rules
STALENESS_THRESHOLD_MINUTES: float = 20.0


def validate_freshness(
    documents: List[Document],
    requested_start_epoch: Optional[int] = None,
    requested_end_epoch: Optional[int] = None,
    reference_dt: Optional[datetime] = None,
    staleness_threshold_minutes: float = STALENESS_THRESHOLD_MINUTES,
) -> Dict[str, Any]:
    """Validate temporal freshness and coverage of retrieved weather documents.

    Rules:
    - If no records are returned, report no data.
    - If the latest observation is older than 20 minutes, flag it as stale.
    - If the data is stale, still answer using available records but clearly state the last observation time.
    - If the requested time range is not covered, disclose coverage limitation.
    - Preserves distinction between observation time and ingestion time.
    """
    ref_dt = reference_dt or datetime.now(timezone.utc)
    now_epoch = int(ref_dt.timestamp())

    if not documents:
        return {
            "has_data": False,
            "is_stale": False,
            "age_minutes": None,
            "latest_observation_time": None,
            "latest_epoch": None,
            "source_timestamps": [],
            "warnings": ["No weather records found for the specified query."],
            "is_range_fully_covered": False,
            "coverage_start": None,
            "coverage_end": None,
        }

    # Extract all recorded observation epochs and strings
    epochs: List[int] = []
    timestamps: List[str] = []

    for doc in documents:
        epoch = doc.metadata.get("recorded_at_epoch")
        ts = doc.metadata.get("recorded_at")
        if epoch is not None:
            epochs.append(int(epoch))
        if ts is not None and ts not in timestamps:
            timestamps.append(ts)

    if not epochs:
        return {
            "has_data": True,
            "is_stale": True,
            "age_minutes": None,
            "latest_observation_time": None,
            "latest_epoch": None,
            "source_timestamps": timestamps,
            "warnings": ["Observation timestamps are missing in retrieved records."],
            "is_range_fully_covered": False,
            "coverage_start": None,
            "coverage_end": None,
        }

    latest_epoch = max(epochs)
    earliest_epoch = min(epochs)

    # Find matching ISO timestamp string for latest observation
    latest_ts: Optional[str] = None
    earliest_ts: Optional[str] = None
    for doc in documents:
        if doc.metadata.get("recorded_at_epoch") == latest_epoch:
            latest_ts = doc.metadata.get("recorded_at")
        if doc.metadata.get("recorded_at_epoch") == earliest_epoch:
            earliest_ts = doc.metadata.get("recorded_at")

    # Age of the most recent observation in minutes
    age_seconds = max(0, now_epoch - latest_epoch)
    age_minutes = round(age_seconds / 60.0, 1)

    is_stale = age_minutes > staleness_threshold_minutes
    warnings: List[str] = []

    if is_stale:
        city_name = documents[0].metadata.get("city", "the requested city")
        warning_msg = (
            f"Notice: Data may be stale. The latest available observation for {city_name} "
            f"was recorded at {latest_ts} ({int(age_minutes)} minutes ago)."
        )
        warnings.append(warning_msg)
        logger.warning_ctx("Stale data detected", city=city_name, age_minutes=age_minutes, latest_ts=latest_ts)

    # Check time window coverage
    is_covered = True
    if requested_start_epoch is not None and earliest_epoch > requested_start_epoch:
        is_covered = False
        warnings.append(
            f"Coverage limitation: Requested history starts earlier than available data. "
            f"Earliest available observation is {earliest_ts}."
        )

    if requested_end_epoch is not None and latest_epoch < requested_end_epoch:
        is_covered = False
        warnings.append(
            f"Coverage limitation: Data extends only up to {latest_ts}."
        )

    # Sort source timestamps chronologically
    timestamps.sort()

    return {
        "has_data": True,
        "is_stale": is_stale,
        "age_minutes": age_minutes,
        "latest_observation_time": latest_ts,
        "latest_epoch": latest_epoch,
        "earliest_observation_time": earliest_ts,
        "earliest_epoch": earliest_epoch,
        "source_timestamps": timestamps,
        "warnings": warnings,
        "is_range_fully_covered": is_covered,
        "coverage_start": earliest_ts,
        "coverage_end": latest_ts,
    }
