"""Unit tests for Freshness and Data Quality module."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from langchain_core.documents import Document

from app.analytics.freshness import STALENESS_THRESHOLD_MINUTES, validate_freshness


@pytest.fixture
def base_time():
    """Fixed reference time: 2026-11-19 12:00:00 UTC."""
    return datetime(2026, 11, 19, 12, 0, 0, tzinfo=timezone.utc)


def test_validate_freshness_empty_documents(base_time):
    res = validate_freshness([], reference_dt=base_time)
    assert res["has_data"] is False
    assert res["is_stale"] is False
    assert res["age_minutes"] is None
    assert len(res["warnings"]) > 0
    assert "No weather records" in res["warnings"][0]


def test_validate_freshness_fresh_data(base_time):
    # Observation recorded 10 minutes prior to base_time (11:50 UTC)
    ref_epoch = int(base_time.timestamp())
    obs_epoch = ref_epoch - (10 * 60)

    docs = [
        Document(
            page_content="Chennai observation",
            metadata={
                "city": "Chennai",
                "recorded_at": "2026-11-19T11:50:00Z",
                "recorded_at_epoch": obs_epoch,
            },
        )
    ]

    res = validate_freshness(docs, reference_dt=base_time)
    assert res["has_data"] is True
    assert res["is_stale"] is False
    assert res["age_minutes"] == 10.0
    assert len(res["warnings"]) == 0
    assert res["source_timestamps"] == ["2026-11-19T11:50:00Z"]


def test_validate_freshness_stale_data(base_time):
    # Observation recorded 45 minutes prior to base_time (11:15 UTC) -> > 20 min threshold
    ref_epoch = int(base_time.timestamp())
    obs_epoch = ref_epoch - (45 * 60)

    docs = [
        Document(
            page_content="Chennai observation",
            metadata={
                "city": "Chennai",
                "recorded_at": "2026-11-19T11:15:00Z",
                "recorded_at_epoch": obs_epoch,
            },
        )
    ]

    res = validate_freshness(docs, reference_dt=base_time)
    assert res["has_data"] is True
    assert res["is_stale"] is True
    assert res["age_minutes"] == 45.0
    assert len(res["warnings"]) >= 1
    assert "Data may be stale" in res["warnings"][0]
    assert "45 minutes ago" in res["warnings"][0]


def test_validate_freshness_partial_time_coverage(base_time):
    # Data covers 10:00 to 11:00 UTC, but user requested 06:00 to 12:00 UTC
    ref_epoch = int(base_time.timestamp())
    doc1 = Document(
        page_content="Hour 1",
        metadata={"recorded_at": "2026-11-19T10:00:00Z", "recorded_at_epoch": ref_epoch - (2 * 3600)},
    )
    doc2 = Document(
        page_content="Hour 2",
        metadata={"recorded_at": "2026-11-19T11:00:00Z", "recorded_at_epoch": ref_epoch - 3600},
    )

    requested_start = ref_epoch - (6 * 3600)  # 06:00 UTC
    requested_end = ref_epoch                 # 12:00 UTC

    res = validate_freshness(
        [doc1, doc2],
        requested_start_epoch=requested_start,
        requested_end_epoch=requested_end,
        reference_dt=base_time,
    )

    assert res["has_data"] is True
    assert res["is_range_fully_covered"] is False
    assert any("Coverage limitation" in w for w in res["warnings"])
    assert res["coverage_start"] == "2026-11-19T10:00:00Z"
    assert res["coverage_end"] == "2026-11-19T11:00:00Z"
