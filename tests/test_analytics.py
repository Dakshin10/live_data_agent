"""Unit tests for deterministic numerical analytics and statistical calculations."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from app.analytics.aggregations import (
    calculate_average,
    calculate_maximum,
    calculate_minimum,
    calculate_statistics,
    extract_metric_series,
    get_metric_unit,
)
from app.analytics.comparisons import (
    calculate_percentage_change,
    compare_cities,
    detect_anomalies,
    rank_cities,
)


@pytest.fixture
def sample_chennai_docs():
    """6 hourly observations for Chennai with temperatures: [30.0, 31.0, 32.0, 33.0, 34.0, None]."""
    return [
        Document(
            page_content="Observation 1",
            metadata={"city": "Chennai", "recorded_at": "2026-11-19T06:00:00Z", "recorded_at_epoch": 6000, "temperature": 30.0, "humidity": 70.0},
        ),
        Document(
            page_content="Observation 2",
            metadata={"city": "Chennai", "recorded_at": "2026-11-19T07:00:00Z", "recorded_at_epoch": 7000, "temperature": 31.0, "humidity": 68.0},
        ),
        Document(
            page_content="Observation 3",
            metadata={"city": "Chennai", "recorded_at": "2026-11-19T08:00:00Z", "recorded_at_epoch": 8000, "temperature": 32.0, "humidity": 65.0},
        ),
        Document(
            page_content="Observation 4",
            metadata={"city": "Chennai", "recorded_at": "2026-11-19T09:00:00Z", "recorded_at_epoch": 9000, "temperature": 33.0, "humidity": 62.0},
        ),
        Document(
            page_content="Observation 5",
            metadata={"city": "Chennai", "recorded_at": "2026-11-19T10:00:00Z", "recorded_at_epoch": 10000, "temperature": 34.0, "humidity": 60.0},
        ),
        Document(
            page_content="Observation 6",
            metadata={"city": "Chennai", "recorded_at": "2026-11-19T11:00:00Z", "recorded_at_epoch": 11000, "temperature": None, "humidity": None},
        ),
    ]


def test_calculate_average(sample_chennai_docs):
    res = calculate_average(sample_chennai_docs, "temperature")
    # Valid values: [30, 31, 32, 33, 34] -> mean = 32.0
    assert res["average"] == 32.0
    assert res["unit"] == "°C"
    assert res["observation_count"] == 6
    assert res["valid_count"] == 5
    assert res["missing_count"] == 1
    assert res["start_time"] == "2026-11-19T06:00:00Z"
    assert res["end_time"] == "2026-11-19T10:00:00Z"


def test_calculate_average_empty():
    res = calculate_average([], "temperature")
    assert res["average"] is None
    assert res["is_empty"] is True
    assert res["valid_count"] == 0


def test_calculate_minimum_and_maximum(sample_chennai_docs):
    min_res = calculate_minimum(sample_chennai_docs, "temperature")
    assert min_res["minimum"] == 30.0
    assert min_res["recorded_at"] == "2026-11-19T06:00:00Z"

    max_res = calculate_maximum(sample_chennai_docs, "temperature")
    assert max_res["maximum"] == 34.0
    assert max_res["recorded_at"] == "2026-11-19T10:00:00Z"


def test_calculate_statistics(sample_chennai_docs):
    stats = calculate_statistics(sample_chennai_docs, "temperature")
    assert stats["mean"] == 32.0
    assert stats["median"] == 32.0
    assert stats["min"] == 30.0
    assert stats["max"] == 34.0
    assert stats["range"] == 4.0
    assert stats["std_dev"] > 0.0
    assert stats["valid_count"] == 5


def test_calculate_percentage_change():
    # 20 to 25 -> +25%
    assert calculate_percentage_change(20.0, 25.0) == 25.0
    # 25 to 20 -> -20%
    assert calculate_percentage_change(25.0, 20.0) == -20.0
    # Zero initial value avoids division by zero
    assert calculate_percentage_change(0.0, 10.0) is None


def test_compare_cities(sample_chennai_docs):
    coimbatore_docs = [
        Document(
            page_content="Coimbatore 1",
            metadata={"city": "Coimbatore", "temperature": 26.0, "recorded_at": "2026-11-19T08:00:00Z", "recorded_at_epoch": 8000},
        ),
        Document(
            page_content="Coimbatore 2",
            metadata={"city": "Coimbatore", "temperature": 28.0, "recorded_at": "2026-11-19T09:00:00Z", "recorded_at_epoch": 9000},
        ),
    ]

    city_map = {
        "Chennai": sample_chennai_docs,
        "Coimbatore": coimbatore_docs,
    }

    comp = compare_cities(city_map, "temperature")
    assert "Chennai" in comp["cities"]
    assert "Coimbatore" in comp["cities"]
    assert comp["cities"]["Chennai"]["average"] == 32.0
    assert comp["cities"]["Coimbatore"]["average"] == 27.0

    delta = comp["comparison_delta"]
    assert delta is not None
    assert delta["absolute_difference"] == 5.0
    assert delta["higher_city"] == "Chennai"


def test_rank_cities(sample_chennai_docs):
    city_map = {
        "Chennai": sample_chennai_docs,  # Max: 34.0
        "Bengaluru": [
            Document(page_content="B1", metadata={"city": "Bengaluru", "temperature": 29.0, "recorded_at_epoch": 1}),
        ],
        "Delhi": [
            Document(page_content="D1", metadata={"city": "Delhi", "temperature": 38.5, "recorded_at_epoch": 1}),
        ],
    }

    ranking = rank_cities(city_map, metric="temperature", criteria="max")
    ranked = ranking["ranked_cities"]
    assert len(ranked) == 3
    # Highest to lowest: Delhi (38.5), Chennai (34.0), Bengaluru (29.0)
    assert ranked[0]["city"] == "Delhi"
    assert ranked[0]["rank"] == 1
    assert ranked[1]["city"] == "Chennai"
    assert ranked[1]["rank"] == 2
    assert ranked[2]["city"] == "Bengaluru"
    assert ranked[2]["rank"] == 3


def test_detect_anomalies_insufficient_baseline():
    few_docs = [
        Document(page_content="Doc", metadata={"temperature": 30.0 + i, "recorded_at_epoch": i})
        for i in range(5)
    ]
    res = detect_anomalies(few_docs, min_baseline_count=12)
    assert res["sufficient_baseline"] is False
    assert res["has_anomalies"] is False
    assert "Insufficient" in res["message"]


def test_detect_anomalies_with_outlier():
    # 20 observations around 30°C, and one sudden heat spike at 48°C
    docs = [
        Document(
            page_content=f"Normal {i}",
            metadata={"temperature": 30.0 + (i % 3) * 0.5, "recorded_at": f"2026-11-19T{i:02d}:00:00Z", "recorded_at_epoch": i * 3600},
        )
        for i in range(20)
    ]
    # Add outlier
    docs.append(
        Document(
            page_content="Extreme Heat Spike",
            metadata={"temperature": 48.0, "recorded_at": "2026-11-19T21:00:00Z", "recorded_at_epoch": 21 * 3600},
        )
    )

    res = detect_anomalies(docs, metric="temperature", threshold_std=2.5, min_baseline_count=12)
    assert res["sufficient_baseline"] is True
    assert res["has_anomalies"] is True
    assert len(res["anomalies"]) >= 1
    assert res["anomalies"][0]["type"] == "unusually_high"
    assert res["anomalies"][0]["value"] == 48.0
