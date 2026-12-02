"""Unit tests for Query Understanding component."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.chains.query_understanding import (
    QueryUnderstandingChain,
    resolve_time_window,
    validate_extracted_query,
)


@pytest.fixture
def fixed_now():
    """Fixed reference time: 2026-11-19 12:00:00 UTC."""
    return datetime(2026, 11, 19, 12, 0, 0, tzinfo=timezone.utc)


def test_resolve_time_window(fixed_now):
    ref_epoch = int(fixed_now.timestamp())

    # "last 6 hours" -> [ref - 6h, ref]
    start, end = resolve_time_window("last 6 hours", reference_dt=fixed_now)
    assert end == ref_epoch
    assert start == ref_epoch - (6 * 3600)

    # "last 24 hours" -> [ref - 24h, ref]
    start24, end24 = resolve_time_window("last 24 hours", reference_dt=fixed_now)
    assert end24 == ref_epoch
    assert start24 == ref_epoch - (24 * 3600)

    # "today" -> start of today to ref
    start_today, end_today = resolve_time_window("today", reference_dt=fixed_now)
    assert end_today == ref_epoch
    today_00 = int(datetime(2026, 11, 19, 0, 0, 0, tzinfo=timezone.utc).timestamp())
    assert start_today == today_00

    # "current" -> None, None (latest point query)
    start_curr, end_curr = resolve_time_window("current", reference_dt=fixed_now)
    assert start_curr is None
    assert end_curr is None


def test_validate_extracted_query_missing_city_clarification():
    raw_data = {
        "city": None,
        "metric": "temperature",
        "intent": "average",
        "time_window": "last 6 hours",
    }
    validated = validate_extracted_query(raw_data, "What was the average temperature in the last 6 hours?")
    assert validated["clarification_needed"] is True
    assert "Which city" in validated["clarification_question"]


def test_validate_extracted_query_comparison_success():
    raw_data = {
        "city": "Chennai",
        "comparison_city": "Coimbatore",
        "cities": ["Chennai", "Coimbatore"],
        "metric": "humidity",
        "intent": "comparison",
    }
    validated = validate_extracted_query(raw_data, "Compare humidity between Chennai and Coimbatore")
    assert validated["clarification_needed"] is False
    assert validated["city"] == "Chennai"
    assert validated["comparison_city"] == "Coimbatore"
    assert validated["intent"] == "comparison"
    assert validated["metric"] == "humidity"


def test_validate_extracted_query_ranking():
    raw_data = {
        "city": None,
        "cities": [],
        "metric": "temperature",
        "intent": "ranking",
        "aggregation_type": "max",
        "time_window": "today",
    }
    validated = validate_extracted_query(raw_data, "Which city had the highest temperature today?")
    # For ranking across all cities, city is not required, so no clarification is asked
    assert validated["clarification_needed"] is False
    assert validated["intent"] == "ranking"
    assert validated["metric"] == "temperature"
    assert validated["aggregation_type"] == "max"


@pytest.mark.asyncio
async def test_query_understanding_chain_rule_based_fallback():
    chain = QueryUnderstandingChain(llm=None)

    # Latest reading question
    res1 = await chain.aunderstand_query("What is the current temperature in Chennai?")
    assert res1["city"] == "Chennai"
    assert res1["metric"] == "temperature"
    assert res1["intent"] == "latest"

    # Average question
    res2 = await chain.aunderstand_query("What was the average temperature in Chennai over the last 6 hours?")
    assert res2["city"] == "Chennai"
    assert res2["intent"] == "average"
    assert res2["aggregation_type"] == "avg"
    assert res2["time_window"] == "last 6 hours"
    assert res2["start_epoch"] is not None

    # Comparison question
    res3 = await chain.aunderstand_query("Compare humidity between Chennai and Coimbatore")
    assert res3["city"] == "Chennai"
    assert res3["comparison_city"] == "Coimbatore"
    assert res3["intent"] == "comparison"
    assert res3["metric"] == "humidity"

    # Typo resilience in rule-based extraction
    res4 = await chain.aunderstand_query("what is the current wheather at chennai")
    assert res4["city"] == "Chennai"
    assert res4["metric"] == "all"
    assert res4["intent"] == "latest"

    res5 = await chain.aunderstand_query("what is the current humdity at chennai")
    assert res5["city"] == "Chennai"
    assert res5["metric"] == "humidity"
    assert res5["intent"] == "latest"

    res6 = await chain.aunderstand_query("what is the current weather in new york")
    assert res6["city"] == "New York"

    res7 = await chain.aunderstand_query("Show Chennai weather for the past 90 days")
    assert res7["city"] == "Chennai"
    assert res7["intent"] == "historical"
    assert res7["time_window"] == "past 90 days"
    assert res7["start_epoch"] is not None


@pytest.mark.asyncio
async def test_query_understanding_chain_with_mock_llm():
    mock_llm = AsyncMock()
    mock_output = (
        '{"city": "Chennai", "comparison_city": null, "cities": ["Chennai"], '
        '"metric": "wind speed", "intent": "maximum", "aggregation_type": "max", '
        '"time_window": "last 24 hours"}'
    )
    mock_llm.ainvoke.return_value = AIMessage(content=mock_output)

    chain = QueryUnderstandingChain(llm=mock_llm)
    res = await chain.aunderstand_query("Show the maximum wind speed recorded in Chennai over the last 24 hours.")

    assert res["city"] == "Chennai"
    assert res["metric"] == "wind speed"
    assert res["intent"] == "maximum"
    assert res["aggregation_type"] == "max"
    assert res["time_window"] == "last 24 hours"
    assert res["start_epoch"] is not None
