"""Unit test verifying the evaluation harness and test cases."""

from __future__ import annotations

import pytest

from app.chains.rag_chain import WeatherRAGChain
from scripts.evaluate_rag import setup_evaluation_vectorstore


@pytest.mark.asyncio
async def test_evaluation_testbed_ground_truth():
    retriever = setup_evaluation_vectorstore()
    rag = WeatherRAGChain(retriever=retriever)

    # 1. Test average temperature calculation accuracy (Chennai: 30, 32, 34 -> mean = 32.0)
    res_avg = await rag.aexecute_query("What was the average temperature in Chennai over the last 6 hours?")
    assert res_avg["analytics"]["average"] == 32.0
    assert res_avg["analytics"]["valid_count"] == 3

    # 2. Test maximum wind speed calculation accuracy (Chennai: 15, 20, 25 -> max = 25.0)
    res_max = await rag.aexecute_query("Show the maximum wind speed recorded in Chennai over the last 24 hours.")
    assert res_max["analytics"]["maximum"] == 25.0

    # 3. Test staleness detection accuracy (StaleCity was recorded 3 hours ago -> > 20 min)
    res_stale = await rag.aexecute_query("What is the temperature in StaleCity?")
    assert res_stale["freshness"]["is_stale"] is True
    assert any("stale" in w.lower() for w in res_stale["warnings"])

    # 4. Test missing city clarification
    res_clarify = await rag.aexecute_query("What was the average temperature over the last 6 hours?")
    assert "Which city" in res_clarify["answer"]
