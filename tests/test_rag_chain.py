"""Unit and integration tests for end-to-end Weather RAG Chain."""

from __future__ import annotations

import time
from unittest.mock import AsyncMock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from app.chains.answer_generation import AnswerGenerationChain
from app.chains.query_understanding import QueryUnderstandingChain
from app.chains.rag_chain import WeatherRAGChain, clear_query_cache
from app.ingestion.document_builder import generate_deterministic_id
from app.retrieval.retriever import WeatherRetriever
from app.vectorstore.collection_manager import CollectionManager
from app.vectorstore.indexer import QdrantWeatherIndexer
from app.vectorstore.qdrant_client import get_qdrant_client


@pytest.fixture
def mock_retriever():
    """In-memory populated retriever fixture with Chennai and Coimbatore observations."""
    clear_query_cache()
    client = get_qdrant_client(location=":memory:")
    coll_name = "test_rag_chain_obs"

    manager = CollectionManager(client=client, dimension=384)
    manager.create_collection(coll_name, recreate=True)

    indexer = QdrantWeatherIndexer(client=client)

    now_epoch = int(time.time())
    docs = [
        # Chennai observations across 3 hours
        Document(
            page_content="Weather in Chennai at 10:00 UTC. Temperature: 32.0°C. Humidity: 65%. Rainfall: 0.0 mm.",
            metadata={
                "id": generate_deterministic_id("chennai", now_epoch - 7200, "observation"),
                "city": "Chennai",
                "city_key": "chennai",
                "country": "India",
                "recorded_at": "2026-11-19T10:00:00Z",
                "recorded_at_epoch": now_epoch - 7200,
                "temperature": 32.0,
                "humidity": 65.0,
                "rainfall": 0.0,
                "document_type": "observation",
            },
            id=generate_deterministic_id("chennai", now_epoch - 7200, "observation"),
        ),
        Document(
            page_content="Weather in Chennai at 11:00 UTC. Temperature: 33.0°C. Humidity: 62%. Rainfall: 0.0 mm.",
            metadata={
                "id": generate_deterministic_id("chennai", now_epoch - 3600, "observation"),
                "city": "Chennai",
                "city_key": "chennai",
                "country": "India",
                "recorded_at": "2026-11-19T11:00:00Z",
                "recorded_at_epoch": now_epoch - 3600,
                "temperature": 33.0,
                "humidity": 62.0,
                "rainfall": 0.0,
                "document_type": "observation",
            },
            id=generate_deterministic_id("chennai", now_epoch - 3600, "observation"),
        ),
        Document(
            page_content="Weather in Chennai at 12:00 UTC. Temperature: 34.0°C. Humidity: 60%. Rainfall: 0.0 mm.",
            metadata={
                "id": generate_deterministic_id("chennai", now_epoch, "observation"),
                "city": "Chennai",
                "city_key": "chennai",
                "country": "India",
                "recorded_at": "2026-11-19T12:00:00Z",
                "recorded_at_epoch": now_epoch,
                "temperature": 34.0,
                "humidity": 60.0,
                "rainfall": 0.0,
                "document_type": "observation",
            },
            id=generate_deterministic_id("chennai", now_epoch, "observation"),
        ),
        # Coimbatore observation
        Document(
            page_content="Weather in Coimbatore at 12:00 UTC. Temperature: 28.0°C. Humidity: 78%. Rainfall: 1.5 mm.",
            metadata={
                "id": generate_deterministic_id("coimbatore", now_epoch, "observation"),
                "city": "Coimbatore",
                "city_key": "coimbatore",
                "country": "India",
                "recorded_at": "2026-11-19T12:00:00Z",
                "recorded_at_epoch": now_epoch,
                "temperature": 28.0,
                "humidity": 78.0,
                "rainfall": 1.5,
                "document_type": "observation",
            },
            id=generate_deterministic_id("coimbatore", now_epoch, "observation"),
        ),
    ]

    indexer.upsert_documents(docs, collection_name=coll_name)

    return WeatherRetriever(client=client, collection_name=coll_name)


@pytest.mark.asyncio
async def test_rag_chain_latest_temperature(mock_retriever):
    rag = WeatherRAGChain(retriever=mock_retriever)
    res = await rag.aexecute_query("What is the current temperature in Chennai?")

    assert res["city"] == "Chennai"
    assert res["intent"] == "latest"
    assert len(res["retrieved_document_ids"]) == 1
    assert "Chennai" in res["answer"]
    assert "34.0" in res["answer"] or "34" in res["answer"]
    assert len(res["source_timestamps"]) == 1
    assert res["latency_ms"] > 0


@pytest.mark.asyncio
async def test_rag_chain_average_temperature(mock_retriever):
    rag = WeatherRAGChain(retriever=mock_retriever)
    res = await rag.aexecute_query("What was the average temperature in Chennai over the last 6 hours?")

    assert res["city"] == "Chennai"
    assert res["intent"] == "average"
    assert res["analytics"]["average"] == 33.0  # mean of 32, 33, 34
    assert res["analytics"]["valid_count"] == 3
    assert "33.0" in res["answer"] or "33" in res["answer"]


@pytest.mark.asyncio
async def test_rag_chain_comparison(mock_retriever):
    rag = WeatherRAGChain(retriever=mock_retriever)
    res = await rag.aexecute_query("Compare humidity between Chennai and Coimbatore")

    assert res["intent"] == "comparison"
    assert "comparison_delta" in res["analytics"]
    assert "Chennai" in res["answer"]
    assert "Coimbatore" in res["answer"]


@pytest.mark.asyncio
async def test_rag_chain_clarification_on_missing_city(mock_retriever):
    rag = WeatherRAGChain(retriever=mock_retriever)
    res = await rag.aexecute_query("What was the average temperature over the last 6 hours?")

    assert "Which city" in res["answer"]
    assert len(res["retrieved_document_ids"]) == 0


@pytest.mark.asyncio
async def test_rag_chain_empty_retrieval(mock_retriever):
    rag = WeatherRAGChain(retriever=mock_retriever)
    res = await rag.aexecute_query("What is the current temperature in NonExistentCity?")

    assert "No weather observations were found" in res["answer"]
    assert len(res["retrieved_document_ids"]) == 0


from langchain_core.runnables import RunnableLambda


@pytest.mark.asyncio
async def test_rag_chain_with_mock_llm(mock_retriever):
    call_tracker = {"count": 0}

    def fake_llm(input_val):
        call_tracker["count"] += 1
        return AIMessage(
            content="The current temperature in Chennai is 34.0°C as recorded at 2026-11-19T12:00:00Z."
        )

    mock_llm = RunnableLambda(fake_llm)
    answer_chain = AnswerGenerationChain(llm=mock_llm)
    rag = WeatherRAGChain(retriever=mock_retriever, answer_chain=answer_chain)

    res = await rag.aexecute_query("What is the current temperature in Chennai?")
    assert "34.0°C" in res["answer"]
    assert call_tracker["count"] == 1


@pytest.mark.asyncio
async def test_rag_chain_allows_weather_typo_end_to_end(mock_retriever):
    rag = WeatherRAGChain(retriever=mock_retriever)
    res = await rag.aexecute_query("what is the current wheather at chennai")

    assert res["intent"] == "latest"
    assert res["city"] == "Chennai"
    assert not res.get("guardrail", {}).get("blocked")
    assert len(res["retrieved_document_ids"]) == 1
    assert "Chennai" in res["answer"]
    assert "34.0" in res["answer"] or "34" in res["answer"]

    events = [ev async for ev in rag.astream_events("what is the current wheather at chennai")]
    metadata_events = [ev["data"] for ev in events if ev["type"] == "metadata"]
    assert len(metadata_events) == 1
    assert metadata_events[0]["intent"] == "latest"
    assert not metadata_events[0].get("guardrail", {}).get("blocked")


def test_clean_answer_formatting_and_note_parsing():
    from app.chains.answer_generation import clean_answer_formatting
    from streamlit_app import format_callout_html, parse_content_and_note

    raw_llm = (
        "The most recent temperature recorded for Chennai was **28.3 °C** at **2026-12-02 T11:00:00 Z**.\n\n"
        "**Data note:** The data is flagged as stale; the latest available observation is from 47 minutes ago "
        "(2026-12-02 T11:00:00 Z)."
    )
    cleaned = clean_answer_formatting(raw_llm)
    assert "28.3°C" in cleaned
    assert "2026-12-02T11:00:00Z" in cleaned
    assert "**Data note:**" not in cleaned
    assert "\n\nData note: The data is flagged as stale" in cleaned

    main_part, note_part = parse_content_and_note(raw_llm)
    assert main_part == "The most recent temperature recorded for Chennai was **28.3°C** at **2026-12-02T11:00:00Z**."
    assert not main_part.endswith("**")
    assert note_part is not None
    assert not note_part.startswith("**")
    assert "2026-12-02T11:00:00Z" in note_part
    assert "**" not in format_callout_html(note_part)
