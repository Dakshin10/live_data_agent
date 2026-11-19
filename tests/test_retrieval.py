"""Unit and integration tests for hybrid retrieval, filters, reranker, and router."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from app.ingestion.document_builder import generate_deterministic_id
from app.retrieval.filters import (
    build_city_filter,
    build_multi_city_filter,
    build_time_range_filter,
    point_to_document,
)
from app.retrieval.query_router import QueryRouter
from app.retrieval.reranker import WeatherReranker
from app.retrieval.retriever import WeatherRetriever
from app.vectorstore.collection_manager import CollectionManager
from app.vectorstore.indexer import QdrantWeatherIndexer
from app.vectorstore.qdrant_client import get_qdrant_client


@pytest.fixture
def populated_retriever():
    """Create an in-memory Qdrant client populated with sample weather observations."""
    client = get_qdrant_client(location=":memory:")
    coll_name = "test_retrieval_obs"

    # 1. Create collection
    manager = CollectionManager(client=client, dimension=384)
    manager.create_collection(coll_name, recreate=True)

    # 2. Populate sample documents: Chennai across 3 hours, Coimbatore across 2 hours
    indexer = QdrantWeatherIndexer(client=client)

    docs = [
        # Chennai 10:00 UTC (oldest)
        Document(
            page_content="Weather in Chennai at 10:00 UTC. Temp: 30.0°C. Humidity: 70%. Condition: Clear sky.",
            metadata={
                "id": generate_deterministic_id("chennai", 1000, "observation"),
                "city": "Chennai",
                "city_key": "chennai",
                "country": "India",
                "recorded_at": "2026-11-19T10:00:00Z",
                "recorded_at_epoch": 1000,
                "temperature": 30.0,
                "humidity": 70.0,
                "document_type": "observation",
                "source": "Open-Meteo",
                "source_type": "numerical_weather_prediction",
            },
            id=generate_deterministic_id("chennai", 1000, "observation"),
        ),
        # Chennai 11:00 UTC
        Document(
            page_content="Weather in Chennai at 11:00 UTC. Temp: 32.5°C. Humidity: 65%. Condition: Partly cloudy.",
            metadata={
                "id": generate_deterministic_id("chennai", 2000, "observation"),
                "city": "Chennai",
                "city_key": "chennai",
                "country": "India",
                "recorded_at": "2026-11-19T11:00:00Z",
                "recorded_at_epoch": 2000,
                "temperature": 32.5,
                "humidity": 65.0,
                "document_type": "observation",
                "source": "Open-Meteo",
                "source_type": "numerical_weather_prediction",
            },
            id=generate_deterministic_id("chennai", 2000, "observation"),
        ),
        # Chennai 12:00 UTC (newest)
        Document(
            page_content="Weather in Chennai at 12:00 UTC. Temp: 34.0°C. Humidity: 60%. Condition: Very hot and sunny.",
            metadata={
                "id": generate_deterministic_id("chennai", 3000, "observation"),
                "city": "Chennai",
                "city_key": "chennai",
                "country": "India",
                "recorded_at": "2026-11-19T12:00:00Z",
                "recorded_at_epoch": 3000,
                "temperature": 34.0,
                "humidity": 60.0,
                "document_type": "observation",
                "source": "Open-Meteo",
                "source_type": "numerical_weather_prediction",
            },
            id=generate_deterministic_id("chennai", 3000, "observation"),
        ),
        # Coimbatore 12:00 UTC
        Document(
            page_content="Weather in Coimbatore at 12:00 UTC. Temp: 27.5°C. Humidity: 80%. Condition: Overcast with light drizzle.",
            metadata={
                "id": generate_deterministic_id("coimbatore", 3000, "observation"),
                "city": "Coimbatore",
                "city_key": "coimbatore",
                "country": "India",
                "recorded_at": "2026-11-19T12:00:00Z",
                "recorded_at_epoch": 3000,
                "temperature": 27.5,
                "humidity": 80.0,
                "document_type": "observation",
                "source": "Open-Meteo",
                "source_type": "numerical_weather_prediction",
            },
            id=generate_deterministic_id("coimbatore", 3000, "observation"),
        ),
    ]

    indexer.upsert_documents(docs, collection_name=coll_name)

    return WeatherRetriever(
        client=client,
        collection_name=coll_name,
    )


def test_get_latest_reading_returns_newest_record(populated_retriever):
    """Verify that latest reading retrieval uses timestamp order and returns epoch 3000."""
    doc = populated_retriever.get_latest_reading("Chennai")
    assert doc is not None
    assert doc.metadata["city"] == "Chennai"
    assert doc.metadata["recorded_at_epoch"] == 3000
    assert doc.metadata["temperature"] == 34.0


def test_get_historical_readings_time_window(populated_retriever):
    """Verify time range filtering returns exact slice chronologically."""
    # Request range [1000, 2000] for Chennai
    docs = populated_retriever.get_historical_readings("Chennai", start_epoch=1000, end_epoch=2000)
    assert len(docs) == 2
    assert docs[0].metadata["recorded_at_epoch"] == 1000
    assert docs[1].metadata["recorded_at_epoch"] == 2000


def test_multi_city_readings_partitioning(populated_retriever):
    """Verify partitioned multi-city retrieval."""
    partitioned = populated_retriever.get_multi_city_readings(["Chennai", "Coimbatore"])
    assert "Chennai" in partitioned
    assert "Coimbatore" in partitioned
    assert len(partitioned["Chennai"]) == 3
    assert len(partitioned["Coimbatore"]) == 1


def test_semantic_search_with_city_filter(populated_retriever):
    """Verify semantic vector search correctly retrieves matching content."""
    docs = populated_retriever.semantic_search(
        query="hot and sunny weather",
        city="Chennai",
        top_k=2,
    )
    assert len(docs) > 0
    assert docs[0].metadata["city"] == "Chennai"
    assert "hot" in docs[0].page_content.lower() or "temp" in docs[0].page_content.lower()


def test_reranker_reordering():
    """Verify WeatherReranker applies recency and relevance composite weighting."""
    reranker = WeatherReranker(enabled=True, recency_weight=0.5, semantic_weight=0.5)

    doc_old = Document(
        page_content="Older observation",
        metadata={"retrieval_score": 0.8, "recorded_at_epoch": 1000},
    )
    doc_new = Document(
        page_content="Newer observation",
        metadata={"retrieval_score": 0.78, "recorded_at_epoch": 5000},
    )

    reranked = reranker.rerank("weather query", [doc_old, doc_new])
    assert len(reranked) == 2
    assert "rerank_score" in reranked[0].metadata
    # The newer document receives a significant recency boost
    assert reranked[0].metadata["recorded_at_epoch"] == 5000


def test_query_router_latest_intent(populated_retriever):
    """Verify router dispatches 'latest' intent to get_latest_reading."""
    router = QueryRouter(retriever=populated_retriever)
    result = router.route_and_retrieve({"intent": "latest", "city": "Chennai"})

    assert result["strategy"] == "latest_reading"
    assert len(result["documents"]) == 1
    assert result["documents"][0].metadata["recorded_at_epoch"] == 3000


def test_query_router_comparison_intent(populated_retriever):
    """Verify router dispatches 'comparison' intent across cities."""
    router = QueryRouter(retriever=populated_retriever)
    result = router.route_and_retrieve({
        "intent": "comparison",
        "city": "Chennai",
        "comparison_city": "Coimbatore",
    })

    assert result["strategy"] == "multi_city_comparison"
    assert "Chennai" in result["partitioned_documents"]
    assert "Coimbatore" in result["partitioned_documents"]


def test_langchain_base_retriever_interface(populated_retriever):
    """Verify that retriever satisfies LangChain's Runnable interface (invoke)."""
    docs = populated_retriever.invoke("Weather conditions in Chennai")
    assert isinstance(docs, list)
    assert len(docs) > 0
    assert isinstance(docs[0], Document)
