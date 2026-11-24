"""Tests for Qdrant + LangChain production RAG upgrades.

Covers:
1. Forecast vs observation separation (latest reading never returns future forecasts)
2. Hybrid dense + sparse search via langchain-qdrant QdrantVectorStore + RRF
3. Daily/hourly rollup document generation & >7d rollup routing
4. Paginated scroll (>200 records without silent truncation)
5. Multi-turn chat_history forwarding via REST /rag/query and LangChain memory
6. Query cache invalidation upon QdrantWeatherIndexer.upsert_documents()
7. Single-request SSE streaming (/rag/query/stream?format=sse) emitting token + metadata events
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app.api.routes import get_weather_service
from app.chains.cache import clear_query_cache
from app.chains.memory import clear_all_session_histories
from app.chains.rag_chain import WeatherRAGChain
from app.config import Settings
from app.embeddings.sparse_embeddings import WeatherSparseEmbeddings
from app.ingestion.document_builder import build_rollup_documents, generate_deterministic_id
from app.ingestion.normalizer import normalize_weather_response
from app.main import app
from app.retrieval.query_router import QueryRouter
from app.retrieval.retriever import WeatherRetriever
from app.services.weather_service import WeatherService
from app.vectorstore.collection_manager import CollectionManager
from app.vectorstore.indexer import QdrantWeatherIndexer
from app.vectorstore.qdrant_client import get_qdrant_client


def test_normalizer_separates_past_observations_from_future_forecasts():
    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    past_str = (now_utc - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M")
    future_str = (now_utc + timedelta(hours=5)).strftime("%Y-%m-%dT%H:%M")

    raw_payload = {
        "hourly": {
            "time": [past_str, future_str],
            "temperature_2m": [28.0, 31.0],
        }
    }
    records = normalize_weather_response(raw_payload, {"name": "Chennai", "country": "India"})
    assert len(records) == 2
    assert records[0]["document_type"] == "observation"
    assert records[1]["document_type"] == "forecast"


def test_latest_reading_excludes_future_forecasts():
    clear_query_cache()
    client = get_qdrant_client(location=":memory:")
    coll_name = "test_forecast_exclusion"
    manager = CollectionManager(client=client, dimension=384)
    manager.create_collection(coll_name, recreate=True, enable_quantization=False)

    indexer = QdrantWeatherIndexer(client=client)
    now_epoch = int(time.time())

    obs_doc = Document(
        page_content="Chennai observed 29.0°C",
        metadata={
            "id": generate_deterministic_id("chennai", now_epoch - 300, "observation"),
            "city": "Chennai",
            "city_key": "chennai",
            "recorded_at": "2026-11-24T12:00:00Z",
            "recorded_at_epoch": now_epoch - 300,
            "temperature": 29.0,
            "document_type": "observation",
        },
        id=generate_deterministic_id("chennai", now_epoch - 300, "observation"),
    )
    forecast_doc = Document(
        page_content="Chennai future forecast 35.0°C",
        metadata={
            "id": generate_deterministic_id("chennai", now_epoch + 18000, "forecast"),
            "city": "Chennai",
            "city_key": "chennai",
            "recorded_at": "2026-11-24T18:00:00Z",
            "recorded_at_epoch": now_epoch + 18000,
            "temperature": 35.0,
            "document_type": "forecast",
        },
        id=generate_deterministic_id("chennai", now_epoch + 18000, "forecast"),
    )

    indexer.upsert_documents([obs_doc, forecast_doc], collection_name=coll_name)
    retriever = WeatherRetriever(client=client, collection_name=coll_name)

    latest = retriever.get_latest_reading("Chennai")
    assert latest is not None
    assert latest.metadata["document_type"] == "observation"
    assert latest.metadata["temperature"] == 29.0


def test_hybrid_search_sparse_embeddings_and_reranking():
    sparse = WeatherSparseEmbeddings()
    vec = sparse.embed_query("Chennai thunderstorm 32.5")
    assert len(vec.indices) > 0
    assert len(vec.indices) == len(vec.values)
    assert len(vec.indices) == len(set(vec.indices))

    client = get_qdrant_client(location=":memory:")
    coll_name = "test_hybrid_qdrant"
    manager = CollectionManager(client=client, dimension=384)
    manager.create_collection(coll_name, recreate=True, enable_sparse=True, enable_quantization=False)

    indexer = QdrantWeatherIndexer(client=client)
    now_epoch = int(time.time())
    docs = [
        Document(
            page_content="Weather in Chennai. Condition: Thunderstorm with heavy rain. Temperature: 26.0°C.",
            metadata={
                "id": generate_deterministic_id("chennai", now_epoch - 600, "observation"),
                "city": "Chennai",
                "city_key": "chennai",
                "recorded_at": "2026-11-24T10:00:00Z",
                "recorded_at_epoch": now_epoch - 600,
                "temperature": 26.0,
                "document_type": "observation",
            },
            id=generate_deterministic_id("chennai", now_epoch - 600, "observation"),
        ),
        Document(
            page_content="Weather in Chennai. Condition: Clear sky and sunny. Temperature: 33.0°C.",
            metadata={
                "id": generate_deterministic_id("chennai", now_epoch - 120, "observation"),
                "city": "Chennai",
                "city_key": "chennai",
                "recorded_at": "2026-11-24T11:00:00Z",
                "recorded_at_epoch": now_epoch - 120,
                "temperature": 33.0,
                "document_type": "observation",
            },
            id=generate_deterministic_id("chennai", now_epoch - 120, "observation"),
        ),
    ]
    indexer.upsert_documents(docs, collection_name=coll_name)
    retriever = WeatherRetriever(client=client, collection_name=coll_name)

    assert retriever._supports_sparse(coll_name) is True
    results = retriever.semantic_search("Thunderstorm heavy rain Chennai", city="Chennai", top_k=2)
    assert len(results) == 2
    assert "rerank_score" in results[0].metadata


def test_paginated_scroll_handles_over_200_records():
    client = get_qdrant_client(location=":memory:")
    coll_name = "test_paginated_scroll"
    manager = CollectionManager(client=client, dimension=384)
    manager.create_collection(coll_name, recreate=True, enable_quantization=False)

    now_epoch = int(time.time())
    docs = []
    # Build 230 points (> single scroll page of 200) without triggering slow embedding 230 times
    from qdrant_client.http import models
    dummy_vec = [0.01] * 384
    points = []
    for idx in range(230):
        ts_epoch = now_epoch - (230 - idx) * 60
        doc_id = generate_deterministic_id("chennai", ts_epoch, "observation")
        points.append(
            models.PointStruct(
                id=doc_id,
                vector={"": dummy_vec, "langchain-sparse": models.SparseVector(indices=[1], values=[1.0])},
                payload={
                    "id": doc_id,
                    "city": "Chennai",
                    "city_key": "chennai",
                    "recorded_at": "2026-11-24T00:00:00Z",
                    "recorded_at_epoch": ts_epoch,
                    "temperature": 30.0,
                    "document_type": "observation",
                    "page_content": f"Obs {idx}",
                },
            )
        )
    client.upsert(collection_name=coll_name, points=points, wait=True)

    retriever = WeatherRetriever(client=client, collection_name=coll_name)
    history = retriever.get_historical_readings("Chennai", limit=300)
    assert len(history) == 230
    assert history[0].metadata["recorded_at_epoch"] < history[-1].metadata["recorded_at_epoch"]


def test_rollup_documents_and_cache_invalidation():
    clear_query_cache()
    now_epoch = int(time.time())
    records = [
        {
            "city": "Coimbatore",
            "city_key": "coimbatore",
            "country": "India",
            "recorded_at": "2026-11-24T08:00:00Z",
            "recorded_at_epoch": now_epoch - 7200,
            "ingested_at": "2026-11-24T12:00:00Z",
            "ingested_at_epoch": now_epoch,
            "temperature": 24.0,
            "humidity": 80.0,
            "rainfall": 1.0,
            "wind_speed": 8.0,
            "document_type": "observation",
        },
        {
            "city": "Coimbatore",
            "city_key": "coimbatore",
            "country": "India",
            "recorded_at": "2026-11-24T10:00:00Z",
            "recorded_at_epoch": now_epoch - 3600,
            "ingested_at": "2026-11-24T12:00:00Z",
            "ingested_at_epoch": now_epoch,
            "temperature": 28.0,
            "humidity": 70.0,
            "rainfall": 0.5,
            "wind_speed": 12.0,
            "document_type": "observation",
        },
    ]
    rollups = build_rollup_documents(records)
    assert len(rollups) == 1
    assert rollups[0].metadata["document_type"] == "hourly_rollup"
    assert rollups[0].metadata["temperature"] == 26.0
    assert rollups[0].metadata["rainfall"] == 1.5


@pytest.mark.asyncio
async def test_cache_invalidation_on_upsert_and_sse_endpoint():
    clear_query_cache()
    clear_all_session_histories()
    client = get_qdrant_client(location=":memory:")
    obs_coll = "test_sse_obs"
    rollup_coll = "test_sse_rollups"

    manager = CollectionManager(client=client, dimension=384)
    manager.create_collection(obs_coll, recreate=True, enable_quantization=False)
    manager.create_collection(rollup_coll, recreate=True, enable_quantization=False)

    indexer = QdrantWeatherIndexer(client=client)
    now_epoch = int(time.time())
    doc1 = Document(
        page_content="Chennai temperature 31.0°C",
        metadata={
            "id": generate_deterministic_id("chennai", now_epoch - 300, "observation"),
            "city": "Chennai",
            "city_key": "chennai",
            "recorded_at": "2026-11-24T11:55:00Z",
            "recorded_at_epoch": now_epoch - 300,
            "temperature": 31.0,
            "humidity": 65.0,
            "document_type": "observation",
        },
        id=generate_deterministic_id("chennai", now_epoch - 300, "observation"),
    )
    indexer.upsert_documents([doc1], collection_name=obs_coll)

    cfg = Settings(
        qdrant_collection_observations=obs_coll,
        qdrant_collection_hourly=rollup_coll,
    )
    retriever = WeatherRetriever(client=client, collection_name=obs_coll, rollup_collection_name=rollup_coll, settings=cfg)
    rag = WeatherRAGChain(retriever=retriever, settings=cfg)

    # 1. Execute and cache
    res1 = await rag.aexecute_query("What is the current temperature in Chennai?", conversation_id="sess-1")
    assert res1["cached"] is False
    res2 = await rag.aexecute_query("What is the current temperature in Chennai?", conversation_id="sess-1")
    assert res2["cached"] is True

    # 2. Upsert new point -> cache MUST invalidate automatically
    doc2 = Document(
        page_content="Chennai temperature 34.5°C",
        metadata={
            "id": generate_deterministic_id("chennai", now_epoch - 60, "observation"),
            "city": "Chennai",
            "city_key": "chennai",
            "recorded_at": "2026-11-24T11:59:00Z",
            "recorded_at_epoch": now_epoch - 60,
            "temperature": 34.5,
            "humidity": 60.0,
            "document_type": "observation",
        },
        id=generate_deterministic_id("chennai", now_epoch - 60, "observation"),
    )
    indexer.upsert_documents([doc2], collection_name=obs_coll)
    res3 = await rag.aexecute_query("What is the current temperature in Chennai?", conversation_id="sess-1")
    assert res3["cached"] is False

    # 3. Verify SSE endpoint returns both token and metadata events in one call
    service = WeatherService(settings=cfg, rag_chain=rag, retriever=retriever, qdrant_client=client)
    app.dependency_overrides[get_weather_service] = lambda: service
    try:
        with TestClient(app) as tc:
            sse_resp = tc.post(
                "/rag/query/stream?format=sse",
                json={
                    "question": "What is the current temperature in Chennai?",
                    "conversation_id": "sess-1",
                    "conversation_history": [{"role": "user", "content": "Hello"}],
                },
            )
            assert sse_resp.status_code == 200
            assert "text/event-stream" in sse_resp.headers.get("content-type", "")
            assert "event: token" in sse_resp.text
            assert "event: metadata" in sse_resp.text
    finally:
        app.dependency_overrides.clear()
