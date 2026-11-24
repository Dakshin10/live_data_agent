"""Integration and unit tests for FastAPI REST API endpoints."""

from __future__ import annotations

import time
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app.api.routes import get_weather_service
from app.ingestion.document_builder import generate_deterministic_id
from app.main import app
from app.retrieval.retriever import WeatherRetriever
from app.services.weather_service import WeatherService
from app.vectorstore.collection_manager import CollectionManager
from app.vectorstore.indexer import QdrantWeatherIndexer
from app.vectorstore.qdrant_client import get_qdrant_client


@pytest.fixture
def mock_service():
    """Create a fully functional in-memory WeatherService with sample data."""
    client = get_qdrant_client(location=":memory:")
    coll_name = "test_api_obs"

    manager = CollectionManager(client=client, dimension=384)
    manager.create_collection(coll_name, recreate=True)

    indexer = QdrantWeatherIndexer(client=client)
    now_epoch = int(time.time())

    docs = [
        Document(
            page_content="Chennai at 12:00 UTC. Temp: 32.5°C. Humidity: 65%.",
            metadata={
                "id": generate_deterministic_id("chennai", now_epoch, "observation"),
                "city": "Chennai",
                "city_key": "chennai",
                "country": "India",
                "recorded_at": "2026-11-19T12:00:00Z",
                "recorded_at_epoch": now_epoch,
                "temperature": 32.5,
                "humidity": 65.0,
                "document_type": "observation",
            },
            id=generate_deterministic_id("chennai", now_epoch, "observation"),
        ),
        Document(
            page_content="Coimbatore at 12:00 UTC. Temp: 28.0°C. Humidity: 75%.",
            metadata={
                "id": generate_deterministic_id("coimbatore", now_epoch, "observation"),
                "city": "Coimbatore",
                "city_key": "coimbatore",
                "country": "India",
                "recorded_at": "2026-11-19T12:00:00Z",
                "recorded_at_epoch": now_epoch,
                "temperature": 28.0,
                "humidity": 75.0,
                "document_type": "observation",
            },
            id=generate_deterministic_id("coimbatore", now_epoch, "observation"),
        ),
    ]

    indexer.upsert_documents(docs, collection_name=coll_name)
    from app.config import Settings
    custom_settings = Settings(qdrant_collection_observations=coll_name)
    retriever = WeatherRetriever(client=client, collection_name=coll_name, settings=custom_settings)

    service = WeatherService(
        settings=custom_settings,
        retriever=retriever,
        qdrant_client=client,
    )

    return service


@pytest.fixture
def client(mock_service):
    """TestClient with overridden service dependency."""
    app.dependency_overrides[get_weather_service] = lambda: mock_service
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_frontend_dashboard_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Weather Metrics RAG" in response.text
    assert "text/html" in response.headers.get("content-type", "")


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "weather-metrics-rag"
    assert "timestamp_utc" in data


def test_current_weather_missing_city_parameter(client):
    response = client.get("/weather/current?city=")
    assert response.status_code == 400


def test_current_weather_city_not_found(client):
    response = client.get("/weather/current?city=NonExistentCityXYZ")
    assert response.status_code == 404
    assert "No weather observations available" in response.json()["detail"]


def test_current_weather_success(client):
    response = client.get("/weather/current?city=Chennai")
    assert response.status_code == 200
    data = response.json()
    assert data["city"] == "Chennai"
    assert data["has_data"] is True
    assert data["reading"]["temperature"] == 32.5
    assert "freshness" in data


def test_weather_history(client):
    response = client.get("/weather/history?city=Chennai&hours=12")
    assert response.status_code == 200
    data = response.json()
    assert data["city"] == "Chennai"
    assert "records" in data
    assert data["observations_count"] >= 1


def test_rag_query_empty_question(client):
    response = client.post("/rag/query", json={"question": ""})
    assert response.status_code == 400


def test_rag_query_success(client):
    response = client.post(
        "/rag/query",
        json={"question": "What is the current temperature in Chennai?"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert data["city"] == "Chennai"
    assert data["intent"] == "latest"
    assert "latency_ms" in data
    assert isinstance(data["source_timestamps"], list)


def test_cities_endpoint(client):
    response = client.get("/cities")
    assert response.status_code == 200
    data = response.json()
    assert "cities" in data
    assert "Chennai" in data["cities"]
    assert "Coimbatore" in data["cities"]


def test_analytics_compare(client):
    response = client.post(
        "/analytics/compare",
        json={
            "cities": ["Chennai", "Coimbatore"],
            "metric": "temperature",
            "hours": 24,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["operation"] == "compare"
    assert data["metric"] == "temperature"
    assert "comparison_delta" in data["results"]


def test_analytics_ranking(client):
    response = client.post(
        "/analytics/ranking",
        json={
            "cities": ["Chennai", "Coimbatore"],
            "metric": "temperature",
            "criteria": "max",
            "hours": 24,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["operation"] == "ranking"
    assert len(data["results"]["ranked_cities"]) == 2
    assert data["results"]["ranked_cities"][0]["rank"] == 1


def test_ingest_city_endpoint(client, mock_service):
    with patch("app.services.weather_service.OpenMeteoClient") as MockClientClass:
        mock_instance = AsyncMock()
        mock_instance.__aenter__.return_value = mock_instance
        mock_instance.geocode_city.return_value = {
            "name": "Bengaluru",
            "country": "India",
            "latitude": 12.97,
            "longitude": 77.59,
        }
        mock_instance.fetch_weather_forecast.return_value = {
            "hourly": {
                "time": ["2026-11-19T10:00"],
                "temperature_2m": [26.0],
            }
        }
        MockClientClass.return_value = mock_instance

        response = client.post("/ingest/Bengaluru?past_days=1&forecast_days=1")
        assert response.status_code == 201
        data = response.json()
        assert data["status"] == "success"
        assert data["city"] == "Bengaluru"


def test_langsmith_status_endpoint(client):
    """Test GET /observability/langsmith status check."""
    response = client.get("/observability/langsmith")
    assert response.status_code == 200
    data = response.json()
    assert "project" in data
    assert "endpoint" in data
    assert "tracing_active" in data


def test_rag_query_stream_endpoint(client, mock_service):
    """Test POST /rag/query/stream returns streaming response chunks."""
    response = client.post(
        "/rag/query/stream",
        json={"question": "What is the temperature in Chennai?"},
    )
    assert response.status_code == 200
    assert "text/plain" in response.headers.get("content-type", "")
    assert len(response.text) > 0
