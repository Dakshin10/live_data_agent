"""Unit and integration tests for LangChain HuggingFace Embeddings and Qdrant Vectorstore."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from app.embeddings.embedding_model import (
    get_embedding_dimension,
    get_embedding_model,
)
from app.ingestion.document_builder import generate_deterministic_id
from app.vectorstore.collection_manager import CollectionManager
from app.vectorstore.indexer import QdrantWeatherIndexer
from app.vectorstore.qdrant_client import get_qdrant_client


@pytest.fixture
def memory_qdrant():
    """In-memory Qdrant client fixture for fast, isolated tests."""
    return get_qdrant_client(location=":memory:")


def test_embedding_model_and_dimension():
    """Verify HuggingFace embedding model loads and computes 384-d vectors."""
    model = get_embedding_model()
    dim = get_embedding_dimension(model)
    assert dim == 384

    # Test single query embedding
    vec = model.embed_query("Current temperature in Chennai is 32C")
    assert len(vec) == 384
    assert isinstance(vec[0], float)


def test_collection_manager_initialization(memory_qdrant):
    """Verify collection creation with cosine similarity and dynamic dimensions."""
    manager = CollectionManager(client=memory_qdrant, dimension=384)
    manager.initialize_standard_collections(recreate=True)

    assert memory_qdrant.collection_exists("weather_observations")
    assert memory_qdrant.collection_exists("weather_hourly_rollups")

    # Verify collection configuration
    info = memory_qdrant.get_collection("weather_observations")
    assert info.config.params.vectors.size == 384
    assert info.config.params.vectors.distance.name == "COSINE"


def test_qdrant_indexer_batch_and_idempotency(memory_qdrant):
    """Verify batch indexing and idempotent point upsert."""
    manager = CollectionManager(client=memory_qdrant, dimension=384)
    manager.create_collection("test_weather_obs", recreate=True)

    indexer = QdrantWeatherIndexer(
        client=memory_qdrant,
        batch_size=2,
    )

    doc_id_1 = generate_deterministic_id("chennai", 1795082400, "observation")
    doc_id_2 = generate_deterministic_id("coimbatore", 1795082400, "observation")

    doc1 = Document(
        page_content="Weather conditions in Chennai at 10:00 UTC. Temperature: 32.5°C.",
        metadata={
            "id": doc_id_1,
            "city": "Chennai",
            "city_key": "chennai",
            "country": "India",
            "recorded_at_epoch": 1795082400,
            "temperature": 32.5,
            "document_type": "observation",
            "source": "Open-Meteo",
            "source_type": "numerical_weather_prediction",
        },
        id=doc_id_1,
    )

    doc2 = Document(
        page_content="Weather conditions in Coimbatore at 10:00 UTC. Temperature: 28.0°C.",
        metadata={
            "id": doc_id_2,
            "city": "Coimbatore",
            "city_key": "coimbatore",
            "country": "India",
            "recorded_at_epoch": 1795082400,
            "temperature": 28.0,
            "document_type": "observation",
            "source": "Open-Meteo",
            "source_type": "numerical_weather_prediction",
        },
        id=doc_id_2,
    )

    # 1. First upsert: 2 documents
    count1 = indexer.upsert_documents([doc1, doc2], collection_name="test_weather_obs")
    assert count1 == 2

    info1 = memory_qdrant.get_collection("test_weather_obs")
    assert info1.points_count == 2

    # 2. Idempotent upsert: Re-ingest the exact same 2 documents
    count2 = indexer.upsert_documents([doc1, doc2], collection_name="test_weather_obs")
    assert count2 == 2

    info2 = memory_qdrant.get_collection("test_weather_obs")
    assert info2.points_count == 2, "Re-upserting identical IDs must not duplicate points"

    # 3. Verify retrieved point payload integrity
    point = memory_qdrant.retrieve(
        collection_name="test_weather_obs",
        ids=[doc_id_1],
        with_payload=True,
    )[0]

    assert point.payload["city"] == "Chennai"
    assert point.payload["temperature"] == 32.5
    assert point.payload["page_content"] == doc1.page_content
