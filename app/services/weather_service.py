"""Weather Service Application Layer.

Decouples presentation (FastAPI routes) from RAG orchestration,
vectorstore retrieval, numerical analytics, and Open-Meteo ingestion.
Does not introduce custom Pydantic schemas.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from app.analytics.comparisons import compare_cities, rank_cities
from app.analytics.freshness import validate_freshness
from app.chains.rag_chain import WeatherRAGChain
from app.clients.open_meteo import OpenMeteoClient
from app.config import Settings, get_settings
from app.ingestion.pipeline import IngestionPipeline
from app.observability.logging import get_logger
from app.retrieval.retriever import WeatherRetriever
from app.schemas.response import (
    format_analytics_response,
    format_rag_response,
    format_weather_response,
)
from app.vectorstore.collection_manager import CollectionManager
from app.vectorstore.indexer import QdrantWeatherIndexer
from app.vectorstore.qdrant_client import get_qdrant_client

logger = get_logger(__name__)


class WeatherService:
    """Service layer orchestrating weather intelligence operations."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        rag_chain: Optional[WeatherRAGChain] = None,
        retriever: Optional[WeatherRetriever] = None,
        qdrant_client: Optional[Any] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.qdrant_client = qdrant_client or get_qdrant_client(self.settings)
        self.collection_manager = CollectionManager(client=self.qdrant_client, settings=self.settings)
        self.indexer = QdrantWeatherIndexer(client=self.qdrant_client, settings=self.settings)
        self.retriever = retriever or WeatherRetriever(client=self.qdrant_client, settings=self.settings)
        self.rag_chain = rag_chain or WeatherRAGChain(
            retriever=self.retriever,
            settings=self.settings,
            auto_ingest_callback=self.ingest_city,
        )

    async def get_current_weather(self, city: str) -> Dict[str, Any]:
        """Retrieve current/latest weather reading for a city."""
        doc = self.retriever.get_latest_reading(city=city)
        if not doc:
            # Auto-ingest fallback if city has not been loaded into Qdrant yet
            try:
                logger.info_ctx(f"No current reading for '{city}'; attempting on-demand ingestion", city=city)
                await self.ingest_city(city=city, past_days=1, forecast_days=1)
                doc = self.retriever.get_latest_reading(city=city)
            except Exception as exc:
                logger.warning_ctx(f"Auto-ingest fallback failed for '{city}': {exc}", error=str(exc))

        if not doc:
            freshness = validate_freshness([])
            return format_weather_response(city=city, reading=None, freshness=freshness)

        freshness = validate_freshness([doc])
        reading = {
            "city": doc.metadata.get("city"),
            "country": doc.metadata.get("country"),
            "recorded_at": doc.metadata.get("recorded_at"),
            "temperature": doc.metadata.get("temperature"),
            "humidity": doc.metadata.get("humidity"),
            "precipitation": doc.metadata.get("precipitation"),
            "rainfall": doc.metadata.get("rainfall"),
            "wind_speed": doc.metadata.get("wind_speed"),
            "wind_direction": doc.metadata.get("wind_direction"),
            "weather_condition": doc.metadata.get("weather_description"),
            "cloud_cover": doc.metadata.get("cloud_cover"),
            "pressure": doc.metadata.get("pressure"),
            "source": doc.metadata.get("source"),
            "source_type": doc.metadata.get("source_type"),
        }
        return format_weather_response(city=city, reading=reading, freshness=freshness)

    async def get_weather_history(
        self,
        city: str,
        hours: int = 24,
    ) -> Dict[str, Any]:
        """Retrieve historical observation time series for a city."""
        now_epoch = int(time.time())
        start_epoch = now_epoch - (max(1, hours) * 3600)

        docs = self.retriever.get_historical_readings(
            city=city,
            start_epoch=start_epoch,
            end_epoch=now_epoch,
            limit=hours * 2,
        )

        freshness = validate_freshness(
            docs,
            requested_start_epoch=start_epoch,
            requested_end_epoch=now_epoch,
        )

        records = [doc.metadata for doc in docs]
        return {
            "city": city,
            "hours_requested": hours,
            "observations_count": len(records),
            "records": records,
            "freshness": freshness,
            "warnings": freshness.get("warnings", []),
        }

    async def query_rag(
        self,
        question: str,
        conversation_id: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Execute natural language weather RAG query."""
        return await self.rag_chain.aexecute_query(
            question=question,
            conversation_id=conversation_id,
            raw_history=conversation_history,
        )

    async def astream_rag(
        self,
        question: str,
        conversation_id: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ):
        """Stream weather RAG response plain-text tokens."""
        async for chunk in self.rag_chain.astream_query(
            question=question,
            conversation_id=conversation_id,
            raw_history=conversation_history,
        ):
            yield chunk

    async def astream_rag_events(
        self,
        question: str,
        conversation_id: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ):
        """Stream structured weather RAG token + metadata events for SSE."""
        async for event in self.rag_chain.astream_events(
            question=question,
            conversation_id=conversation_id,
            raw_history=conversation_history,
        ):
            yield event

    async def ingest_city(
        self,
        city: str,
        past_days: int = 2,
        forecast_days: int = 1,
    ) -> Dict[str, Any]:
        """Trigger ingestion of weather data from Open-Meteo into Qdrant (observations + rollups)."""
        self.collection_manager.initialize_standard_collections(recreate=False)

        async with OpenMeteoClient(settings=self.settings) as client:
            pipeline = IngestionPipeline(
                client=client,
                settings=self.settings,
                indexer_callback=self.indexer.upsert_documents,
                rollup_indexer_callback=lambda docs: self.indexer.upsert_documents(
                    docs, collection_name=self.settings.qdrant_collection_hourly
                ),
            )
            result = await pipeline.ingest_city(
                city_name=city,
                past_days=past_days,
                forecast_days=forecast_days,
            )

        return {
            "status": "success",
            "city": result["city"],
            "country": result["country"],
            "records_count": result["records_count"],
            "documents_indexed": result["indexed_count"],
        }

    async def list_available_cities(self) -> Dict[str, Any]:
        """List distinct cities currently indexed in the vector database."""
        cities = self.retriever.get_indexed_cities()
        return {
            "count": len(cities),
            "cities": cities,
        }

    async def compare_analytics(
        self,
        cities: List[str],
        metric: str = "temperature",
        hours: int = 24,
    ) -> Dict[str, Any]:
        """Perform deterministic comparative analysis between cities."""
        now_epoch = int(time.time())
        start_epoch = now_epoch - (max(1, hours) * 3600)

        city_map = self.retriever.get_multi_city_readings(
            cities=cities,
            start_epoch=start_epoch,
            end_epoch=now_epoch,
        )

        data = compare_cities(city_map, metric=metric)
        return format_analytics_response(operation="compare", metric=metric, data=data)

    async def rank_analytics(
        self,
        cities: Optional[List[str]] = None,
        metric: str = "temperature",
        criteria: str = "max",
        hours: int = 24,
    ) -> Dict[str, Any]:
        """Perform deterministic ranking across cities."""
        target_cities = cities
        if not target_cities:
            available = await self.list_available_cities()
            target_cities = available.get("cities") or ["Chennai", "Coimbatore", "Bengaluru"]

        now_epoch = int(time.time())
        start_epoch = now_epoch - (max(1, hours) * 3600)

        city_map = self.retriever.get_multi_city_readings(
            cities=target_cities,
            start_epoch=start_epoch,
            end_epoch=now_epoch,
        )

        data = rank_cities(city_map, metric=metric, criteria=criteria)
        return format_analytics_response(operation="ranking", metric=metric, data=data)
