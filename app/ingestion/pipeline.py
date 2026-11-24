"""End-to-End Weather Data Ingestion Pipeline.

Orchestrates geocoding, API retrieval, snapshot storage, normalization,
and LangChain Document generation. Supports integration with Qdrant indexing.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from langchain_core.documents import Document

from app.clients.open_meteo import CityNotFoundError, OpenMeteoClient, OpenMeteoError
from app.config import Settings, get_settings
from app.ingestion.document_builder import (
    build_documents_from_records,
    build_rollup_documents,
)
from app.ingestion.normalizer import normalize_weather_response
from app.observability.logging import get_logger

logger = get_logger(__name__)


class IngestionPipeline:
    """Production ingestion pipeline orchestrator."""

    def __init__(
        self,
        client: Optional[OpenMeteoClient] = None,
        settings: Optional[Settings] = None,
        indexer_callback: Optional[Callable[[List[Document]], Any]] = None,
        rollup_indexer_callback: Optional[Callable[[List[Document]], Any]] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client or OpenMeteoClient(settings=self.settings)
        self.indexer_callback = indexer_callback
        self.rollup_indexer_callback = rollup_indexer_callback

    async def ingest_city(
        self,
        city_name: str,
        past_days: int = 2,
        forecast_days: int = 2,
    ) -> Dict[str, Any]:
        """Ingest weather data for a single city.

        Steps:
        1. Resolve city via Geocoding API.
        2. Fetch hourly weather observations from Open-Meteo Forecast API.
        3. Normalize API response into validated dictionaries.
        4. Generate LangChain Document objects with deterministic IDs.
        5. Invoke indexer callback if configured (Phase 2 integration).
        """
        logger.info_ctx(f"Starting ingestion for city: '{city_name}'", city=city_name)

        # 1. Geocode
        geo_info = await self.client.geocode_city(city_name)
        canonical_name = geo_info["name"]

        # 2. Fetch weather observations
        raw_payload = await self.client.fetch_weather_forecast(
            latitude=geo_info["latitude"],
            longitude=geo_info["longitude"],
            past_days=past_days,
            forecast_days=forecast_days,
            city_metadata=geo_info,
        )

        # 3. Normalize records
        normalized_records = normalize_weather_response(
            raw_response=raw_payload,
            city_metadata=geo_info,
            document_type="observation",
        )

        # 4. Build LangChain Documents (observations/forecasts + daily summary rollups)
        documents = build_documents_from_records(normalized_records)
        rollup_documents = build_rollup_documents(normalized_records)

        # 5. Index into Vectorstore if indexer callback provided
        indexed_count = 0
        if self.indexer_callback is not None and documents:
            try:
                res = self.indexer_callback(documents)
                if hasattr(res, "__await__"):
                    await res
                indexed_count = len(documents)
            except Exception as exc:
                logger.error_ctx(
                    f"Indexing error during city ingestion: {exc}",
                    city=canonical_name,
                    error=str(exc),
                )
                raise

        if self.rollup_indexer_callback is not None and rollup_documents:
            try:
                r_res = self.rollup_indexer_callback(rollup_documents)
                if hasattr(r_res, "__await__"):
                    await r_res
            except Exception as exc:
                logger.warning_ctx(f"Rollup indexing skipped for '{canonical_name}': {exc}")

        result: Dict[str, Any] = {
            "city": canonical_name,
            "city_key": canonical_name.strip().lower(),
            "country": geo_info.get("country", ""),
            "latitude": geo_info["latitude"],
            "longitude": geo_info["longitude"],
            "records_count": len(normalized_records),
            "documents_count": len(documents),
            "indexed_count": indexed_count,
            "normalized_records": normalized_records,
            "documents": documents,
        }

        logger.info_ctx(
            f"Successfully processed city '{canonical_name}'",
            city=canonical_name,
            documents_count=len(documents),
        )
        return result

    async def ingest_cities(
        self,
        cities: List[str],
        past_days: int = 2,
        forecast_days: int = 2,
    ) -> Dict[str, Any]:
        """Ingest weather data for multiple cities with isolated error handling."""
        results: List[Dict[str, Any]] = []
        errors: List[Dict[str, str]] = []
        total_docs = 0

        for city in cities:
            try:
                city_result = await self.ingest_city(
                    city_name=city,
                    past_days=past_days,
                    forecast_days=forecast_days,
                )
                results.append({
                    "city": city_result["city"],
                    "country": city_result["country"],
                    "documents_count": city_result["documents_count"],
                    "indexed_count": city_result["indexed_count"],
                })
                total_docs += city_result["documents_count"]
            except (CityNotFoundError, OpenMeteoError) as err:
                logger.error_ctx(f"Ingestion failed for city '{city}': {err}", city=city)
                errors.append({"city": city, "error": str(err)})
            except Exception as unhandled:
                logger.error_ctx(f"Unexpected error for city '{city}': {unhandled}", city=city)
                errors.append({"city": city, "error": str(unhandled)})

        return {
            "successful_cities_count": len(results),
            "failed_cities_count": len(errors),
            "total_documents_count": total_docs,
            "results": results,
            "errors": errors,
        }
