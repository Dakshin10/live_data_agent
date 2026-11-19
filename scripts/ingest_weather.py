"""CLI script for ingesting weather data from Open-Meteo into Qdrant.

Usage:
    uv run python scripts/ingest_weather.py --cities Chennai Coimbatore Bengaluru Mumbai
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.clients.open_meteo import OpenMeteoClient
from app.ingestion.pipeline import IngestionPipeline
from app.observability.logging import get_logger, setup_logging
from app.vectorstore.collection_manager import CollectionManager
from app.vectorstore.indexer import QdrantWeatherIndexer
from app.vectorstore.qdrant_client import get_qdrant_client

logger = get_logger("scripts.ingest_weather")

DEFAULT_CITIES = [
    "Chennai",
    "Coimbatore",
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Kolkata",
]


async def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest weather data from Open-Meteo API into Qdrant.")
    parser.add_argument(
        "--cities",
        nargs="+",
        default=DEFAULT_CITIES,
        help="List of city names to ingest (e.g. --cities Chennai Coimbatore)",
    )
    parser.add_argument(
        "--past-days",
        type=int,
        default=2,
        help="Number of past days of hourly observations to retrieve (default: 2)",
    )
    parser.add_argument(
        "--forecast-days",
        type=int,
        default=1,
        help="Number of forecast days of hourly observations to retrieve (default: 1)",
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Only fetch and normalize documents, skip Qdrant indexing.",
    )
    args = parser.parse_args()

    setup_logging()
    logger.info_ctx("Starting weather data ingestion script", cities=args.cities, skip_index=args.skip_index)

    indexer_cb = None
    if not args.skip_index:
        qdrant_client = get_qdrant_client()
        coll_manager = CollectionManager(client=qdrant_client)
        coll_manager.initialize_standard_collections(recreate=False)
        indexer = QdrantWeatherIndexer(client=qdrant_client)
        indexer_cb = indexer.upsert_documents

    async with OpenMeteoClient() as client:
        pipeline = IngestionPipeline(client=client, indexer_callback=indexer_cb)
        summary = await pipeline.ingest_cities(
            cities=args.cities,
            past_days=args.past_days,
            forecast_days=args.forecast_days,
        )

    logger.info_ctx(
        "Ingestion completed",
        successful=summary["successful_cities_count"],
        failed=summary["failed_cities_count"],
        total_documents=summary["total_documents_count"],
    )

    if summary["errors"]:
        logger.warning_ctx("Encountered city ingestion errors", errors=summary["errors"])
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
