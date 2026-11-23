"""Standalone Scheduled Weather Ingestion Worker.

Runs continuous periodic ingestion into Qdrant at a configurable interval
(default: every 5 minutes).

Usage:
    uv run python scripts/schedule_ingestion.py --interval 5 --cities Chennai Mumbai Delhi Bengaluru
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
from pathlib import Path
import sys

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.clients.open_meteo import OpenMeteoClient
from app.config import get_settings
from app.ingestion.pipeline import IngestionPipeline
from app.observability.logging import get_logger, setup_logging
from app.vectorstore.collection_manager import CollectionManager
from app.vectorstore.indexer import QdrantWeatherIndexer
from app.vectorstore.qdrant_client import get_qdrant_client

logger = get_logger("scripts.schedule_ingestion")

DEFAULT_CITIES = [
    "Chennai",
    "Mumbai",
    "Delhi",
    "Bengaluru",
    "Hyderabad",
    "Kolkata",
]


async def run_scheduler(cities: list[str], interval_minutes: int, past_days: int = 1, forecast_days: int = 1) -> None:
    settings = get_settings()
    setup_logging(log_level=settings.log_level)

    client = get_qdrant_client(settings)
    manager = CollectionManager(client=client, settings=settings)
    manager.initialize_standard_collections(recreate=False)
    indexer = QdrantWeatherIndexer(client=client, settings=settings)

    interval_seconds = max(30, interval_minutes * 60)
    print(f"\n=======================================================")
    print(f"[+] Weather Ingestion Scheduler Active")
    print(f"[+] Interval: {interval_minutes} minutes ({interval_seconds}s)")
    print(f"[+] Cities ({len(cities)}): {', '.join(cities)}")
    print(f"[+] Storage: Qdrant ({settings.qdrant_collection_observations})")
    print(f"=======================================================\n")

    cycle = 1
    while True:
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        print(f"[{now_str}] --- Starting Ingestion Cycle #{cycle} ---")

        async with OpenMeteoClient(settings=settings) as meteo_client:
            pipeline = IngestionPipeline(
                client=meteo_client,
                settings=settings,
                indexer_callback=indexer.upsert_documents,
            )
            for city in cities:
                try:
                    res = await pipeline.ingest_city(
                        city_name=city,
                        past_days=past_days,
                        forecast_days=forecast_days,
                    )
                    print(f"  [✓] {city:12} -> Indexed {res['indexed_count']} records (Total: {res['records_count']})")
                except Exception as err:
                    print(f"  [!] {city:12} -> Failed: {err}")

        print(f"[{now_str}] Cycle #{cycle} complete. Sleeping for {interval_minutes} minutes...\n")
        cycle += 1
        await asyncio.sleep(interval_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run periodic weather data ingestion into Qdrant.")
    parser.add_argument(
        "--interval",
        type=int,
        default=5,
        help="Ingestion interval in minutes (default: 5)",
    )
    parser.add_argument(
        "--cities",
        nargs="+",
        default=DEFAULT_CITIES,
        help="List of cities to periodically ingest",
    )
    parser.add_argument(
        "--past-days",
        type=int,
        default=1,
        help="Past days to retrieve per cycle (default: 1)",
    )
    parser.add_argument(
        "--forecast-days",
        type=int,
        default=1,
        help="Forecast days to retrieve per cycle (default: 1)",
    )

    args = parser.parse_args()
    try:
        asyncio.run(
            run_scheduler(
                cities=args.cities,
                interval_minutes=args.interval,
                past_days=args.past_days,
                forecast_days=args.forecast_days,
            )
        )
    except KeyboardInterrupt:
        print("\n[!] Ingestion scheduler stopped by user.")


if __name__ == "__main__":
    main()
