"""LangChain Document Builder.

Converts normalized weather observation dictionaries into LangChain Document objects
with human-readable text representations, deterministic UUIDs for idempotent upsert,
and structured metadata for Qdrant payload indexing.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document

from app.observability.logging import get_logger

logger = get_logger(__name__)

# Fixed namespace UUID for deterministic weather point ID generation
WEATHER_NAMESPACE_UUID = uuid.UUID("a7e8b83e-3f6e-4c7b-a3d8-5089c67e81b2")


def generate_deterministic_id(
    city_key: str,
    recorded_at_epoch: int,
    document_type: str = "observation",
) -> str:
    """Generate a deterministic UUID string based on city, timestamp, and doc type.

    Guarantees idempotent upserts: ingesting the same weather observation twice
    will yield the exact same document ID.
    """
    unique_key = f"weather:{city_key.strip().lower()}:{recorded_at_epoch}:{document_type}"
    return str(uuid.uuid5(WEATHER_NAMESPACE_UUID, unique_key))


def format_wind_direction(degrees: Optional[float]) -> str:
    """Convert meteorological wind direction in degrees to compass heading."""
    if degrees is None:
        return ""
    headings = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    idx = int((degrees + 11.25) / 22.5) % 16
    return f" ({headings[idx]})"


def build_page_content(record: Dict[str, Any]) -> str:
    """Create a grounded, human-readable natural language weather summary for embedding."""
    city = record.get("city", "Unknown")
    country = record.get("country", "")
    location = f"{city}, {country}" if country else city
    recorded_at = record.get("recorded_at", "Unknown time")

    parts: List[str] = [
        f"Weather conditions in {location} at {recorded_at}.",
    ]

    # Weather condition description
    desc = record.get("weather_description")
    if desc:
        parts.append(f"Condition: {desc}.")

    # Temperature
    temp = record.get("temperature")
    if temp is not None:
        parts.append(f"Temperature: {temp}°C.")

    # Humidity
    hum = record.get("humidity")
    if hum is not None:
        parts.append(f"Relative humidity: {hum}%.")

    # Precipitation and Rainfall
    precip = record.get("precipitation")
    rain = record.get("rainfall")
    if rain is not None:
        parts.append(f"Rainfall: {rain} mm.")
    elif precip is not None:
        parts.append(f"Precipitation: {precip} mm.")

    # Wind
    wind_spd = record.get("wind_speed")
    wind_dir = record.get("wind_direction")
    if wind_spd is not None:
        dir_str = format_wind_direction(wind_dir)
        deg_str = f" from {wind_dir}°{dir_str}" if wind_dir is not None else ""
        parts.append(f"Wind speed: {wind_spd} km/h{deg_str}.")

    # Cloud cover
    clouds = record.get("cloud_cover")
    if clouds is not None:
        parts.append(f"Cloud cover: {clouds}%.")

    # Atmospheric Pressure
    press = record.get("pressure")
    if press is not None:
        parts.append(f"Atmospheric pressure: {press} hPa.")

    # Source attribution (avoiding claiming model data as direct station measurements)
    source_type = record.get("source_type", "numerical_weather_prediction")
    source_name = record.get("source", "Open-Meteo")
    parts.append(f"Source: {source_name} ({source_type}).")

    return " ".join(parts)


def build_document_from_record(record: Dict[str, Any]) -> Document:
    """Convert a single normalized record dictionary into a LangChain Document."""
    city_key = record["city_key"]
    recorded_at_epoch = record["recorded_at_epoch"]
    doc_type = record.get("document_type", "observation")

    doc_id = generate_deterministic_id(city_key, recorded_at_epoch, doc_type)
    content = build_page_content(record)

    # Metadata dictionary for Qdrant payload
    metadata: Dict[str, Any] = {
        "id": doc_id,
        "city": record.get("city"),
        "city_key": city_key,
        "country": record.get("country"),
        "latitude": record.get("latitude"),
        "longitude": record.get("longitude"),
        "elevation": record.get("elevation"),
        "timezone": record.get("timezone"),
        "recorded_at": record.get("recorded_at"),
        "recorded_at_epoch": recorded_at_epoch,
        "ingested_at": record.get("ingested_at"),
        "ingested_at_epoch": record.get("ingested_at_epoch"),
        "temperature": record.get("temperature"),
        "humidity": record.get("humidity"),
        "precipitation": record.get("precipitation"),
        "rainfall": record.get("rainfall"),
        "wind_speed": record.get("wind_speed"),
        "wind_direction": record.get("wind_direction"),
        "weather_code": record.get("weather_code"),
        "weather_description": record.get("weather_description"),
        "cloud_cover": record.get("cloud_cover"),
        "pressure": record.get("pressure"),
        "source": record.get("source", "Open-Meteo"),
        "source_type": record.get("source_type", "numerical_weather_prediction"),
        "document_type": doc_type,
    }

    return Document(
        page_content=content,
        metadata=metadata,
        id=doc_id,
    )


def build_documents_from_records(records: List[Dict[str, Any]]) -> List[Document]:
    """Batch convert normalized weather records into LangChain Documents."""
    documents: List[Document] = []
    for record in records:
        try:
            doc = build_document_from_record(record)
            documents.append(doc)
        except Exception as exc:
            logger.warning_ctx(
                f"Failed to build document for record at {record.get('recorded_at')}: {exc}"
            )
    return documents


def build_rollup_documents(records: List[Dict[str, Any]]) -> List[Document]:
    """Aggregate normalized observation records into daily summary rollup Documents."""
    obs_records = [
        r for r in records
        if r.get("document_type", "observation") == "observation"
        and r.get("recorded_at")
    ]
    if not obs_records:
        return []

    by_day: Dict[str, List[Dict[str, Any]]] = {}
    for rec in obs_records:
        day_str = str(rec["recorded_at"])[:10]
        by_day.setdefault(f"{rec['city_key']}:{day_str}", []).append(rec)

    rollups: List[Document] = []
    for _, day_recs in by_day.items():
        first = day_recs[0]
        day_str = str(first["recorded_at"])[:10]
        city = first.get("city", "Unknown")
        city_key = first["city_key"]
        temps = [r["temperature"] for r in day_recs if r.get("temperature") is not None]
        hums = [r["humidity"] for r in day_recs if r.get("humidity") is not None]
        rains = [r["rainfall"] for r in day_recs if r.get("rainfall") is not None]
        winds = [r["wind_speed"] for r in day_recs if r.get("wind_speed") is not None]
        latest_epoch = max(r["recorded_at_epoch"] for r in day_recs)

        avg_t = round(sum(temps) / len(temps), 2) if temps else None
        min_t = round(min(temps), 2) if temps else None
        max_t = round(max(temps), 2) if temps else None
        avg_h = round(sum(hums) / len(hums), 2) if hums else None
        total_r = round(sum(rains), 2) if rains else None
        max_w = round(max(winds), 2) if winds else None

        doc_id = generate_deterministic_id(city_key, latest_epoch, "hourly_rollup")
        summary_parts = [f"Daily weather rollup for {city} on {day_str} ({len(day_recs)} hourly observations)."]
        if avg_t is not None:
            summary_parts.append(f"Temperature avg {avg_t}°C (min {min_t}°C, max {max_t}°C).")
        if avg_h is not None:
            summary_parts.append(f"Average humidity {avg_h}%.")
        if total_r is not None:
            summary_parts.append(f"Total rainfall {total_r} mm.")
        if max_w is not None:
            summary_parts.append(f"Peak wind speed {max_w} km/h.")

        metadata: Dict[str, Any] = {
            "id": doc_id,
            "city": city,
            "city_key": city_key,
            "country": first.get("country"),
            "date_utc": day_str,
            "recorded_at": f"{day_str}T23:59:59Z",
            "recorded_at_epoch": latest_epoch,
            "ingested_at": first.get("ingested_at"),
            "ingested_at_epoch": first.get("ingested_at_epoch"),
            "observation_count": len(day_recs),
            "temperature": avg_t,
            "temperature_min": min_t,
            "temperature_max": max_t,
            "humidity": avg_h,
            "rainfall": total_r,
            "wind_speed": max_w,
            "source": first.get("source", "Open-Meteo"),
            "source_type": first.get("source_type", "numerical_weather_prediction"),
            "document_type": "hourly_rollup",
        }
        rollups.append(Document(page_content=" ".join(summary_parts), metadata=metadata, id=doc_id))

    return rollups
