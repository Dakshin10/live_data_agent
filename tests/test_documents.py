"""Unit tests for LangChain Document generation and deterministic IDs."""

from __future__ import annotations

from langchain_core.documents import Document

from app.ingestion.document_builder import (
    build_document_from_record,
    build_documents_from_records,
    build_page_content,
    format_wind_direction,
    generate_deterministic_id,
)


def test_deterministic_id_generation():
    id1 = generate_deterministic_id("chennai", 1795082400, "observation")
    id2 = generate_deterministic_id("chennai", 1795082400, "observation")
    assert id1 == id2, "Identical inputs must yield identical deterministic IDs"

    # Different time gives different ID
    id3 = generate_deterministic_id("chennai", 1795086000, "observation")
    assert id1 != id3

    # Different city gives different ID
    id4 = generate_deterministic_id("coimbatore", 1795082400, "observation")
    assert id1 != id4


def test_format_wind_direction():
    assert "N" in format_wind_direction(0.0)
    assert "E" in format_wind_direction(90.0)
    assert "S" in format_wind_direction(180.0)
    assert "W" in format_wind_direction(270.0)
    assert format_wind_direction(None) == ""


def test_build_document_from_record():
    record = {
        "city": "Chennai",
        "city_key": "chennai",
        "country": "India",
        "latitude": 13.0827,
        "longitude": 80.2707,
        "elevation": 14.0,
        "timezone": "UTC",
        "recorded_at": "2026-11-19T10:00:00Z",
        "recorded_at_epoch": 1795082400,
        "ingested_at": "2026-11-19T12:00:00Z",
        "ingested_at_epoch": 1795089600,
        "temperature": 32.5,
        "humidity": 68.0,
        "precipitation": 0.0,
        "rainfall": 0.0,
        "wind_speed": 12.0,
        "wind_direction": 90.0,
        "weather_code": 2,
        "weather_description": "Partly cloudy",
        "cloud_cover": 20.0,
        "pressure": 1012.0,
        "source": "Open-Meteo",
        "source_type": "numerical_weather_prediction",
        "document_type": "observation",
    }

    doc = build_document_from_record(record)
    assert isinstance(doc, Document)
    assert doc.id == generate_deterministic_id("chennai", 1795082400, "observation")

    # Verify content formatting
    assert "Weather conditions in Chennai, India" in doc.page_content
    assert "Temperature: 32.5°C" in doc.page_content
    assert "Relative humidity: 68.0%" in doc.page_content
    assert "Wind speed: 12.0 km/h" in doc.page_content
    assert "Source: Open-Meteo (numerical_weather_prediction)" in doc.page_content

    # Verify metadata fields
    assert doc.metadata["city"] == "Chennai"
    assert doc.metadata["temperature"] == 32.5
    assert doc.metadata["recorded_at_epoch"] == 1795082400
    assert doc.metadata["document_type"] == "observation"


def test_build_documents_from_records_batch():
    records = [
        {
            "city": "Chennai",
            "city_key": "chennai",
            "country": "India",
            "latitude": 13.0827,
            "longitude": 80.2707,
            "recorded_at": "2026-11-19T10:00:00Z",
            "recorded_at_epoch": 1795082400,
            "temperature": 32.5,
            "humidity": 65.0,
            "document_type": "observation",
        },
        {
            "city": "Coimbatore",
            "city_key": "coimbatore",
            "country": "India",
            "latitude": 11.0168,
            "longitude": 76.9558,
            "recorded_at": "2026-11-19T10:00:00Z",
            "recorded_at_epoch": 1795082400,
            "temperature": 27.8,
            "humidity": 78.0,
            "document_type": "observation",
        },
    ]

    docs = build_documents_from_records(records)
    assert len(docs) == 2
    assert docs[0].metadata["city"] == "Chennai"
    assert docs[1].metadata["city"] == "Coimbatore"
