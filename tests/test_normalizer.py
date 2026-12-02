"""Unit tests for weather data normalization and validation."""

from __future__ import annotations

import pytest

from app.ingestion.normalizer import (
    DataValidationError,
    get_weather_description,
    normalize_weather_response,
    parse_utc_timestamp,
    validate_metric_range,
)


def test_parse_utc_timestamp():
    iso_utc, epoch = parse_utc_timestamp("2026-11-19T10:00")
    assert iso_utc == "2026-11-19T10:00:00Z"
    assert epoch > 0

    iso_utc_z, epoch_z = parse_utc_timestamp("2026-11-19T10:00:00Z")
    assert iso_utc_z == "2026-11-19T10:00:00Z"
    assert epoch_z == epoch


def test_validate_metric_range():
    # Valid values
    assert validate_metric_range("temperature", 32.5) == 32.5
    assert validate_metric_range("humidity", 65) == 65.0
    assert validate_metric_range("wind_speed", 15.2) == 15.2
    assert validate_metric_range("cloud_cover", 0.0) == 0.0

    # None preservation
    assert validate_metric_range("temperature", None) is None
    assert validate_metric_range("rainfall", None) is None

    # Invalid out of bounds
    assert validate_metric_range("temperature", 150.0) is None  # Too hot for Earth
    assert validate_metric_range("temperature", -120.0) is None
    assert validate_metric_range("humidity", 120.0) is None     # > 100%
    assert validate_metric_range("humidity", -5.0) is None      # < 0%
    assert validate_metric_range("wind_speed", -10.0) is None
    assert validate_metric_range("wind_direction", 400.0) is None

    # Non-numeric garbage
    assert validate_metric_range("pressure", "invalid_string") is None


def test_wmo_code_description():
    assert get_weather_description(0) == "Clear sky"
    assert get_weather_description(2) == "Partly cloudy"
    assert get_weather_description(63) == "Moderate rain"
    assert get_weather_description(95) == "Thunderstorm"
    assert get_weather_description(None) is None


def test_normalize_weather_response_success():
    raw_payload = {
        "latitude": 13.08,
        "longitude": 80.28,
        "timezone": "UTC",
        "hourly": {
            "time": ["2026-11-19T08:00", "2026-11-19T09:00"],
            "temperature_2m": [31.2, 33.5],
            "relative_humidity_2m": [70, 65],
            "precipitation": [0.0, 1.2],
            "rain": [0.0, 1.2],
            "wind_speed_10m": [12.0, 14.5],
            "wind_direction_10m": [90, 110],
            "weather_code": [1, 61],
            "cloud_cover": [15, 80],
            "pressure_msl": [1012.0, 1010.5],
        },
    }
    city_meta = {
        "name": "Chennai",
        "country": "India",
        "latitude": 13.0827,
        "longitude": 80.2707,
        "timezone": "Asia/Kolkata",
    }

    records = normalize_weather_response(raw_payload, city_meta)
    assert len(records) == 2

    first = records[0]
    assert first["city"] == "Chennai"
    assert first["city_key"] == "chennai"
    assert first["country"] == "India"
    assert first["recorded_at"] == "2026-11-19T08:00:00Z"
    assert first["temperature"] == 31.2
    assert first["humidity"] == 70.0
    assert first["weather_code"] == 1
    assert first["weather_description"] == "Mainly clear"
    assert first["source"] == "Open-Meteo"
    assert first["source_type"] == "numerical_weather_prediction"
    assert "ingested_at" in first
    assert "recorded_at_epoch" in first


def test_normalize_weather_array_mismatch_raises_error():
    raw_payload = {
        "hourly": {
            "time": ["2026-11-19T08:00", "2026-11-19T09:00"],
            "temperature_2m": [31.2],  # Length mismatch: 1 vs 2
        }
    }
    city_meta = {"name": "Chennai"}
    with pytest.raises(DataValidationError, match="Array length mismatch"):
        normalize_weather_response(raw_payload, city_meta)


def test_normalize_weather_missing_hourly_section():
    with pytest.raises(DataValidationError, match="missing 'hourly'"):
        normalize_weather_response({}, {"name": "Chennai"})


def test_normalize_weather_includes_live_current_observation():
    from datetime import datetime, timedelta, timezone

    now_utc = datetime.now(timezone.utc)
    hourly_past = (now_utc - timedelta(minutes=47)).replace(minute=0, second=0, microsecond=0)
    current_slot = (now_utc - timedelta(minutes=2)).replace(second=0, microsecond=0)

    raw_payload = {
        "hourly": {
            "time": [hourly_past.strftime("%Y-%m-%dT%H:%M")],
            "temperature_2m": [28.0],
            "relative_humidity_2m": [76],
        },
        "current": {
            "time": current_slot.strftime("%Y-%m-%dT%H:%M"),
            "temperature_2m": 28.3,
            "relative_humidity_2m": 74,
            "weather_code": 2,
        },
    }
    records = normalize_weather_response(raw_payload, {"name": "Chennai", "country": "India"})
    assert len(records) == 2
    curr = records[-1]
    assert curr["recorded_at"] == current_slot.strftime("%Y-%m-%dT%H:%M:%SZ")
    assert curr["temperature"] == 28.3
    assert curr["humidity"] == 74.0
    assert curr["weather_description"] == "Partly cloudy"
    assert curr["document_type"] == "observation"
