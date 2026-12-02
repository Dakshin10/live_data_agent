"""Unit tests for Open-Meteo API Client."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.clients.open_meteo import (
    CityNotFoundError,
    OpenMeteoClient,
    OpenMeteoError,
    RateLimitExceededError,
    WeatherAPIResponseError,
)
from app.config import Settings


@pytest.fixture
def test_settings(tmp_path):
    return Settings(
        raw_data_dir=tmp_path / "raw",
        open_meteo_timeout_seconds=2.0,
        open_meteo_max_retries=2,
        open_meteo_retry_backoff=0.01,
    )


@pytest.mark.asyncio
async def test_geocode_city_success(test_settings):
    mock_payload = {
        "results": [
            {
                "id": 1264527,
                "name": "Chennai",
                "latitude": 13.08784,
                "longitude": 80.27847,
                "elevation": 14.0,
                "country": "India",
                "country_code": "IN",
                "timezone": "Asia/Kolkata",
            }
        ]
    }

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_response = httpx.Response(200, json=mock_payload, request=httpx.Request("GET", "http://test"))
    mock_client.get.return_value = mock_response

    client = OpenMeteoClient(settings=test_settings, http_client=mock_client)
    res = await client.geocode_city("Chennai")

    assert res["name"] == "Chennai"
    assert res["country"] == "India"
    assert res["latitude"] == pytest.approx(13.08784)
    assert res["longitude"] == pytest.approx(80.27847)


@pytest.mark.asyncio
async def test_geocode_city_not_found(test_settings):
    mock_payload = {"results": []}
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_response = httpx.Response(200, json=mock_payload, request=httpx.Request("GET", "http://test"))
    mock_client.get.return_value = mock_response

    client = OpenMeteoClient(settings=test_settings, http_client=mock_client)
    with pytest.raises(CityNotFoundError, match="Could not find coordinates"):
        await client.geocode_city("NonExistentCityXYZ123")


@pytest.mark.asyncio
async def test_geocode_city_empty_name(test_settings):
    client = OpenMeteoClient(settings=test_settings)
    with pytest.raises(CityNotFoundError, match="Empty city name"):
        await client.geocode_city("   ")


@pytest.mark.asyncio
async def test_fetch_weather_forecast_success(test_settings):
    mock_payload = {
        "latitude": 13.08,
        "longitude": 80.28,
        "timezone": "UTC",
        "hourly": {
            "time": ["2026-11-19T00:00", "2026-11-19T01:00"],
            "temperature_2m": [28.5, 29.1],
            "relative_humidity_2m": [75, 72],
            "precipitation": [0.0, 0.0],
            "rain": [0.0, 0.0],
            "wind_speed_10m": [10.2, 11.5],
            "wind_direction_10m": [90, 85],
            "weather_code": [1, 2],
            "cloud_cover": [10, 25],
            "pressure_msl": [1013.2, 1012.8],
        },
    }

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_response = httpx.Response(200, json=mock_payload, request=httpx.Request("GET", "http://test"))
    mock_client.get.return_value = mock_response

    client = OpenMeteoClient(settings=test_settings, http_client=mock_client)
    res = await client.fetch_weather_forecast(13.08, 80.28, past_days=1, forecast_days=1)

    assert "hourly" in res
    assert len(res["hourly"]["time"]) == 2
    sent_params = mock_client.get.call_args.kwargs["params"]
    assert "current" in sent_params and "hourly" in sent_params
    # Verify snapshot saved
    snapshots = list(client.raw_data_dir.glob("*.json"))
    assert len(snapshots) == 1
    with open(snapshots[0], encoding="utf-8") as f:
        data = json.load(f)
        assert data["raw_response"]["latitude"] == 13.08


@pytest.mark.asyncio
async def test_fetch_weather_forecast_retry_on_500(test_settings):
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    # First attempt fails with 500, second succeeds with 200
    mock_err_resp = httpx.Response(500, text="Internal Server Error", request=httpx.Request("GET", "http://test"))
    mock_ok_resp = httpx.Response(200, json={"hourly": {"time": []}}, request=httpx.Request("GET", "http://test"))
    mock_client.get.side_effect = [mock_err_resp, mock_ok_resp]

    client = OpenMeteoClient(settings=test_settings, http_client=mock_client)
    res = await client.fetch_weather_forecast(13.08, 80.28)
    assert res == {"hourly": {"time": []}}
    assert mock_client.get.call_count == 2


@pytest.mark.asyncio
async def test_fetch_weather_rate_limit_exceeded(test_settings):
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_429 = httpx.Response(429, headers={"Retry-After": "0"}, request=httpx.Request("GET", "http://test"))
    mock_client.get.return_value = mock_429

    client = OpenMeteoClient(settings=test_settings, http_client=mock_client)
    with pytest.raises(RateLimitExceededError):
        await client.fetch_weather_forecast(13.08, 80.28)


@pytest.mark.asyncio
async def test_fetch_weather_malformed_json(test_settings):
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_resp = httpx.Response(200, text="Not a JSON response", request=httpx.Request("GET", "http://test"))
    mock_client.get.return_value = mock_resp

    client = OpenMeteoClient(settings=test_settings, http_client=mock_client)
    with pytest.raises(WeatherAPIResponseError, match="Malformed JSON"):
        await client.fetch_weather_forecast(13.08, 80.28)
