"""Asynchronous Open-Meteo API Client.

Handles city geocoding, current and historical weather data retrieval,
timeouts, exponential backoff retries (including HTTP 429 / 5xx handling),
and raw data snapshotting.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure repository root is on sys.path for direct execution
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import httpx

from app.config import Settings, get_settings
from app.observability.logging import get_logger

logger = get_logger(__name__)


# ------------------------------------------------------------------------------
# Exceptions
# ------------------------------------------------------------------------------
class OpenMeteoError(Exception):
    """Base exception for Open-Meteo API errors."""


class CityNotFoundError(OpenMeteoError):
    """Raised when geocoding fails to resolve a city name."""


class RateLimitExceededError(OpenMeteoError):
    """Raised when HTTP 429 rate limit is encountered and retries are exhausted."""


class WeatherAPIResponseError(OpenMeteoError):
    """Raised when the API returns an error or malformed payload."""


# ------------------------------------------------------------------------------
# Client Implementation
# ------------------------------------------------------------------------------
class OpenMeteoClient:
    """Production-grade asynchronous client for the Open-Meteo APIs."""

    STANDARD_HOURLY_VARS: List[str] = [
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "rain",
        "wind_speed_10m",
        "wind_direction_10m",
        "weather_code",
        "cloud_cover",
        "pressure_msl",
    ]

    def __init__(
        self,
        settings: Optional[Settings] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._external_client = http_client
        self._client: Optional[httpx.AsyncClient] = http_client
        self.raw_data_dir = Path(self.settings.raw_data_dir)
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)

    async def __aenter__(self) -> "OpenMeteoClient":
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.settings.open_meteo_timeout_seconds),
                headers={"User-Agent": "WeatherMetricsRAG/1.0"},
            )
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._external_client is None and self._client is not None:
            await self._client.aclose()
            self._client = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.settings.open_meteo_timeout_seconds),
                headers={"User-Agent": "WeatherMetricsRAG/1.0"},
            )
        return self._client

    async def close(self) -> None:
        """Explicitly close the internal HTTP client if created internally."""
        if self._external_client is None and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _execute_with_retry(
        self,
        url: str,
        params: Dict[str, Any],
        operation_name: str,
    ) -> Dict[str, Any]:
        """Execute an HTTP GET request with exponential backoff and jitter."""
        client = self._get_client()
        max_retries = self.settings.open_meteo_max_retries
        base_backoff = self.settings.open_meteo_retry_backoff

        for attempt in range(1, max_retries + 1):
            try:
                logger.debug_ctx(
                    f"Executing {operation_name} (attempt {attempt}/{max_retries})",
                    url=url,
                    params=params,
                )
                response = await client.get(url, params=params)

                # Handle HTTP 429 Rate Limit
                if response.status_code == 429:
                    retry_after_header = response.headers.get("Retry-After")
                    wait_time = (
                        float(retry_after_header)
                        if retry_after_header and retry_after_header.isdigit()
                        else base_backoff * (2 ** (attempt - 1)) + random.uniform(0.1, 0.5)
                    )
                    logger.warning_ctx(
                        f"Rate limit (429) hit for {operation_name}",
                        attempt=attempt,
                        wait_seconds=wait_time,
                    )
                    if attempt == max_retries:
                        raise RateLimitExceededError(
                            f"Open-Meteo rate limit exceeded after {max_retries} attempts."
                        )
                    await asyncio.sleep(wait_time)
                    continue

                # Handle server errors (5xx)
                if response.status_code >= 500:
                    wait_time = base_backoff * (2 ** (attempt - 1)) + random.uniform(0.1, 0.5)
                    logger.warning_ctx(
                        f"Server error ({response.status_code}) on {operation_name}",
                        attempt=attempt,
                        wait_seconds=wait_time,
                    )
                    if attempt == max_retries:
                        raise WeatherAPIResponseError(
                            f"Server error {response.status_code} from Open-Meteo: {response.text}"
                        )
                    await asyncio.sleep(wait_time)
                    continue

                # Handle client errors (4xx) other than 429
                if response.status_code >= 400:
                    raise WeatherAPIResponseError(
                        f"Client error {response.status_code} from Open-Meteo: {response.text}"
                    )

                # Parse JSON
                try:
                    payload = response.json()
                except Exception as exc:
                    raise WeatherAPIResponseError(
                        f"Malformed JSON received from {url}: {exc}"
                    ) from exc

                # Check if API returned internal error object
                if isinstance(payload, dict) and payload.get("error") is True:
                    reason = payload.get("reason", "Unknown API error")
                    raise WeatherAPIResponseError(f"Open-Meteo returned error: {reason}")

                return payload

            except (httpx.TimeoutException, httpx.NetworkError) as err:
                wait_time = base_backoff * (2 ** (attempt - 1)) + random.uniform(0.1, 0.5)
                logger.warning_ctx(
                    f"Network/timeout error during {operation_name}",
                    attempt=attempt,
                    error=str(err),
                    wait_seconds=wait_time,
                )
                if attempt == max_retries:
                    raise OpenMeteoError(
                        f"Network error communicating with Open-Meteo after {max_retries} attempts: {err}"
                    ) from err
                await asyncio.sleep(wait_time)

        raise OpenMeteoError(f"Exhausted retries for {operation_name}")

    async def geocode_city(self, city_name: str) -> Dict[str, Any]:
        """Resolve a city name into geographical coordinates and metadata.

        Returns a dictionary containing:
        - name: Canonical city name
        - country: Country name
        - country_code: 2-letter ISO code
        - latitude: float
        - longitude: float
        - timezone: string
        - elevation: float or None
        """
        clean_name = city_name.strip()
        if not clean_name:
            raise CityNotFoundError("Empty city name provided.")

        params = {
            "name": clean_name,
            "count": 5,
            "language": "en",
            "format": "json",
        }

        payload = await self._execute_with_retry(
            url=self.settings.open_meteo_geocoding_url,
            params=params,
            operation_name=f"geocoding for '{clean_name}'",
        )

        results = payload.get("results")
        if not results or not isinstance(results, list):
            logger.warning_ctx(f"No geocoding matches found for '{clean_name}'")
            raise CityNotFoundError(f"Could not find coordinates for city: '{clean_name}'")

        # Pick best match: exact match on name (case-insensitive) if possible, else first result
        best_match = results[0]
        for item in results:
            if item.get("name", "").strip().lower() == clean_name.lower():
                best_match = item
                break

        canonical_info = {
            "name": best_match.get("name", clean_name),
            "country": best_match.get("country", "Unknown"),
            "country_code": best_match.get("country_code", ""),
            "latitude": float(best_match["latitude"]),
            "longitude": float(best_match["longitude"]),
            "timezone": best_match.get("timezone", "UTC"),
            "elevation": best_match.get("elevation"),
        }

        logger.info_ctx(
            f"Geocoded city '{clean_name}'",
            canonical_name=canonical_info["name"],
            country=canonical_info["country"],
            latitude=canonical_info["latitude"],
            longitude=canonical_info["longitude"],
        )
        return canonical_info

    async def fetch_weather_forecast(
        self,
        latitude: float,
        longitude: float,
        past_days: int = 2,
        forecast_days: int = 2,
        hourly_vars: Optional[List[str]] = None,
        city_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Fetch hourly weather observations and forecast for specified coordinates in UTC."""
        variables = hourly_vars or self.STANDARD_HOURLY_VARS
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "hourly": ",".join(variables),
            "past_days": max(0, min(past_days, 92)),
            "forecast_days": max(1, min(forecast_days, 16)),
            "timezone": "UTC",  # Guarantee UTC timestamp format
        }

        payload = await self._execute_with_retry(
            url=self.settings.open_meteo_forecast_url,
            params=params,
            operation_name="fetch_weather_forecast",
        )

        # Snapshot raw response
        city_name = (city_metadata or {}).get("name", f"{latitude}_{longitude}")
        self._save_raw_snapshot(
            city_name=city_name,
            data_type="forecast",
            payload=payload,
            metadata=city_metadata,
        )

        return payload

    async def fetch_weather_archive(
        self,
        latitude: float,
        longitude: float,
        start_date: str,
        end_date: str,
        hourly_vars: Optional[List[str]] = None,
        city_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Fetch historical weather data from the Open-Meteo Archive API."""
        variables = hourly_vars or self.STANDARD_HOURLY_VARS
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join(variables),
            "timezone": "UTC",
        }

        payload = await self._execute_with_retry(
            url=self.settings.open_meteo_archive_url,
            params=params,
            operation_name="fetch_weather_archive",
        )

        city_name = (city_metadata or {}).get("name", f"{latitude}_{longitude}")
        self._save_raw_snapshot(
            city_name=city_name,
            data_type="archive",
            payload=payload,
            metadata=city_metadata,
        )

        return payload

    def _save_raw_snapshot(
        self,
        city_name: str,
        data_type: str,
        payload: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[Path]:
        """Save a raw API response snapshot to disk for provenance and testing."""
        try:
            safe_city = re.sub(r"[^\w\-]", "_", city_name).lower()
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            filename = f"{safe_city}_{data_type}_{timestamp}.json"
            file_path = self.raw_data_dir / filename

            snapshot_record = {
                "saved_at_utc": datetime.now(timezone.utc).isoformat(),
                "city": city_name,
                "data_type": data_type,
                "city_metadata": metadata or {},
                "raw_response": payload,
            }

            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(snapshot_record, f, indent=2)

            logger.debug_ctx(f"Saved raw snapshot to {file_path}")
            return file_path
        except Exception as err:
            logger.warning_ctx(f"Failed to save raw snapshot: {err}")
            return None


if __name__ == "__main__":
    async def _demo() -> None:
        city = sys.argv[1] if len(sys.argv) > 1 else "Chennai"
        print(f"\n[+] Testing OpenMeteoClient for city: '{city}'...")
        async with OpenMeteoClient() as client:
            try:
                geo = await client.geocode_city(city)
                print(f"[✓] Geocoding resolved:")
                print(f"    - Name:      {geo['name']}")
                print(f"    - Country:   {geo.get('country', 'N/A')}")
                print(f"    - Latitude:  {geo['latitude']}")
                print(f"    - Longitude: {geo['longitude']}")

                print(f"\n[+] Fetching live forecast & observations (past 1 day + 1 day forecast)...")
                forecast = await client.fetch_weather_forecast(
                    latitude=geo["latitude"],
                    longitude=geo["longitude"],
                    past_days=1,
                    forecast_days=1,
                    city_metadata=geo,
                )
                hourly = forecast.get("hourly", {})
                times = hourly.get("time", [])
                temps = hourly.get("temperature_2m", [])
                humidities = hourly.get("relative_humidity_2m", [])
                winds = hourly.get("wind_speed_10m", [])

                print(f"[✓] Successfully retrieved {len(times)} hourly records.")
                if times:
                    latest_idx = len(times) - 1
                    # Find observation closest to current hour if possible
                    print(f"    - Most recent observation: {times[latest_idx]}")
                    print(f"    - Temperature:             {temps[latest_idx]} °C")
                    print(f"    - Relative Humidity:       {humidities[latest_idx]} %")
                    print(f"    - Wind Speed (10m):        {winds[latest_idx]} km/h")
                    print(f"[✓] Raw snapshot saved to data/raw/")
            except Exception as e:
                print(f"[!] Error running OpenMeteoClient: {e}")

    asyncio.run(_demo())
