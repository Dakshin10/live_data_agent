"""Weather Observation Data Normalizer.

Transforms raw Open-Meteo API payloads into validated, standardized Python dictionaries.
Ensures strict UTC timestamp normalization, bounds validation, missing value preservation,
and meteorological code mapping without introducing custom Pydantic schemas.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.observability.logging import get_logger

logger = get_logger(__name__)


# ------------------------------------------------------------------------------
# Exceptions
# ------------------------------------------------------------------------------
class DataValidationError(Exception):
    """Raised when weather API data fails structural or length validation."""


# ------------------------------------------------------------------------------
# Meteorological Constants & Mappings
# ------------------------------------------------------------------------------
WMO_WEATHER_CODE_DESCRIPTIONS: Dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow fall",
    73: "Moderate snow fall",
    75: "Heavy snow fall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}

# Physical bounds for validation
METRIC_BOUNDS: Dict[str, tuple[float, float]] = {
    "temperature": (-90.0, 65.0),      # Celsius
    "humidity": (0.0, 100.0),           # Percentage
    "precipitation": (0.0, 1000.0),     # mm
    "rainfall": (0.0, 1000.0),          # mm
    "wind_speed": (0.0, 450.0),         # km/h
    "wind_direction": (0.0, 360.0),     # Degrees
    "cloud_cover": (0.0, 100.0),        # Percentage
    "pressure": (850.0, 1100.0),        # hPa (sea level)
}


def get_weather_description(code: Optional[int]) -> Optional[str]:
    """Map a WMO weather code to its human-readable description."""
    if code is None:
        return None
    return WMO_WEATHER_CODE_DESCRIPTIONS.get(code, f"Weather condition code {code}")


def validate_metric_range(name: str, value: Any) -> Optional[float]:
    """Validate a numeric metric against meteorological physical bounds.

    Returns the float value if within bounds, or None if invalid or out of bounds.
    Preserves missing values as None. Never invents values.
    """
    if value is None:
        return None

    try:
        num = float(value)
    except (ValueError, TypeError):
        logger.warning_ctx(f"Invalid non-numeric value for {name}: {value}")
        return None

    if name in METRIC_BOUNDS:
        min_val, max_val = METRIC_BOUNDS[name]
        if not (min_val <= num <= max_val):
            logger.warning_ctx(
                f"Metric {name} out of physical bounds: {num} (expected [{min_val}, {max_val}])"
            )
            return None

    return round(num, 2)


def parse_utc_timestamp(time_str: str) -> tuple[str, int]:
    """Parse an Open-Meteo timestamp string into normalized UTC ISO string and epoch seconds."""
    # Open-Meteo returns 'YYYY-MM-DDTHH:MM' or 'YYYY-MM-DDTHH:MM:SS'
    clean_str = time_str.strip()
    if clean_str.endswith("Z"):
        dt = datetime.fromisoformat(clean_str.replace("Z", "+00:00"))
    else:
        dt = datetime.fromisoformat(clean_str)
        # Ensure UTC timezone awareness
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)

    iso_utc = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    epoch_seconds = int(dt.timestamp())
    return iso_utc, epoch_seconds


def normalize_weather_response(
    raw_response: Dict[str, Any],
    city_metadata: Dict[str, Any],
    document_type: str = "observation",
    classify_forecasts: bool = True,
) -> List[Dict[str, Any]]:
    """Normalize raw Open-Meteo response into a list of standardized record dictionaries.

    Parameters:
    - raw_response: The dictionary returned by Open-Meteo forecast or archive endpoint.
    - city_metadata: Dictionary with canonical city, country, lat, lon from geocoding.
    - document_type: Default document type ("observation" or "hourly_rollup").
    - classify_forecasts: When True and document_type is "observation", future timestamps
      (`recorded_at_epoch > ingested_at_epoch`) are tagged as "forecast" so they never
      masquerade as current observations.

    Returns:
    - List of validated, flat observation dictionaries.
    """
    if not isinstance(raw_response, dict):
        raise DataValidationError("Raw response must be a dictionary.")

    hourly = raw_response.get("hourly")
    if not hourly or not isinstance(hourly, dict):
        raise DataValidationError("API response missing 'hourly' section.")

    times = hourly.get("time")
    if not times or not isinstance(times, list):
        raise DataValidationError("API response missing 'hourly.time' list.")

    record_count = len(times)
    if record_count == 0:
        logger.warning_ctx("Received empty hourly time array from API.")
        return []

    # Verify that all present metric arrays have matching lengths
    for key, array in hourly.items():
        if isinstance(array, list) and len(array) != record_count:
            raise DataValidationError(
                f"Array length mismatch for hourly metric '{key}': "
                f"expected {record_count}, found {len(array)}"
            )

    # Ingestion time metadata
    now_utc = datetime.now(timezone.utc)
    ingested_at = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    ingested_at_epoch = int(now_utc.timestamp())

    city_name = city_metadata.get("name", "Unknown")
    city_key = city_name.strip().lower()
    country = city_metadata.get("country", "Unknown")
    latitude = float(city_metadata.get("latitude", raw_response.get("latitude", 0.0)))
    longitude = float(city_metadata.get("longitude", raw_response.get("longitude", 0.0)))
    elevation = city_metadata.get("elevation", raw_response.get("elevation"))
    tz_name = city_metadata.get("timezone", raw_response.get("timezone", "UTC"))

    # Extract hourly metric arrays
    temps = hourly.get("temperature_2m", [None] * record_count)
    humidities = hourly.get("relative_humidity_2m", [None] * record_count)
    precipitations = hourly.get("precipitation", [None] * record_count)
    rains = hourly.get("rain", [None] * record_count)
    wind_speeds = hourly.get("wind_speed_10m", [None] * record_count)
    wind_directions = hourly.get("wind_direction_10m", [None] * record_count)
    weather_codes = hourly.get("weather_code", [None] * record_count)
    cloud_covers = hourly.get("cloud_cover", [None] * record_count)
    pressures = hourly.get("pressure_msl", [None] * record_count)

    normalized_records: List[Dict[str, Any]] = []

    for i in range(record_count):
        raw_time_str = times[i]
        try:
            recorded_at, recorded_at_epoch = parse_utc_timestamp(str(raw_time_str))
        except Exception as exc:
            logger.warning_ctx(f"Skipping record with unparseable timestamp '{raw_time_str}': {exc}")
            continue

        raw_code = weather_codes[i]
        valid_code: Optional[int] = None
        if raw_code is not None:
            try:
                valid_code = int(raw_code)
            except (ValueError, TypeError):
                valid_code = None

        effective_doc_type = document_type
        if (
            classify_forecasts
            and document_type == "observation"
            and recorded_at_epoch > ingested_at_epoch
        ):
            effective_doc_type = "forecast"

        record: Dict[str, Any] = {
            "city": city_name,
            "city_key": city_key,
            "country": country,
            "latitude": latitude,
            "longitude": longitude,
            "elevation": elevation,
            "timezone": tz_name,
            "recorded_at": recorded_at,
            "recorded_at_epoch": recorded_at_epoch,
            "ingested_at": ingested_at,
            "ingested_at_epoch": ingested_at_epoch,
            "temperature": validate_metric_range("temperature", temps[i]),
            "humidity": validate_metric_range("humidity", humidities[i]),
            "precipitation": validate_metric_range("precipitation", precipitations[i]),
            "rainfall": validate_metric_range("rainfall", rains[i]),
            "wind_speed": validate_metric_range("wind_speed", wind_speeds[i]),
            "wind_direction": validate_metric_range("wind_direction", wind_directions[i]),
            "weather_code": valid_code,
            "weather_description": get_weather_description(valid_code),
            "cloud_cover": validate_metric_range("cloud_cover", cloud_covers[i]),
            "pressure": validate_metric_range("pressure", pressures[i]),
            "source": "Open-Meteo",
            "source_type": "numerical_weather_prediction",
            "document_type": effective_doc_type,
        }
        normalized_records.append(record)

    logger.info_ctx(
        f"Normalized {len(normalized_records)} records for city '{city_name}'",
        city=city_name,
        record_count=len(normalized_records),
    )
    return normalized_records
