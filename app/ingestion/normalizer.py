"""Weather Observation Data Normalizer.

Transforms raw Open-Meteo API payloads into validated, standardized Python dictionaries.
Ensures strict UTC timestamp normalization, bounds validation, missing value preservation,
and meteorological code mapping 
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

    # Extract hourly metric arrays once via mapping
    metric_field_map = (
        ("temperature_2m", "temperature"),
        ("relative_humidity_2m", "humidity"),
        ("precipitation", "precipitation"),
        ("rain", "rainfall"),
        ("wind_speed_10m", "wind_speed"),
        ("wind_direction_10m", "wind_direction"),
        ("cloud_cover", "cloud_cover"),
        ("pressure_msl", "pressure"),
    )
    metric_arrays = {
        norm_key: hourly.get(api_key)
        for api_key, norm_key in metric_field_map
    }
    weather_codes = hourly.get("weather_code", [None] * record_count)

    def _build_record(
        recorded_at: str,
        recorded_at_epoch: int,
        raw_code: Any,
        values_by_norm_key: Dict[str, Any],
    ) -> Dict[str, Any]:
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

        return {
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
            **{
                norm_key: validate_metric_range(norm_key, values_by_norm_key.get(norm_key))
                for norm_key in metric_arrays
            },
            "weather_code": valid_code,
            "weather_description": get_weather_description(valid_code),
            "source": "Open-Meteo",
            "source_type": "numerical_weather_prediction",
            "document_type": effective_doc_type,
        }

    normalized_records: List[Dict[str, Any]] = []
    epoch_to_index: Dict[int, int] = {}

    for i in range(record_count):
        raw_time_str = times[i]
        try:
            recorded_at, recorded_at_epoch = parse_utc_timestamp(str(raw_time_str))
        except Exception as exc:
            logger.warning_ctx(f"Skipping record with unparseable timestamp '{raw_time_str}': {exc}")
            continue

        row_values = {
            norm_key: (arr[i] if arr is not None else None)
            for norm_key, arr in metric_arrays.items()
        }
        record = _build_record(recorded_at, recorded_at_epoch, weather_codes[i], row_values)
        epoch_to_index[recorded_at_epoch] = len(normalized_records)
        normalized_records.append(record)

    # Also ingest Open-Meteo's 15-minute live `current` reading when present so observations stay <=20m fresh
    current_block = raw_response.get("current")
    if isinstance(current_block, dict) and current_block.get("time"):
        try:
            curr_at, curr_epoch = parse_utc_timestamp(str(current_block["time"]))
            curr_values = {
                norm_key: current_block.get(api_key)
                for api_key, norm_key in metric_field_map
            }
            curr_record = _build_record(curr_at, curr_epoch, current_block.get("weather_code"), curr_values)
            if curr_epoch in epoch_to_index:
                normalized_records[epoch_to_index[curr_epoch]] = curr_record
            else:
                normalized_records.append(curr_record)
        except Exception as exc:
            logger.warning_ctx(f"Skipping unparseable current observation '{current_block.get('time')}': {exc}")

    logger.info_ctx(
        f"Normalized {len(normalized_records)} records for city '{city_name}'",
        city=city_name,
        record_count=len(normalized_records),
    )
    return normalized_records
