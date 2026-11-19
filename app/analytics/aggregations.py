"""Deterministic Numerical Weather Aggregations.

Provides mathematical and statistical calculation functions strictly in Python.
Handles missing values, empty datasets, division by zero, and unit preservation
without using custom Pydantic schemas.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document

from app.observability.logging import get_logger

logger = get_logger(__name__)

# Standard units mapping for meteorological metrics
METRIC_UNITS: Dict[str, str] = {
    "temperature": "°C",
    "humidity": "%",
    "precipitation": "mm",
    "rainfall": "mm",
    "wind_speed": "km/h",
    "wind speed": "km/h",
    "wind_direction": "°",
    "wind direction": "°",
    "cloud_cover": "%",
    "cloud cover": "%",
    "pressure": "hPa",
}

# Alias mapping for metric keys in metadata
METRIC_FIELD_ALIASES: Dict[str, str] = {
    "temperature": "temperature",
    "temp": "temperature",
    "humidity": "humidity",
    "precipitation": "precipitation",
    "rainfall": "rainfall",
    "rain": "rainfall",
    "wind speed": "wind_speed",
    "wind_speed": "wind_speed",
    "wind direction": "wind_direction",
    "wind_direction": "wind_direction",
    "cloud cover": "cloud_cover",
    "cloud_cover": "cloud_cover",
    "pressure": "pressure",
}


def get_metric_unit(metric_name: str) -> str:
    """Return the physical unit symbol for a given meteorological variable."""
    return METRIC_UNITS.get(metric_name.lower().strip(), "")


def normalize_metric_name(metric_name: str) -> str:
    """Normalize user or query metric name to the internal metadata key."""
    clean = metric_name.lower().strip()
    return METRIC_FIELD_ALIASES.get(clean, clean)


def extract_metric_series(
    documents: List[Document],
    metric: str,
) -> Tuple[List[float], List[Dict[str, Any]], int]:
    """Extract valid numerical series, timestamps, and missing counts from documents.

    Returns:
    - values: list of float values
    - points: list of dicts with {"value": float, "recorded_at": str, "recorded_at_epoch": int}
    - missing_count: number of records where value was None or non-numeric
    """
    key = normalize_metric_name(metric)
    values: List[float] = []
    points: List[Dict[str, Any]] = []
    missing_count = 0

    for doc in documents:
        raw_val = doc.metadata.get(key)
        if raw_val is None:
            missing_count += 1
            continue

        try:
            val = float(raw_val)
            values.append(val)
            points.append({
                "value": val,
                "recorded_at": doc.metadata.get("recorded_at"),
                "recorded_at_epoch": doc.metadata.get("recorded_at_epoch"),
            })
        except (ValueError, TypeError):
            missing_count += 1

    return values, points, missing_count


def calculate_average(
    documents: List[Document],
    metric: str = "temperature",
) -> Dict[str, Any]:
    """Calculate deterministic arithmetic mean of a metric across observations."""
    unit = get_metric_unit(metric)
    values, points, missing_count = extract_metric_series(documents, metric)
    total_docs = len(documents)

    if not values:
        return {
            "metric": metric,
            "unit": unit,
            "average": None,
            "observation_count": total_docs,
            "valid_count": 0,
            "missing_count": missing_count,
            "start_time": None,
            "end_time": None,
            "is_empty": True,
        }

    avg_val = round(sum(values) / len(values), 2)
    sorted_points = sorted(points, key=lambda p: p.get("recorded_at_epoch") or 0)

    return {
        "metric": metric,
        "unit": unit,
        "average": avg_val,
        "observation_count": total_docs,
        "valid_count": len(values),
        "missing_count": missing_count,
        "start_time": sorted_points[0].get("recorded_at"),
        "end_time": sorted_points[-1].get("recorded_at"),
        "is_empty": False,
    }


def calculate_minimum(
    documents: List[Document],
    metric: str = "temperature",
) -> Dict[str, Any]:
    """Find deterministic minimum value and corresponding timestamp."""
    unit = get_metric_unit(metric)
    values, points, missing_count = extract_metric_series(documents, metric)
    total_docs = len(documents)

    if not values:
        return {
            "metric": metric,
            "unit": unit,
            "minimum": None,
            "recorded_at": None,
            "observation_count": total_docs,
            "valid_count": 0,
            "missing_count": missing_count,
            "is_empty": True,
        }

    min_point = min(points, key=lambda p: p["value"])

    return {
        "metric": metric,
        "unit": unit,
        "minimum": round(min_point["value"], 2),
        "recorded_at": min_point.get("recorded_at"),
        "observation_count": total_docs,
        "valid_count": len(values),
        "missing_count": missing_count,
        "is_empty": False,
    }


def calculate_maximum(
    documents: List[Document],
    metric: str = "temperature",
) -> Dict[str, Any]:
    """Find deterministic maximum value and corresponding timestamp."""
    unit = get_metric_unit(metric)
    values, points, missing_count = extract_metric_series(documents, metric)
    total_docs = len(documents)

    if not values:
        return {
            "metric": metric,
            "unit": unit,
            "maximum": None,
            "recorded_at": None,
            "observation_count": total_docs,
            "valid_count": 0,
            "missing_count": missing_count,
            "is_empty": True,
        }

    max_point = max(points, key=lambda p: p["value"])

    return {
        "metric": metric,
        "unit": unit,
        "maximum": round(max_point["value"], 2),
        "recorded_at": max_point.get("recorded_at"),
        "observation_count": total_docs,
        "valid_count": len(values),
        "missing_count": missing_count,
        "is_empty": False,
    }


def calculate_statistics(
    documents: List[Document],
    metric: str = "temperature",
) -> Dict[str, Any]:
    """Calculate comprehensive deterministic statistics (mean, median, min, max, std_dev, variance)."""
    unit = get_metric_unit(metric)
    values, points, missing_count = extract_metric_series(documents, metric)
    total_docs = len(documents)

    if not values:
        return {
            "metric": metric,
            "unit": unit,
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "std_dev": None,
            "variance": None,
            "range": None,
            "observation_count": total_docs,
            "valid_count": 0,
            "missing_count": missing_count,
            "is_empty": True,
        }

    n = len(values)
    mean_val = round(sum(values) / n, 2)
    median_val = round(statistics.median(values), 2)
    min_val = round(min(values), 2)
    max_val = round(max(values), 2)
    range_val = round(max_val - min_val, 2)

    std_dev_val = round(statistics.stdev(values), 2) if n > 1 else 0.0
    var_val = round(statistics.variance(values), 2) if n > 1 else 0.0

    return {
        "metric": metric,
        "unit": unit,
        "mean": mean_val,
        "median": median_val,
        "min": min_val,
        "max": max_val,
        "std_dev": std_dev_val,
        "variance": var_val,
        "range": range_val,
        "observation_count": total_docs,
        "valid_count": n,
        "missing_count": missing_count,
        "is_empty": False,
    }
