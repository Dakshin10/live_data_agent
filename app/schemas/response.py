"""Response builders and formatting helpers for the FastAPI presentation layer.

Ensures strict dictionary schemas without creating custom Pydantic BaseModel classes.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


def format_weather_response(
    city: str,
    reading: Optional[Dict[str, Any]],
    freshness: Dict[str, Any],
) -> Dict[str, Any]:
    """Build the standardized current weather response dictionary."""
    return {
        "city": city,
        "has_data": reading is not None,
        "reading": reading,
        "freshness": freshness,
        "warnings": freshness.get("warnings", []),
    }


def format_analytics_response(
    operation: str,
    metric: str,
    data: Dict[str, Any],
) -> Dict[str, Any]:
    """Build the standardized analytics response dictionary."""
    return {
        "operation": operation,
        "metric": metric,
        "results": data,
    }
