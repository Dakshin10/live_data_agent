"""Analytics and Data Quality Package."""

from app.analytics.aggregations import (
    calculate_average,
    calculate_maximum,
    calculate_minimum,
    calculate_statistics,
    extract_metric_series,
    get_metric_unit,
    normalize_metric_name,
)
from app.analytics.comparisons import (
    calculate_percentage_change,
    compare_cities,
    detect_anomalies,
    rank_cities,
)
from app.analytics.freshness import STALENESS_THRESHOLD_MINUTES, validate_freshness

__all__ = [
    "calculate_average",
    "calculate_minimum",
    "calculate_maximum",
    "calculate_statistics",
    "calculate_percentage_change",
    "compare_cities",
    "rank_cities",
    "detect_anomalies",
    "validate_freshness",
    "get_metric_unit",
    "normalize_metric_name",
    "extract_metric_series",
    "STALENESS_THRESHOLD_MINUTES",
]
