"""Deterministic City Comparisons, Rankings, and Anomaly Detection.

All calculations are performed strictly in Python. Results include
observation counts, units, and clear metadata.
Does not introduce custom Pydantic schemas.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document

from app.analytics.aggregations import (
    calculate_average,
    calculate_maximum,
    calculate_minimum,
    extract_metric_series,
    get_metric_unit,
)
from app.observability.logging import get_logger

logger = get_logger(__name__)


def calculate_percentage_change(initial: float, final: float) -> Optional[float]:
    """Calculate percentage change between initial and final values safely.

    Avoids division by zero. Returns percentage rounded to 2 decimal places.
    """
    if initial == 0.0:
        return None
    pct = ((final - initial) / abs(initial)) * 100.0
    return round(pct, 2)


def compare_cities(
    city_docs_map: Dict[str, List[Document]],
    metric: str = "temperature",
) -> Dict[str, Any]:
    """Compare weather metrics across two or more cities deterministically."""
    unit = get_metric_unit(metric)
    city_summaries: Dict[str, Any] = {}

    for city, docs in city_docs_map.items():
        avg_res = calculate_average(docs, metric)
        min_res = calculate_minimum(docs, metric)
        max_res = calculate_maximum(docs, metric)

        city_summaries[city] = {
            "city": city,
            "metric": metric,
            "unit": unit,
            "average": avg_res.get("average"),
            "minimum": min_res.get("minimum"),
            "maximum": max_res.get("maximum"),
            "observation_count": len(docs),
            "valid_count": avg_res.get("valid_count", 0),
        }

    # If exactly two cities, calculate comparative delta
    city_names = list(city_docs_map.keys())
    delta_info: Optional[Dict[str, Any]] = None

    if len(city_names) >= 2:
        c1, c2 = city_names[0], city_names[1]
        s1, s2 = city_summaries[c1], city_summaries[c2]

        avg1, avg2 = s1.get("average"), s2.get("average")
        if avg1 is not None and avg2 is not None:
            diff = round(avg1 - avg2, 2)
            higher = c1 if diff > 0 else (c2 if diff < 0 else "Equal")
            pct_diff = calculate_percentage_change(avg2, avg1)

            delta_info = {
                "reference_city": c1,
                "comparison_city": c2,
                "absolute_difference": abs(diff),
                "higher_city": higher,
                "unit": unit,
                "percentage_difference": pct_diff,
            }

    return {
        "metric": metric,
        "unit": unit,
        "cities": city_summaries,
        "comparison_delta": delta_info,
    }


def rank_cities(
    city_docs_map: Dict[str, List[Document]],
    metric: str = "temperature",
    criteria: str = "max",
) -> Dict[str, Any]:
    """Rank cities based on metric criteria (max, min, or avg)."""
    unit = get_metric_unit(metric)
    ranked_entries: List[Dict[str, Any]] = []

    for city, docs in city_docs_map.items():
        if criteria == "max":
            res = calculate_maximum(docs, metric)
            score = res.get("maximum")
        elif criteria == "min":
            res = calculate_minimum(docs, metric)
            score = res.get("minimum")
        else:  # "avg"
            res = calculate_average(docs, metric)
            score = res.get("average")

        if score is not None:
            ranked_entries.append({
                "city": city,
                "metric": metric,
                "criteria": criteria,
                "value": score,
                "unit": unit,
                "observation_count": len(docs),
            })

    # Sort: descending for max/avg, ascending for min
    reverse = criteria != "min"
    ranked_entries.sort(key=lambda x: x["value"], reverse=reverse)

    # Assign 1-based ranks
    for idx, entry in enumerate(ranked_entries, start=1):
        entry["rank"] = idx

    return {
        "metric": metric,
        "unit": unit,
        "criteria": criteria,
        "ranked_cities": ranked_entries,
        "total_ranked": len(ranked_entries),
    }


def detect_anomalies(
    documents: List[Document],
    metric: str = "temperature",
    threshold_std: float = 2.0,
    min_baseline_count: int = 12,
) -> Dict[str, Any]:
    """Detect statistical anomalies based on mean and standard deviation.

    Guarantees:
    - Never declares statistical anomalies without sufficient baseline observations.
    - Deterministic threshold calculation (mean +/- threshold_std * std_dev).
    """
    unit = get_metric_unit(metric)
    values, points, _ = extract_metric_series(documents, metric)
    valid_count = len(values)

    if valid_count < min_baseline_count:
        return {
            "metric": metric,
            "unit": unit,
            "has_anomalies": False,
            "sufficient_baseline": False,
            "observation_count": valid_count,
            "required_baseline": min_baseline_count,
            "message": (
                f"Insufficient historical baseline to detect anomalies. "
                f"Found {valid_count} observations; at least {min_baseline_count} required."
            ),
            "anomalies": [],
            "baseline": None,
        }

    mean_val = statistics.mean(values)
    std_val = statistics.stdev(values)

    if std_val == 0.0:
        return {
            "metric": metric,
            "unit": unit,
            "has_anomalies": False,
            "sufficient_baseline": True,
            "observation_count": valid_count,
            "anomalies": [],
            "baseline": {
                "mean": round(mean_val, 2),
                "std_dev": 0.0,
                "sample_size": valid_count,
            },
        }

    upper_bound = mean_val + (threshold_std * std_val)
    lower_bound = mean_val - (threshold_std * std_val)

    anomalies: List[Dict[str, Any]] = []
    for pt in points:
        v = pt["value"]
        if v > upper_bound:
            z_score = round((v - mean_val) / std_val, 2)
            anomalies.append({
                "value": round(v, 2),
                "type": "unusually_high",
                "recorded_at": pt.get("recorded_at"),
                "z_score": z_score,
                "unit": unit,
            })
        elif v < lower_bound:
            z_score = round((v - mean_val) / std_val, 2)
            anomalies.append({
                "value": round(v, 2),
                "type": "unusually_low",
                "recorded_at": pt.get("recorded_at"),
                "z_score": z_score,
                "unit": unit,
            })

    return {
        "metric": metric,
        "unit": unit,
        "has_anomalies": len(anomalies) > 0,
        "sufficient_baseline": True,
        "observation_count": valid_count,
        "threshold_multiplier": threshold_std,
        "anomalies": anomalies,
        "baseline": {
            "mean": round(mean_val, 2),
            "std_dev": round(std_val, 2),
            "upper_bound": round(upper_bound, 2),
            "lower_bound": round(lower_bound, 2),
            "sample_size": valid_count,
        },
    }
