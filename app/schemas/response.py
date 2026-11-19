"""Response builders and formatting helpers for the FastAPI presentation layer.

Ensures strict dictionary schemas without creating custom Pydantic BaseModel classes.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def format_rag_response(
    answer: str,
    city: Optional[str] = None,
    metric: Optional[str] = None,
    intent: Optional[str] = None,
    source_timestamps: Optional[List[str]] = None,
    retrieved_document_ids: Optional[List[str]] = None,
    analytics: Optional[Dict[str, Any]] = None,
    freshness: Optional[Dict[str, Any]] = None,
    warnings: Optional[List[str]] = None,
    latency_ms: float = 0.0,
) -> Dict[str, Any]:
    """Build the standardized RAG query response dictionary."""
    return {
        "answer": answer,
        "city": city,
        "metric": metric,
        "intent": intent,
        "source_timestamps": source_timestamps or [],
        "retrieved_document_ids": retrieved_document_ids or [],
        "analytics": analytics or {},
        "freshness": freshness or {},
        "warnings": warnings or [],
        "latency_ms": round(latency_ms, 2),
    }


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


def format_error_response(
    error: str,
    status_code: int = 400,
    details: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a standardized API error response dictionary."""
    return {
        "error": error,
        "status_code": status_code,
        "details": details or {},
    }
