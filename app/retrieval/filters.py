"""Qdrant Metadata Filter Builders and Document Adapters.

Provides deterministic filter constructors for city, time range,
document types, and conversion between Qdrant points and LangChain Documents.
Does not introduce custom Pydantic schemas.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from qdrant_client.http import models

from app.observability.logging import get_logger

logger = get_logger(__name__)


def build_city_filter(city: str) -> models.Filter:
    """Build a Qdrant filter matching city name or normalized city_key."""
    clean_city = city.strip()
    city_key = clean_city.lower()

    return models.Filter(
        should=[
            models.FieldCondition(
                key="city_key",
                match=models.MatchValue(value=city_key),
            ),
            models.FieldCondition(
                key="city",
                match=models.MatchValue(value=clean_city),
            ),
        ]
    )


def build_multi_city_filter(cities: List[str]) -> models.Filter:
    """Build a Qdrant filter matching any of the specified cities."""
    city_keys = [c.strip().lower() for c in cities if c.strip()]
    city_names = [c.strip() for c in cities if c.strip()]

    return models.Filter(
        should=[
            models.FieldCondition(
                key="city_key",
                match=models.MatchAny(any=city_keys),
            ),
            models.FieldCondition(
                key="city",
                match=models.MatchAny(any=city_names),
            ),
        ]
    )


def build_time_range_filter(
    start_epoch: Optional[int] = None,
    end_epoch: Optional[int] = None,
    city: Optional[str] = None,
    document_type: Optional[str] = "observation",
) -> models.Filter:
    """Build a compound Qdrant filter for time window, city, and document type."""
    must_conditions: List[models.Condition] = []
    if document_type:
        must_conditions.append(
            models.FieldCondition(
                key="document_type",
                match=models.MatchValue(value=document_type),
            )
        )

    # Time range condition
    if start_epoch is not None or end_epoch is not None:
        range_args: Dict[str, Any] = {}
        if start_epoch is not None:
            range_args["gte"] = int(start_epoch)
        if end_epoch is not None:
            range_args["lte"] = int(end_epoch)

        must_conditions.append(
            models.FieldCondition(
                key="recorded_at_epoch",
                range=models.Range(**range_args),
            )
        )

    # City condition
    if city:
        clean_city = city.strip()
        city_key = clean_city.lower()
        must_conditions.append(
            models.Filter(
                should=[
                    models.FieldCondition(
                        key="city_key",
                        match=models.MatchValue(value=city_key),
                    ),
                    models.FieldCondition(
                        key="city",
                        match=models.MatchValue(value=clean_city),
                    ),
                ]
            )
        )

    return models.Filter(must=must_conditions)


def point_to_document(point: Any) -> Document:
    """Convert a Qdrant point (flat payload or LangChain-nested metadata) into a LangChain Document."""
    payload = getattr(point, "payload", None) or {}
    nested_meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    point_id = str(getattr(point, "id", payload.get("id", nested_meta.get("id", ""))))
    content = payload.get("page_content") or ""

    metadata = dict(nested_meta)
    for k, v in payload.items():
        if k not in ("page_content", "metadata"):
            metadata[k] = v
    metadata["id"] = point_id
    if hasattr(point, "score") and point.score is not None:
        metadata["retrieval_score"] = float(point.score)

    return Document(
        page_content=content,
        metadata=metadata,
        id=point_id,
    )
