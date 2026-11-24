"""FastAPI REST API Routes.

Exposes endpoints for health checks, current weather, historical observations,
RAG natural language queries, on-demand ingestion, city listings, and deterministic analytics.
Strictly adheres to the constraint of avoiding custom Pydantic schemas.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse

from app.clients.open_meteo import CityNotFoundError, OpenMeteoError
from app.observability.logging import get_logger
from app.schemas.response import format_error_response
from app.services.weather_service import WeatherService

logger = get_logger(__name__)

router = APIRouter()

# Global or dependency-injected WeatherService instance
_service_instance: Optional[WeatherService] = None


def get_weather_service() -> WeatherService:
    """Dependency provider for WeatherService."""
    global _service_instance
    if _service_instance is None:
        _service_instance = WeatherService()
    return _service_instance


# ------------------------------------------------------------------------------
# 1. Health Endpoint
# ------------------------------------------------------------------------------
@router.get("/health", status_code=status.HTTP_200_OK)
async def health_check() -> Dict[str, Any]:
    """Health check endpoint confirming application and dependency availability."""
    return {
        "status": "healthy",
        "service": "weather-metrics-rag",
        "version": "0.1.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


# ------------------------------------------------------------------------------
# 2. Current Weather Endpoint
# ------------------------------------------------------------------------------
@router.get("/weather/current", status_code=status.HTTP_200_OK)
async def get_current_weather(
    city: str = Query(..., description="Canonical or common name of the city"),
    service: WeatherService = Depends(get_weather_service),
) -> Dict[str, Any]:
    """Retrieve the latest observed weather reading for a city."""
    if not city.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query parameter 'city' must not be empty.",
        )
    result = await service.get_current_weather(city=city.strip())
    if not result.get("has_data"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No weather observations available for city '{city}'. Ingest data first via POST /ingest/{city}.",
        )
    return result


# ------------------------------------------------------------------------------
# 3. Weather History Endpoint
# ------------------------------------------------------------------------------
@router.get("/weather/history", status_code=status.HTTP_200_OK)
async def get_weather_history(
    city: str = Query(..., description="Canonical or common name of the city"),
    hours: int = Query(24, ge=1, le=168, description="Number of past hours of history to retrieve (1 to 168)"),
    service: WeatherService = Depends(get_weather_service),
) -> Dict[str, Any]:
    """Retrieve chronological hourly weather observations for a city."""
    if not city.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query parameter 'city' must not be empty.",
        )
    return await service.get_weather_history(city=city.strip(), hours=hours)


# ------------------------------------------------------------------------------
# 4. RAG Query Endpoint
# ------------------------------------------------------------------------------
@router.post("/rag/query", status_code=status.HTTP_200_OK)
async def query_rag(
    payload: Dict[str, Any] = Body(...),
    service: WeatherService = Depends(get_weather_service),
) -> Dict[str, Any]:
    """Answer natural-language weather inquiries using the grounded RAG pipeline."""
    question = payload.get("question") or payload.get("query")
    if not question or not str(question).strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request body must include a non-empty 'question' or 'query' field.",
        )

    conversation_id = payload.get("conversation_id")
    raw_history = payload.get("conversation_history")
    history = raw_history if isinstance(raw_history, list) else None
    try:
        return await service.query_rag(
            question=str(question).strip(),
            conversation_id=str(conversation_id) if conversation_id else None,
            conversation_history=history,
        )
    except Exception as exc:
        logger.error_ctx(f"RAG execution failure: {exc}", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while processing the RAG query: {exc}",
        )


@router.post("/rag/query/stream")
async def query_rag_stream(
    request: Request,
    payload: Dict[str, Any] = Body(...),
    format: Optional[str] = Query(None, description="Set 'sse' for token+metadata Server-Sent Events"),
    service: WeatherService = Depends(get_weather_service),
) -> StreamingResponse:
    """Stream grounded RAG tokens (plain text or SSE with final metadata event)."""
    question = payload.get("question") or payload.get("query")
    if not question or not str(question).strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request body must include a non-empty 'question' or 'query' field.",
        )

    conversation_id = payload.get("conversation_id")
    raw_history = payload.get("conversation_history")
    history = raw_history if isinstance(raw_history, list) else None
    use_sse = (format == "sse") or ("text/event-stream" in request.headers.get("accept", ""))

    if use_sse:
        async def sse_generator():
            try:
                async for event in service.astream_rag_events(
                    question=str(question).strip(),
                    conversation_id=str(conversation_id) if conversation_id else None,
                    conversation_history=history,
                ):
                    yield f"event: {event['type']}\ndata: {json.dumps(event['data'], default=str)}\n\n"
            except Exception as exc:
                logger.error_ctx(f"SSE streaming failure: {exc}", error=str(exc))
                yield f"event: error\ndata: {json.dumps({'error': str(exc)})}\n\n"

        return StreamingResponse(sse_generator(), media_type="text/event-stream")

    async def token_generator():
        try:
            async for chunk in service.astream_rag(
                question=str(question).strip(),
                conversation_id=str(conversation_id) if conversation_id else None,
                conversation_history=history,
            ):
                yield chunk
        except Exception as exc:
            logger.error_ctx(f"Streaming failure: {exc}", error=str(exc))
            yield f"\n[Streaming Error: {exc}]"

    return StreamingResponse(token_generator(), media_type="text/plain; charset=utf-8")


# ------------------------------------------------------------------------------
# 4b. LangSmith Observability Status Endpoint
# ------------------------------------------------------------------------------
@router.get("/observability/langsmith", status_code=status.HTTP_200_OK)
async def langsmith_status() -> Dict[str, Any]:
    """Retrieve active LangSmith tracing and observability configuration."""
    from app.observability.telemetry import verify_langsmith_tracing
    return verify_langsmith_tracing()


# ------------------------------------------------------------------------------
# 5. Ingestion Endpoint
# ------------------------------------------------------------------------------
@router.post("/ingest/{city}", status_code=status.HTTP_201_CREATED)
async def ingest_city(
    city: str,
    past_days: int = Query(2, ge=0, le=90, description="Past observation days to ingest"),
    forecast_days: int = Query(1, ge=1, le=16, description="Forecast days to ingest"),
    service: WeatherService = Depends(get_weather_service),
) -> Dict[str, Any]:
    """Fetch weather observations from Open-Meteo and index them into Qdrant."""
    clean_city = city.strip()
    if not clean_city:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="City path parameter cannot be empty.",
        )

    try:
        return await service.ingest_city(
            city=clean_city,
            past_days=past_days,
            forecast_days=forecast_days,
        )
    except CityNotFoundError as err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(err),
        )
    except OpenMeteoError as err:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Upstream weather provider error: {err}",
        )
    except Exception as unhandled:
        logger.error_ctx(f"Ingestion failed for '{clean_city}': {unhandled}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to ingest weather data for '{clean_city}': {unhandled}",
        )


# ------------------------------------------------------------------------------
# 6. Available Cities Endpoint
# ------------------------------------------------------------------------------
@router.get("/cities", status_code=status.HTTP_200_OK)
async def list_cities(
    service: WeatherService = Depends(get_weather_service),
) -> Dict[str, Any]:
    """List all cities currently indexed and available in the vectorstore."""
    return await service.list_available_cities()


# ------------------------------------------------------------------------------
# 7. Comparison Analytics Endpoint
# ------------------------------------------------------------------------------
@router.post("/analytics/compare", status_code=status.HTTP_200_OK)
async def compare_analytics(
    payload: Dict[str, Any] = Body(...),
    service: WeatherService = Depends(get_weather_service),
) -> Dict[str, Any]:
    """Perform deterministic mathematical comparison between two or more cities."""
    cities = payload.get("cities")
    if not isinstance(cities, list) or len(cities) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Field 'cities' must be a list containing at least 2 city names.",
        )

    metric = payload.get("metric", "temperature")
    hours = int(payload.get("hours", 24))

    return await service.compare_analytics(
        cities=cities,
        metric=metric,
        hours=hours,
    )


# ------------------------------------------------------------------------------
# 8. Ranking Analytics Endpoint
# ------------------------------------------------------------------------------
@router.post("/analytics/ranking", status_code=status.HTTP_200_OK)
async def rank_analytics(
    payload: Dict[str, Any] = Body(...),
    service: WeatherService = Depends(get_weather_service),
) -> Dict[str, Any]:
    """Rank cities based on deterministic calculation (max, min, or avg of a metric)."""
    metric = payload.get("metric", "temperature")
    criteria = payload.get("criteria", "max")
    hours = int(payload.get("hours", 24))
    cities = payload.get("cities")

    return await service.rank_analytics(
        cities=cities if isinstance(cities, list) else None,
        metric=metric,
        criteria=criteria,
        hours=hours,
    )
