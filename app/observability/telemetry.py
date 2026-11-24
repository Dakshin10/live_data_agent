"""Observability and Telemetry Helpers for RAG Pipeline.

Tracks granular latencies (query parsing, embedding, retrieval, analytics, LLM generation)
and manages LangSmith tracing integration without logging sensitive credentials.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

from app.config import Settings, get_settings
from app.observability.logging import get_logger

logger = get_logger(__name__)


class RequestTelemetry:
    """Collects and reports granular latency and metric telemetry for a single RAG request."""

    def __init__(self, request_id: Optional[str] = None) -> None:
        self.request_id = request_id
        self.start_time = time.perf_counter()
        self.metrics: Dict[str, Any] = {
            "query_understanding_latency_ms": 0.0,
            "embedding_latency_ms": 0.0,
            "retrieval_latency_ms": 0.0,
            "analytics_latency_ms": 0.0,
            "llm_latency_ms": 0.0,
            "total_latency_ms": 0.0,
            "retrieved_doc_count": 0,
            "retrieved_doc_ids": [],
            "intent": None,
            "city": None,
            "errors": [],
        }

    def record_stage(self, stage_name: str, latency_ms: float) -> None:
        """Record latency for an execution stage."""
        self.metrics[f"{stage_name}_latency_ms"] = round(latency_ms, 2)

    def record_retrieval(self, doc_ids: List[str], latency_ms: float) -> None:
        """Record retrieval count, IDs, and retrieval latency."""
        self.metrics["retrieval_latency_ms"] = round(latency_ms, 2)
        self.metrics["retrieved_doc_count"] = len(doc_ids)
        self.metrics["retrieved_doc_ids"] = doc_ids

    def record_error(self, error_msg: str) -> None:
        """Record error or retry message."""
        self.metrics["errors"].append(error_msg)

    def finalize(self) -> Dict[str, Any]:
        """Finalize total request duration and log structured event."""
        self.metrics["total_latency_ms"] = round(
            (time.perf_counter() - self.start_time) * 1000, 2
        )
        logger.info_ctx(
            "RAG Request Completed",
            request_id=self.request_id,
            total_latency_ms=self.metrics["total_latency_ms"],
            retrieval_latency_ms=self.metrics["retrieval_latency_ms"],
            doc_count=self.metrics["retrieved_doc_count"],
            intent=self.metrics.get("intent"),
            city=self.metrics.get("city"),
        )
        return self.metrics


def verify_langsmith_tracing(settings: Optional[Settings] = None) -> Dict[str, Any]:
    """Check whether LangSmith tracing is enabled and configured, and activate environment."""
    cfg = settings or get_settings()
    api_key = (
        cfg.langchain_api_key
        or os.getenv("LANGCHAIN_API_KEY")
        or os.getenv("LANGSMITH_API_KEY")
    )
    has_api_key = bool(api_key)
    tracing_enabled = (
        cfg.langchain_tracing_v2
        or os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true"
        or os.getenv("LANGSMITH_TRACING", "").lower() == "true"
        or has_api_key
    )
    agent_id = cfg.langsmith_agent_id or os.getenv("LANGSMITH_AGENT_ID", "live-data-agent-weather")
    agent_env = cfg.langsmith_agent_environment or os.getenv("LANGSMITH_AGENT_ENVIRONMENT", "local")
    endpoint = (
        cfg.langchain_endpoint
        or os.getenv("LANGCHAIN_ENDPOINT")
        or os.getenv("LANGSMITH_ENDPOINT")
        or "https://api.smith.langchain.com"
    )

    # If API key is present, activate environment variables for LangChain & LangSmith agent tracing
    if has_api_key and api_key:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = api_key
        os.environ["LANGSMITH_API_KEY"] = api_key
        os.environ["LANGCHAIN_ENDPOINT"] = endpoint
        os.environ["LANGSMITH_ENDPOINT"] = endpoint
        os.environ["LANGSMITH_AGENT_ID"] = agent_id
        os.environ["LANGSMITH_AGENT_ENVIRONMENT"] = agent_env
        # Unset project variables so agent id routing takes precedence
        os.environ.pop("LANGCHAIN_PROJECT", None)
        os.environ.pop("LANGSMITH_PROJECT", None)

    status_info = {
        "tracing_active": tracing_enabled and has_api_key,
        "langchain_tracing_v2": tracing_enabled,
        "has_api_key": has_api_key,
        "project": agent_id,
        "agent_id": agent_id,
        "environment": agent_env,
        "endpoint": endpoint,
    }

    if status_info["tracing_active"]:
        logger.info_ctx(
            "LangSmith agent tracing is ACTIVE and streaming traces to dashboard",
            agent_id=agent_id,
            environment=agent_env,
            endpoint=endpoint,
        )
    else:
        logger.debug_ctx(
            "LangSmith tracing is standby (set LANGCHAIN_API_KEY in .env to stream traces)",
            status=status_info,
        )
    return status_info
