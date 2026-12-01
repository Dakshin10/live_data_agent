"""Observability and Telemetry Helpers for RAG Pipeline.

Tracks granular latencies (query parsing, embedding, retrieval, analytics, LLM generation)
and manages LangSmith tracing integration without logging sensitive credentials.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

from app.config import Settings, get_settings
from app.observability.logging import get_logger

logger = get_logger(__name__)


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
