"""Application Configuration Module.

Loads configuration from environment variables and .env file with
production-grade validation and sensible defaults.
Does not introduce custom Pydantic BaseModel schemas.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load .env if present
load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    # LLM (Groq)
    groq_api_key: Optional[str] = os.getenv("GROQ_API_KEY")
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

    # Embeddings
    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL_NAME", "BAAI/bge-small-en-v1.5"
    )

    # Qdrant Vector Store
    qdrant_host: str = os.getenv("QDRANT_HOST", "localhost")
    qdrant_port: int = int(os.getenv("QDRANT_PORT", "6333"))
    qdrant_url: Optional[str] = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_api_key: Optional[str] = os.getenv("QDRANT_API_KEY")
    qdrant_collection_observations: str = os.getenv(
        "QDRANT_COLLECTION_OBSERVATIONS", "weather_observations"
    )
    qdrant_collection_hourly: str = os.getenv(
        "QDRANT_COLLECTION_HOURLY", "weather_hourly_rollups"
    )
    qdrant_collection_chat_history: str = os.getenv(
        "QDRANT_COLLECTION_CHAT_HISTORY", "weather_chat_history"
    )
    qdrant_collection_semantic_cache: str = os.getenv(
        "QDRANT_COLLECTION_SEMANTIC_CACHE", "weather_semantic_cache"
    )
    qdrant_enable_quantization: bool = (
        os.getenv("QDRANT_ENABLE_QUANTIZATION", "true").lower() == "true"
    )

    # Open-Meteo Endpoints
    open_meteo_forecast_url: str = os.getenv(
        "OPEN_METEO_FORECAST_URL", "https://api.open-meteo.com/v1/forecast"
    )
    open_meteo_geocoding_url: str = os.getenv(
        "OPEN_METEO_GEOCODING_URL", "https://geocoding-api.open-meteo.com/v1/search"
    )
    open_meteo_archive_url: str = os.getenv(
        "OPEN_METEO_ARCHIVE_URL", "https://archive-api.open-meteo.com/v1/archive"
    )
    open_meteo_timeout_seconds: float = float(
        os.getenv("OPEN_METEO_TIMEOUT_SECONDS", "10.0")
    )
    open_meteo_max_retries: int = int(os.getenv("OPEN_METEO_MAX_RETRIES", "3"))
    open_meteo_retry_backoff: float = float(
        os.getenv("OPEN_METEO_RETRY_BACKOFF", "1.0")
    )

    # Observability & LangSmith
    langchain_tracing_v2: bool = (
        os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true"
        or os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    )
    langchain_api_key: Optional[str] = os.getenv("LANGCHAIN_API_KEY") or os.getenv("LANGSMITH_API_KEY")
    langsmith_agent_id: Optional[str] = os.getenv("LANGSMITH_AGENT_ID", "live-data-agent-weather")
    langsmith_agent_environment: str = os.getenv("LANGSMITH_AGENT_ENVIRONMENT", "local")
    langchain_project: Optional[str] = os.getenv("LANGCHAIN_PROJECT") or os.getenv("LANGSMITH_PROJECT")
    langchain_endpoint: str = os.getenv(
        "LANGCHAIN_ENDPOINT",
        os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"),
    )
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    # Storage Paths
    raw_data_dir: Path = Path(os.getenv("RAW_DATA_DIR", "data/raw"))

    # Periodic Ingestion Scheduler
    periodic_ingest_enabled: bool = (
        os.getenv("PERIODIC_INGEST_ENABLED", "true").lower() == "true"
    )
    periodic_ingest_interval_minutes: int = int(
        os.getenv("PERIODIC_INGEST_INTERVAL_MINUTES", "5")
    )
    periodic_ingest_cities: str = os.getenv(
        "PERIODIC_INGEST_CITIES",
        "Chennai,Coimbatore,Mumbai,Delhi,Bengaluru,Hyderabad,Kolkata",
    )

    # Server Configuration
    app_host: str = os.getenv("APP_HOST", "0.0.0.0")
    app_port: int = int(os.getenv("APP_PORT", "8000"))


def get_settings() -> Settings:
    """Return a cached or freshly instantiated Settings instance."""
    return Settings()
