"""Qdrant Client Factory and Connection Manager.

Provides connections to local Docker Qdrant (http://localhost:6333) with
support for local persistent disk storage or in-memory mode during testing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse

from app.config import Settings, get_settings
from app.observability.logging import get_logger

logger = get_logger(__name__)


class QdrantConnectionError(Exception):
    """Raised when communication with Qdrant fails."""


def get_qdrant_client(
    settings: Optional[Settings] = None,
    location: Optional[str] = None,
    path: Optional[str] = None,
    allow_local_fallback: bool = True,
) -> QdrantClient:
    """Instantiate a QdrantClient.

    Priority:
    1. Explicit `location` (e.g. `":memory:"`).
    2. Explicit `path` (e.g. `"./qdrant_storage"`).
    3. Remote Qdrant URL from configuration (`http://localhost:6333`).
       If remote is unreachable and `allow_local_fallback` is True,
       falls back to local embedded disk storage (`qdrant_storage`)
       with a clear operational warning.
    """
    cfg = settings or get_settings()

    if location == ":memory:":
        logger.info_ctx("Initializing in-memory Qdrant client")
        return QdrantClient(location=":memory:")

    if path is not None:
        storage_path = Path(path)
        storage_path.mkdir(parents=True, exist_ok=True)
        logger.info_ctx(f"Initializing embedded disk Qdrant client at {storage_path}")
        return QdrantClient(path=str(storage_path))

    # Connect to remote / Docker Qdrant URL
    url = cfg.qdrant_url or f"http://{cfg.qdrant_host}:{cfg.qdrant_port}"
    api_key = cfg.qdrant_api_key

    try:
        client = QdrantClient(
            url=url,
            api_key=api_key,
            timeout=5.0,
        )
        # Verify connectivity via get_collections
        client.get_collections()
        logger.info_ctx(f"Connected to remote Qdrant instance at {url}", url=url)
        return client
    except Exception as exc:
        if allow_local_fallback:
            fallback_dir = Path("qdrant_storage")
            fallback_dir.mkdir(parents=True, exist_ok=True)
            logger.warning_ctx(
                f"Could not connect to Qdrant at {url}: {exc}. "
                f"Falling back to embedded local disk storage at '{fallback_dir.resolve()}'.",
                url=url,
                fallback_path=str(fallback_dir),
            )
            return QdrantClient(path=str(fallback_dir))
        else:
            raise QdrantConnectionError(
                f"Failed to connect to Qdrant at {url}: {exc}. "
                f"Ensure Qdrant is running via 'docker compose up -d'."
            ) from exc
