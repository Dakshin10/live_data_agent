"""Qdrant Client Factory and Connection Manager.

Provides connections to local Docker Qdrant (http://localhost:6333) with
support for local persistent disk storage or in-memory mode during testing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse

from app.config import Settings, get_settings
from app.observability.logging import get_logger

logger = get_logger(__name__)

_client_singleton: Optional[QdrantClient] = None
_client_cache_key: Optional[str] = None
_async_client_singleton: Optional[AsyncQdrantClient] = None
_async_client_cache_key: Optional[str] = None


class QdrantConnectionError(Exception):
    """Raised when communication with Qdrant fails."""


def reset_qdrant_client() -> None:
    """Reset the cached singleton clients (useful for test isolation)."""
    global _client_singleton, _client_cache_key, _async_client_singleton, _async_client_cache_key
    _client_singleton = None
    _client_cache_key = None
    _async_client_singleton = None
    _async_client_cache_key = None


async def get_async_qdrant_client(
    settings: Optional[Settings] = None,
    location: Optional[str] = None,
) -> Optional[AsyncQdrantClient]:
    """Return an AsyncQdrantClient for remote Qdrant servers (non-blocking async I/O).

    Returns None when running against local disk embedded storage (which holds a file lock
    owned by the synchronous QdrantClient).
    """
    global _async_client_singleton, _async_client_cache_key

    if location == ":memory:":
        return AsyncQdrantClient(location=":memory:")

    cfg = settings or get_settings()
    url = cfg.qdrant_url or f"http://{cfg.qdrant_host}:{cfg.qdrant_port}"
    if _async_client_singleton is not None and _async_client_cache_key == url:
        return _async_client_singleton

    try:
        async_client = AsyncQdrantClient(url=url, api_key=cfg.qdrant_api_key, timeout=5.0)
        await async_client.get_collections()
        _async_client_singleton = async_client
        _async_client_cache_key = url
        return async_client
    except Exception:
        return None


def get_qdrant_client(
    settings: Optional[Settings] = None,
    location: Optional[str] = None,
    path: Optional[str] = None,
    allow_local_fallback: bool = True,
) -> QdrantClient:
    """Instantiate or return the shared singleton QdrantClient.

    Priority:
    1. Explicit `location` (e.g. `":memory:"`). Fresh client returned (not cached).
    2. Explicit `path` (e.g. `"./qdrant_storage"`). Cached per path.
    3. Remote Qdrant URL from configuration (`http://localhost:6333`).
       If remote is unreachable and `allow_local_fallback` is True,
       falls back to local embedded disk storage (`qdrant_storage`)
       with a clear operational warning.
       Reuses the existing client instance to avoid file-lock contention on embedded disk.
    """
    global _client_singleton, _client_cache_key

    # In-memory mode (used for test isolation): always create fresh instance
    if location == ":memory:":
        logger.info_ctx("Initializing in-memory Qdrant client")
        return QdrantClient(location=":memory:")

    cfg = settings or get_settings()
    url = cfg.qdrant_url or f"http://{cfg.qdrant_host}:{cfg.qdrant_port}"
    target_key = f"path:{path}|url:{url}"

    # Return cached singleton if already initialized
    if _client_singleton is not None and _client_cache_key == target_key:
        return _client_singleton

    if path is not None:
        storage_path = Path(path)
        storage_path.mkdir(parents=True, exist_ok=True)
        logger.info_ctx(f"Initializing embedded disk Qdrant client at {storage_path}")
        client = QdrantClient(path=str(storage_path))
        _client_singleton = client
        _client_cache_key = target_key
        return client

    # Connect to remote / Docker Qdrant URL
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
        _client_singleton = client
        _client_cache_key = target_key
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
            client = QdrantClient(path=str(fallback_dir))
            _client_singleton = client
            _client_cache_key = target_key
            return client
        else:
            raise QdrantConnectionError(
                f"Failed to connect to Qdrant at {url}: {exc}. "
                f"Ensure Qdrant is running via 'docker compose up -d'."
            ) from exc
