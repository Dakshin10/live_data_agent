"""LangChain HuggingFace Embeddings Model Provider.

Manages initialization, caching, and dynamic vector dimension resolution
for HuggingFace sentence transformer models.
"""

from __future__ import annotations

from typing import Optional

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import Settings, get_settings
from app.observability.logging import get_logger

logger = get_logger(__name__)

# Global singleton cache for embedding model instance
_EMBEDDING_MODEL_CACHE: Optional[Embeddings] = None
_EMBEDDING_DIMENSION_CACHE: Optional[int] = None


def get_embedding_model(settings: Optional[Settings] = None) -> Embeddings:
    """Return a cached or newly initialized HuggingFaceEmbeddings instance."""
    global _EMBEDDING_MODEL_CACHE

    if _EMBEDDING_MODEL_CACHE is not None:
        return _EMBEDDING_MODEL_CACHE

    cfg = settings or get_settings()
    model_name = cfg.embedding_model_name

    logger.info_ctx(f"Initializing embedding model: '{model_name}'", model=model_name)
    try:
        model = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        _EMBEDDING_MODEL_CACHE = model
        logger.info_ctx(f"Successfully loaded embedding model '{model_name}'")
        return model
    except Exception as exc:
        logger.error_ctx(
            f"Failed to load embedding model '{model_name}': {exc}",
            model=model_name,
            error=str(exc),
        )
        raise


def get_embedding_dimension(embedding_model: Optional[Embeddings] = None) -> int:
    """Dynamically determine the embedding dimension of the active model.

    Embeds a probe token to verify vector length dynamically rather than hardcoding.
    """
    global _EMBEDDING_DIMENSION_CACHE

    if _EMBEDDING_DIMENSION_CACHE is not None:
        return _EMBEDDING_DIMENSION_CACHE

    model = embedding_model or get_embedding_model()
    try:
        probe_vector = model.embed_query("probe dimension")
        dimension = len(probe_vector)
        _EMBEDDING_DIMENSION_CACHE = dimension
        logger.info_ctx(
            f"Resolved embedding dimension dynamically: {dimension}",
            dimension=dimension,
        )
        return dimension
    except Exception as exc:
        logger.error_ctx(f"Failed to determine embedding dimension: {exc}", error=str(exc))
        raise
