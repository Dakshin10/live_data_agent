"""Embeddings management package."""

from app.embeddings.embedding_model import (
    get_embedding_dimension,
    get_embedding_model,
)

__all__ = ["get_embedding_model", "get_embedding_dimension"]
