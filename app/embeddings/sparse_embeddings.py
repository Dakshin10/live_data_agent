"""Deterministic BM25-Style Sparse Embeddings for Qdrant Hybrid Search.

Implements LangChain's `SparseEmbeddings` interface with zero external model downloads,
mapping meteorological keywords, city names, ISO date tokens, and numeric measurements
into Qdrant-compatible `SparseVector` representations for hybrid dense + sparse RRF search.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Dict, List, Optional

from langchain_qdrant import SparseEmbeddings, SparseVector

from app.observability.logging import get_logger

logger = get_logger(__name__)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[._:-][a-z0-9]+)*")
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
    "to", "was", "were", "will", "with",
}
_SPARSE_HASH_SPACE = 2_000_000


def _tokenize_weather_text(text: str) -> List[str]:
    """Tokenize weather prose and queries into unigrams and high-signal bigrams."""
    raw_tokens = _TOKEN_PATTERN.findall(text.lower())
    filtered = [tok for tok in raw_tokens if tok not in _STOP_WORDS and len(tok) > 1]
    if not filtered:
        filtered = raw_tokens

    bigrams = [f"{filtered[i]}_{filtered[i + 1]}" for i in range(len(filtered) - 1)]
    return filtered + bigrams


def _hash_token(token: str) -> int:
    """Map token deterministically into positive 31-bit integer index."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") % _SPARSE_HASH_SPACE


class WeatherSparseEmbeddings(SparseEmbeddings):
    """Lightweight deterministic BM25-style sparse embedder for Qdrant hybrid retrieval."""

    def __init__(self, k1: float = 1.5) -> None:
        self.k1 = k1

    def _encode_single(self, text: str) -> SparseVector:
        tokens = _tokenize_weather_text(text)
        if not tokens:
            return SparseVector(indices=[], values=[])

        counts = Counter(tokens)
        index_weights: Dict[int, float] = {}
        for token, freq in counts.items():
            idx = _hash_token(token)
            # Sublinear BM25-style term saturation weight
            tf_weight = ((self.k1 + 1.0) * freq) / (self.k1 + freq)
            # Keep max weight on rare hash collisions
            if idx not in index_weights or tf_weight > index_weights[idx]:
                index_weights[idx] = round(tf_weight, 4)

        sorted_items = sorted(index_weights.items(), key=lambda item: item[0])
        return SparseVector(
            indices=[idx for idx, _ in sorted_items],
            values=[val for _, val in sorted_items],
        )

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        """Embed documents into Qdrant sparse vectors."""
        return [self._encode_single(text) for text in texts]

    def embed_query(self, text: str) -> SparseVector:
        """Embed a natural-language query into a Qdrant sparse vector."""
        return self._encode_single(text)


_SPARSE_SINGLETON: Optional[WeatherSparseEmbeddings] = None


def get_sparse_embedding_model() -> WeatherSparseEmbeddings:
    """Return shared singleton WeatherSparseEmbeddings instance."""
    global _SPARSE_SINGLETON
    if _SPARSE_SINGLETON is None:
        _SPARSE_SINGLETON = WeatherSparseEmbeddings()
    return _SPARSE_SINGLETON
