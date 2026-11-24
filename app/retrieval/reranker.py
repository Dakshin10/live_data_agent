"""Optional Document Reranker Layer.

Allows re-scoring retrieved documents using query relevance and temporal recency weighting.
Fully configurable and can be toggled on/off without breaking basic retrieval.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

from langchain_core.documents import Document

from app.observability.logging import get_logger

logger = get_logger(__name__)


def reciprocal_rank_fusion(
    results_list: List[List[Document]],
    k: int = 60,
) -> List[Document]:
    """Reciprocal Rank Fusion (RRF) algorithm to combine multiple retrieval runs."""
    scores: Dict[str, float] = {}
    doc_map: Dict[str, Document] = {}

    for doc_list in results_list:
        for rank, doc in enumerate(doc_list):
            doc_id = (
                getattr(doc, "id", None)
                or doc.metadata.get("id")
                or f"{doc.metadata.get('city')}_{doc.metadata.get('recorded_at_epoch')}"
            )
            if doc_id not in scores:
                scores[doc_id] = 0.0
                doc_map[doc_id] = doc
            scores[doc_id] += 1.0 / (k + rank + 1)

    sorted_ids = sorted(scores.keys(), key=lambda d_id: scores[d_id], reverse=True)
    return [doc_map[d_id] for d_id in sorted_ids]


class WeatherReranker:
    """Configurable reranker for weather documents."""

    def __init__(
        self,
        enabled: bool = True,
        recency_weight: float = 0.3,
        semantic_weight: float = 0.7,
    ) -> None:
        self.enabled = enabled
        self.recency_weight = recency_weight
        self.semantic_weight = semantic_weight

    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: Optional[int] = None,
    ) -> List[Document]:
        """Rerank candidate documents if enabled, or return original list truncated to top_k."""
        if not documents:
            return []

        limit = top_k or len(documents)

        if not self.enabled:
            return documents[:limit]

        logger.debug_ctx(
            f"Reranking {len(documents)} documents for query: '{query}'",
            count=len(documents),
        )

        now_epoch = int(time.time())
        scored_docs: List[tuple[float, Document]] = []

        # Find maximum timestamp in candidate pool to normalize recency
        max_epoch = max(
            (doc.metadata.get("recorded_at_epoch") or 0 for doc in documents),
            default=now_epoch,
        )
        min_epoch = min(
            (doc.metadata.get("recorded_at_epoch") or 0 for doc in documents),
            default=0,
        )
        epoch_range = max(1, max_epoch - min_epoch)

        for doc in documents:
            base_score = float(doc.metadata.get("retrieval_score", 0.5))
            doc_epoch = doc.metadata.get("recorded_at_epoch") or min_epoch

            # Normalize recency score to [0.0, 1.0]
            recency_score = (doc_epoch - min_epoch) / epoch_range

            combined_score = (
                self.semantic_weight * base_score
                + self.recency_weight * recency_score
            )

            # Store computed composite score in metadata
            doc.metadata["rerank_score"] = round(combined_score, 4)
            scored_docs.append((combined_score, doc))

        # Sort descending by composite score
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        reranked = [doc for _, doc in scored_docs[:limit]]

        logger.debug_ctx(
            f"Reranked {len(documents)} candidates down to {len(reranked)} documents"
        )
        return reranked
