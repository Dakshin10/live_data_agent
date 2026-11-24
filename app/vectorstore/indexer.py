"""Qdrant Weather Document Indexer.

Handles batch embedding generation, deterministic point ID mapping,
and idempotent upserts into Qdrant collections.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import SparseEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.chains.cache import clear_query_cache
from app.config import Settings, get_settings
from app.embeddings.embedding_model import get_embedding_model
from app.embeddings.sparse_embeddings import get_sparse_embedding_model
from app.observability.logging import get_logger

logger = get_logger(__name__)


class QdrantWeatherIndexer:
    """Production vectorstore indexer for weather documents (dense + sparse hybrid)."""

    SPARSE_VECTOR_NAME = "langchain-sparse"

    def __init__(
        self,
        client: QdrantClient,
        embedding_model: Optional[Embeddings] = None,
        sparse_embedding_model: Optional[SparseEmbeddings] = None,
        settings: Optional[Settings] = None,
        batch_size: int = 50,
    ) -> None:
        self.client = client
        self.settings = settings or get_settings()
        self.embedding_model = embedding_model or get_embedding_model(self.settings)
        self.sparse_embedding_model = sparse_embedding_model or get_sparse_embedding_model()
        self.batch_size = batch_size

    def _collection_supports_sparse(self, collection_name: str) -> bool:
        """Check whether the target Qdrant collection has the sparse vector field configured."""
        try:
            info = self.client.get_collection(collection_name=collection_name)
            sparse_params = getattr(info.config.params, "sparse_vectors", None) or {}
            return self.SPARSE_VECTOR_NAME in sparse_params
        except Exception:
            return False

    def upsert_documents(
        self,
        documents: List[Document],
        collection_name: Optional[str] = None,
    ) -> int:
        """Embed and upsert LangChain Documents into Qdrant (dense + sparse vectors).

        Guarantees:
        - Deterministic IDs derived from document metadata.
        - Idempotent upserts (no duplicate points on re-ingestion).
        - Hybrid dense + sparse indexing when collection supports sparse vectors.
        - Flat + metadata-nested payloads compatible with both Qdrant filters & QdrantVectorStore.
        - Automatic query cache invalidation on write.
        """
        if not documents:
            logger.info_ctx("No documents provided for indexing. Skipping.")
            return 0

        target_collection = (
            collection_name or self.settings.qdrant_collection_observations
        )
        total_docs = len(documents)
        upserted_count = 0
        start_time = time.perf_counter()
        use_sparse = self._collection_supports_sparse(target_collection)

        logger.info_ctx(
            f"Starting indexing of {total_docs} documents into '{target_collection}'",
            total_documents=total_docs,
            collection=target_collection,
            batch_size=self.batch_size,
            hybrid_sparse=use_sparse,
        )

        for i in range(0, total_docs, self.batch_size):
            batch = documents[i : i + self.batch_size]
            texts = [doc.page_content for doc in batch]

            # Generate dense & sparse embeddings
            embed_start = time.perf_counter()
            vectors = self.embedding_model.embed_documents(texts)
            sparse_vectors = (
                self.sparse_embedding_model.embed_documents(texts) if use_sparse else None
            )
            embed_latency_ms = round((time.perf_counter() - embed_start) * 1000, 2)

            points: List[models.PointStruct] = []
            for idx, (doc, vector) in enumerate(zip(batch, vectors)):
                point_id = doc.id
                payload: Dict[str, Any] = dict(doc.metadata)
                payload["page_content"] = doc.page_content
                payload["metadata"] = dict(doc.metadata)

                point_vector: Any = vector
                if use_sparse and sparse_vectors is not None:
                    sv = sparse_vectors[idx]
                    point_vector = {
                        "": vector,
                        self.SPARSE_VECTOR_NAME: models.SparseVector(
                            indices=sv.indices,
                            values=sv.values,
                        ),
                    }

                point = models.PointStruct(
                    id=point_id,
                    vector=point_vector,
                    payload=payload,
                )
                points.append(point)

            # Idempotent upsert into Qdrant
            upsert_start = time.perf_counter()
            self.client.upsert(
                collection_name=target_collection,
                points=points,
                wait=True,
            )
            upsert_latency_ms = round((time.perf_counter() - upsert_start) * 1000, 2)

            upserted_count += len(points)
            logger.debug_ctx(
                f"Indexed batch {i // self.batch_size + 1} "
                f"({len(points)} points, embed={embed_latency_ms}ms, upsert={upsert_latency_ms}ms)",
                batch_number=i // self.batch_size + 1,
                points_in_batch=len(points),
            )

        # Invalidate cached RAG answers so fresh data is immediately served
        clear_query_cache()

        total_latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        logger.info_ctx(
            f"Successfully indexed {upserted_count} documents into '{target_collection}'",
            total_upserted=upserted_count,
            latency_ms=total_latency_ms,
        )
        return upserted_count
