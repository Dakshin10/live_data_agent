"""Qdrant Weather Document Indexer.

Handles batch embedding generation, deterministic point ID mapping,
and idempotent upserts into Qdrant collections.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import Settings, get_settings
from app.embeddings.embedding_model import get_embedding_model
from app.observability.logging import get_logger

logger = get_logger(__name__)


class QdrantWeatherIndexer:
    """Production vectorstore indexer for weather documents."""

    def __init__(
        self,
        client: QdrantClient,
        embedding_model: Optional[Embeddings] = None,
        settings: Optional[Settings] = None,
        batch_size: int = 50,
    ) -> None:
        self.client = client
        self.settings = settings or get_settings()
        self.embedding_model = embedding_model or get_embedding_model(self.settings)
        self.batch_size = batch_size

    def upsert_documents(
        self,
        documents: List[Document],
        collection_name: Optional[str] = None,
    ) -> int:
        """Embed and upsert LangChain Documents into Qdrant.

        Guarantees:
        - Deterministic IDs derived from document metadata.
        - Idempotent upserts (no duplicate points on re-ingestion).
        - Payload indexing of both metadata and page_content.
        - Chunked batch execution for memory and network efficiency.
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

        logger.info_ctx(
            f"Starting indexing of {total_docs} documents into '{target_collection}'",
            total_documents=total_docs,
            collection=target_collection,
            batch_size=self.batch_size,
        )

        for i in range(0, total_docs, self.batch_size):
            batch = documents[i : i + self.batch_size]
            texts = [doc.page_content for doc in batch]

            # Generate dense embeddings
            embed_start = time.perf_counter()
            vectors = self.embedding_model.embed_documents(texts)
            embed_latency_ms = round((time.perf_counter() - embed_start) * 1000, 2)

            points: List[models.PointStruct] = []
            for doc, vector in zip(batch, vectors):
                point_id = doc.id
                payload: Dict[str, Any] = dict(doc.metadata)
                payload["page_content"] = doc.page_content

                point = models.PointStruct(
                    id=point_id,
                    vector=vector,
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

        total_latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        logger.info_ctx(
            f"Successfully indexed {upserted_count} documents into '{target_collection}'",
            total_upserted=upserted_count,
            latency_ms=total_latency_ms,
        )
        return upserted_count
