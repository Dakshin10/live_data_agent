"""Production Weather Retriever.

Implements hybrid retrieval:
- Direct payload-filtered latest observation retrieval (bypassing vector search)
- Dense semantic vector search with HuggingFace embeddings
- Exact historical time-range retrieval
- Multi-city partitioned retrieval for aggregations and ranking
- LangChain BaseRetriever compatibility for LCEL chains
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import Settings, get_settings
from app.embeddings.embedding_model import get_embedding_model
from app.observability.logging import get_logger
from app.retrieval.filters import (
    build_city_filter,
    build_multi_city_filter,
    build_time_range_filter,
    point_to_document,
)
from app.retrieval.reranker import WeatherReranker
from app.vectorstore.qdrant_client import get_qdrant_client

logger = get_logger(__name__)


class WeatherRetriever(BaseRetriever):
    """Hybrid weather retriever combining direct payload queries and semantic search."""

    client: Any  # QdrantClient
    embedding_model: Any  # Embeddings
    settings: Any  # Settings
    reranker: Any  # WeatherReranker
    collection_name: str = "weather_observations"
    default_top_k: int = 5

    model_config = {"arbitrary_types_allowed": True}

    def __init__(
        self,
        client: Optional[QdrantClient] = None,
        embedding_model: Optional[Embeddings] = None,
        settings: Optional[Settings] = None,
        reranker: Optional[WeatherReranker] = None,
        collection_name: Optional[str] = None,
        default_top_k: int = 5,
        **kwargs: Any,
    ) -> None:
        cfg = settings or get_settings()
        q_client = client or get_qdrant_client(cfg)
        emb_model = embedding_model or get_embedding_model(cfg)
        r_ranker = reranker or WeatherReranker(enabled=False)
        target_collection = collection_name or cfg.qdrant_collection_observations

        super().__init__(
            client=q_client,
            embedding_model=emb_model,
            settings=cfg,
            reranker=r_ranker,
            collection_name=target_collection,
            default_top_k=default_top_k,
            **kwargs,
        )

    def get_latest_reading(self, city: str) -> Optional[Document]:
        """Retrieve the single newest weather observation for a city.

        Uses direct payload filtering and timestamp sorting without vector math.
        """
        logger.info_ctx(f"Retrieving latest reading for city: '{city}'", city=city)
        start_time = time.perf_counter()
        city_filter = build_city_filter(city)

        try:
            # First try Qdrant query_points with order_by recorded_at_epoch DESC
            try:
                response = self.client.query_points(
                    collection_name=self.collection_name,
                    query_filter=city_filter,
                    order_by=models.OrderBy(
                        key="recorded_at_epoch",
                        direction=models.Direction.DESC,
                    ),
                    limit=1,
                    with_payload=True,
                )
                points = response.points if hasattr(response, "points") else response
                if points:
                    doc = point_to_document(points[0])
                    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
                    logger.debug_ctx(
                        f"Retrieved latest reading via order_by for '{city}' in {latency_ms}ms",
                        city=city,
                        recorded_at=doc.metadata.get("recorded_at"),
                    )
                    return doc
            except Exception as order_exc:
                logger.debug_ctx(
                    f"Direct order_by not supported or failed ({order_exc}); falling back to scroll-and-sort",
                    city=city,
                )

            # Fallback: Scroll matching points and pick the one with max recorded_at_epoch
            records, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=city_filter,
                limit=200,
                with_payload=True,
                with_vectors=False,
            )

            if not records:
                logger.warning_ctx(f"No records found for city '{city}'", city=city)
                return None

            latest_record = max(
                records,
                key=lambda p: (p.payload or {}).get("recorded_at_epoch", 0),
            )
            doc = point_to_document(latest_record)
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            logger.info_ctx(
                f"Retrieved latest reading for '{city}' in {latency_ms}ms",
                city=city,
                recorded_at=doc.metadata.get("recorded_at"),
            )
            return doc

        except Exception as exc:
            logger.error_ctx(
                f"Error retrieving latest reading for '{city}': {exc}",
                city=city,
                error=str(exc),
            )
            return None

    def get_historical_readings(
        self,
        city: str,
        start_epoch: Optional[int] = None,
        end_epoch: Optional[int] = None,
        limit: int = 100,
    ) -> List[Document]:
        """Retrieve historical observations for a city within a specific time window."""
        logger.info_ctx(
            f"Retrieving historical readings for '{city}'",
            city=city,
            start_epoch=start_epoch,
            end_epoch=end_epoch,
            limit=limit,
        )
        time_filter = build_time_range_filter(
            start_epoch=start_epoch,
            end_epoch=end_epoch,
            city=city,
            document_type="observation",
        )

        try:
            records, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=time_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )

            docs = [point_to_document(p) for p in records]
            # Sort chronologically
            docs.sort(key=lambda d: d.metadata.get("recorded_at_epoch", 0))

            logger.info_ctx(
                f"Retrieved {len(docs)} historical records for '{city}'",
                city=city,
                count=len(docs),
            )
            return docs

        except Exception as exc:
            logger.error_ctx(
                f"Failed to retrieve historical readings for '{city}': {exc}",
                city=city,
                error=str(exc),
            )
            return []

    def get_multi_city_readings(
        self,
        cities: List[str],
        start_epoch: Optional[int] = None,
        end_epoch: Optional[int] = None,
        limit_per_city: int = 48,
    ) -> Dict[str, List[Document]]:
        """Retrieve weather observations partitioned by city for comparisons and rankings."""
        results: Dict[str, List[Document]] = {}
        for city in cities:
            docs = self.get_historical_readings(
                city=city,
                start_epoch=start_epoch,
                end_epoch=end_epoch,
                limit=limit_per_city,
            )
            results[city] = docs
        return results

    def get_indexed_cities(self) -> List[str]:
        """Retrieve all distinct city names currently present in the vector collection."""
        try:
            records, _ = self.client.scroll(
                collection_name=self.collection_name,
                limit=500,
                with_payload=True,
                with_vectors=False,
            )
            cities: List[str] = []
            for r in records:
                c = (r.payload or {}).get("city")
                if c and c not in cities:
                    cities.append(c)
            return sorted(cities)
        except Exception as exc:
            logger.warning_ctx(f"Could not retrieve indexed cities: {exc}")
            return []

    def semantic_search(
        self,
        query: str,
        city: Optional[str] = None,
        start_epoch: Optional[int] = None,
        end_epoch: Optional[int] = None,
        top_k: Optional[int] = None,
    ) -> List[Document]:
        """Execute dense semantic search using query embeddings and payload filters."""
        limit = top_k or self.default_top_k
        logger.info_ctx(
            f"Executing semantic search: '{query}' (top_k={limit})",
            query=query,
            city=city,
        )
        start_time = time.perf_counter()

        # Embed query text
        query_vector = self.embedding_model.embed_query(query)

        # Build optional filters
        search_filter = None
        if city or start_epoch is not None or end_epoch is not None:
            search_filter = build_time_range_filter(
                start_epoch=start_epoch,
                end_epoch=end_epoch,
                city=city,
                document_type="observation",
            )

        try:
            # Query Qdrant vector space
            results = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=search_filter,
                limit=limit * 2 if self.reranker.enabled else limit,
                with_payload=True,
            )
            points = results.points if hasattr(results, "points") else results
            candidate_docs = [point_to_document(p) for p in points]

            # Optional reranking
            final_docs = self.reranker.rerank(
                query=query,
                documents=candidate_docs,
                top_k=limit,
            )

            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            logger.info_ctx(
                f"Semantic search returned {len(final_docs)} documents in {latency_ms}ms",
                count=len(final_docs),
                latency_ms=latency_ms,
            )
            return final_docs

        except Exception as exc:
            logger.error_ctx(
                f"Semantic search failed for query '{query}': {exc}",
                query=query,
                error=str(exc),
            )
            return []

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
    ) -> List[Document]:
        """LangChain BaseRetriever compatibility method."""
        return self.semantic_search(query=query)
