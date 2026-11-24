"""Production Weather Retriever using LangChain QdrantVectorStore + Hybrid RRF.

Implements hybrid retrieval:
- Direct payload-filtered latest observation retrieval (filtering out future forecasts)
- Paginated historical time-range retrieval (observations and daily/hourly rollups)
- Multi-city partitioned retrieval for aggregations, comparisons, and ranking
- LangChain `QdrantVectorStore` hybrid search (dense BGE + sparse BM25-style) with RRF + reranking
- Native sync + async LangChain BaseRetriever compatibility for LCEL chains
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_qdrant import QdrantVectorStore, RetrievalMode, SparseEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import Settings, get_settings
from app.embeddings.embedding_model import get_embedding_model
from app.embeddings.sparse_embeddings import get_sparse_embedding_model
from app.observability.logging import get_logger
from app.retrieval.filters import (
    build_city_filter,
    build_time_range_filter,
    point_to_document,
)
from app.retrieval.reranker import WeatherReranker, reciprocal_rank_fusion
from app.vectorstore.qdrant_client import get_qdrant_client

logger = get_logger(__name__)


class WeatherQdrantVectorStore(QdrantVectorStore):
    """LangChain QdrantVectorStore adapter supporting flat + metadata-nested payloads."""

    @classmethod
    def _document_from_point(
        cls,
        scored_point: Any,
        collection_name: str,
        content_payload_key: str,
        metadata_payload_key: str,
    ) -> Document:
        return point_to_document(scored_point)


class WeatherRetriever(BaseRetriever):
    """Hybrid weather retriever combining direct payload queries and LangChain QdrantVectorStore."""

    client: Any  # QdrantClient
    embedding_model: Any  # Embeddings
    sparse_embedding_model: Any  # SparseEmbeddings
    settings: Any  # Settings
    reranker: Any  # WeatherReranker
    collection_name: str = "weather_observations"
    rollup_collection_name: str = "weather_hourly_rollups"
    default_top_k: int = 5

    model_config = {"arbitrary_types_allowed": True}

    def __init__(
        self,
        client: Optional[QdrantClient] = None,
        embedding_model: Optional[Embeddings] = None,
        sparse_embedding_model: Optional[SparseEmbeddings] = None,
        settings: Optional[Settings] = None,
        reranker: Optional[WeatherReranker] = None,
        collection_name: Optional[str] = None,
        rollup_collection_name: Optional[str] = None,
        default_top_k: int = 5,
        **kwargs: Any,
    ) -> None:
        cfg = settings or get_settings()
        q_client = client or get_qdrant_client(cfg)
        emb_model = embedding_model or get_embedding_model(cfg)
        sparse_model = sparse_embedding_model or get_sparse_embedding_model()
        r_ranker = reranker or WeatherReranker(enabled=True)
        target_collection = collection_name or cfg.qdrant_collection_observations
        target_rollups = rollup_collection_name or cfg.qdrant_collection_hourly

        super().__init__(
            client=q_client,
            embedding_model=emb_model,
            sparse_embedding_model=sparse_model,
            settings=cfg,
            reranker=r_ranker,
            collection_name=target_collection,
            rollup_collection_name=target_rollups,
            default_top_k=default_top_k,
            **kwargs,
        )

    def _supports_sparse(self, collection_name: str) -> bool:
        """Check if a Qdrant collection has `langchain-sparse` configured."""
        try:
            info = self.client.get_collection(collection_name=collection_name)
            sparse_params = getattr(info.config.params, "sparse_vectors", None) or {}
            return "langchain-sparse" in sparse_params
        except Exception:
            return False

    def _get_vector_store(self, collection_name: Optional[str] = None) -> WeatherQdrantVectorStore:
        """Build a LangChain QdrantVectorStore configured for HYBRID or DENSE retrieval."""
        coll = collection_name or self.collection_name
        use_hybrid = self._supports_sparse(coll)
        return WeatherQdrantVectorStore(
            client=self.client,
            collection_name=coll,
            embedding=self.embedding_model,
            sparse_embedding=self.sparse_embedding_model if use_hybrid else None,
            retrieval_mode=RetrievalMode.HYBRID if use_hybrid else RetrievalMode.DENSE,
            sparse_vector_name="langchain-sparse",
            validate_embeddings=False,
            validate_collection_config=False,
        )

    def _scroll_all(
        self,
        collection_name: str,
        scroll_filter: Optional[models.Filter],
        max_records: int = 1000,
    ) -> List[Any]:
        """Paginate Qdrant scroll() safely so windows are never silently truncated."""
        collected: List[Any] = []
        offset = None
        page_size = min(200, max_records)

        while len(collected) < max_records:
            records, next_offset = self.client.scroll(
                collection_name=collection_name,
                scroll_filter=scroll_filter,
                limit=min(page_size, max_records - len(collected)),
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            if not records:
                break
            collected.extend(records)
            if next_offset is None:
                break
            offset = next_offset

        return collected

    def get_latest_reading(self, city: str) -> Optional[Document]:
        """Retrieve the single newest *observed* weather record for a city (never future forecasts)."""
        logger.info_ctx(f"Retrieving latest reading for city: '{city}'", city=city)
        start_time = time.perf_counter()
        now_epoch = int(time.time())

        # Exclude future forecast slots and explicitly match observation documents
        obs_filter = build_time_range_filter(
            end_epoch=now_epoch,
            city=city,
            document_type="observation",
        )

        try:
            # First try Qdrant query_points with order_by recorded_at_epoch DESC
            try:
                response = self.client.query_points(
                    collection_name=self.collection_name,
                    query_filter=obs_filter,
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

            # Fallback: Paginated scroll matching observation filter (or city filter for legacy docs)
            records = self._scroll_all(self.collection_name, obs_filter, max_records=500)
            if not records:
                # Backward-compatible check for test/legacy docs without document_type or slightly skewed clock
                records = self._scroll_all(self.collection_name, build_city_filter(city), max_records=500)
                records = [
                    r for r in records
                    if (r.payload or {}).get("document_type", "observation") != "forecast"
                    and ((r.payload or {}).get("recorded_at_epoch") or 0) <= now_epoch + 60
                ]

            if not records:
                logger.warning_ctx(f"No current observation records found for city '{city}'", city=city)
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
        limit: int = 500,
        document_type: str = "observation",
        collection_name: Optional[str] = None,
    ) -> List[Document]:
        """Retrieve historical observations (or rollups) for a city within a time window."""
        target_coll = collection_name or self.collection_name
        effective_end = end_epoch if end_epoch is not None else int(time.time())
        logger.info_ctx(
            f"Retrieving historical readings for '{city}'",
            city=city,
            start_epoch=start_epoch,
            end_epoch=effective_end,
            limit=limit,
            collection=target_coll,
        )
        time_filter = build_time_range_filter(
            start_epoch=start_epoch,
            end_epoch=effective_end,
            city=city,
            document_type=document_type,
        )

        try:
            records = self._scroll_all(target_coll, time_filter, max_records=limit)
            docs = [point_to_document(p) for p in records]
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
        limit_per_city: int = 168,
        document_type: str = "observation",
        collection_name: Optional[str] = None,
    ) -> Dict[str, List[Document]]:
        """Retrieve weather observations partitioned by city for comparisons and rankings."""
        results: Dict[str, List[Document]] = {}
        for city in cities:
            docs = self.get_historical_readings(
                city=city,
                start_epoch=start_epoch,
                end_epoch=end_epoch,
                limit=limit_per_city,
                document_type=document_type,
                collection_name=collection_name,
            )
            results[city] = docs
        return results

    def get_indexed_cities(self) -> List[str]:
        """Retrieve all distinct city names using Qdrant Facet API with paginated scroll fallback."""
        try:
            try:
                facet_res = self.client.facet(
                    collection_name=self.collection_name,
                    key="city",
                    limit=200,
                )
                hits = getattr(facet_res, "hits", []) or []
                if hits:
                    return sorted({str(h.value) for h in hits if getattr(h, "value", None)})
            except Exception:
                pass

            records = self._scroll_all(self.collection_name, None, max_records=2000)
            cities = {
                str((r.payload or {}).get("city"))
                for r in records
                if (r.payload or {}).get("city")
            }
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
        collection_name: Optional[str] = None,
    ) -> List[Document]:
        """Execute hybrid (dense + sparse) vector search via LangChain QdrantVectorStore + RRF + Reranker."""
        limit = top_k or self.default_top_k
        target_coll = collection_name or self.collection_name
        logger.info_ctx(
            f"Executing LangChain Qdrant hybrid search: '{query}' (top_k={limit})",
            query=query,
            city=city,
            collection=target_coll,
        )
        start_time = time.perf_counter()

        search_filter = None
        if city or start_epoch is not None or end_epoch is not None:
            search_filter = build_time_range_filter(
                start_epoch=start_epoch,
                end_epoch=end_epoch,
                city=city,
                document_type="observation",
            )

        try:
            vector_store = self._get_vector_store(target_coll)
            candidate_k = limit * 3 if self.reranker.enabled else limit

            scored_results = vector_store.similarity_search_with_score(
                query=query,
                k=candidate_k,
                filter=search_filter,
            )
            hybrid_docs: List[Document] = []
            for doc, score in scored_results:
                doc.metadata["retrieval_score"] = float(score)
                hybrid_docs.append(doc)

            # Secondary recency-sorted signal fused with Reciprocal Rank Fusion
            if city and len(hybrid_docs) > 1:
                recency_sorted = sorted(
                    hybrid_docs,
                    key=lambda d: d.metadata.get("recorded_at_epoch", 0),
                    reverse=True,
                )
                fused_docs = reciprocal_rank_fusion([hybrid_docs, recency_sorted])
            else:
                fused_docs = hybrid_docs

            final_docs = self.reranker.rerank(
                query=query,
                documents=fused_docs,
                top_k=limit,
            )

            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            logger.info_ctx(
                f"Hybrid search returned {len(final_docs)} documents in {latency_ms}ms",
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
        """LangChain BaseRetriever synchronous compatibility method."""
        return self.semantic_search(query=query)

    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[AsyncCallbackManagerForRetrieverRun] = None,
    ) -> List[Document]:
        """Non-blocking async LangChain BaseRetriever retrieval."""
        return await asyncio.to_thread(self.semantic_search, query)
