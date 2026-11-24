"""Qdrant Collection and Index Manager.

Dynamically configures collections and creates payload indexes for
fast filtering by city, time window, document type, and weather metrics.
"""

from __future__ import annotations

from typing import List, Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import Settings, get_settings
from app.embeddings.embedding_model import get_embedding_dimension
from app.observability.logging import get_logger

logger = get_logger(__name__)


class CollectionManager:
    """Manages Qdrant collections, vector configurations, and metadata indexes."""

    INDEX_DEFINITIONS: List[tuple[str, models.PayloadSchemaType]] = [
        ("city", models.PayloadSchemaType.KEYWORD),
        ("city_key", models.PayloadSchemaType.KEYWORD),
        ("country", models.PayloadSchemaType.KEYWORD),
        ("recorded_at_epoch", models.PayloadSchemaType.INTEGER),
        ("ingested_at_epoch", models.PayloadSchemaType.INTEGER),
        ("document_type", models.PayloadSchemaType.KEYWORD),
        ("source", models.PayloadSchemaType.KEYWORD),
        ("source_type", models.PayloadSchemaType.KEYWORD),
        # Numeric metric payload indexes for range queries and analytics
        ("temperature", models.PayloadSchemaType.FLOAT),
        ("humidity", models.PayloadSchemaType.FLOAT),
        ("rainfall", models.PayloadSchemaType.FLOAT),
        ("precipitation", models.PayloadSchemaType.FLOAT),
        ("wind_speed", models.PayloadSchemaType.FLOAT),
        ("weather_code", models.PayloadSchemaType.INTEGER),
    ]

    SPARSE_VECTOR_NAME: str = "langchain-sparse"

    def __init__(
        self,
        client: QdrantClient,
        settings: Optional[Settings] = None,
        dimension: Optional[int] = None,
    ) -> None:
        self.client = client
        self.settings = settings or get_settings()
        self.dimension = dimension or get_embedding_dimension()

    def create_collection(
        self,
        collection_name: str,
        recreate: bool = False,
        enable_quantization: Optional[bool] = None,
        enable_sparse: bool = True,
        hnsw_m: int = 16,
        hnsw_ef_construct: int = 100,
    ) -> None:
        """Create a collection configured with cosine distance, sparse hybrid vectors, HNSW tuning, and quantization."""
        exists = self.client.collection_exists(collection_name=collection_name)
        use_quantization = (
            self.settings.qdrant_enable_quantization
            if enable_quantization is None
            else enable_quantization
        )

        if exists and recreate:
            logger.warning_ctx(f"Recreating existing collection '{collection_name}'")
            self.client.delete_collection(collection_name=collection_name)
            exists = False

        if not exists:
            logger.info_ctx(
                f"Creating Qdrant collection '{collection_name}'",
                collection=collection_name,
                dimension=self.dimension,
                distance="Cosine",
                hnsw_m=hnsw_m,
                hnsw_ef_construct=hnsw_ef_construct,
                sparse_enabled=enable_sparse,
                quantization=use_quantization,
            )
            quantization = None
            if use_quantization:
                quantization = models.ScalarQuantization(
                    scalar=models.ScalarQuantizationConfig(
                        type=models.ScalarType.INT8,
                        quantile=0.99,
                        always_ram=True,
                    )
                )

            sparse_cfg = (
                {
                    self.SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        index=models.SparseIndexParams(on_disk=False)
                    )
                }
                if enable_sparse
                else None
            )

            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=self.dimension,
                    distance=models.Distance.COSINE,
                ),
                sparse_vectors_config=sparse_cfg,
                hnsw_config=models.HnswConfigDiff(
                    m=hnsw_m,
                    ef_construct=hnsw_ef_construct,
                ),
                quantization_config=quantization,
            )
        else:
            logger.info_ctx(
                f"Collection '{collection_name}' already exists. Skipping creation.",
                collection=collection_name,
            )
            if enable_sparse:
                self._ensure_sparse_config(collection_name)

        # Create payload indexes
        self._ensure_payload_indexes(collection_name)

    def _ensure_sparse_config(self, collection_name: str) -> None:
        """Upgrade an existing collection in-place to support hybrid sparse vectors if supported."""
        try:
            info = self.client.get_collection(collection_name=collection_name)
            sparse_params = getattr(info.config.params, "sparse_vectors", None) or {}
            if self.SPARSE_VECTOR_NAME not in sparse_params:
                self.client.update_collection(
                    collection_name=collection_name,
                    sparse_vectors_config={
                        self.SPARSE_VECTOR_NAME: models.SparseVectorParams(
                            index=models.SparseIndexParams(on_disk=False)
                        )
                    },
                )
                logger.info_ctx(
                    f"Upgraded collection '{collection_name}' with sparse vector '{self.SPARSE_VECTOR_NAME}'"
                )
        except Exception as exc:
            logger.debug_ctx(
                f"Sparse vector upgrade skipped for '{collection_name}': {exc}"
            )

    def _ensure_payload_indexes(self, collection_name: str) -> None:
        """Create payload indexes required for fast metadata filtering."""
        logger.info_ctx(
            f"Ensuring payload indexes for collection '{collection_name}'",
            collection=collection_name,
        )
        for field_name, schema_type in self.INDEX_DEFINITIONS:
            try:
                self.client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema=schema_type,
                )
                logger.debug_ctx(
                    f"Created payload index for '{field_name}' ({schema_type}) in '{collection_name}'"
                )
            except Exception as exc:
                # Qdrant raises an error if index already exists; we handle idempotently
                logger.debug_ctx(
                    f"Index on '{field_name}' in '{collection_name}' ready or skipped: {exc}"
                )

    def initialize_standard_collections(self, recreate: bool = False) -> None:
        """Initialize both observations and hourly rollups collections."""
        obs_collection = self.settings.qdrant_collection_observations
        rollup_collection = self.settings.qdrant_collection_hourly

        self.create_collection(obs_collection, recreate=recreate)
        self.create_collection(rollup_collection, recreate=recreate)

        logger.info_ctx("Standard Qdrant collections initialized successfully.")
