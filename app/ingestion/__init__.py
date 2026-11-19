"""Weather Data Ingestion Package."""

from app.ingestion.document_builder import (
    build_document_from_record,
    build_documents_from_records,
    generate_deterministic_id,
)
from app.ingestion.normalizer import (
    DataValidationError,
    normalize_weather_response,
    validate_metric_range,
)
from app.ingestion.pipeline import IngestionPipeline

__all__ = [
    "IngestionPipeline",
    "normalize_weather_response",
    "validate_metric_range",
    "DataValidationError",
    "build_document_from_record",
    "build_documents_from_records",
    "generate_deterministic_id",
]
