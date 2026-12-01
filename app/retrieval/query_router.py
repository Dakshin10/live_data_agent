"""Query Routing Engine.

Maps extracted query parameters and user intents (latest, historical,
semantic, aggregation, comparison, ranking) to the appropriate retrieval strategy.
Does not introduce custom Pydantic schemas.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from langchain_core.documents import Document

from app.observability.logging import get_logger
from app.retrieval.retriever import WeatherRetriever

logger = get_logger(__name__)


def _collect_cities(
    city: Optional[str],
    comparison_city: Optional[str],
    cities: List[str],
) -> List[str]:
    """Combine and deduplicate target cities while preserving order."""
    raw = [c for c in [city, comparison_city, *cities] if c]
    return list(dict.fromkeys(raw))


def _flatten_partitioned(partitioned: Dict[str, List[Document]]) -> List[Document]:
    return [doc for docs in partitioned.values() for doc in docs]


class QueryRouter:
    """Routes structured query intents to the appropriate retrieval execution path."""

    def __init__(self, retriever: WeatherRetriever) -> None:
        self.retriever = retriever

    def route_and_retrieve(
        self,
        parsed_query: Dict[str, Any],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Dispatch query intent to optimal retrieval strategy."""
        intent = parsed_query.get("intent", "semantic")
        city = parsed_query.get("city")
        comparison_city = parsed_query.get("comparison_city")
        cities = parsed_query.get("cities") or []
        start_epoch = parsed_query.get("start_epoch")
        end_epoch = parsed_query.get("end_epoch")
        question = parsed_query.get("question") or parsed_query.get("raw_question") or ""
        unique_cities = _collect_cities(city, comparison_city, cities)

        logger.info_ctx(
            f"Routing query with intent '{intent}'",
            intent=intent,
            city=city,
            comparison_city=comparison_city,
        )

        # 1. Latest Reading Intent (single or multi-city)
        if intent == "latest" and unique_cities:
            if len(unique_cities) > 1:
                partitioned_dict = {
                    c: [d]
                    for c in unique_cities
                    if (d := self.retriever.get_latest_reading(city=c)) is not None
                }
                return {
                    "strategy": "latest_multi_city",
                    "intent": intent,
                    "documents": _flatten_partitioned(partitioned_dict),
                    "partitioned_documents": partitioned_dict,
                }
            single_city = unique_cities[0]
            doc = self.retriever.get_latest_reading(city=single_city)
            docs = [doc] if doc else []
            return {
                "strategy": "latest_reading",
                "intent": intent,
                "documents": docs,
                "partitioned_documents": {single_city: docs} if docs else {},
            }

        # 2. Comparison & Ranking Intents
        if intent in ("comparison", "ranking"):
            target_cities = unique_cities if intent == "comparison" else (cities or ([city] if city else self.retriever.get_indexed_cities()))
            partitioned = self.retriever.get_multi_city_readings(
                cities=target_cities,
                start_epoch=start_epoch,
                end_epoch=end_epoch,
            )
            return {
                "strategy": "multi_city_comparison" if intent == "comparison" else "multi_city_ranking",
                "intent": intent,
                "documents": _flatten_partitioned(partitioned),
                "partitioned_documents": partitioned,
            }

        # 3. Historical, Statistical, Summary, or Anomaly Detection Intent
        if intent in ("historical", "average", "minimum", "maximum", "summary", "anomaly detection") and unique_cities:
            use_rollups = (
                intent in ("summary", "historical")
                and start_epoch is not None
                and end_epoch is not None
                and (end_epoch - start_epoch) > 7 * 86400
            )
            doc_type = "hourly_rollup" if use_rollups else "observation"
            target_coll = self.retriever.rollup_collection_name if use_rollups else self.retriever.collection_name

            if len(unique_cities) > 1:
                partitioned = self.retriever.get_multi_city_readings(
                    cities=unique_cities,
                    start_epoch=start_epoch,
                    end_epoch=end_epoch,
                    document_type=doc_type,
                    collection_name=target_coll,
                )
                return {
                    "strategy": "multi_city_historical",
                    "intent": intent,
                    "documents": _flatten_partitioned(partitioned),
                    "partitioned_documents": partitioned,
                }

            single_city = unique_cities[0]
            docs = self.retriever.get_historical_readings(
                city=single_city,
                start_epoch=start_epoch,
                end_epoch=end_epoch,
                document_type=doc_type,
                collection_name=target_coll,
            )
            if not docs and use_rollups:
                docs = self.retriever.get_historical_readings(
                    city=single_city,
                    start_epoch=start_epoch,
                    end_epoch=end_epoch,
                )
            return {
                "strategy": "historical_time_range",
                "intent": intent,
                "documents": docs,
                "partitioned_documents": {single_city: docs},
            }

        # 4. Semantic / Hybrid Search Fallback
        search_query = question or (f"Weather in {city}" if city else "Current weather")
        docs = self.retriever.semantic_search(
            query=search_query,
            city=city,
            start_epoch=start_epoch,
            end_epoch=end_epoch,
            top_k=top_k,
        )
        return {
            "strategy": "semantic_search",
            "intent": intent,
            "documents": docs,
            "partitioned_documents": {city: docs} if city else {},
        }
