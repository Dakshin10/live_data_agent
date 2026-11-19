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


class QueryRouter:
    """Routes structured query intents to the appropriate retrieval execution path."""

    def __init__(self, retriever: WeatherRetriever) -> None:
        self.retriever = retriever

    def route_and_retrieve(
        self,
        parsed_query: Dict[str, Any],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Dispatch query intent to optimal retrieval strategy.

        Supported intents:
        - latest: direct payload sort on recorded_at_epoch
        - historical / average / minimum / maximum: timestamp range retrieval
        - comparison: multi-city historical retrieval
        - ranking: multi-city retrieval across available cities
        - semantic / summary / anomaly detection: vector similarity search with filters
        """
        intent = parsed_query.get("intent", "semantic")
        city = parsed_query.get("city")
        comparison_city = parsed_query.get("comparison_city")
        cities = parsed_query.get("cities") or []
        start_epoch = parsed_query.get("start_epoch")
        end_epoch = parsed_query.get("end_epoch")
        question = parsed_query.get("question", "")

        logger.info_ctx(
            f"Routing query with intent '{intent}'",
            intent=intent,
            city=city,
            comparison_city=comparison_city,
        )

        # 1. Latest Reading Intent
        if intent == "latest" and city:
            doc = self.retriever.get_latest_reading(city=city)
            docs = [doc] if doc else []
            return {
                "strategy": "latest_reading",
                "intent": intent,
                "documents": docs,
                "partitioned_documents": {city: docs} if docs else {},
            }

        # 2. Comparison Intent
        if intent == "comparison":
            target_cities: List[str] = []
            if city:
                target_cities.append(city)
            if comparison_city:
                target_cities.append(comparison_city)
            for c in cities:
                if c not in target_cities:
                    target_cities.append(c)

            partitioned = self.retriever.get_multi_city_readings(
                cities=target_cities,
                start_epoch=start_epoch,
                end_epoch=end_epoch,
            )
            all_docs: List[Document] = []
            for city_docs in partitioned.values():
                all_docs.extend(city_docs)

            return {
                "strategy": "multi_city_comparison",
                "intent": intent,
                "documents": all_docs,
                "partitioned_documents": partitioned,
            }

        # 3. Ranking Intent
        if intent == "ranking":
            target_cities = cities or ([city] if city else [])
            if not target_cities:
                target_cities = self.retriever.get_indexed_cities()

            partitioned = self.retriever.get_multi_city_readings(
                cities=target_cities,
                start_epoch=start_epoch,
                end_epoch=end_epoch,
            )
            all_docs = []
            for city_docs in partitioned.values():
                all_docs.extend(city_docs)

            return {
                "strategy": "multi_city_ranking",
                "intent": intent,
                "documents": all_docs,
                "partitioned_documents": partitioned,
            }

        # 4. Historical or Statistical Intent (average, minimum, maximum, historical)
        if intent in ("historical", "average", "minimum", "maximum") and city:
            docs = self.retriever.get_historical_readings(
                city=city,
                start_epoch=start_epoch,
                end_epoch=end_epoch,
            )
            return {
                "strategy": "historical_time_range",
                "intent": intent,
                "documents": docs,
                "partitioned_documents": {city: docs},
            }

        # 5. Semantic / Hybrid Search Fallback
        search_query = question or f"Weather in {city}" if city else "Current weather"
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
