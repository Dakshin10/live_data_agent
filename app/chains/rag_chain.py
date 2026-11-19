"""Master Weather RAG Chain Orchestrator.

Orchestrates Query Understanding -> Intent Routing & Retrieval ->
Deterministic Python Analytics -> Freshness Validation -> Grounded Answer Generation.
Does not introduce custom Pydantic schemas.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from langchain_core.messages import BaseMessage

from app.analytics.aggregations import (
    calculate_average,
    calculate_maximum,
    calculate_minimum,
    calculate_statistics,
)
from app.analytics.comparisons import (
    compare_cities,
    detect_anomalies,
    rank_cities,
)
from app.analytics.freshness import validate_freshness
from app.chains.answer_generation import AnswerGenerationChain
from app.chains.query_understanding import QueryUnderstandingChain
from app.config import Settings, get_settings
from app.observability.logging import get_logger
from app.retrieval.query_router import QueryRouter
from app.retrieval.retriever import WeatherRetriever

logger = get_logger(__name__)


class WeatherRAGChain:
    """Production end-to-end Weather Metrics RAG Orchestrator."""

    def __init__(
        self,
        retriever: Optional[WeatherRetriever] = None,
        query_chain: Optional[QueryUnderstandingChain] = None,
        answer_chain: Optional[AnswerGenerationChain] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever or WeatherRetriever(settings=self.settings)
        self.router = QueryRouter(retriever=self.retriever)
        self.query_chain = query_chain or QueryUnderstandingChain(settings=self.settings)
        self.answer_chain = answer_chain or AnswerGenerationChain(settings=self.settings)

    async def aexecute_query(
        self,
        question: str,
        conversation_id: Optional[str] = None,
        chat_history: Optional[List[BaseMessage]] = None,
    ) -> Dict[str, Any]:
        """Execute complete RAG pipeline asynchronously and return structured dictionary."""
        start_time = time.perf_counter()
        logger.info_ctx(
            f"Executing RAG query: '{question}'",
            question=question,
            conversation_id=conversation_id,
        )

        # Step 1: Query Understanding
        parsed = await self.query_chain.aunderstand_query(
            question=question,
            chat_history=chat_history,
        )

        # Check if clarification is needed
        if parsed.get("clarification_needed"):
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            logger.info_ctx(
                "Clarification required for query",
                clarification=parsed.get("clarification_question"),
            )
            return {
                "answer": parsed.get("clarification_question"),
                "city": parsed.get("city"),
                "metric": parsed.get("metric"),
                "intent": parsed.get("intent"),
                "source_timestamps": [],
                "retrieved_document_ids": [],
                "analytics": {},
                "freshness": {},
                "warnings": ["Clarification requested."],
                "latency_ms": latency_ms,
            }

        # Step 2: Route and Retrieve Documents
        retrieval_res = self.router.route_and_retrieve(parsed_query=parsed)
        documents = retrieval_res.get("documents", [])
        partitioned = retrieval_res.get("partitioned_documents", {})

        # Step 3: Handle Empty Retrieval
        if not documents:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            target_city = parsed.get("city") or "the specified area"
            no_data_msg = (
                f"No weather observations were found for {target_city}. "
                f"Please ensure weather data for this city has been ingested into the system."
            )
            logger.warning_ctx(f"Empty retrieval for '{question}'", city=target_city)
            return {
                "answer": no_data_msg,
                "city": parsed.get("city"),
                "metric": parsed.get("metric"),
                "intent": parsed.get("intent"),
                "source_timestamps": [],
                "retrieved_document_ids": [],
                "analytics": {},
                "freshness": {
                    "has_data": False,
                    "is_stale": False,
                    "warnings": ["No matching records found in vectorstore."],
                },
                "warnings": ["No matching records found in vectorstore."],
                "latency_ms": latency_ms,
            }

        # Step 4: Deterministic Python Numerical Analytics
        intent = parsed.get("intent", "latest")
        metric = parsed.get("metric", "temperature")
        analytics_result: Dict[str, Any] = {}

        if intent == "average":
            analytics_result = calculate_average(documents, metric=metric)
        elif intent == "minimum":
            analytics_result = calculate_minimum(documents, metric=metric)
        elif intent == "maximum":
            analytics_result = calculate_maximum(documents, metric=metric)
        elif intent == "comparison":
            analytics_result = compare_cities(partitioned, metric=metric)
        elif intent == "ranking":
            criteria = parsed.get("aggregation_type") or "max"
            analytics_result = rank_cities(partitioned, metric=metric, criteria=criteria)
        elif intent == "anomaly detection":
            analytics_result = detect_anomalies(documents, metric=metric)
        elif intent in ("summary", "historical"):
            analytics_result = calculate_statistics(documents, metric=metric)

        # Step 5: Freshness & Data Quality Validation
        freshness_info = validate_freshness(
            documents=documents,
            requested_start_epoch=parsed.get("start_epoch"),
            requested_end_epoch=parsed.get("end_epoch"),
        )

        # Step 6: Grounded Answer Generation
        answer = await self.answer_chain.agenerate_answer(
            question=question,
            context_documents=documents,
            analytics=analytics_result,
            freshness=freshness_info,
            intent=intent,
            city=parsed.get("city"),
            chat_history=chat_history,
        )

        total_latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        doc_ids = [doc.id for doc in documents if doc.id]

        response: Dict[str, Any] = {
            "answer": answer,
            "city": parsed.get("city"),
            "metric": metric,
            "intent": intent,
            "source_timestamps": freshness_info.get("source_timestamps", []),
            "retrieved_document_ids": doc_ids,
            "analytics": analytics_result,
            "freshness": freshness_info,
            "warnings": freshness_info.get("warnings", []),
            "latency_ms": total_latency_ms,
        }

        logger.info_ctx(
            f"Completed RAG query in {total_latency_ms}ms",
            latency_ms=total_latency_ms,
            doc_count=len(documents),
            intent=intent,
        )
        return response

    def execute_query(
        self,
        question: str,
        conversation_id: Optional[str] = None,
        chat_history: Optional[List[BaseMessage]] = None,
    ) -> Dict[str, Any]:
        """Synchronous wrapper for RAG query execution."""
        import asyncio
        return asyncio.run(self.aexecute_query(question, conversation_id, chat_history))
