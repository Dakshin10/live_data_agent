"""Master Weather RAG Chain Orchestrator.

Orchestrates Query Understanding -> Intent Routing & Qdrant Retrieval ->
Deterministic Python Analytics -> Freshness Validation -> Grounded Answer Generation
under one unified LangSmith trace tree, with bounded TTL caching and multi-turn memory.
Does not introduce custom Pydantic schemas.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, AsyncGenerator, Awaitable, Callable, Dict, List, Optional, Tuple

from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableLambda
from langsmith import traceable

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
from app.chains.cache import clear_query_cache, get_query_cache
from app.chains.guardrails import WeatherGuardrailChain
from app.chains.memory import append_turn_to_history, build_chat_history
from app.chains.query_understanding import QueryUnderstandingChain
from app.config import Settings, get_settings
from app.observability.logging import get_logger
from app.retrieval.query_router import QueryRouter
from app.retrieval.retriever import WeatherRetriever

logger = get_logger(__name__)


def _compute_analytics_sync(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic Python numerical analytics executed inside LangChain RunnableLambda."""
    intent = payload["intent"]
    metric = payload["metric"]
    documents = payload["documents"]
    partitioned = payload["partitioned"]
    parsed = payload["parsed"]

    if intent == "average":
        return calculate_average(documents, metric=metric)
    if intent == "minimum":
        return calculate_minimum(documents, metric=metric)
    if intent == "maximum":
        return calculate_maximum(documents, metric=metric)
    if intent == "comparison":
        return compare_cities(partitioned, metric=metric)
    if intent == "ranking":
        criteria = parsed.get("aggregation_type") or "max"
        return rank_cities(partitioned, metric=metric, criteria=criteria)
    if intent == "anomaly detection":
        return detect_anomalies(documents, metric=metric)
    if intent in ("summary", "historical"):
        return calculate_statistics(documents, metric=metric)
    return {}


class WeatherRAGChain:
    """Production end-to-end Weather Metrics RAG Orchestrator."""

    def __init__(
        self,
        retriever: Optional[WeatherRetriever] = None,
        query_chain: Optional[QueryUnderstandingChain] = None,
        answer_chain: Optional[AnswerGenerationChain] = None,
        settings: Optional[Settings] = None,
        use_cache: bool = True,
        auto_ingest_callback: Optional[Callable[..., Awaitable[Any]]] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever or WeatherRetriever(settings=self.settings)
        self.router = QueryRouter(retriever=self.retriever)
        self.query_chain = query_chain or QueryUnderstandingChain(settings=self.settings)
        self.answer_chain = answer_chain or AnswerGenerationChain(settings=self.settings)
        self.use_cache = use_cache
        self.auto_ingest_callback = auto_ingest_callback
        self.guardrails = WeatherGuardrailChain()
        self._analytics_runnable = RunnableLambda(_compute_analytics_sync).with_config(
            {"run_name": "DeterministicPythonAnalytics"}
        )
        self._freshness_runnable = RunnableLambda(
            lambda p: validate_freshness(
                documents=p["documents"],
                requested_start_epoch=p.get("start_epoch"),
                requested_end_epoch=p.get("end_epoch"),
            )
        ).with_config({"run_name": "FreshnessValidation"})

    def _build_guardrail_response(
        self,
        guardrail_res: Dict[str, Any],
        start_time: float,
    ) -> Dict[str, Any]:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        reason = guardrail_res.get("reason") or "Blocked by safety guardrails."
        return {
            "answer": guardrail_res.get("refusal_message") or reason,
            "city": None,
            "metric": None,
            "intent": "blocked",
            "query_understanding": {},
            "source_timestamps": [],
            "retrieved_document_ids": [],
            "analytics": {},
            "freshness": {
                "has_data": False,
                "is_stale": False,
                "warnings": [reason],
            },
            "guardrail": {
                "blocked": True,
                "category": guardrail_res.get("category"),
                "reason": reason,
            },
            "warnings": [reason],
            "latency_ms": latency_ms,
            "cached": False,
        }

    def _build_empty_response(
        self,
        parsed: Dict[str, Any],
        question: str,
        start_time: float,
    ) -> Dict[str, Any]:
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
            "query_understanding": parsed,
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
            "cached": False,
        }

    def _build_clarification_response(
        self,
        parsed: Dict[str, Any],
        start_time: float,
    ) -> Dict[str, Any]:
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
            "query_understanding": parsed,
            "source_timestamps": [],
            "retrieved_document_ids": [],
            "analytics": {},
            "freshness": {},
            "warnings": ["Clarification requested."],
            "latency_ms": latency_ms,
            "cached": False,
        }

    async def _prepare_context(
        self,
        question: str,
        history: List[BaseMessage],
        conversation_id: Optional[str],
    ) -> Dict[str, Any]:
        """Run Query Understanding -> Qdrant Retrieval -> Python Analytics -> Freshness inside trace."""
        parsed = await self.query_chain.aunderstand_query(
            question=question,
            chat_history=history,
        )

        if parsed.get("clarification_needed"):
            return {"status": "clarification", "parsed": parsed}

        # Execute Qdrant routing off the asyncio event loop for non-blocking concurrency
        retrieval_res = await asyncio.to_thread(
            self.router.route_and_retrieve, parsed_query=parsed
        )
        documents = retrieval_res.get("documents", [])
        partitioned = retrieval_res.get("partitioned_documents", {})

        # Self-healing on-demand auto-ingestion if vectorstore has no records for the query city
        if not documents and self.auto_ingest_callback:
            cities_to_ingest = [
                c for c in ([parsed.get("city")] + (parsed.get("cities") or []) + [parsed.get("comparison_city")])
                if c
            ]
            unique_targets = list(dict.fromkeys(cities_to_ingest))
            if unique_targets:
                logger.info_ctx(
                    f"No records found for {unique_targets}; triggering on-demand live weather ingestion",
                    cities=unique_targets,
                )
                try:
                    for target_city in unique_targets:
                        await self.auto_ingest_callback(city=target_city)
                    retrieval_res = await asyncio.to_thread(
                        self.router.route_and_retrieve, parsed_query=parsed
                    )
                    documents = retrieval_res.get("documents", [])
                    partitioned = retrieval_res.get("partitioned_documents", {})
                except Exception as ingest_exc:
                    logger.warning_ctx(f"On-demand live ingestion failed: {ingest_exc}", error=str(ingest_exc))

        if not documents:
            return {"status": "empty", "parsed": parsed}

        intent = parsed.get("intent", "latest")
        metric = parsed.get("metric", "temperature")

        analytics_result = await self._analytics_runnable.ainvoke(
            {
                "intent": intent,
                "metric": metric,
                "documents": documents,
                "partitioned": partitioned,
                "parsed": parsed,
            },
            config={"tags": ["analytics", f"intent:{intent}"]},
        )
        freshness_info = await self._freshness_runnable.ainvoke(
            {
                "documents": documents,
                "start_epoch": parsed.get("start_epoch"),
                "end_epoch": parsed.get("end_epoch"),
            },
            config={"tags": ["freshness"]},
        )

        return {
            "status": "ready",
            "parsed": parsed,
            "documents": documents,
            "analytics": analytics_result,
            "freshness": freshness_info,
            "intent": intent,
            "metric": metric,
        }

    def _assemble_response(
        self,
        answer: str,
        context: Dict[str, Any],
        start_time: float,
    ) -> Dict[str, Any]:
        parsed = context["parsed"]
        documents = context["documents"]
        analytics_result = context["analytics"]
        freshness_info = context["freshness"]
        intent = context["intent"]
        metric = context["metric"]

        total_latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        doc_ids = [doc.id for doc in documents if doc.id]

        return {
            "answer": answer,
            "city": parsed.get("city"),
            "metric": metric,
            "intent": intent,
            "query_understanding": parsed,
            "source_timestamps": freshness_info.get("source_timestamps", []),
            "retrieved_document_ids": doc_ids,
            "analytics": analytics_result,
            "freshness": freshness_info,
            "warnings": freshness_info.get("warnings", []),
            "latency_ms": total_latency_ms,
            "cached": False,
        }

    @traceable(name="WeatherRAGPipeline", run_type="chain")
    async def aexecute_query(
        self,
        question: str,
        conversation_id: Optional[str] = None,
        chat_history: Optional[List[BaseMessage]] = None,
        raw_history: Optional[List[Dict[str, str]]] = None,
        bypass_cache: bool = False,
    ) -> Dict[str, Any]:
        """Execute complete RAG pipeline asynchronously under one unified LangSmith trace."""
        start_time = time.perf_counter()
        clean_q = question.strip()
        history = (
            chat_history
            if chat_history is not None
            else build_chat_history(conversation_id=conversation_id, raw_history=raw_history)
        )

        # 0. Input Guardrail (prompt injection, code-gen hijacking, off-topic rejection)
        guard_in = await self.guardrails.acheck_input(question=clean_q, chat_history=history)
        if not guard_in.get("allowed", True):
            return self._build_guardrail_response(guard_in, start_time)
        clean_q = guard_in.get("sanitized_question", clean_q)

        cache = get_query_cache()
        coll_name = getattr(self.retriever, "collection_name", "default")
        cache_key = cache.make_key(
            collection_name=coll_name,
            question=clean_q,
            conversation_id=conversation_id,
            history_len=len(history),
        )
        if self.use_cache and not bypass_cache:
            cached_res = cache.get(cache_key)
            if cached_res is not None:
                logger.info_ctx(f"Cache hit for query: '{clean_q}'", latency_ms=1.5)
                return cached_res

        logger.info_ctx(
            f"Executing RAG query: '{clean_q}'",
            question=clean_q,
            conversation_id=conversation_id,
            history_turns=len(history),
        )

        ctx = await self._prepare_context(clean_q, history, conversation_id)
        if ctx["status"] == "clarification":
            return self._build_clarification_response(ctx["parsed"], start_time)
        if ctx["status"] == "empty":
            return self._build_empty_response(ctx["parsed"], clean_q, start_time)

        answer = await self.answer_chain.agenerate_answer(
            question=clean_q,
            context_documents=ctx["documents"],
            analytics=ctx["analytics"],
            freshness=ctx["freshness"],
            intent=ctx["intent"],
            city=ctx["parsed"].get("city"),
            chat_history=history,
        )

        # Output Guardrail (prevents code blocks or leaked system prompt/secrets)
        guard_out = await self.guardrails.acheck_output(answer)
        answer = guard_out["answer"]

        response = self._assemble_response(answer, ctx, start_time)
        if not guard_out.get("allowed", True):
            response["guardrail"] = {"blocked": True, "category": guard_out.get("category")}
            response["warnings"] = list(response.get("warnings", [])) + ["Output sanitized by guardrails."]
            return response

        append_turn_to_history(conversation_id, clean_q, answer)

        if self.use_cache and not bypass_cache:
            cache.set(cache_key, response)

        logger.info_ctx(
            f"Completed RAG query in {response['latency_ms']}ms",
            latency_ms=response["latency_ms"],
            doc_count=len(ctx["documents"]),
            intent=ctx["intent"],
        )
        return response

    @traceable(name="WeatherRAGStreamingPipeline", run_type="chain")
    async def astream_events(
        self,
        question: str,
        conversation_id: Optional[str] = None,
        chat_history: Optional[List[BaseMessage]] = None,
        raw_history: Optional[List[Dict[str, str]]] = None,
        bypass_cache: bool = False,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Stream structured token chunks followed by a final metadata event (zero double-calls)."""
        start_time = time.perf_counter()
        clean_q = question.strip()
        history = (
            chat_history
            if chat_history is not None
            else build_chat_history(conversation_id=conversation_id, raw_history=raw_history)
        )

        # 0. Input Guardrail (prompt injection, code-gen hijacking, off-topic rejection)
        guard_in = await self.guardrails.acheck_input(question=clean_q, chat_history=history)
        if not guard_in.get("allowed", True):
            res = self._build_guardrail_response(guard_in, start_time)
            yield {"type": "token", "data": res["answer"] or ""}
            yield {"type": "metadata", "data": res}
            return
        clean_q = guard_in.get("sanitized_question", clean_q)

        cache = get_query_cache()
        coll_name = getattr(self.retriever, "collection_name", "default")
        cache_key = cache.make_key(
            collection_name=coll_name,
            question=clean_q,
            conversation_id=conversation_id,
            history_len=len(history),
        )
        if self.use_cache and not bypass_cache:
            cached_res = cache.get(cache_key)
            if cached_res is not None:
                logger.info_ctx(f"Streaming cache hit for query: '{clean_q}'", latency_ms=1.5)
                yield {"type": "token", "data": cached_res["answer"]}
                yield {"type": "metadata", "data": cached_res}
                return

        ctx = await self._prepare_context(clean_q, history, conversation_id)
        if ctx["status"] == "clarification":
            res = self._build_clarification_response(ctx["parsed"], start_time)
            yield {"type": "token", "data": res["answer"] or ""}
            yield {"type": "metadata", "data": res}
            return
        if ctx["status"] == "empty":
            res = self._build_empty_response(ctx["parsed"], clean_q, start_time)
            yield {"type": "token", "data": res["answer"]}
            yield {"type": "metadata", "data": res}
            return

        collected_chunks: List[str] = []
        async for chunk in self.answer_chain.astream_answer(
            question=clean_q,
            context_documents=ctx["documents"],
            analytics=ctx["analytics"],
            freshness=ctx["freshness"],
            intent=ctx["intent"],
            city=ctx["parsed"].get("city"),
            chat_history=history,
        ):
            collected_chunks.append(chunk)
            yield {"type": "token", "data": chunk}

        full_answer = "".join(collected_chunks).strip()
        guard_out = await self.guardrails.acheck_output(full_answer)
        if not guard_out.get("allowed", True):
            full_answer = guard_out["answer"]
            yield {"type": "token", "data": f"\n\n[Guardrail Notice]: {full_answer}"}
            response = self._assemble_response(full_answer, ctx, start_time)
            response["guardrail"] = {"blocked": True, "category": guard_out.get("category")}
            yield {"type": "metadata", "data": response}
            return

        response = self._assemble_response(full_answer, ctx, start_time)
        append_turn_to_history(conversation_id, clean_q, full_answer)

        if self.use_cache and not bypass_cache:
            cache.set(cache_key, response)

        yield {"type": "metadata", "data": response}

    async def astream_query(
        self,
        question: str,
        conversation_id: Optional[str] = None,
        chat_history: Optional[List[BaseMessage]] = None,
        raw_history: Optional[List[Dict[str, str]]] = None,
    ) -> AsyncGenerator[str, None]:
        """Asynchronously stream plain text answer tokens in real-time."""
        async for event in self.astream_events(
            question=question,
            conversation_id=conversation_id,
            chat_history=chat_history,
            raw_history=raw_history,
        ):
            if event["type"] == "token":
                yield event["data"]

    def execute_query(
        self,
        question: str,
        conversation_id: Optional[str] = None,
        chat_history: Optional[List[BaseMessage]] = None,
    ) -> Dict[str, Any]:
        """Synchronous wrapper for RAG query execution."""
        return asyncio.run(self.aexecute_query(question, conversation_id, chat_history))
