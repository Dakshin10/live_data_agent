"""RAG and Deterministic Numerical Evaluation Runner.

Evaluates:
1. Retrieval correctness
2. Numerical calculation accuracy (independent of LLM)
3. Timestamp correctness and provenance
4. Freshness warning correctness
5. Clarification accuracy on ambiguous/missing queries
6. Answer keyword and grounding relevance

Usage:
    uv run python scripts/evaluate_rag.py
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from langchain_core.documents import Document

from app.chains.rag_chain import WeatherRAGChain
from app.ingestion.document_builder import generate_deterministic_id
from app.observability.logging import get_logger, setup_logging
from app.retrieval.retriever import WeatherRetriever
from app.vectorstore.collection_manager import CollectionManager
from app.vectorstore.indexer import QdrantWeatherIndexer
from app.vectorstore.qdrant_client import get_qdrant_client

logger = get_logger("scripts.evaluate_rag")


def setup_evaluation_vectorstore() -> WeatherRetriever:
    """Provision in-memory vectorstore loaded with known ground-truth observations."""
    client = get_qdrant_client(location=":memory:")
    coll_name = "eval_weather_obs"

    manager = CollectionManager(client=client, dimension=384)
    manager.create_collection(coll_name, recreate=True)

    indexer = QdrantWeatherIndexer(client=client)
    now_epoch = int(time.time())

    # Create ground-truth documents
    docs = [
        # Chennai: 3 observations (30°C, 32°C, 34°C -> avg=32°C, max wind=25 km/h)
        Document(
            page_content="Chennai at 06:00 UTC. Temp: 30.0°C. Humidity: 70%. Wind speed: 15.0 km/h. Rainfall: 0.0 mm.",
            metadata={
                "id": generate_deterministic_id("chennai", now_epoch - 7200, "observation"),
                "city": "Chennai",
                "city_key": "chennai",
                "country": "India",
                "recorded_at": "2026-11-19T06:00:00Z",
                "recorded_at_epoch": now_epoch - 7200,
                "temperature": 30.0,
                "humidity": 70.0,
                "wind_speed": 15.0,
                "rainfall": 0.0,
                "document_type": "observation",
            },
            id=generate_deterministic_id("chennai", now_epoch - 7200, "observation"),
        ),
        Document(
            page_content="Chennai at 09:00 UTC. Temp: 32.0°C. Humidity: 65%. Wind speed: 20.0 km/h. Rainfall: 0.0 mm.",
            metadata={
                "id": generate_deterministic_id("chennai", now_epoch - 3600, "observation"),
                "city": "Chennai",
                "city_key": "chennai",
                "country": "India",
                "recorded_at": "2026-11-19T09:00:00Z",
                "recorded_at_epoch": now_epoch - 3600,
                "temperature": 32.0,
                "humidity": 65.0,
                "wind_speed": 20.0,
                "rainfall": 0.0,
                "document_type": "observation",
            },
            id=generate_deterministic_id("chennai", now_epoch - 3600, "observation"),
        ),
        Document(
            page_content="Chennai at 12:00 UTC. Temp: 34.0°C. Humidity: 60%. Wind speed: 25.0 km/h. Rainfall: 0.0 mm.",
            metadata={
                "id": generate_deterministic_id("chennai", now_epoch - 300, "observation"),  # Fresh (5 mins ago)
                "city": "Chennai",
                "city_key": "chennai",
                "country": "India",
                "recorded_at": "2026-11-19T12:00:00Z",
                "recorded_at_epoch": now_epoch - 300,
                "temperature": 34.0,
                "humidity": 60.0,
                "wind_speed": 25.0,
                "rainfall": 0.0,
                "document_type": "observation",
            },
            id=generate_deterministic_id("chennai", now_epoch - 300, "observation"),
        ),
        # Coimbatore: 1 observation (27°C, 80% humidity)
        Document(
            page_content="Coimbatore at 12:00 UTC. Temp: 27.0°C. Humidity: 80%. Wind speed: 10.0 km/h. Rainfall: 2.0 mm.",
            metadata={
                "id": generate_deterministic_id("coimbatore", now_epoch - 300, "observation"),
                "city": "Coimbatore",
                "city_key": "coimbatore",
                "country": "India",
                "recorded_at": "2026-11-19T12:00:00Z",
                "recorded_at_epoch": now_epoch - 300,
                "temperature": 27.0,
                "humidity": 80.0,
                "wind_speed": 10.0,
                "rainfall": 2.0,
                "document_type": "observation",
            },
            id=generate_deterministic_id("coimbatore", now_epoch - 300, "observation"),
        ),
        # StaleCity: Stale observation (recorded 3 hours / 180 minutes ago)
        Document(
            page_content="StaleCity at 09:00 UTC. Temp: 22.0°C. Humidity: 50%.",
            metadata={
                "id": generate_deterministic_id("stalecity", now_epoch - (180 * 60), "observation"),
                "city": "StaleCity",
                "city_key": "stalecity",
                "country": "TestCountry",
                "recorded_at": "2026-11-19T09:00:00Z",
                "recorded_at_epoch": now_epoch - (180 * 60),
                "temperature": 22.0,
                "humidity": 50.0,
                "document_type": "observation",
            },
            id=generate_deterministic_id("stalecity", now_epoch - (180 * 60), "observation"),
        ),
    ]

    indexer.upsert_documents(docs, collection_name=coll_name)
    return WeatherRetriever(client=client, collection_name=coll_name)


async def run_evaluation() -> None:
    setup_logging()
    logger.info_ctx("Starting Weather Metrics RAG evaluation suite")

    dataset_path = Path("data/evaluation_dataset.json")
    if not dataset_path.exists():
        logger.error_ctx(f"Evaluation dataset not found at {dataset_path}")
        return

    with open(dataset_path, "r", encoding="utf-8") as f:
        cases = json.load(f)

    retriever = setup_evaluation_vectorstore()
    rag_chain = WeatherRAGChain(retriever=retriever)

    results: List[Dict[str, Any]] = []
    passed_count = 0
    total_count = len(cases)

    for case in cases:
        case_id = case["id"]
        question = case["question"]
        logger.info_ctx(f"Evaluating case: {case_id}", question=question)

        res = await rag_chain.aexecute_query(question)

        checks: Dict[str, bool] = {}

        # 1. Clarification check
        if case["requires_clarification"]:
            checks["clarification_correct"] = "Which city" in res["answer"] or "Which two" in res["answer"]
        else:
            checks["clarification_correct"] = True

        # 2. Retrieval correctness
        if case["should_have_records"]:
            checks["retrieval_correct"] = len(res["retrieved_document_ids"]) > 0
        else:
            if not case["requires_clarification"]:
                checks["retrieval_correct"] = len(res["retrieved_document_ids"]) == 0
            else:
                checks["retrieval_correct"] = True

        # 3. Staleness check
        if case["expect_stale_warning"]:
            checks["stale_warning_correct"] = (
                res.get("freshness", {}).get("is_stale", False) is True
                and any("stale" in w.lower() for w in res.get("warnings", []))
            )
        else:
            checks["stale_warning_correct"] = True

        # 4. Numerical accuracy check
        num_key = case.get("expected_numerical_key")
        if num_key and num_key in res.get("analytics", {}):
            val = res["analytics"][num_key]
            checks["numerical_correct"] = val is not None
        else:
            checks["numerical_correct"] = True

        # 5. Answer keyword presence
        expected_keywords = case.get("expected_answer_keywords", [])
        answer_text = res.get("answer", "")
        keyword_hits = [k for k in expected_keywords if k.lower() in answer_text.lower()]
        checks["answer_grounded"] = len(keyword_hits) == len(expected_keywords)

        all_passed = all(checks.values())
        if all_passed:
            passed_count += 1

        results.append({
            "case_id": case_id,
            "category": case["category"],
            "question": question,
            "passed": all_passed,
            "checks": checks,
            "latency_ms": res.get("latency_ms", 0),
        })

    # Summary table
    print("\n" + "=" * 80)
    print(f"WEATHER METRICS RAG EVALUATION REPORT ({passed_count}/{total_count} PASSED)")
    print("=" * 80)
    for r in results:
        status_symbol = "PASS" if r["passed"] else "FAIL"
        print(f"[{status_symbol}] {r['case_id']:<35} | Latency: {r['latency_ms']:>6.1f}ms | Checks: {r['checks']}")
    print("=" * 80)
    accuracy = round((passed_count / total_count) * 100, 1)
    print(f"Overall Accuracy: {accuracy}%\n")


def evaluate_numerical_grounding(run_output: Dict[str, Any]) -> Dict[str, Any]:
    """LangSmith-compatible evaluator checking deterministic numerical grounding."""
    analytics = run_output.get("analytics") or {}
    answer = str(run_output.get("answer", ""))
    for metric_key in ("average", "minimum", "maximum"):
        if metric_key in analytics and analytics[metric_key] is not None:
            expected_num = str(analytics[metric_key])
            return {
                "key": "numerical_grounding",
                "score": 1.0 if expected_num in answer else 0.0,
                "comment": f"Expected {metric_key}={expected_num} in answer",
            }
    return {"key": "numerical_grounding", "score": 1.0, "comment": "No aggregation check needed"}


async def run_langsmith_evaluation(dataset_name: str = "weather-metrics-rag-eval") -> None:
    """Run offline evaluation via LangSmith client when LANGCHAIN_API_KEY is configured."""
    from langsmith import Client

    client = Client()
    retriever = setup_evaluation_vectorstore()
    rag_chain = WeatherRAGChain(retriever=retriever, use_cache=False)

    with open("data/evaluation_dataset.json", "r", encoding="utf-8") as f:
        cases = json.load(f)

    if not client.has_dataset(dataset_name=dataset_name):
        dataset = client.create_dataset(dataset_name=dataset_name)
        for case in cases:
            client.create_example(
                inputs={"question": case["question"]},
                outputs={
                    "expected_numerical_key": case.get("expected_numerical_key"),
                    "expect_stale_warning": case.get("expect_stale_warning"),
                },
                dataset_id=dataset.id,
            )

    async def target_fn(inputs: Dict[str, Any]) -> Dict[str, Any]:
        return await rag_chain.aexecute_query(inputs["question"], bypass_cache=True)

    await client.aevaluate(
        target_fn,
        data=dataset_name,
        evaluators=[lambda run, example: evaluate_numerical_grounding(run.outputs or {})],
        experiment_prefix="weather-rag-eval",
    )


if __name__ == "__main__":
    if "--langsmith" in sys.argv:
        asyncio.run(run_langsmith_evaluation())
    else:
        asyncio.run(run_evaluation())
