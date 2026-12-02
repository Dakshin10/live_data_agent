![Weather Metrics RAG System Banner](assets/banner.svg)


A production-grade, modular Retrieval-Augmented Generation (RAG) meteorological intelligence platform built with **Python 3.12**, **LangChain**, **Qdrant**, **Groq**, **FastAPI**, and **Streamlit**.

The platform ingests live and historical hourly weather metrics from Open-Meteo in strict UTC, indexes them into **Qdrant** using **Hybrid Dense + Sparse BM25 vectors** and **daily rollups**, executes **strictly deterministic numerical calculations in Python** (never delegated to the LLM), and streams grounded, citation-backed responses over Server-Sent Events (SSE) with full **LangSmith** distributed tracing.

---

## Table of Contents

1. [Core Architectural Guarantees](#1-core-architectural-guarantees)
2. [System Architecture](#2-system-architecture)
3. [Technology Stack](#3-technology-stack)
4. [Project Structure](#4-project-structure)
5. [Quickstart and Local Installation](#5-quickstart-and-local-installation)
6. [Configuration Reference](#6-configuration-reference)
7. [Vector Database Setup and Data Ingestion](#7-vector-database-setup-and-data-ingestion)
8. [Running the Application](#8-running-the-application)
9. [REST API Reference](#9-rest-api-reference)
10. [Production RAG Features](#10-production-rag-features)
11. [Automated Testing and RAG Evaluation](#11-automated-testing-and-rag-evaluation)
12. [Docker Deployment](#12-docker-deployment)
13. [Meteorological Variables Reference](#13-meteorological-variables-reference)
14. [Data Transformation Pipeline (Open-Meteo JSON to Qdrant PointStruct)](#14-data-transformation-pipeline-open-meteo-json-to-qdrant-pointstruct)

---

## 1. Core Architectural Guarantees

1. **Deterministic Calculations in Python**: Averages, minimums, maximums, standard deviations, city-to-city deltas, rankings, and anomaly detections (`app/analytics/`) are computed exclusively in Python. The LLM only verbalizes pre-computed, verified metrics and never estimates math.
2. **Forecast vs. Observation Separation**: Open-Meteo responses mix past observations and future forecast hours. During normalization (`app/ingestion/normalizer.py`), records where `recorded_at_epoch > ingested_at_epoch` are explicitly tagged as `document_type="forecast"`, while historical and current readings are tagged as `document_type="observation"`. Latest-reading and historical analytics strictly filter out future forecasts.
3. **20-Minute Staleness Enforcement**: Every retrieved observation set passes through `app/analytics/freshness.py`. If the newest observation is older than 20 minutes, `is_stale=True` is set and an explicit warning with the exact UTC observation timestamp is surfaced in the response.
4. **Idempotent UUIDv5 Point IDs**: Point IDs are deterministically derived via UUIDv5 from `(city, timestamp, document_type)`. Repeated 5-minute ingestion cycles update existing points in-place without vector duplication.
5. **No Custom Pydantic BaseModels for Application Data**: Application records use typed Python dictionaries, vector documents use LangChain `Document`, and pipeline orchestration uses LangChain Runnables and LCEL.

---

## 2. System Architecture

The platform is organized into two decoupled pipelines: a periodic/on-demand **Ingestion & Rollup Pipeline** and a real-time **RAG Query & Analytics Pipeline**.

### A. Ingestion, Normalization, and Rollup Pipeline

```mermaid
flowchart TD
    A[Open-Meteo Geocoding and Forecast APIs] --> B[Async HTTPX Client with Exponential Backoff]
    B --> C[Raw JSON Snapshot to data/raw]
    B --> D[Deterministic Normalizer in UTC]
    D -->|recorded_at <= ingested_at| E1[Observation Records]
    D -->|recorded_at > ingested_at| E2[Forecast Records]
    E1 & E2 --> F1[Hourly LangChain Document Builder with UUIDv5]
    E1 --> F2[Daily Rollup Aggregator avg, min, max, rain sum]
    F1 --> G1[Dense BGE-small + Sparse BM25 Embeddings]
    F2 --> G2[Dense BGE-small + Sparse BM25 Embeddings]
    G1 --> H1[Qdrant: weather_observations]
    G2 --> H2[Qdrant: weather_hourly_rollups]
    H1 & H2 --> I[Invalidate Bounded TTL Query Cache]
```

### B. RAG Query, Hybrid Retrieval, and SSE Streaming Pipeline

```mermaid
flowchart TD
    U[User Query + Conversation ID] --> C0[Bounded TTL Cache Check]
    C0 -->|Cache Hit| OUT[Return Cached Grounded Response]
    C0 -->|Cache Miss| M[LangChain Session History Lookup]
    M --> Q[Query Understanding Chain Groq / LCEL with Retry]
    Q -->|Clarification Needed| CL[Return Clarification Prompt]
    Q -->|City, Metric, Intent, Time Window| R[Query Router]
    R -->|Latest Observation| D1[Payload Filter observation + Sort recorded_at_epoch DESC]
    R -->|Short Window <= 7d| D2[Qdrant Hybrid Search Dense + Sparse RRF on weather_observations]
    R -->|Long Window > 7d| D3[Qdrant Hybrid Search on weather_hourly_rollups]
    R -->|Multi-City Comparison| D4[Partitioned Multi-City Retrieval]
    D1 & D2 & D3 & D4 --> RR[Optional Temporal Recency Reranker]
    RR --> F[Freshness and Window Coverage Validator]
    RR --> P[Deterministic Python Analytics Engine]
    F & P --> G[Grounded Answer Generation Chain with Fallback]
    G --> SSE[Single-Request SSE Token + Metadata Stream]
    SSE --> LS[LangSmith Trace + Session History Append]
```

---

## 3. Technology Stack

| Layer | Technology | Implementation Details |
|---|---|---|
| Language and Runtime | Python 3.12 | Managed with `uv` package manager and `uv.lock` |
| RAG Orchestration | LangChain (`langchain`, `langchain-core`, `langchain-community`) | LCEL chains, `RunnableLambda`, `.with_retry()`, `.with_fallbacks()`, `BaseChatMessageHistory` |
| Vector Store | Qdrant (`langchain-qdrant`, `qdrant-client`) | `RetrievalMode.HYBRID`, Reciprocal Rank Fusion (RRF), HNSW (`m=16`, `ef_construct=100`), INT8 scalar quantization, Docker + local disk fallback |
| Dense Embeddings | Hugging Face (`sentence-transformers`, `langchain-huggingface`) | `BAAI/bge-small-en-v1.5` (384-dimensional normalized Cosine vectors) |
| Sparse Embeddings | Custom BM25 (`app/embeddings/sparse_embeddings.py`) | Deterministic `WeatherSparseEmbeddings(SparseEmbeddings)` for meteorological term weighting without external sparse model downloads |
| LLM Provider | Groq (`langchain-groq`) | `openai/gpt-oss-120b` (configurable via `GROQ_MODEL`) with deterministic offline fallback |
| Data Provider | Open-Meteo | Geocoding, Forecast, and Archive APIs queried strictly in UTC |
| Web Backend | FastAPI + Uvicorn | Async REST API with plain-text and Server-Sent Events (`text/event-stream`) streaming |
| Frontend UI | Streamlit | Single-request SSE streaming chat client with analytics telemetry, freshness badges, and multi-turn session tracking |
| Observability | LangSmith + Structured Logging | `@traceable` pipeline spans, stage latency tracking, credential redaction |
| Testing and Eval | Pytest + Custom Eval Harness | 74 automated tests across 12 test files + 10-case RAG evaluation suite |

---

## 4. Project Structure

```text
live_data_agent/
├── assets/
│   └── banner.svg                      # Flat, non-gradient project banner SVG
├── app/
│   ├── __init__.py
│   ├── main.py                         # FastAPI entrypoint, lifespan, Qdrant init, 5-min ingestion loop
│   ├── config.py                       # Immutable Settings dataclass loaded from environment/.env
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py                   # All 10 REST and SSE API endpoints
│   ├── analytics/
│   │   ├── __init__.py
│   │   ├── aggregations.py             # Deterministic mean, min, max, sum, std dev, summary stats
│   │   ├── comparisons.py              # Multi-city deltas, rankings, anomaly z-score detection
│   │   └── freshness.py                # 20-minute staleness validation and window coverage checks
│   ├── chains/
│   │   ├── __init__.py
│   │   ├── answer_generation.py        # Grounded LLM synthesis with retry and deterministic fallback
│   │   ├── cache.py                    # Thread-safe BoundedTTLCache with versioned write invalidation
│   │   ├── memory.py                   # Session-scoped LangChain BaseChatMessageHistory store
│   │   ├── query_understanding.py      # LCEL intent, city, metric, and time-window extractor
│   │   └── rag_chain.py                # Master @traceable RAG orchestrator (sync, async, SSE events)
│   ├── clients/
│   │   ├── __init__.py
│   │   └── open_meteo.py               # Async HTTPX client with backoff, retries, and rate-limit handling
│   ├── embeddings/
│   │   ├── __init__.py
│   │   ├── embedding_model.py          # BAAI/bge-small-en-v1.5 loader and vector dimension resolver
│   │   └── sparse_embeddings.py        # Deterministic BM25-style SparseEmbeddings for Qdrant hybrid search
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── document_builder.py         # Hourly Document factory + daily rollup aggregator (UUIDv5 IDs)
│   │   ├── normalizer.py               # Meteorological bounds validation, UTC epoch, forecast tagging
│   │   └── pipeline.py                 # End-to-end fetch, snapshot, normalize, build, and index pipeline
│   ├── observability/
│   │   ├── __init__.py
│   │   ├── logging.py                  # JSON/structured logger with secret redaction
│   │   └── telemetry.py                # Stage latency tracker and LangSmith configuration verifier
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── filters.py                  # Qdrant payload filters (city, time range, document_type, multi-city)
│   │   ├── query_router.py             # Intent-based collection and retrieval strategy router
│   │   ├── reranker.py                 # Temporal recency and relevance reranker
│   │   └── retriever.py                # WeatherQdrantVectorStore hybrid retriever, RRF, paginated scroll, facet
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── response.py                 # Standardized dictionary response builders
│   ├── services/
│   │   ├── __init__.py
│   │   └── weather_service.py          # Business service layer decoupling FastAPI routes from RAG logic
│   ├── static/
│   │   └── index.html                  # Static landing asset
│   └── vectorstore/
│       ├── __init__.py
│       ├── collection_manager.py       # Qdrant collection creation, HNSW/INT8 tuning, 13+ payload indexes
│       ├── indexer.py                  # Dual dense + sparse batch upserter with cache invalidation
│       └── qdrant_client.py            # Sync/Async Qdrant clients with transparent local disk fallback
├── data/
│   ├── evaluation_dataset.json         # 10-case RAG evaluation suite with ground truth and edge cases
│   └── raw/                            # Timestamped raw Open-Meteo JSON snapshots
├── scripts/
│   ├── evaluate_rag.py                 # Automated RAG evaluation runner (with optional --langsmith)
│   ├── ingest_weather.py               # CLI ingestion script for target cities
│   ├── initialize_qdrant.py            # CLI Qdrant collection and index initializer
│   └── schedule_ingestion.py           # Standalone periodic ingestion scheduler
├── tests/
│   ├── test_analytics.py               # Aggregations, city comparisons, rankings, anomaly detection
│   ├── test_api_client.py              # Open-Meteo client timeouts, retries, HTTP 429/500 handling
│   ├── test_api_endpoints.py           # REST API endpoints, validation, SSE streaming, LangSmith status
│   ├── test_documents.py               # LangChain Document construction and UUIDv5 determinism
│   ├── test_embeddings.py              # Dense embedding dimensions and idempotent upserts
│   ├── test_evaluation.py              # Evaluation dataset schema and runner verification
│   ├── test_freshness.py               # 20-minute staleness rule and coverage boundary checks
│   ├── test_normalizer.py              # Meteorological bounds validation and UTC parsing
│   ├── test_production_upgrades.py     # Hybrid search, forecast/observation split, rollups, memory, cache, SSE
│   ├── test_query_understanding.py     # Parameter extraction, week/ISO date parsing, clarifications
│   ├── test_rag_chain.py               # End-to-end RAG execution and fallback handling
│   └── test_retrieval.py               # Filters, routing, paginated scroll, latest observation lookup
├── .env.example                        # Environment configuration template
├── .gitignore
├── Dockerfile                          # Production container image
├── docker-compose.yml                  # Multi-container orchestration (Qdrant + FastAPI)
├── pyproject.toml                      # Project metadata, dependencies, pytest configuration
├── streamlit_app.py                    # Interactive Streamlit chat and telemetry dashboard
└── uv.lock                             # Locked dependency graph
```

---

## 5. Quickstart and Local Installation

### Prerequisites

- **Python 3.12+**
- **uv** package manager ([Astral uv documentation](https://docs.astral.sh/uv/getting-started/installation/))
- **Docker & Docker Compose** (optional; required only if running Qdrant as a standalone container rather than embedded local disk mode)

### Step 1: Clone and Install Dependencies

```bash
git clone https://github.com/Dakshin10/live_data_agent.git
cd live_data_agent
uv sync
```

### Step 2: Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` to add your `GROQ_API_KEY` and, if observability is desired, your `LANGCHAIN_API_KEY`. Note that the system includes deterministic fallbacks for offline testing when `GROQ_API_KEY` is omitted.

---

## 6. Configuration Reference

All settings are loaded via `app/config.py` (`Settings` dataclass):

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | `None` | Groq API key for query understanding and answer generation |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq chat model identifier |
| `EMBEDDING_MODEL_NAME` | `BAAI/bge-small-en-v1.5` | Hugging Face sentence-transformer model for dense vectors |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant server URL; falls back to `./qdrant_storage/` if unreachable |
| `QDRANT_API_KEY` | `None` | Optional Qdrant Cloud API key |
| `QDRANT_COLLECTION_OBSERVATIONS` | `weather_observations` | Primary collection for hourly observation and forecast documents |
| `QDRANT_COLLECTION_HOURLY` | `weather_hourly_rollups` | Collection for daily aggregated weather rollups |
| `QDRANT_COLLECTION_CHAT_HISTORY` | `weather_chat_history` | Reserved collection name for vector-backed chat history |
| `QDRANT_COLLECTION_SEMANTIC_CACHE` | `weather_semantic_cache` | Reserved collection name for semantic cache |
| `QDRANT_ENABLE_QUANTIZATION` | `true` | Enables Qdrant INT8 scalar quantization (`always_ram=True`) |
| `OPEN_METEO_TIMEOUT_SECONDS` | `10.0` | HTTPX request timeout for Open-Meteo |
| `OPEN_METEO_MAX_RETRIES` | `3` | Retry count with exponential backoff |
| `PERIODIC_INGEST_ENABLED` | `true` | Runs background ingestion inside FastAPI lifespan |
| `PERIODIC_INGEST_INTERVAL_MINUTES` | `5` | Interval in minutes between background refreshes |
| `PERIODIC_INGEST_CITIES` | `Chennai,Coimbatore,Mumbai,Delhi,Bengaluru,Hyderabad,Kolkata` | Comma-separated cities refreshed automatically |
| `LANGCHAIN_TRACING_V2` | `false` | Set `true` (or `LANGSMITH_TRACING=true`) to enable LangSmith tracing |
| `LANGCHAIN_API_KEY` | `None` | LangSmith API key (`LANGSMITH_API_KEY` also accepted) |
| `LANGCHAIN_PROJECT` | `None` | LangSmith project name |
| `LANGSMITH_AGENT_ID` | `live-data-agent-weather` | Agent identifier tag for LangSmith telemetry |
| `LANGSMITH_AGENT_ENVIRONMENT` | `local` | Environment label (`local`, `staging`, `production`) |
| `APP_HOST` / `APP_PORT` | `0.0.0.0` / `8000` | FastAPI server bind host and port |

---

## 7. Vector Database Setup and Data Ingestion

### Option A: Qdrant via Docker (Recommended for Concurrent Access)

```bash
docker compose up -d qdrant
```

### Option B: Embedded Local Disk Mode

If Qdrant is not listening at `QDRANT_URL`, `app/vectorstore/qdrant_client.py` automatically falls back to embedded local disk storage at `./qdrant_storage/`. Note that embedded local storage supports single-process access only; stop background servers before running standalone CLI scripts against `./qdrant_storage/`.

### Initialize Collections and Indexes

```bash
uv run python scripts/initialize_qdrant.py
```

This creates `weather_observations` and `weather_hourly_rollups` with:
- Named dense vector (`384` dims, Cosine distance, HNSW `m=16`, `ef_construct=100`, optional INT8 quantization)
- Named sparse vector (`langchain-sparse` with IDF modifier for BM25 hybrid search)
- Payload indexes on `city`, `recorded_at_epoch`, `document_type`, `temperature`, `humidity`, `rainfall`, `wind_speed`, and related fields

### Ingest Weather Observations and Daily Rollups

```bash
uv run python scripts/ingest_weather.py --cities Chennai Coimbatore Bengaluru Mumbai Delhi Hyderabad Kolkata --past-days 2 --forecast-days 1
```

When FastAPI starts with `PERIODIC_INGEST_ENABLED=true`, the application automatically ingests all configured cities immediately on startup and repeats every 5 minutes.

---

## 8. Running the Application

### 1. Start the FastAPI Backend

```bash
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive API documentation:
- **Swagger UI**: `http://127.0.0.1:8000/docs`
- **ReDoc**: `http://127.0.0.1:8000/redoc`

### 2. Start the Streamlit Chat UI

In a separate terminal:

```bash
uv run streamlit run streamlit_app.py --server.port 8501 --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501` in your browser. The UI streams tokens and final provenance metadata in a single Server-Sent Events request (`POST /rag/query/stream?format=sse`), preserving multi-turn `conversation_id` context across turns.

---

## 9. REST API Reference

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Service health check and current UTC timestamp |
| `GET` | `/weather/current?city=...` | Latest non-forecast weather observation and freshness status |
| `GET` | `/weather/history?city=...&hours=24` | Chronological hourly observations (`1` to `168` hours) |
| `POST` | `/rag/query` | Full synchronous RAG query returning answer, analytics, freshness, and citations |
| `POST` | `/rag/query/stream` | Token streaming (`text/plain` default, or `event: token` / `event: metadata` SSE with `?format=sse`) |
| `GET` | `/observability/langsmith` | Active LangSmith tracing configuration and status |
| `POST` | `/ingest/{city}?past_days=2&forecast_days=1` | On-demand ingestion for a city into Qdrant (`weather_observations` + `weather_hourly_rollups`) |
| `GET` | `/cities` | Lists all indexed cities via Qdrant `facet()` |
| `POST` | `/analytics/compare` | Deterministic multi-city comparison for a metric and hour window |
| `POST` | `/analytics/ranking` | Deterministic ranking of cities by `max`, `min`, or `avg` |

### Example: RAG Query (`POST /rag/query`)

Request:
```json
{
  "question": "What was the average temperature in Chennai over the last 6 hours?",
  "conversation_id": "session-123"
}
```

Response:
```json
{
  "answer": "The average temperature in Chennai over the last 6 hours was 32.17°C based on 6 observations recorded between 2026-11-25T03:00:00Z and 2026-11-25T09:00:00Z.",
  "city": "Chennai",
  "metric": "temperature",
  "intent": "average",
  "source_timestamps": [
    "2026-11-25T04:00:00Z",
    "2026-11-25T05:00:00Z",
    "2026-11-25T06:00:00Z",
    "2026-11-25T07:00:00Z",
    "2026-11-25T08:00:00Z",
    "2026-11-25T09:00:00Z"
  ],
  "retrieved_document_ids": ["c4436579-d39b-52c6-9975-dcf42f7c2295"],
  "analytics": {
    "metric": "temperature",
    "unit": "°C",
    "average": 32.17,
    "observation_count": 6,
    "valid_count": 6,
    "missing_count": 0,
    "start_time": "2026-11-25T04:00:00Z",
    "end_time": "2026-11-25T09:00:00Z"
  },
  "freshness": {
    "has_data": true,
    "is_stale": false,
    "age_minutes": 5.0
  },
  "warnings": [],
  "latency_ms": 34.2
}
```

### Example: Single-Request SSE Stream (`POST /rag/query/stream?format=sse`)

Streams `event: token` payloads containing incremental text chunks followed by a single `event: metadata` payload carrying `analytics`, `freshness`, `source_timestamps`, `retrieved_document_ids`, `warnings`, and `latency_ms`, eliminating duplicate pipeline execution.

---

## 10. Production RAG Features

### Hybrid Dense + Sparse Retrieval and Reciprocal Rank Fusion
- `WeatherQdrantVectorStore` (`app/retrieval/retriever.py`) subclasses `langchain_qdrant.QdrantVectorStore` using `RetrievalMode.HYBRID` to combine `BAAI/bge-small-en-v1.5` dense semantic similarity with `WeatherSparseEmbeddings` BM25-style keyword weights.
- Multi-signal candidates are merged using `reciprocal_rank_fusion()` (`k=60`).
- Historical queries use paginated `_scroll_all()` loops to prevent silent truncation beyond Qdrant's default scroll page size, while `/cities` uses Qdrant's native `facet()` API.

### Multi-Turn LangChain Conversation Memory
- `app/chains/memory.py` manages session-scoped `InMemoryChatMessageHistory` (`BaseChatMessageHistory`) keyed by `conversation_id`, enabling follow-up questions (for example, `"What about yesterday?"` or `"Compare it with Mumbai"`) to inherit city and metric context automatically.

### Bounded TTL Query Cache with Write Invalidation
- `app/chains/cache.py` implements a thread-safe `BoundedTTLCache(maxsize=512, ttl_seconds=300)` keyed by `(cache_version, collection_name, conversation_id, normalized_query)`.
- Every upsert in `app/vectorstore/indexer.py` increments the cache version, ensuring fresh Open-Meteo ingestions immediately invalidate stale cached answers.

### Resilience and LangSmith Observability
- Query understanding and answer generation chains use `.with_retry(stop_after_attempt=2)` and `.with_fallbacks([fallback_runnable])`.
- `WeatherRAGPipeline` is decorated with `@traceable` and exposes named `RunnableLambda` spans (`QueryUnderstanding`, `DeterministicPythonAnalytics`, `FreshnessValidation`, `GroundedAnswerGeneration`) to LangSmith.

---

## 11. Automated Testing and RAG Evaluation

### Run the Full Test Suite

```bash
uv run pytest tests/ -v
```

All **74 tests** across 12 modules verify:
- Open-Meteo HTTPX retries, backoff, and error mapping (`test_api_client.py`)
- Meteorological bounds validation and forecast vs. observation separation (`test_normalizer.py`)
- UUIDv5 document construction and daily rollup aggregation (`test_documents.py`)
- Dense/sparse embedding generation and idempotent Qdrant upserts (`test_embeddings.py`)
- Hybrid retrieval, RRF, paginated scroll, and query routing (`test_retrieval.py`)
- Query understanding, relative weeks, ISO dates, and clarifications (`test_query_understanding.py`)
- Deterministic aggregations, comparisons, rankings, and anomaly z-scores (`test_analytics.py`)
- 20-minute staleness alerts and window coverage (`test_freshness.py`)
- End-to-end RAG execution and fallback parity (`test_rag_chain.py`)
- FastAPI REST routes, SSE format, and LangSmith status (`test_api_endpoints.py`)
- Hybrid search, rollups, memory, TTL cache invalidation, and SSE integration (`test_production_upgrades.py`)
- Evaluation dataset integrity (`test_evaluation.py`)

### Run the RAG Evaluation Harness

```bash
uv run python scripts/evaluate_rag.py
```

Optional LangSmith experiment upload:

```bash
uv run python scripts/evaluate_rag.py --langsmith
```

Evaluates 10 end-to-end benchmark cases (`data/evaluation_dataset.json`) across context retrieval, numerical grounding, timestamp provenance, stale-data warnings, clarification triggers, and edge cases (`10/10 PASSED`, `100.0% Overall Accuracy`).

---

## 12. Docker Deployment

Run both Qdrant and the FastAPI application with Docker Compose:

```bash
docker compose up --build -d
```

Operational commands:

```bash
# Inspect service status
docker compose ps

# Follow container logs
docker compose logs -f

# Stop and remove containers
docker compose down
```

---

## 13. Meteorological Variables Reference

| Open-Meteo Field | Normalized Key | Unit | Notes |
|---|---|---|---|
| `temperature_2m` | `temperature` | `deg C` | Air temperature at 2 meters above ground |
| `relative_humidity_2m` | `humidity` | `%` | Relative humidity (`0` to `100`) |
| `precipitation` / `rain` | `rainfall` | `mm` | Hourly liquid precipitation |
| `wind_speed_10m` | `wind_speed` | `km/h` | Wind speed at 10 meters |
| `wind_direction_10m` | `wind_direction` | `deg` | Meteorological wind direction (`0` to `360`) |
| `pressure_msl` | `pressure` | `hPa` | Mean sea level atmospheric pressure |
| `cloud_cover` | `cloud_cover` | `%` | Total cloud cover (`0` to `100`) |
| `weather_code` | `weather_condition` | `WMO` | Mapped to standard meteorological descriptions |

---

## 14. Data Transformation Pipeline (Open-Meteo JSON to Qdrant PointStruct)

Below is the exact data shape at each stage, from the **raw Open-Meteo JSON** to the **Qdrant `PointStruct`** passed to `client.upsert()`:

### Stage 1: Raw Open-Meteo JSON (`app/clients/open_meteo.py`)
Open-Meteo returns column-oriented parallel arrays under `hourly` plus a single live object under `current`:

```json
{
  "latitude": 13.110721,
  "longitude": 80.2459,
  "timezone": "GMT",
  "current": {
    "time": "2026-12-02T11:45",
    "temperature_2m": 28.3,
    "relative_humidity_2m": 74,
    "precipitation": 0.0,
    "rain": 0.0,
    "wind_speed_10m": 16.2,
    "wind_direction_10m": 95,
    "weather_code": 2,
    "cloud_cover": 35,
    "pressure_msl": 1011.8
  },
  "hourly": {
    "time": ["2026-12-02T10:00", "2026-12-02T11:00", "2026-12-02T12:00"],
    "temperature_2m": [27.5, 28.0, 29.1],
    "relative_humidity_2m": [78, 76, 70]
  }
}
```

### Stage 2: Normalized Flat Record (`app/ingestion/normalizer.py`)
`normalize_weather_response()` unpacks each hourly index + `current` into row-oriented dictionaries:
- Parses `time` -> UTC ISO string + Unix `recorded_at_epoch`
- Validates bounds (`METRIC_BOUNDS`) and preserves missing values as `None`
- Maps `weather_code` (`2`) -> `weather_description` (`"Partly cloudy"`)
- Tags `document_type`: `"observation"` if `recorded_at_epoch <= ingested_at_epoch`, else `"forecast"`

```json
{
  "city": "Chennai",
  "city_key": "chennai",
  "country": "India",
  "latitude": 13.08784,
  "longitude": 80.27847,
  "elevation": 14.0,
  "timezone": "Asia/Kolkata",
  "recorded_at": "2026-12-02T11:45:00Z",
  "recorded_at_epoch": 1796211900,
  "ingested_at": "2026-12-02T11:47:12Z",
  "ingested_at_epoch": 1796212032,
  "temperature": 28.3,
  "humidity": 74.0,
  "precipitation": 0.0,
  "rainfall": 0.0,
  "wind_speed": 16.2,
  "wind_direction": 95.0,
  "weather_code": 2,
  "weather_description": "Partly cloudy",
  "cloud_cover": 35.0,
  "pressure": 1011.8,
  "source": "Open-Meteo",
  "source_type": "numerical_weather_prediction",
  "document_type": "observation"
}
```

### Stage 3: LangChain `Document` (`app/ingestion/document_builder.py`)
`build_document_from_record()` generates:
- **`id`**: Deterministic `UUIDv5` from `"weather:chennai:1796211900:observation"`
- **`page_content`**: Natural-language prose (used for embedding)
- **`metadata`**: Structured dict (used for Qdrant filters & Python math)

```python
Document(
    id="d4c8e2a1-...",  # UUIDv5(city_key, recorded_at_epoch, document_type)
    page_content=(
        "Weather conditions in Chennai, India at 2026-12-02T11:45:00Z. "
        "Condition: Partly cloudy. Temperature: 28.3°C. Relative humidity: 74.0%. "
        "Rainfall: 0.0 mm. Wind speed: 16.2 km/h from 95.0° (E). "
        "Cloud cover: 35.0%. Atmospheric pressure: 1011.8 hPa. "
        "Source: Open-Meteo (numerical_weather_prediction)."
    ),
    metadata={
        "id": "d4c8e2a1-...",
        "city": "Chennai",
        "city_key": "chennai",
        "recorded_at": "2026-12-02T11:45:00Z",
        "recorded_at_epoch": 1796211900,
        "temperature": 28.3,
        "humidity": 74.0,
        "document_type": "observation",
        # ...all other fields
    },
)
```

*(In parallel, `build_rollup_documents()` aggregates all `"observation"` records for the same city+date into a daily `hourly_rollup` `Document` for the `weather_hourly_rollups` collection.)*

### Stage 4: Final Qdrant `PointStruct` Passed to `client.upsert()` (`app/vectorstore/indexer.py`)
`QdrantWeatherIndexer.upsert_documents()` embeds `page_content` with both **BGE dense** (`384` floats) and **BM25 sparse** (`indices` + `values`), and builds the exact Qdrant point:

```json
{
  "id": "d4c8e2a1-...",
  "vector": {
    "": [0.0184, -0.0421, 0.0732, "... (384 normalized floats from bge-small-en-v1.5)"],
    "langchain-sparse": {
      "indices": [142819, 398210, 812044, "... (blake2b hashed unigrams/bigrams)"],
      "values": [1.0, 1.3846, 1.0, "... (BM25 term-saturation weights)"]
    }
  },
  "payload": {
    "id": "d4c8e2a1-...",
    "city": "Chennai",
    "city_key": "chennai",
    "country": "India",
    "recorded_at": "2026-12-02T11:45:00Z",
    "recorded_at_epoch": 1796211900,
    "ingested_at": "2026-12-02T11:47:12Z",
    "ingested_at_epoch": 1796212032,
    "temperature": 28.3,
    "humidity": 74.0,
    "precipitation": 0.0,
    "rainfall": 0.0,
    "wind_speed": 16.2,
    "wind_direction": 95.0,
    "weather_code": 2,
    "weather_description": "Partly cloudy",
    "cloud_cover": 35.0,
    "pressure": 1011.8,
    "source": "Open-Meteo",
    "source_type": "numerical_weather_prediction",
    "document_type": "observation",
    "page_content": "Weather conditions in Chennai, India at 2026-12-02T11:45:00Z. ...",
    "metadata": {
      "id": "d4c8e2a1-...",
      "city": "Chennai",
      "city_key": "chennai",
      "temperature": 28.3
    }
  }
}
```

#### Why `payload` has both flat keys AND `"metadata"`
- **Top-level flat keys** (`city_key`, `recorded_at_epoch`, `document_type`, `temperature`, etc.) are indexed by Qdrant's payload indexes for fast filtering and sorting (`get_latest_reading`, `get_historical_readings`).
- **`page_content` + nested `"metadata"`** make the exact same point natively readable by LangChain's `QdrantVectorStore` during hybrid search (`semantic_search`).