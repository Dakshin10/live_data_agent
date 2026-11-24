# Weather Metrics RAG System

A production-grade, modular Retrieval-Augmented Generation (RAG) weather intelligence platform built with **Python 3.12**, **LangChain**, **Qdrant**, and **Groq**. 

The system retrieves structured meteorological observations from Open-Meteo, performs **strictly deterministic numerical calculations in Python** (never delegated to the LLM), and generates factual, grounded answers using an LLM while enforcing strict temporal provenance and a **20-minute data staleness rule**.

---

## 1. System Architecture

The platform is split into two decoupled pipelines:

### A. Data Ingestion Pipeline
```mermaid
flowchart TD
    A[Open-Meteo API] --> B[Async HTTPX Client with Backoff]
    B --> C[City Geocoding API]
    C --> D[Hourly Weather Retrieval in UTC]
    D --> E[Raw Response JSON Snapshot]
    D --> F[Deterministic Normalization & Bounds Validation]
    F --> G[LangChain Document Builder with UUIDv5 Deterministic IDs]
    G --> H[HuggingFace BAAI/bge-small-en-v1.5 Embeddings]
    H --> I[Qdrant Vector Database with Payload Indexes]
```

### B. RAG Query & Analytics Pipeline
```mermaid
flowchart TD
    U[User Query + Chat History] --> Q[Query Understanding Groq / LCEL]
    Q -->|Extract City, Metric, Intent, Time Window| R[Query Router]
    R -->|Latest Reading| D1[Qdrant Payload Sort on recorded_at_epoch]
    R -->|Semantic Search| D2[Cosine Vector Similarity Search]
    R -->|Historical / Aggregation| D3[Timestamp Range Filtering]
    R -->|Multi-City Comparison| D4[Partitioned Multi-City Query]
    D1 & D2 & D3 & D4 --> F[Freshness & Coverage Validation 20-min rule]
    D1 & D2 & D3 & D4 --> P[Deterministic Python Analytics Engine]
    P --> C[Context & Grounding Assembly]
    F --> C
    C --> G[Groq Grounded Answer Generation Chain]
    G --> A[FastAPI Response with Source Timestamps & Analytics]
```

---

## 2. Technology Stack & Key Architectural Decisions

| Layer | Component | Specification |
|---|---|---|
| Language | Python 3.12 | Managed with `uv` package manager |
| RAG Framework | LangChain | `langchain`, `langchain-core`, `langchain-community`, `langchain-groq`, `langchain-huggingface` |
| Vector Database | Qdrant | Local Docker (`http://localhost:6333`) with persistent storage and transparent local disk fallback |
| Embeddings | Hugging Face | `BAAI/bge-small-en-v1.5` (384 dimensions, normalized embeddings) |
| LLM Provider | Groq | `openai/gpt-oss-120b` (configurable via `GROQ_MODEL`) |
| Data Source | Open-Meteo | Hourly weather variables strictly formatted in UTC |
| Web Backend | FastAPI + Uvicorn | Production asynchronous REST API |
| Testing & Eval | Pytest + RAGAS | 65 automated tests + 10-case evaluation harness |
| Observability | LangSmith + Structured Logs | Granular stage latencies, trace IDs, secret redaction |

### Core Architectural Principles
1. **Deterministic Calculations in Python**: Averaging, minimum, maximum, statistical distributions, percentage differences, and anomaly detections are executed strictly in Python. The LLM is never permitted to perform numerical estimations or hallucinate math.
2. **No Custom Pydantic BaseModels for Application Data**: Per project design constraints, normalized weather records use Python dictionaries, document representations use LangChain `Document`, and composition uses LangChain Runnables and LCEL.
3. **Idempotent Ingestion**: Point IDs are generated using deterministic UUIDv5 strings based on `(city, timestamp, document_type)`. Re-ingesting data updates existing points in-place without vector duplication.
4. **Data Freshness Enforcement**: If the most recent observation for a city is older than **20 minutes**, it is marked as `is_stale = True`, and an explicit warning with the last observation timestamp is surfaced in the answer.

---

## 3. Project Structure

```text
weather-metrics-rag/
│
├── app/
│   ├── __init__.py
│   ├── main.py                     # FastAPI application entrypoint & lifecycle
│   ├── config.py                   # Environment settings loader
│   │
│   ├── clients/
│   │   ├── __init__.py
│   │   └── open_meteo.py           # Async HTTPX client for Geocoding & Weather APIs
│   │
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── normalizer.py           # Meteorological bounds validation & UTC normalization
│   │   ├── document_builder.py     # LangChain Document factory with UUIDv5 IDs
│   │   └── pipeline.py             # End-to-end ingestion pipeline
│   │
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── embedding_model.py      # BAAI/bge-small-en-v1.5 provider & dimension resolver
│   │
│   ├── vectorstore/
│   │   ├── __init__.py
│   │   ├── qdrant_client.py        # Qdrant client with Docker URL & local fallback
│   │   ├── collection_manager.py   # Collection creation, cosine distance, payload indexes
│   │   └── indexer.py              # Batch document embedder & upsert handler
│   │
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── filters.py              # Qdrant metadata filters (city, time range, multi-city)
│   │   ├── retriever.py            # Hybrid retriever (latest, historical, semantic)
│   │   ├── query_router.py         # Routes query intents to optimal retrieval strategy
│   │   └── reranker.py             # Optional temporal recency & semantic reranker
│   │
│   ├── chains/
│   │   ├── __init__.py
│   │   ├── query_understanding.py  # Groq LCEL query understanding & parameter extraction
│   │   ├── answer_generation.py    # Grounded answer generation chain with strict rules
│   │   └── rag_chain.py            # Master RAG orchestrator
│   │
│   ├── analytics/
│   │   ├── __init__.py
│   │   ├── aggregations.py         # calculate_average, minimum, maximum, statistics
│   │   ├── comparisons.py          # compare_cities, rank_cities, detect_anomalies
│   │   └── freshness.py            # 20-min staleness check & time window coverage
│   │
│   ├── services/
│   │   ├── __init__.py
│   │   └── weather_service.py      # Business service layer decoupling API from RAG logic
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py               # REST API endpoints
│   │
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── response.py             # Standardized dictionary response formatters
│   │
│   └── observability/
│       ├── __init__.py
│       ├── logging.py              # Structured logging with credential redaction
│       └── telemetry.py            # Stage latency tracker & LangSmith integration
│
├── data/
│   ├── raw/                        # Snapshots of raw API payloads (.gitkeep)
│   └── evaluation_dataset.json     # 10-case evaluation dataset with edge cases
│
├── scripts/
│   ├── ingest_weather.py           # CLI ingestion script
│   ├── initialize_qdrant.py        # CLI Qdrant collection initialization script
│   └── evaluate_rag.py             # Automated RAG evaluation runner
│
├── tests/
│   ├── test_api_client.py          # Tests for Open-Meteo client, timeouts, and retries
│   ├── test_normalizer.py          # Tests for data validation and UTC parsing
│   ├── test_documents.py           # Tests for LangChain documents and UUIDv5
│   ├── test_embeddings.py          # Tests for BGE embeddings and Qdrant indexing
│   ├── test_retrieval.py           # Tests for hybrid retrieval, filters, and router
│   ├── test_query_understanding.py # Tests for Groq parameter extraction & clarification
│   ├── test_analytics.py           # Tests for deterministic math, comparisons, and anomalies
│   ├── test_freshness.py           # Tests for staleness warnings and coverage bounds
│   ├── test_rag_chain.py           # Tests for end-to-end RAG orchestrator
│   ├── test_api_endpoints.py       # Tests for all 8 FastAPI endpoints
│   └── test_evaluation.py          # Tests for evaluation testbed ground truth
│
├── .env.example                    # Environment variable configuration template
├── .gitignore
├── Dockerfile                      # Production container image
├── docker-compose.yml              # Multi-container orchestration (Qdrant + API)
├── pyproject.toml                  # uv project definition and dependencies
└── uv.lock
```

---

## 4. Quickstart & Local Installation

### Prerequisites
- Python 3.12+
- `uv` installed ([Install uv](https://docs.astral.sh/uv/getting-started/installation/))
- Docker & Docker Compose (optional, for running local Qdrant in container)

### Step 1: Clone and Sync Dependencies
```bash
git clone https://github.com/Dakshin10/live_data_agent.git
cd live_data_agent

# Install all dependencies with uv
uv sync
```

### Step 2: Configure Environment
Copy `.env.example` to `.env` and set your credentials:
```bash
cp .env.example .env
```
Key variables:
- `GROQ_API_KEY`: Your Groq API key (optional for offline testing; deterministic fallback included).
- `GROQ_MODEL`: Model name (default `openai/gpt-oss-120b`).
- `QDRANT_URL`: `http://localhost:6333` (defaults to embedded local disk fallback if offline).
- `LANGCHAIN_TRACING_V2`: Set to `true` to enable LangSmith tracing.
- `LANGCHAIN_API_KEY`: Your LangSmith API key.

---

## 5. Vector Database Setup & Ingestion

### Option A: Using Docker for Qdrant
```bash
docker compose up -d qdrant
```

### Option B: Local Embedded Mode
If Docker is not running, the application automatically initializes embedded local disk storage at `./qdrant_storage/`.

### Initialize Collections & Indexes
```bash
uv run python scripts/initialize_qdrant.py
```

### Ingest Weather Observations
Ingest observations for default cities (Chennai, Coimbatore, Bengaluru, Mumbai, Delhi, Hyderabad, Kolkata):
```bash
uv run python scripts/ingest_weather.py --cities Chennai Coimbatore Bengaluru Mumbai --past-days 2 --forecast-days 1
```

---

## 6. Running the Application

### Start the FastAPI Server
```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive API documentation will be available at:
- **Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## 7. REST API Endpoints

### 1. `GET /health`
Returns service health and UTC timestamp.
```bash
curl http://localhost:8000/health
```

### 2. `GET /weather/current?city=Chennai`
Retrieves the latest weather reading for a city.
```json
{
  "city": "Chennai",
  "has_data": true,
  "reading": {
    "temperature": 32.5,
    "humidity": 68.0,
    "rainfall": 0.0,
    "wind_speed": 12.0,
    "wind_direction": 85.0,
    "weather_condition": "Partly cloudy",
    "recorded_at": "2026-11-19T12:00:00Z"
  },
  "freshness": {
    "is_stale": false,
    "age_minutes": 5.2
  },
  "warnings": []
}
```

### 3. `GET /weather/history?city=Chennai&hours=24`
Retrieves chronological hourly observations for the past N hours.

### 4. `POST /rag/query`
Natural language weather intelligence query.
**Request:**
```json
{
  "question": "What was the average temperature in Chennai over the last 6 hours?",
  "conversation_id": "session-123"
}
```
**Response:**
```json
{
  "answer": "The average temperature in Chennai over the last 6 hours was 32.17°C based on 6 observations recorded between 2026-11-19T06:00:00Z and 2026-11-19T12:00:00Z. Source: Open-Meteo numerical weather prediction.",
  "city": "Chennai",
  "metric": "temperature",
  "intent": "average",
  "source_timestamps": [
    "2026-11-19T06:00:00Z",
    "2026-11-19T07:00:00Z",
    "2026-11-19T08:00:00Z",
    "2026-11-19T09:00:00Z",
    "2026-11-19T10:00:00Z",
    "2026-11-19T11:00:00Z",
    "2026-11-19T12:00:00Z"
  ],
  "retrieved_document_ids": ["c4436579-d39b-52c6-9975-dcf42f7c2295"],
  "analytics": {
    "metric": "temperature",
    "unit": "°C",
    "average": 32.17,
    "observation_count": 6,
    "valid_count": 6,
    "missing_count": 0,
    "start_time": "2026-11-19T06:00:00Z",
    "end_time": "2026-11-19T12:00:00Z"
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

### 5. `POST /ingest/{city}?past_days=2&forecast_days=1`
On-demand ingestion of a city into Qdrant.

### 6. `GET /cities`
Lists all cities currently indexed in Qdrant.

### 7. `POST /analytics/compare`
Deterministic comparative analysis between two or more cities.
**Request:**
```json
{
  "cities": ["Chennai", "Coimbatore"],
  "metric": "humidity",
  "hours": 24
}
```

### 8. `POST /analytics/ranking`
Deterministic ranking of cities based on specified metric and criteria.
**Request:**
```json
{
  "metric": "temperature",
  "criteria": "max",
  "hours": 24,
  "cities": ["Chennai", "Coimbatore", "Bengaluru"]
}
```

---

## 8. Automated Testing & Verification

Run the complete test suite (65 tests across all 10 modules):
```bash
uv run pytest -v
```

Test coverage includes:
- `test_api_client.py`: API timeouts, exponential backoff retries, HTTP 429 and 500 handling.
- `test_normalizer.py`: Bounds validation, missing value preservation, UTC epoch normalization.
- `test_documents.py`: Deterministic UUIDv5 point ID generation, human-readable text generation.
- `test_embeddings.py`: HuggingFace embedding dimension resolution, idempotent upserts.
- `test_retrieval.py`: Direct payload-sorted latest readings, time windows, semantic search.
- `test_query_understanding.py`: Natural language parameter extraction, clarification questions.
- `test_analytics.py`: Arithmetic means, statistical distributions, city deltas, anomaly detection.
- `test_freshness.py`: 20-minute staleness alerts, time window coverage boundaries.
- `test_rag_chain.py`: End-to-end question answering pipeline and edge cases.
- `test_api_endpoints.py`: All 8 FastAPI REST API routes and HTTP status codes.
- `test_evaluation.py`: Verification of evaluation testbed ground truth.

---

## 9. RAG Evaluation Suite

The platform includes a dedicated evaluation dataset (`data/evaluation_dataset.json`) and automated testbed assessing:
1. **Context Precision & Recall**: Verifies correct historical documents are retrieved.
2. **Numerical Correctness**: Evaluates arithmetic and statistical accuracy independently of LLM.
3. **Timestamp Provenance**: Validates that all answers cite true source observation timestamps.
4. **Stale Data Warnings**: Confirms alerts fire when observations are older than 20 minutes.
5. **Clarification Handling**: Confirms ambiguity triggers a clarification question instead of hallucinating.
6. **Difficult Edge Cases**: Missing city, unknown city, missing metrics, and out-of-range historical requests.

### Run Evaluation Runner:
```bash
uv run python scripts/evaluate_rag.py
```
Output:
```text
================================================================================
WEATHER METRICS RAG EVALUATION REPORT (10/10 PASSED)
================================================================================
[PASS] eval_01_latest_temperature          | Latency:    0.8ms | Checks: {'clarification_correct': True, 'retrieval_correct': True, 'stale_warning_correct': True, 'numerical_correct': True, 'answer_grounded': True}
[PASS] eval_02_average_temperature_window  | Latency:    1.0ms | Checks: {'clarification_correct': True, 'retrieval_correct': True, 'stale_warning_correct': True, 'numerical_correct': True, 'answer_grounded': True}
[PASS] eval_03_maximum_wind_speed          | Latency:    0.5ms | Checks: {'clarification_correct': True, 'retrieval_correct': True, 'stale_warning_correct': True, 'numerical_correct': True, 'answer_grounded': True}
[PASS] eval_04_city_comparison             | Latency:    0.7ms | Checks: {'clarification_correct': True, 'retrieval_correct': True, 'stale_warning_correct': True, 'numerical_correct': True, 'answer_grounded': True}
[PASS] eval_05_city_ranking                | Latency:    1.3ms | Checks: {'clarification_correct': True, 'retrieval_correct': True, 'stale_warning_correct': True, 'numerical_correct': True, 'answer_grounded': True}
[PASS] eval_06_missing_city                | Latency:    0.1ms | Checks: {'clarification_correct': True, 'retrieval_correct': True, 'stale_warning_correct': True, 'numerical_correct': True, 'answer_grounded': True}
[PASS] eval_07_unknown_city                | Latency:    0.3ms | Checks: {'clarification_correct': True, 'retrieval_correct': True, 'stale_warning_correct': True, 'numerical_correct': True, 'answer_grounded': True}
[PASS] eval_08_stale_records               | Latency:    0.5ms | Checks: {'clarification_correct': True, 'retrieval_correct': True, 'stale_warning_correct': True, 'numerical_correct': True, 'answer_grounded': True}
[PASS] eval_09_missing_metric_values       | Latency:    0.6ms | Checks: {'clarification_correct': True, 'retrieval_correct': True, 'stale_warning_correct': True, 'numerical_correct': True, 'answer_grounded': True}
[PASS] eval_10_out_of_range_history        | Latency:    0.5ms | Checks: {'clarification_correct': True, 'retrieval_correct': True, 'stale_warning_correct': True, 'numerical_correct': True, 'answer_grounded': True}
================================================================================
Overall Accuracy: 100.0%
```

---

## 10. Production-Ready RAG Features & LangSmith Tracing

### A. Qdrant & LangChain Mandatory Architecture
- **Vector Database**: Qdrant is the primary vector search engine configured with Cosine similarity distance and 13 payload indexes (`city`, `recorded_at_epoch`, `document_type`, `temperature`, `humidity`, `rainfall`, `wind_speed`, etc.).
- **Vector Tuning**: Supports custom HNSW index parameters (`m=16`, `ef_construct=100`) and optional scalar quantization (`INT8`).
- **Framework**: LangChain 1.5+ LCEL (`langchain_core`) orchestrates the pipeline with `RunnableLambda` deterministic math and `.with_fallbacks([fallback_runnable])` for zero-downtime resilience.

### B. Distributed Observability with LangSmith
Set the following in `.env` to enable end-to-end distributed tracing across all chains, retrievers, and LLM calls:
```bash
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=lsv2_pt_your_langsmith_key_here
LANGCHAIN_PROJECT=weather-metrics-rag
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
```
- **Live Status Check**:
  ```bash
  curl http://127.0.0.1:8000/observability/langsmith
  ```
- **Tags & Metadata**: All runs are tagged with `production`, `weather-rag`, and `intent:<type>`, with metadata tracking city, document count, and staleness flags.

### C. In-Memory Query Caching (Sub-2ms Response)
- High-performance 5-minute TTL query cache storing deterministic pipeline outputs keyed on collection and query text.
- Repeated queries hit the cache in ~1.5ms (`cached: True`), dramatically reducing LLM costs and vectorstore query overhead.

### D. Real-Time Token Streaming
- **FastAPI Endpoint**: `POST /rag/query/stream` yields chunks chunk-by-chunk with `StreamingResponse(media_type="text/plain")` achieving sub-300ms time-to-first-token.
- **Streamlit Integration**: Chat UI leverages `st.write_stream()` to display tokens live as they are generated.

---

## 11. Docker Deployment

Deploy both Qdrant and the FastAPI application using Docker Compose:
```bash
docker compose up --build -d
```
Check running containers:
```bash
docker compose ps
```
Stream logs:
```bash
docker compose logs -f
```
Stop services:
```bash
docker compose down
```

---

## 12. Meteorological Variables Reference

Variables Retrieved from Open-Meteo:
- `temperature_2m` (°C)
- `relative_humidity_2m` (%)
- `precipitation` & `rain` (mm)
- `wind_speed_10m` (km/h) & `wind_direction_10m` (deg)
- `pressure_msl` (hPa)
- `cloud_cover` (%)
- `weather_code` (WMO weather code converted to standard meteorological descriptions)