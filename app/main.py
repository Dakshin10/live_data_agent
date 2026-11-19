"""FastAPI Application Main Entry Point.

Sets up application lifecycle, CORS, structured logging, request latency middleware,
and mounts API routers.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from app.api.routes import router as api_router
from app.config import get_settings
from app.observability.logging import get_logger, setup_logging
from app.vectorstore.collection_manager import CollectionManager
from app.vectorstore.qdrant_client import get_qdrant_client

logger = get_logger("app.main")
INDEX_HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application startup and shutdown lifecycle management."""
    settings = get_settings()
    setup_logging(log_level=settings.log_level)
    logger.info_ctx("Starting Weather Metrics RAG System API", app_port=settings.app_port)

    # Initialize Qdrant standard collections if possible
    try:
        client = get_qdrant_client(settings)
        manager = CollectionManager(client=client, settings=settings)
        manager.initialize_standard_collections(recreate=False)
        logger.info_ctx("Verified Qdrant collections on application startup.")
    except Exception as exc:
        logger.warning_ctx(f"Could not verify Qdrant collections on startup: {exc}")

    yield

    logger.info_ctx("Shutting down Weather Metrics RAG System API.")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title="Weather Metrics RAG Intelligence Platform",
        description=(
            "A production-grade Retrieval-Augmented Generation (RAG) system for weather metrics. "
            "Combines Qdrant vector retrieval, deterministic Python analytics, and Groq LLM answer generation."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS configuration
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Process time middleware
    @app.middleware("http")
    async def add_process_time_header(request: Request, call_next):
        start_time = time.perf_counter()
        response = await call_next(request)
        process_time_ms = round((time.perf_counter() - start_time) * 1000, 2)
        response.headers["X-Process-Time-Ms"] = str(process_time_ms)
        return response

    # Mount API routes
    app.include_router(api_router)

    # Serve interactive Web Frontend
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def serve_frontend() -> HTMLResponse:
        """Serve the interactive Weather Intelligence frontend dashboard."""
        if INDEX_HTML_PATH.exists():
            with open(INDEX_HTML_PATH, "r", encoding="utf-8") as f:
                return HTMLResponse(content=f.read())
        return HTMLResponse(content="<h1>Weather Metrics RAG API</h1><p>Visit <a href='/docs'>/docs</a></p>")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=True,
    )
