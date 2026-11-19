"""CLI script to initialize Qdrant collections and payload indexes.

Usage:
    uv run python scripts/initialize_qdrant.py [--recreate]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.observability.logging import get_logger, setup_logging
from app.vectorstore.collection_manager import CollectionManager
from app.vectorstore.qdrant_client import get_qdrant_client

logger = get_logger("scripts.initialize_qdrant")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Initialize Qdrant collections and metadata indexes."
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Recreate collections if they already exist (deletes existing points).",
    )
    args = parser.parse_args()

    setup_logging()
    logger.info_ctx("Initializing Qdrant collections...", recreate=args.recreate)

    client = get_qdrant_client()
    manager = CollectionManager(client=client)
    manager.initialize_standard_collections(recreate=args.recreate)

    logger.info_ctx("Qdrant initialization complete.")


if __name__ == "__main__":
    main()
