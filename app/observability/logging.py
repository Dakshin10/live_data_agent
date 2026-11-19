"""Structured logging module for the Weather Metrics RAG system.

Provides structured, timestamped logs with context fields and secret redaction.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Optional


# Redacted key patterns to prevent accidental credential leakage
SENSITIVE_KEYS = {
    "api_key",
    "apikey",
    "groq_api_key",
    "authorization",
    "password",
    "secret",
    "token",
    "langchain_api_key",
}


def sanitize_data(data: Any) -> Any:
    """Recursively sanitize sensitive values from dictionaries and collections."""
    if isinstance(data, dict):
        sanitized = {}
        for key, value in data.items():
            if any(s_key in str(key).lower() for s_key in SENSITIVE_KEYS):
                sanitized[key] = "***REDACTED***"
            else:
                sanitized[key] = sanitize_data(value)
        return sanitized
    elif isinstance(data, list):
        return [sanitize_data(item) for item in data]
    return data


class StructuredJsonFormatter(logging.Formatter):
    """JSON log formatter adhering to structured logging standards."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Include custom attributes if passed via extra
        if hasattr(record, "extra_fields") and isinstance(record.extra_fields, dict):
            log_entry["data"] = sanitize_data(record.extra_fields)

        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_entry)


class TextStructuredFormatter(logging.Formatter):
    """Human-readable console formatter with contextual attributes."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        message = record.getMessage()

        extra_str = ""
        if hasattr(record, "extra_fields") and isinstance(record.extra_fields, dict):
            clean_extra = sanitize_data(record.extra_fields)
            extra_str = f" | {json.dumps(clean_extra)}"

        base = f"[{timestamp}] [{record.levelname:<8}] [{record.name}] {message}{extra_str}"
        if record.exc_info:
            base += f"\n{self.formatException(record.exc_info)}"
        return base


def setup_logging(
    log_level: Optional[str] = None, json_format: bool = False
) -> None:
    """Initialize root and application loggers."""
    level_name = (log_level or os.getenv("LOG_LEVEL", "INFO")).upper()
    level = getattr(logging, level_name, logging.INFO)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Avoid duplicate handlers if setup_logging is called multiple times
    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)

        if json_format or os.getenv("LOG_FORMAT", "").lower() == "json":
            handler.setFormatter(StructuredJsonFormatter())
        else:
            handler.setFormatter(TextStructuredFormatter())

        root_logger.addHandler(handler)


class StructuredLoggerAdapter(logging.LoggerAdapter):
    """Logger adapter that supports contextual key-value fields."""

    def log_with_context(
        self,
        level: int,
        msg: str,
        *args: Any,
        **extra_fields: Any,
    ) -> None:
        """Log a message with structured extra fields."""
        if self.isEnabledFor(level):
            self.logger.log(
                level,
                msg,
                *args,
                extra={"extra_fields": extra_fields},
            )

    def info_ctx(self, msg: str, **kwargs: Any) -> None:
        self.log_with_context(logging.INFO, msg, **kwargs)

    def warning_ctx(self, msg: str, **kwargs: Any) -> None:
        self.log_with_context(logging.WARNING, msg, **kwargs)

    def error_ctx(self, msg: str, **kwargs: Any) -> None:
        self.log_with_context(logging.ERROR, msg, **kwargs)

    def debug_ctx(self, msg: str, **kwargs: Any) -> None:
        self.log_with_context(logging.DEBUG, msg, **kwargs)


def get_logger(name: str) -> StructuredLoggerAdapter:
    """Obtain a structured logger for the given component name."""
    logger = logging.getLogger(name)
    return StructuredLoggerAdapter(logger, {})
