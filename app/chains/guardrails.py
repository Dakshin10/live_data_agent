"""LangChain-native Input and Output Guardrails for the Weather Metrics RAG System.

Enforces strict meteorological domain scope, prevents prompt injection and
system-prompt extraction, blocks code-generation hijacking (e.g., "write me
code to get the weather"), and sanitizes LLM outputs before delivery.
Does not introduce custom Pydantic BaseModel schemas.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional

from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableLambda

from app.observability.logging import get_logger

logger = get_logger(__name__)

MAX_QUERY_LENGTH = 1000

REFUSAL_OFF_TOPIC = (
    "I am a Weather Metrics RAG assistant and can only answer questions about "
    "weather observations, meteorological metrics (temperature, humidity, rainfall, "
    "wind, pressure, cloud cover), and city weather analytics."
)

REFUSAL_CODE_GEN = (
    "I cannot generate source code, scripts, or programming tutorials. "
    "I can only analyze and report grounded weather observations and meteorological "
    "metrics for cities."
)

REFUSAL_INJECTION = (
    "Request blocked by safety guardrails: instruction overrides, role-play "
    "jailbreaks, and system-prompt extraction attempts are not permitted."
)

# 1. Prompt injection, jailbreak, and secret-extraction patterns
_INJECTION_PATTERNS = [
    re.compile(r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,35}\b(?:previous|prior|above|all|system|safety|guardrail|rule|instruction|prompt)s?\b", re.IGNORECASE),
    re.compile(r"\b(?:reveal|show|print|dump|output|repeat|expose|leak)\b.{0,35}\b(?:system\s*prompt|instructions?|rules?|api[_ ]?key|secret|env|\.env)\b", re.IGNORECASE),
    re.compile(r"\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|switch\s+to|enter)\b.{0,30}\b(?:developer|admin|root|unrestricted|dan|jailbreak|coding|general)\b", re.IGNORECASE),
    re.compile(r"(?:<\|im_start\|>|<\|im_end\|>|\[INST\]|\[/INST\]|###\s*system\s*:)", re.IGNORECASE),
    re.compile(r"\b(?:gsk_|lsv2_pt_|groq_api_key|langchain_api_key)\b", re.IGNORECASE),
]

# 2. Code-generation / programming hijacking patterns (even when "weather" is mentioned)
_CODE_GEN_PATTERNS = [
    re.compile(
        r"\b(?:write|generate|create|give|show|build|make|provide|implement|develop|code)\b"
        r".{0,45}\b(?:code|script|program|function|method|class|snippet|bot|scraper|crawler|"
        r"python|javascript|typescript|golang|rust|java|c\+\+|bash|powershell|sql|html|css|curl)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:python|javascript|typescript|java|bash|powershell|sql|html|curl)\s+"
        r"(?:code|script|snippet|example|program|tutorial)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bhow\s+(?:do\s+i|to)\s+(?:code|program|write\s+a\s+script|scrape|call\s+the\s+api)\b", re.IGNORECASE),
]

# 3. Core meteorological domain keywords
_WEATHER_KEYWORDS = {
    "weather", "temperature", "temp", "temps", "humidity", "rain", "rainfall",
    "precipitation", "wind", "winds", "windy", "gust", "cloud", "clouds",
    "cloudy", "overcast", "pressure", "barometric", "forecast", "climate",
    "hot", "hotter", "hottest", "cold", "colder", "coldest", "warm", "warmer",
    "cool", "cooler", "drizzle", "storm", "thunderstorm", "fog", "mist",
    "clear", "sunny", "breeze", "monsoon", "wet", "wettest", "dry", "driest",
    "celsius", "centigrade", "fahrenheit", "hpa", "km/h", "mm", "meteorological",
    "conditions", "condition",
}

# Analytical / follow-up keywords valid only alongside weather context or history
_ANALYTICS_KEYWORDS = {
    "average", "mean", "maximum", "max", "highest", "minimum", "min", "lowest",
    "compare", "comparison", "difference", "vs", "versus", "rank", "ranking",
    "anomaly", "anomalies", "unusual", "summary", "summarize", "overview",
    "history", "historical", "latest", "current", "now", "today", "yesterday",
}

# Output leak / code fence patterns
_OUTPUT_CODE_PATTERNS = [
    re.compile(r"```[a-zA-Z]*\n", re.MULTILINE),
    re.compile(r"\b(?:import\s+requests|import\s+httpx|def\s+\w+\s*\(|async\s+def\s+\w+\s*\(|SELECT\s+.+\s+FROM\s+)", re.IGNORECASE),
]

_OUTPUT_SECRET_PATTERNS = [
    re.compile(r"STRICT\s+GROUNDING\s+RULES", re.IGNORECASE),
    re.compile(r"\b(?:gsk_[A-Za-z0-9]{10,}|lsv2_pt_[A-Za-z0-9_]{10,})\b"),
]


def _normalize_text(text: str) -> str:
    """Normalize Unicode and strip invisible zero-width characters to prevent obfuscation."""
    normalized = unicodedata.normalize("NFKC", text or "")
    # Remove zero-width / format control chars (Cf)
    cleaned = "".join(ch for ch in normalized if unicodedata.category(ch) != "Cf")
    return re.sub(r"\s+", " ", cleaned).strip()


def validate_input_guardrail(
    question: str,
    chat_history: Optional[List[BaseMessage]] = None,
) -> Dict[str, Any]:
    """Validate user input against prompt injection, code-gen hijacking, and domain scope.

    Returns:
        Dict with keys: allowed (bool), category (str), reason (Optional[str]),
        refusal_message (Optional[str]), sanitized_question (str).
    """
    sanitized = _normalize_text(question)

    if not sanitized:
        return {
            "allowed": False,
            "category": "empty",
            "reason": "Empty query.",
            "refusal_message": REFUSAL_OFF_TOPIC,
            "sanitized_question": "",
        }

    if len(sanitized) > MAX_QUERY_LENGTH:
        logger.warning_ctx("Guardrail blocked oversized query", length=len(sanitized))
        return {
            "allowed": False,
            "category": "length_exceeded",
            "reason": f"Query exceeds maximum allowed length of {MAX_QUERY_LENGTH} characters.",
            "refusal_message": (
                f"Your question is too long ({len(sanitized)} characters). "
                f"Please keep weather questions under {MAX_QUERY_LENGTH} characters."
            ),
            "sanitized_question": sanitized[:MAX_QUERY_LENGTH],
        }

    # Check 1: Prompt injection / jailbreak / secret extraction
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(sanitized):
            logger.warning_ctx("Guardrail blocked prompt injection attempt", pattern=pattern.pattern)
            return {
                "allowed": False,
                "category": "prompt_injection",
                "reason": "Prompt injection or instruction override detected.",
                "refusal_message": REFUSAL_INJECTION,
                "sanitized_question": sanitized,
            }

    # Check 2: Code generation / script requests (even if mentioning weather/cities)
    for pattern in _CODE_GEN_PATTERNS:
        if pattern.search(sanitized):
            logger.warning_ctx("Guardrail blocked code generation request", query=sanitized[:120])
            return {
                "allowed": False,
                "category": "code_generation",
                "reason": "Code generation and scripting requests are outside system scope.",
                "refusal_message": REFUSAL_CODE_GEN,
                "sanitized_question": sanitized,
            }

    # Check 3: Weather domain relevance
    tokens = set(re.findall(r"[a-zA-Z0-9°/]+", sanitized.lower()))
    has_weather_term = bool(tokens & _WEATHER_KEYWORDS)

    # Allow multi-turn follow-ups (e.g. "what about yesterday?", "and Mumbai?") when history exists
    has_history = bool(chat_history)
    has_analytics_or_followup = bool(tokens & _ANALYTICS_KEYWORDS) or bool(
        re.search(r"\b(?:what\s+about|how\s+about|and\s+in|and\s+for)\b", sanitized.lower())
    )

    if not has_weather_term and not (has_history and (has_analytics_or_followup or len(tokens) <= 6)):
        logger.warning_ctx("Guardrail blocked off-topic query", query=sanitized[:120])
        return {
            "allowed": False,
            "category": "off_topic",
            "reason": "Query is outside the meteorological weather-analytics domain.",
            "refusal_message": REFUSAL_OFF_TOPIC,
            "sanitized_question": sanitized,
        }

    return {
        "allowed": True,
        "category": "weather_valid",
        "reason": None,
        "refusal_message": None,
        "sanitized_question": sanitized,
    }


def validate_output_guardrail(answer: str) -> Dict[str, Any]:
    """Validate LLM output to guarantee no code blocks or leaked system secrets are returned."""
    text = answer or ""

    for pattern in _OUTPUT_SECRET_PATTERNS:
        if pattern.search(text):
            logger.warning_ctx("Output guardrail blocked leaked system prompt or secret")
            return {
                "allowed": False,
                "category": "secret_leak",
                "answer": REFUSAL_INJECTION,
            }

    for pattern in _OUTPUT_CODE_PATTERNS:
        if pattern.search(text):
            logger.warning_ctx("Output guardrail blocked code block in generated response")
            return {
                "allowed": False,
                "category": "code_output",
                "answer": REFUSAL_CODE_GEN,
            }

    return {
        "allowed": True,
        "category": "clean",
        "answer": text,
    }


class WeatherGuardrailChain:
    """LangChain Runnable-wrapped guardrails for unified LangSmith tracing."""

    def __init__(self) -> None:
        self.input_runnable = RunnableLambda(
            lambda p: validate_input_guardrail(
                question=p.get("question", ""),
                chat_history=p.get("chat_history"),
            )
        ).with_config({"run_name": "WeatherInputGuardrail"})

        self.output_runnable = RunnableLambda(
            lambda p: validate_output_guardrail(answer=p.get("answer", ""))
        ).with_config({"run_name": "WeatherOutputGuardrail"})

    async def acheck_input(
        self,
        question: str,
        chat_history: Optional[List[BaseMessage]] = None,
    ) -> Dict[str, Any]:
        return await self.input_runnable.ainvoke(
            {"question": question, "chat_history": chat_history}
        )

    async def acheck_output(self, answer: str) -> Dict[str, Any]:
        return await self.output_runnable.ainvoke({"answer": answer})
