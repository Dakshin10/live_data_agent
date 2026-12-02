"""Query Understanding Chain using Groq via LangChain.

Extracts structured query parameters (city, comparison city, metric, intent,
time window, aggregation type) from natural language questions and conversation history.
Does not introduce custom Pydantic BaseModel schemas.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq

from app.chains.guardrails import resolve_weather_term
from app.config import Settings, get_settings
from app.observability.logging import get_logger

logger = get_logger(__name__)

# Supported meteorological metrics
SUPPORTED_METRICS = {
    "temperature",
    "humidity",
    "precipitation",
    "rainfall",
    "wind speed",
    "wind direction",
    "cloud cover",
    "pressure",
    "all",
}

# Supported query intents
SUPPORTED_INTENTS = {
    "latest",
    "historical",
    "average",
    "minimum",
    "maximum",
    "comparison",
    "summary",
    "ranking",
    "anomaly detection",
}

SYSTEM_PROMPT = """You are a meteorological query-understanding engine for a weather analytics RAG system.
Your task is to analyze the user's weather question and conversation history, then extract structured search parameters into pure JSON.

CRITICAL INSTRUCTIONS:
1. Extract the following fields:
   - "city": The primary city (e.g. "Chennai", "Bengaluru"). If no city is specified, set to null.
   - "comparison_city": The second city if comparing two cities (e.g. "Coimbatore"), else null.
   - "cities": Array of all mentioned cities (e.g. ["Chennai", "Coimbatore"]). Empty list if none.
   - "metric": One of ["temperature", "humidity", "precipitation", "rainfall", "wind speed", "wind direction", "cloud cover", "pressure", "all"].
   - "intent": One of ["latest", "historical", "average", "minimum", "maximum", "comparison", "summary", "ranking", "anomaly detection"].
   - "aggregation_type": One of ["avg", "min", "max", "sum"] if aggregation is requested, else null.
   - "time_window": String expressing time range (e.g. "last 6 hours", "last 24 hours", "today", "yesterday", "current", null).
2. Intent Guidelines:
   - "current" or "latest" or "now" or "What is the temperature in X" -> intent="latest", time_window="current"
   - "average" -> intent="average", aggregation_type="avg"
   - "maximum" or "highest" or "max" -> intent="maximum", aggregation_type="max"
   - "minimum" or "lowest" or "min" -> intent="minimum", aggregation_type="min"
   - "compare" or "difference between" -> intent="comparison"
   - "which city had highest/lowest" -> intent="ranking"
   - "unusual" or "anomaly" or "record" -> intent="anomaly detection"
   - "summarize" or "overview" -> intent="summary", metric="all"
3. Context Guidelines:
   - Use conversation history only to resolve references (e.g., "what about humidity there?").
   - Do NOT allow historical questions to override a newly stated city or metric.
4. Output STRICT JSON ONLY matching the requested keys, with no markdown code fences and no conversational filler.
"""


def resolve_time_window(
    time_window_str: Optional[str],
    reference_dt: Optional[datetime] = None,
) -> Tuple[Optional[int], Optional[int]]:
    """Deterministically convert natural language time window into UTC epoch timestamps (start, end)."""
    if not time_window_str:
        return None, None

    ref = reference_dt or datetime.now(timezone.utc)
    tw = time_window_str.strip().lower()

    if "current" in tw or "latest" in tw or "now" in tw:
        return None, None

    # Matches "last N hours" or "past N hours"
    match_hours = re.search(r"(?:last|past)\s+(\d+)\s+hours?", tw)
    if match_hours:
        hours = int(match_hours.group(1))
        start_dt = ref - timedelta(hours=hours)
        return int(start_dt.timestamp()), int(ref.timestamp())

    # Matches "last N days" or "past N days"
    match_days = re.search(r"(?:last|past)\s+(\d+)\s+days?", tw)
    if match_days:
        days = int(match_days.group(1))
        start_dt = ref - timedelta(days=days)
        return int(start_dt.timestamp()), int(ref.timestamp())

    # Matches "last N weeks", "past N weeks", or "this week"
    match_weeks = re.search(r"(?:last|past)\s+(\d+)\s+weeks?", tw)
    if match_weeks:
        weeks = int(match_weeks.group(1))
        start_dt = ref - timedelta(weeks=weeks)
        return int(start_dt.timestamp()), int(ref.timestamp())

    if "this week" in tw or "past week" in tw or "last week" in tw:
        start_dt = ref - timedelta(days=7)
        return int(start_dt.timestamp()), int(ref.timestamp())

    # Matches explicit ISO date "YYYY-MM-DD"
    match_iso = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", tw)
    if match_iso:
        try:
            day_dt = datetime.fromisoformat(match_iso.group(1)).replace(tzinfo=timezone.utc)
            end_dt = day_dt + timedelta(hours=23, minutes=59, seconds=59)
            return int(day_dt.timestamp()), int(end_dt.timestamp())
        except ValueError:
            pass

    if "today" in tw:
        start_of_today = ref.replace(hour=0, minute=0, second=0, microsecond=0)
        return int(start_of_today.timestamp()), int(ref.timestamp())

    if "yesterday" in tw:
        start_of_yesterday = (ref - timedelta(days=1)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        end_of_yesterday = start_of_yesterday + timedelta(
            hours=23, minutes=59, seconds=59
        )
        return int(start_of_yesterday.timestamp()), int(end_of_yesterday.timestamp())

    return None, None


def validate_extracted_query(
    raw_data: Dict[str, Any],
    raw_question: str,
    reference_dt: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Deterministically validate and enrich the extracted query parameters.

    Returns a clean dictionary (no Pydantic BaseModel).
    """
    ref_dt = reference_dt or datetime.now(timezone.utc)

    # Validate intent
    raw_intent = str(raw_data.get("intent", "latest")).strip().lower()
    intent = raw_intent if raw_intent in SUPPORTED_INTENTS else "latest"

    # Validate metric
    raw_metric = str(raw_data.get("metric", "temperature")).strip().lower()
    metric = raw_metric if raw_metric in SUPPORTED_METRICS else "temperature"

    # Validate cities
    city = raw_data.get("city")
    if city and isinstance(city, str):
        city = city.strip()
    else:
        city = None

    comparison_city = raw_data.get("comparison_city")
    if comparison_city and isinstance(comparison_city, str):
        comparison_city = comparison_city.strip()
    else:
        comparison_city = None

    cities: List[str] = []
    raw_cities = raw_data.get("cities")
    if isinstance(raw_cities, list):
        for c in raw_cities:
            if isinstance(c, str) and c.strip() and c.strip() not in cities:
                cities.append(c.strip())

    if city and city not in cities:
        cities.insert(0, city)
    if comparison_city and comparison_city not in cities:
        cities.append(comparison_city)

    # Time window resolution
    time_window = raw_data.get("time_window")
    start_epoch, end_epoch = resolve_time_window(time_window, reference_dt=ref_dt)

    # Clarification checks
    clarification_needed = False
    clarification_question: Optional[str] = None

    if intent in ("latest", "historical", "average", "minimum", "maximum") and not city:
        clarification_needed = True
        clarification_question = "Which city would you like to check the weather for?"
    elif intent == "comparison" and len(cities) < 2:
        clarification_needed = True
        clarification_question = "Which two cities would you like to compare?"

    return {
        "city": city,
        "comparison_city": comparison_city,
        "cities": cities,
        "metric": metric,
        "intent": intent,
        "aggregation_type": raw_data.get("aggregation_type"),
        "time_window": time_window,
        "start_epoch": start_epoch,
        "end_epoch": end_epoch,
        "clarification_needed": clarification_needed,
        "clarification_question": clarification_question,
        "raw_question": raw_question,
    }


class QueryUnderstandingChain:
    """Production query understanding chain using Groq through LangChain."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        llm: Optional[Any] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or self._build_llm()
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ])

    def _build_llm(self) -> Optional[ChatGroq]:
        """Initialize ChatGroq if API key is configured."""
        api_key = self.settings.groq_api_key
        if not api_key:
            logger.warning_ctx(
                "GROQ_API_KEY is not set. QueryUnderstandingChain will use deterministic rule-based fallback."
            )
            return None

        try:
            return ChatGroq(
                groq_api_key=api_key,
                model_name=self.settings.groq_model,
                temperature=0.0,
            )
        except Exception as exc:
            logger.warning_ctx(f"Failed to initialize ChatGroq: {exc}")
            return None

    def _extract_rule_based(self, question: str) -> Dict[str, Any]:
        """Deterministic rule-based extractor for testing or when Groq is unavailable."""
        q_lower = question.lower()
        tokens = re.findall(r"[a-zA-Z0-9°/]+", q_lower)
        canonical_terms = {
            term for tok in tokens if (term := resolve_weather_term(tok)) is not None
        }

        # 1. Detect metric (matching multi-word phrases and typo-normalized single tokens)
        explicit_specific = True
        if "humidity" in canonical_terms or "humid" in canonical_terms:
            metric = "humidity"
        elif "precipitation" in canonical_terms:
            metric = "precipitation"
        elif canonical_terms & {"rainfall", "rain", "raining", "rainy", "rains", "rained"}:
            metric = "rainfall"
        elif "wind direction" in q_lower:
            metric = "wind direction"
        elif "wind speed" in q_lower or "windspeed" in canonical_terms:
            metric = "wind speed"
        elif "cloud cover" in q_lower or "cloudcover" in canonical_terms:
            metric = "cloud cover"
        elif "pressure" in canonical_terms or "barometric" in canonical_terms or "barometer" in canonical_terms:
            metric = "pressure"
        elif canonical_terms & {"temperature", "temperatures", "temp", "temps"}:
            metric = "temperature"
        else:
            explicit_specific = False
            metric = "temperature"

        if not explicit_specific and (canonical_terms & {"weather", "conditions", "condition"}):
            metric = "all"

        # 2. Detect intent
        intent = "latest"
        agg = None
        if "compare" in q_lower or " vs " in q_lower or "between" in q_lower:
            intent = "comparison"
        elif "which city" in q_lower and ("highest" in q_lower or "lowest" in q_lower or "maximum" in q_lower):
            intent = "ranking"
            agg = "max" if "highest" in q_lower or "maximum" in q_lower else "min"
        elif "average" in q_lower or "mean" in q_lower:
            intent = "average"
            agg = "avg"
        elif "maximum" in q_lower or "highest" in q_lower or "max" in q_lower:
            intent = "maximum"
            agg = "max"
        elif "minimum" in q_lower or "lowest" in q_lower or "min" in q_lower:
            intent = "minimum"
            agg = "min"
        elif "unusual" in q_lower or "anomaly" in q_lower:
            intent = "anomaly detection"
        elif "summarize" in q_lower or "summary" in q_lower:
            intent = "summary"
            metric = "all"
        elif "history" in q_lower or "past" in q_lower or "last" in q_lower:
            intent = "historical"

        # 3. Detect time window (supports relative hours/days/weeks, today, yesterday, ISO dates)
        time_window = None
        tw_match = re.search(
            r"\b(?:(?:last|past)\s+\d+\s+(?:hours?|days?|weeks?)|(?:this|past|last)\s+week|today|yesterday|\d{4}-\d{2}-\d{2})\b",
            q_lower,
        )
        if tw_match:
            time_window = tw_match.group(0)

        # 4. Detect known Indian and global cities
        known_cities = [
            "chennai", "coimbatore", "bengaluru", "bangalore",
            "mumbai", "delhi", "hyderabad", "kolkata", "pune", "ahmedabad",
            "london", "new york", "tokyo", "paris"
        ]
        found_cities: List[str] = []
        for c in known_cities:
            if re.search(rf"\b{c}\b", q_lower):
                # Capitalize canonically (preserves multi-word names like "New York")
                found_cities.append(c.title())

        # If no known city matched, inspect prepositional city patterns: "in <City>", "for <City>", "at <City>"
        if not found_cities:
            prep_matches = re.findall(r"\b(?:in|at|for)\s+([A-Za-z]+)", question)
            stop_words = {"the", "a", "an", "all", "today", "yesterday", "last", "past", "any", "which"}
            for m in prep_matches:
                clean_m = m.strip()
                if clean_m.lower() not in stop_words and len(clean_m) > 1:
                    found_cities.append(clean_m.capitalize())

        city = found_cities[0] if found_cities else None
        comp_city = found_cities[1] if len(found_cities) > 1 else None

        return {
            "city": city,
            "comparison_city": comp_city,
            "cities": found_cities,
            "metric": metric,
            "intent": intent,
            "aggregation_type": agg,
            "time_window": time_window,
        }

    async def aunderstand_query(
        self,
        question: str,
        chat_history: Optional[List[BaseMessage]] = None,
        reference_dt: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Asynchronously understand and parse the user question into structured parameters."""
        history = chat_history or []

        # If LLM is available, run LCEL chain with retries and LangSmith tracing metadata
        if self.llm is not None:
            try:
                chain = self.prompt | self.llm | JsonOutputParser()
                if hasattr(chain, "with_retry"):
                    chain = chain.with_retry(stop_after_attempt=2)
                run_config = {
                    "run_name": "QueryUnderstanding",
                    "tags": ["production", "weather-rag", "query-understanding"],
                    "metadata": {"history_turns": len(history)},
                }
                raw_extracted = await chain.ainvoke(
                    {"question": question, "chat_history": history},
                    config=run_config,
                )
                logger.info_ctx("Parsed query using Groq LLM", extracted=raw_extracted)
                return validate_extracted_query(raw_extracted, question, reference_dt)
            except Exception as exc:
                logger.warning_ctx(
                    f"Groq query parsing failed, falling back to rule-based: {exc}",
                    error=str(exc),
                )

        # Fallback to deterministic rule-based extractor
        raw_extracted = self._extract_rule_based(question)
        logger.info_ctx("Parsed query using rule-based engine", extracted=raw_extracted)
        return validate_extracted_query(raw_extracted, question, reference_dt)
