"""Weather Intelligence Chatbot - Streamlit UI.

High-End Minimalist Black, Grey, and White Chatbot interface.
Uses native Streamlit chat architecture with custom CSS styling to guarantee
flawless Markdown tables, KPI callouts, and latency telemetry without HTML parsing bugs.
"""

from __future__ import annotations

import html
import json
import os
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple

import httpx
import streamlit as st

# ------------------------------------------------------------------------------
# Page Setup
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Weather Intelligence AI",
    page_icon="☁",
    layout="centered",
    initial_sidebar_state="collapsed",
)

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

# ------------------------------------------------------------------------------
# Strict Black, Grey & White Monochrome Styling
# ------------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

/* Global Reset */
html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"], .main, .block-container, section[data-testid="stMain"] {
    background-color: #000000 !important;
    color: #EDEDED !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    -webkit-font-smoothing: antialiased !important;
}

/* Hide Streamlit Header, Footer, Menu */
header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"], .stDeployButton,
div[data-testid="stSidebarCollapsedControl"], section[data-testid="stSidebar"] {
    display: none !important;
}

/* Page Layout */
.block-container {
    max-width: 820px !important;
    padding-top: 1.8rem !important;
    padding-bottom: 7rem !important;
}

/* Streamlit Chat Messages */
[data-testid="stChatMessage"] {
    background-color: transparent !important;
    padding: 1rem 0 !important;
    border-bottom: 1px solid #141418 !important;
}

/* User Message Specific Styling */
div[data-testid="stChatMessage"]:has(div[data-testid="chatAvatarIcon-user"]) {
    background-color: transparent !important;
}
div[data-testid="stChatMessage"]:has(div[data-testid="chatAvatarIcon-user"]) [data-testid="stChatMessageContent"] {
    background-color: #141418 !important;
    border: 1px solid #27272E !important;
    border-radius: 14px 14px 4px 14px !important;
    padding: 12px 18px !important;
    color: #FFFFFF !important;
    font-size: 0.96rem !important;
    max-width: 85% !important;
    margin-left: auto !important;
}

/* Assistant Message Specific Styling */
div[data-testid="stChatMessage"]:has(div[data-testid="chatAvatarIcon-assistant"]) [data-testid="stChatMessageContent"] {
    background-color: #0A0A0D !important;
    border: 1px solid #1F1F24 !important;
    border-radius: 14px !important;
    padding: 18px 22px !important;
    color: #EDEDED !important;
    font-size: 0.95rem !important;
    line-height: 1.65 !important;
}

/* Markdown Tables Inside Assistant Messages */
table {
    border-collapse: collapse !important;
    width: 100% !important;
    margin: 14px 0 !important;
    background-color: #0E0E12 !important;
    border: 1px solid #222228 !important;
    border-radius: 8px !important;
    overflow: hidden !important;
}
th {
    background-color: #17171C !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.04em !important;
    padding: 10px 14px !important;
    border: 1px solid #24242C !important;
    text-align: left !important;
}
td {
    padding: 10px 14px !important;
    border: 1px solid #1E1E24 !important;
    color: #D4D4D8 !important;
    font-size: 0.9rem !important;
    font-family: 'JetBrains Mono', monospace !important;
}
tr:hover td {
    background-color: #131318 !important;
}

/* Unordered Lists */
ul {
    padding-left: 1.2rem !important;
    margin-top: 8px !important;
    margin-bottom: 12px !important;
}
li {
    margin-bottom: 6px !important;
    color: #D4D4D8 !important;
    line-height: 1.6 !important;
}
li strong {
    color: #FFFFFF !important;
}

/* Badges */
.badge {
    display: inline-flex;
    align-items: center;
    padding: 2px 8px;
    border-radius: 9999px;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.badge-intent {
    background-color: #18181E;
    color: #D4D4D8;
    border: 1px solid #2B2B36;
    font-family: 'JetBrains Mono', monospace;
}
.badge-fresh {
    background-color: #121216;
    color: #FFFFFF;
    border: 1px solid #3F3F46;
}
.badge-stale {
    background-color: #1A140B;
    color: #FBBF24;
    border: 1px solid #452E0B;
}

/* Hero KPI Metric Box */
.kpi-hero-box {
    background: linear-gradient(180deg, #121216 0%, #0E0E12 100%);
    border: 1px solid #24242C;
    border-radius: 12px;
    padding: 14px 18px;
    margin: 10px 0 16px 0;
}
.kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #8E8E93;
}
.kpi-value-row {
    display: flex;
    align-items: baseline;
    gap: 6px;
    margin: 4px 0;
}
.kpi-number {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.1rem;
    font-weight: 700;
    color: #FFFFFF;
    letter-spacing: -0.03em;
    line-height: 1.1;
}
.kpi-unit {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.2rem;
    font-weight: 500;
    color: #A1A1AA;
}
.kpi-subtext {
    font-size: 0.76rem;
    color: #71717A;
    margin-top: 2px;
}

/* Notice / Callout Box */
.callout-box {
    background-color: #120E09;
    border-left: 3px solid #D97706;
    border-top: 1px solid #241A0E;
    border-right: 1px solid #241A0E;
    border-bottom: 1px solid #241A0E;
    border-radius: 0 8px 8px 0;
    padding: 11px 15px;
    margin: 14px 0 12px 0;
}
.callout-title {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #FBBF24;
    display: flex;
    align-items: center;
    gap: 6px;
    margin-bottom: 4px;
}
.callout-content {
    font-size: 0.83rem;
    color: #D4D4D8;
    line-height: 1.5;
}

/* Observation Timeline Chips */
.timeline-section {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid #16161B;
}
.timeline-title {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #52525B;
    margin-right: 4px;
    font-weight: 600;
}
.timeline-chip {
    background-color: #121216;
    border: 1px solid #222228;
    border-radius: 6px;
    padding: 2px 7px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #A1A1AA;
}

/* Chat Input Bar Pinned to Viewport Bottom */
[data-testid="stChatInput"] {
    background-color: rgba(0, 0, 0, 0.95) !important;
    border-top: 1px solid #1A1A1F !important;
    backdrop-filter: blur(12px) !important;
    padding: 12px 0 !important;
}
[data-testid="stChatInput"] textarea {
    background-color: #0C0C0F !important;
    border: 1px solid #24242A !important;
    color: #FFFFFF !important;
    border-radius: 14px !important;
    font-size: 0.94rem !important;
    padding: 13px 18px !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #52525B !important;
    box-shadow: 0 0 0 1px #52525B !important;
}
[data-testid="stChatInput"] button {
    color: #000000 !important;
    background-color: #FFFFFF !important;
    border-radius: 8px !important;
}

/* Starter Prompts Buttons */
.stButton > button {
    background-color: #0E0E12 !important;
    color: #A1A1AA !important;
    border: 1px solid #222228 !important;
    border-radius: 20px !important;
    font-size: 0.82rem !important;
    padding: 7px 15px !important;
    transition: all 0.2s ease !important;
    text-align: left !important;
}
.stButton > button:hover {
    background-color: #18181E !important;
    border-color: #3F3F46 !important;
    color: #FFFFFF !important;
}

/* Expanders */
div[data-testid="stExpander"] {
    background-color: #070709 !important;
    border: 1px solid #18181E !important;
    border-radius: 8px !important;
    margin-top: 8px !important;
}
div[data-testid="stExpander"] details summary {
    font-size: 0.76rem !important;
    color: #71717A !important;
    padding: 8px 12px !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------------------
# Backend Communication & Auto-Ingest
# ------------------------------------------------------------------------------
def fetch_available_cities() -> List[str]:
    try:
        with httpx.Client(timeout=4.0, trust_env=False) as client:
            resp = client.get(f"{API_BASE_URL}/cities")
            if resp.status_code == 200:
                return resp.json().get("cities", [])
    except Exception:
        pass
    return []


def auto_refresh_city_if_stale(question: str) -> None:
    """Detect if the user asks about a city, and if it is missing or stale (>20m),
    automatically fetch and index fresh weather observations from Open-Meteo."""
    matches = re.findall(
        r"\b(?:in|at|for|about|between|and|of)\s+([A-Za-z]+(?:\s+[A-Za-z]+)?)\b",
        question,
        re.IGNORECASE,
    )
    common_stops = {"the", "a", "an", "yesterday", "today", "tomorrow", "last", "past", "next", "current"}

    for candidate in matches:
        candidate_clean = candidate.strip()
        words = candidate_clean.lower().split()
        if len(candidate_clean) < 3 or any(w in common_stops for w in words):
            continue

        try:
            with httpx.Client(timeout=4.0, trust_env=False) as client:
                res = client.get(f"{API_BASE_URL}/weather/current", params={"city": candidate_clean})
                should_refresh = True
                if res.status_code == 200:
                    data = res.json()
                    freshness = data.get("freshness", {})
                    # If fresh data within 20 minutes already exists, no need to re-fetch
                    if freshness.get("has_data") and not freshness.get("is_stale", True):
                        should_refresh = False

                if should_refresh:
                    client.post(
                        f"{API_BASE_URL}/ingest/{candidate_clean}",
                        params={"past_days": 1, "forecast_days": 1},
                        timeout=25.0,
                    )
        except Exception:
            pass


def query_rag_backend(
    question: str,
    history: List[Dict[str, str]],
    conversation_id: Optional[str] = None,
) -> Dict[str, Any]:
    with httpx.Client(timeout=60.0, trust_env=False) as client:
        payload = {
            "question": question,
            "query": question,
            "conversation_id": conversation_id,
            "conversation_history": history,
        }
        resp = client.post(f"{API_BASE_URL}/rag/query", json=payload)
        resp.raise_for_status()
        return resp.json()


def stream_rag_sse(
    question: str,
    history: List[Dict[str, str]],
    conversation_id: Optional[str],
    metadata_out: Dict[str, Any],
):
    """Stream tokens AND capture final metadata in a single SSE HTTP request (zero double-calls)."""
    with httpx.Client(timeout=60.0, trust_env=False) as client:
        payload = {
            "question": question,
            "query": question,
            "conversation_id": conversation_id,
            "conversation_history": history,
        }
        with client.stream(
            "POST",
            f"{API_BASE_URL}/rag/query/stream",
            params={"format": "sse"},
            json=payload,
        ) as response:
            response.raise_for_status()
            event_type = "token"
            for line in response.iter_lines():
                if not line:
                    continue
                if line.startswith("event:"):
                    event_type = line[6:].strip()
                elif line.startswith("data:"):
                    raw_data = line[5:].strip()
                    if not raw_data:
                        continue
                    parsed = json.loads(raw_data)
                    if event_type == "token":
                        yield str(parsed)
                    elif event_type == "metadata" and isinstance(parsed, dict):
                        metadata_out.update(parsed)
                    elif event_type == "error":
                        raise RuntimeError(parsed.get("error", "Streaming error"))


# ------------------------------------------------------------------------------
# Parsing & Safe HTML Rendering Helpers
# ------------------------------------------------------------------------------
def render_html(html_str: str) -> None:
    """Render HTML safely in Streamlit without CommonMark markdown code-block indentation bugs."""
    collapsed = " ".join(line.strip() for line in html_str.strip().splitlines())
    st.markdown(collapsed, unsafe_allow_html=True)


def clean_display_text(text: str) -> str:
    """Normalize spaced ISO-8601 timestamps and degree symbols before rendering."""
    cleaned = re.sub(
        r"(\d{4}-\d{2}-\d{2})\s+T(\d{2}:\d{2}(?::\d{2})?)\s+Z\b",
        r"\1T\2Z",
        text or "",
    )
    return re.sub(r"(\d)\s+°([CF])\b", r"\1°\2", cleaned)


def parse_content_and_note(text: str) -> Tuple[str, Optional[str]]:
    """Separate the main prose answer from any trailing Data note / Staleness notice block."""
    normalized = clean_display_text(text)
    match = re.search(
        r"(?:^|\n)[ \t]*(?:[-*>#]+[ \t]*)?[*_`]*\b(?:Data\s+transparency\s+notice|Data\s+note|Staleness\s+notice|Staleness\s+warning|Note)\b[*_`]*:[*_`]*[ \t]*(.*)",
        normalized,
        re.IGNORECASE | re.DOTALL,
    )
    if match:
        main_part = re.sub(r"(?:\n\s*[*_`]+|\s*\*+$)", "", normalized[: match.start()]).strip()
        note_part = re.sub(r"^[*_`]+\s*", "", match.group(1)).strip()
        if note_part.count("**") % 2 == 1:
            note_part = re.sub(r"\s*\*\*$", "", note_part).strip()
        return main_part, (note_part or None)
    return normalized.strip(), None


def format_callout_html(note: str) -> str:
    """Escape HTML in note text and convert paired **bold** spans safely for callout rendering."""
    escaped = html.escape(note)
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)


def format_timestamp_chips(timestamps: List[str]) -> List[str]:
    """Convert full UTC ISO timestamps into clean HH:MM UTC chips."""
    chips: List[str] = []
    for ts in timestamps:
        if "T" in ts:
            time_part = ts.split("T")[-1].replace(":00Z", "Z").replace("Z", " UTC")
            chips.append(time_part)
        else:
            chips.append(ts)
    return chips


def extract_hero_kpi(details: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """Extract primary computed metric to display in a Hero KPI Banner."""
    analytics = details.get("analytics", {})
    qu = details.get("query_understanding", {})
    city = qu.get("city") or analytics.get("city") or "City"
    metric = qu.get("metric") or analytics.get("metric") or "Metric"
    unit = analytics.get("unit") or ""

    if "average" in analytics and analytics["average"] is not None:
        return {
            "value": str(analytics["average"]),
            "unit": unit,
            "label": f"{city.upper()} • AVERAGE {metric.upper()}",
            "sub": f"Deterministically computed across {analytics.get('valid_count', analytics.get('observation_count', 'multiple'))} observations",
        }
    elif "maximum" in analytics and analytics["maximum"] is not None:
        return {
            "value": str(analytics["maximum"]),
            "unit": unit,
            "label": f"{city.upper()} • MAXIMUM {metric.upper()}",
            "sub": f"Peak recorded across {analytics.get('observation_count', 'hourly')} observations",
        }
    elif "minimum" in analytics and analytics["minimum"] is not None:
        return {
            "value": str(analytics["minimum"]),
            "unit": unit,
            "label": f"{city.upper()} • MINIMUM {metric.upper()}",
            "sub": f"Lowest recorded across {analytics.get('observation_count', 'hourly')} observations",
        }

    return None


# ------------------------------------------------------------------------------
# App Header & Controls
# ------------------------------------------------------------------------------
header_col1, header_col2 = st.columns([5, 1])
with header_col1:
    render_html(
        """
        <div style='margin-bottom: 1.2rem;'>
            <div style='display:flex; align-items:center; gap:8px;'>
                <span style='font-size:1.4rem; font-weight:700; color:#FFFFFF; letter-spacing:-0.03em;'>Weather Intelligence AI</span>
                <span class='badge' style='background:#18181B; border:1px solid #2E2E36; color:#A1A1AA;'>RAG + Python Math</span>
            </div>
            <div style='font-size:0.835rem; color:#71717A; margin-top:3px;'>
                Grounded weather retrieval, deterministic analytics, and 20-minute freshness tracking.
            </div>
        </div>
        """
    )

with header_col2:
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

# ------------------------------------------------------------------------------
# Session State & Starter Suggestions
# ------------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = str(uuid.uuid4())

active_prompt = None
if "pending_prompt" in st.session_state and st.session_state.pending_prompt:
    active_prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if not st.session_state.messages and not active_prompt:
    render_html(
        "<div style='font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: #52525B; margin-bottom: 8px;'>Suggested Queries</div>"
    )
    starters = [
        "What is the latest temperature in Chennai?",
        "Average humidity in Bengaluru over last 6 hours?",
        "Compare temperature between Chennai and Mumbai",
        "Which city had the highest wind speed today?",
    ]
    p_cols = st.columns(2)
    for idx, prompt_text in enumerate(starters):
        col = p_cols[idx % 2]
        if col.button(prompt_text, key=f"starter_{idx}", use_container_width=True):
            st.session_state.pending_prompt = prompt_text
            st.rerun()


# ------------------------------------------------------------------------------
# Render Conversation Feed
# ------------------------------------------------------------------------------
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.write(msg["content"])
    else:
        with st.chat_message("assistant", avatar="☁"):
            details = msg.get("details", {})
            latency = details.get("latency_ms", 0)
            freshness = details.get("freshness", {})
            is_stale = freshness.get("is_stale", False)
            provenance = details.get("source_timestamps", []) or details.get(
                "provenance_timestamps", []
            )
            analytics = details.get("analytics", {})
            qu = details.get("query_understanding", {})
            intent = (qu.get("intent") or details.get("intent") or "retrieval").upper()

            # Staleness Badge HTML
            guardrail_info = details.get("guardrail", {})
            has_data = freshness.get("has_data", True) and bool(
                details.get("retrieved_document_ids") or provenance or details.get("reading")
            )
            age_min = freshness.get("age_minutes")
            if guardrail_info.get("blocked") or intent == "BLOCKED":
                staleness_html = "<span class='badge badge-stale'>GUARDRAIL BLOCKED</span>"
            elif not has_data:
                staleness_html = "<span class='badge' style='background:#27272A; color:#A1A1AA;'>NO OBSERVATIONS</span>"
            elif is_stale:
                staleness_html = (
                    f"<span class='badge badge-stale'>▲ STALE ({int(age_min)}m ago)</span>"
                    if age_min is not None
                    else "<span class='badge badge-stale'>▲ STALE (>20m)</span>"
                )
            else:
                staleness_html = "<span class='badge badge-fresh'>● FRESH (&le;20m)</span>"

            # Top Badge Bar
            render_html(
                f"""<div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;'>
                    <span class='badge badge-intent'>{intent}</span>
                    {staleness_html}
                </div>"""
            )

            # Hero KPI if aggregation was computed
            hero_kpi = extract_hero_kpi(details)
            if hero_kpi:
                render_html(
                    f"""<div class='kpi-hero-box'>
                        <div class='kpi-label'>{hero_kpi['label']}</div>
                        <div class='kpi-value-row'>
                            <span class='kpi-number'>{hero_kpi['value']}</span>
                            <span class='kpi-unit'>{hero_kpi['unit']}</span>
                        </div>
                        <div class='kpi-subtext'>{hero_kpi['sub']}</div>
                    </div>"""
                )

            # Main text & Data Note Separation
            main_text, data_note = parse_content_and_note(msg["content"])

            # Render Main Markdown content (Tables, bold text, bullets)
            st.markdown(main_text)

            # Styled Data Note Callout if present
            if data_note:
                render_html(
                    f"""<div class='callout-box'>
                        <div class='callout-title'>⚠ DATA TRANSPARENCY NOTICE</div>
                        <div class='callout-content'>{format_callout_html(data_note)}</div>
                    </div>"""
                )

            # Observation timeline chips
            if provenance:
                chip_list = format_timestamp_chips(provenance)
                chips_html = "".join(f"<span class='timeline-chip'>{c}</span>" for c in chip_list[:12])
                render_html(
                    f"""<div class='timeline-section'>
                        <span class='timeline-title'>Observations:</span>
                        {chips_html}
                    </div>"""
                )

            # Footer
            st.caption(f"⚡ {latency:.0f} ms • Source: Open-Meteo • Qdrant Vectorstore")

            # Technical details expander
            if analytics or provenance or qu:
                with st.expander("Inspect Grounding, Arithmetic & Document IDs"):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**Deterministic Python Analytics:**")
                        if analytics:
                            st.json(analytics)
                        else:
                            render_html(
                                "<span style='color:#71717A; font-size:0.8rem;'>Direct observation retrieval (no aggregation required).</span>"
                            )
                    with c2:
                        st.markdown("**Query Understanding Extraction:**")
                        st.json(qu)

                    doc_ids = details.get("retrieved_document_ids", [])
                    if doc_ids:
                        st.markdown("**Retrieved Qdrant Point UUIDs:**")
                        st.code("\n".join(doc_ids), language="text")


# ------------------------------------------------------------------------------
# Chat Input & Real-Time Token Streaming Execution
# ------------------------------------------------------------------------------
user_input = st.chat_input("Ask any weather question (e.g. Compare temperature between Chennai and Mumbai)...")
prompt_to_run = active_prompt or user_input

if prompt_to_run and prompt_to_run.strip():
    clean_prompt = prompt_to_run.strip()

    # Append user question
    st.session_state.messages.append({"role": "user", "content": clean_prompt})

    # Render user bubble immediately
    with st.chat_message("user"):
        st.write(clean_prompt)

    try:
        # Auto-refresh city from Open-Meteo if missing or stale (>20m)
        with st.spinner("Checking real-time weather observations..."):
            auto_refresh_city_if_stale(clean_prompt)

        # Format history
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]
        ]

        # Single-request SSE token + metadata stream
        response_data: Dict[str, Any] = {}
        with st.chat_message("assistant", avatar="☁"):
            streamed_text = st.write_stream(
                stream_rag_sse(
                    clean_prompt,
                    history,
                    st.session_state.get("conversation_id"),
                    response_data,
                )
            )

        if not response_data:
            response_data = query_rag_backend(
                clean_prompt, history, st.session_state.get("conversation_id")
            )
        answer_text = clean_display_text(
            response_data.get("answer") or streamed_text or "No response generated."
        )

        # Persist assistant message with telemetry and metadata
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer_text,
                "details": response_data,
            }
        )
        st.rerun()

    except Exception as err:
        err_msg = f"Error communicating with Weather RAG service: {err}"
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": err_msg,
                "details": {},
            }
        )
        st.rerun()
