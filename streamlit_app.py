"""Weather Intelligence Chatbot - Streamlit UI.

Minimalist Black, Grey, and White Chatbot interface.
Connects to the Weather Metrics RAG backend, with automatic on-demand
city ingestion, deterministic Python analytics, and grounded LLM answers.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional

import httpx
import streamlit as st

# ------------------------------------------------------------------------------
# Page Setup
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Weather AI Chat",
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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

/* Global Reset */
html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"], .main, .block-container, section[data-testid="stMain"] {
    background-color: #000000 !important;
    color: #FFFFFF !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* Hide Streamlit Header, Footer & MainMenu */
header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"], .stDeployButton,
div[data-testid="stSidebarCollapsedControl"], section[data-testid="stSidebar"] {
    display: none !important;
}

/* Main Container Sizing */
.block-container {
    max-width: 820px !important;
    padding-top: 2rem !important;
    padding-bottom: 6rem !important;
}

/* Chat Input Styling */
[data-testid="stChatInput"] {
    background-color: #000000 !important;
    border-top: 1px solid #1F1F24 !important;
    padding-top: 10px !important;
}
[data-testid="stChatInput"] textarea {
    background-color: #0F0F12 !important;
    border: 1px solid #27272A !important;
    color: #FFFFFF !important;
    border-radius: 12px !important;
    font-size: 0.95rem !important;
    padding: 12px 16px !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #FFFFFF !important;
    box-shadow: 0 0 0 1px #FFFFFF !important;
}
[data-testid="stChatInput"] button {
    color: #000000 !important;
    background-color: #FFFFFF !important;
    border-radius: 8px !important;
}

/* Chat Messages */
[data-testid="stChatMessage"] {
    background-color: transparent !important;
    padding: 12px 0 !important;
}

/* User Message Bubble */
.user-bubble {
    background-color: #141418;
    border: 1px solid #27272A;
    border-radius: 14px;
    padding: 14px 18px;
    color: #FFFFFF;
    font-size: 0.98rem;
    line-height: 1.5;
    margin-bottom: 12px;
}

/* Assistant Message Bubble */
.assistant-bubble {
    background-color: #0A0A0D;
    border: 1px solid #1F1F24;
    border-radius: 14px;
    padding: 16px 20px;
    color: #F4F4F5;
    font-size: 0.98rem;
    line-height: 1.6;
    margin-bottom: 14px;
}

/* Meta Footer in Assistant Message */
.meta-footer {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid #1B1B20;
    font-size: 0.76rem;
    color: #71717A;
    font-family: 'JetBrains Mono', monospace;
}

/* Badges */
.badge {
    display: inline-flex;
    align-items: center;
    padding: 2px 8px;
    border-radius: 9999px;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.03em;
}
.badge-fresh {
    background-color: #18181B;
    color: #FFFFFF;
    border: 1px solid #3F3F46;
}
.badge-stale {
    background-color: #141416;
    color: #A1A1AA;
    border: 1px solid #27272A;
}

/* Suggestion Buttons */
.stButton > button {
    background-color: #0F0F12 !important;
    color: #D4D4D8 !important;
    border: 1px solid #222228 !important;
    border-radius: 20px !important;
    font-size: 0.82rem !important;
    padding: 6px 14px !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    background-color: #1C1C22 !important;
    border-color: #3F3F46 !important;
    color: #FFFFFF !important;
}

/* Technical Details Expander */
div[data-testid="stExpander"] {
    background-color: #08080A !important;
    border: 1px solid #1B1B20 !important;
    border-radius: 8px !important;
    margin-top: 8px !important;
}
div[data-testid="stExpander"] details summary {
    font-size: 0.78rem !important;
    color: #71717A !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------------------
# Backend Communication & Auto-Ingestion
# ------------------------------------------------------------------------------
def fetch_available_cities() -> List[str]:
    try:
        with httpx.Client(timeout=4.0) as client:
            resp = client.get(f"{API_BASE_URL}/cities")
            if resp.status_code == 200:
                return resp.json().get("cities", [])
    except Exception:
        pass
    return []


def auto_ingest_city_if_needed(question: str) -> None:
    """Detect if the user is asking about a specific city that is not yet indexed,
    and automatically ingest it from Open-Meteo in real time."""
    known_cities = [c.lower() for c in fetch_available_cities()]

    # Match common city query patterns (e.g. "in Paris", "for Tokyo", "at London")
    matches = re.findall(r"\b(?:in|at|for|about|between|and)\s+([A-Za-z]+(?:\s+[A-Za-z]+)?)\b", question, re.IGNORECASE)
    common_stops = {"the", "a", "an", "yesterday", "today", "tomorrow", "last", "past", "next"}

    for candidate in matches:
        candidate_clean = candidate.strip()
        if candidate_clean.lower() in common_stops or len(candidate_clean) < 3:
            continue
        if candidate_clean.lower() not in known_cities:
            try:
                with httpx.Client(timeout=20.0) as client:
                    client.post(
                        f"{API_BASE_URL}/ingest/{candidate_clean}",
                        params={"past_days": 1, "forecast_days": 1},
                    )
            except Exception:
                pass


def query_rag_backend(question: str, history: List[Dict[str, str]]) -> Dict[str, Any]:
    with httpx.Client(timeout=60.0) as client:
        payload = {"question": question, "query": question, "conversation_history": history}
        resp = client.post(f"{API_BASE_URL}/rag/query", json=payload)
        resp.raise_for_status()
        return resp.json()


# ------------------------------------------------------------------------------
# Header & Controls
# ------------------------------------------------------------------------------
h_col1, h_col2 = st.columns([5, 1])
with h_col1:
    st.markdown(
        """
        <div style='margin-bottom: 1.2rem;'>
            <div style='font-size: 1.5rem; font-weight: 700; color: #FFFFFF; letter-spacing: -0.03em;'>
                Weather Intelligence AI
            </div>
            <div style='font-size: 0.86rem; color: #71717A; margin-top: 2px;'>
                Deterministic Python analytics & grounded RAG across global weather observations.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with h_col2:
    if st.button("Clear", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ------------------------------------------------------------------------------
# Chat History State
# ------------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# If conversation is empty, display helpful starter pills
if not st.session_state.messages:
    st.markdown(
        "<div style='font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; color: #52525B; margin-bottom: 8px;'>Suggested Queries</div>",
        unsafe_allow_html=True,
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

# Check for starter button click
active_prompt = None
if "pending_prompt" in st.session_state and st.session_state.pending_prompt:
    active_prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

# ------------------------------------------------------------------------------
# Render Conversation
# ------------------------------------------------------------------------------
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(
            f"""
            <div class='user-bubble'>
                {msg["content"]}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        details = msg.get("details", {})
        latency = details.get("latency_ms", 0)
        freshness = details.get("freshness", {})
        is_stale = freshness.get("is_stale", False)
        provenance = details.get("provenance_timestamps", [])
        analytics = details.get("analytics", {})

        staleness_tag = (
            "<span class='badge badge-stale'>STALE (>20m)</span>"
            if is_stale
            else "<span class='badge badge-fresh'>FRESH</span>"
        )

        provenance_str = " • ".join(provenance[:2]) if provenance else "Source: Open-Meteo"

        st.markdown(
            f"""
            <div class='assistant-bubble'>
                <div>{msg["content"]}</div>
                <div class='meta-footer'>
                    {staleness_tag}
                    <span>{provenance_str}</span>
                    <span style='margin-left: auto;'>{latency:.0f} ms</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Technical details toggle (collapsible)
        if analytics or provenance:
            with st.expander("Technical Grounding & Arithmetic Breakdown"):
                if analytics:
                    st.markdown("**Deterministic Python Analytics:**")
                    st.json(analytics)
                if provenance:
                    st.markdown("**Observation Timestamps (UTC):**")
                    st.code("\n".join(provenance), language="text")

# ------------------------------------------------------------------------------
# Chat Input & Execution
# ------------------------------------------------------------------------------
user_input = st.chat_input("Ask a weather question (e.g., Current temperature in Chennai)...")
prompt_to_run = active_prompt or user_input

if prompt_to_run and prompt_to_run.strip():
    clean_prompt = prompt_to_run.strip()

    # Append user question
    st.session_state.messages.append({"role": "user", "content": clean_prompt})

    # Render user message immediately
    st.markdown(
        f"""
        <div class='user-bubble'>
            {clean_prompt}
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.spinner("Analyzing weather observations..."):
        try:
            # Auto-ingest city if mentioned and not currently in database
            auto_ingest_city_if_needed(clean_prompt)

            # Format previous history
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]
            ]

            # Query backend
            response_data = query_rag_backend(clean_prompt, history)
            answer_text = response_data.get("answer", "No answer could be retrieved.")

            # Append assistant message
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
