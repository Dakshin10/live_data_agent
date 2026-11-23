"""Weather Intelligence Chatbot - Streamlit UI.

High-End Minimalist Black, Grey, and White Chatbot interface.
Features KPI highlight callouts, discrete observation timeline chips,
styled data transparency banners, deterministic Python arithmetic, and grounded RAG.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

import httpx
import streamlit as st

# ------------------------------------------------------------------------------
# Page Setup
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Weather AI",
    page_icon="☁",
    layout="centered",
    initial_sidebar_state="collapsed",
)

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

# ------------------------------------------------------------------------------
# Premium Black, Grey & White Monochrome Styling
# ------------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

/* Global Reset & Theme */
html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"], .main, .block-container, section[data-testid="stMain"] {
    background-color: #000000 !important;
    color: #EDEDED !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    -webkit-font-smoothing: antialiased !important;
}

/* Hide Default Chrome */
header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"], .stDeployButton,
div[data-testid="stSidebarCollapsedControl"], section[data-testid="stSidebar"] {
    display: none !important;
}

/* Centered Container */
.block-container {
    max-width: 840px !important;
    padding-top: 2rem !important;
    padding-bottom: 6.5rem !important;
}

/* Chat Input Bar */
[data-testid="stChatInput"] {
    background-color: rgba(0, 0, 0, 0.95) !important;
    border-top: 1px solid #1A1A1F !important;
    backdrop-filter: blur(12px) !important;
    padding-top: 12px !important;
    padding-bottom: 12px !important;
}
[data-testid="stChatInput"] textarea {
    background-color: #0C0C0F !important;
    border: 1px solid #24242A !important;
    color: #FFFFFF !important;
    border-radius: 14px !important;
    font-size: 0.94rem !important;
    padding: 13px 18px !important;
    transition: all 0.2s ease !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #52525B !important;
    box-shadow: 0 0 0 1px #52525B !important;
    background-color: #101014 !important;
}
[data-testid="stChatInput"] button {
    color: #000000 !important;
    background-color: #FFFFFF !important;
    border-radius: 9px !important;
}

/* User Message Styling (Right Aligned) */
.user-msg-row {
    display: flex;
    justify-content: flex-end;
    margin-bottom: 1.4rem;
}
.user-bubble {
    background-color: #141418;
    border: 1px solid #27272E;
    border-radius: 16px 16px 4px 16px;
    padding: 13px 18px;
    max-width: 82%;
    color: #FFFFFF;
    font-size: 0.96rem;
    line-height: 1.5;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.25);
}

/* Assistant Message Card */
.assistant-card {
    background-color: #0A0A0D;
    border: 1px solid #1E1E24;
    border-radius: 16px;
    padding: 22px 24px;
    margin-bottom: 1.6rem;
    box-shadow: 0 4px 24px rgba(0, 0, 0, 0.35);
}

/* Assistant Header */
.assistant-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 16px;
    padding-bottom: 12px;
    border-bottom: 1px solid #17171C;
}
.agent-title-group {
    display: flex;
    align-items: center;
    gap: 8px;
}
.agent-avatar {
    width: 24px;
    height: 24px;
    background-color: #18181C;
    border: 1px solid #2C2C34;
    border-radius: 6px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.75rem;
    color: #FFFFFF;
}
.agent-name {
    font-weight: 600;
    font-size: 0.88rem;
    color: #FFFFFF;
    letter-spacing: -0.01em;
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
    padding: 16px 20px;
    margin: 14px 0 16px 0;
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
    font-size: 2.2rem;
    font-weight: 700;
    color: #FFFFFF;
    letter-spacing: -0.03em;
    line-height: 1.1;
}
.kpi-unit {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.25rem;
    font-weight: 500;
    color: #A1A1AA;
}
.kpi-subtext {
    font-size: 0.78rem;
    color: #71717A;
    margin-top: 2px;
}

/* Text & Body Content */
.assistant-body {
    font-size: 0.96rem;
    line-height: 1.65;
    color: #E4E4E7;
    margin-bottom: 12px;
}
.assistant-body p {
    margin-bottom: 8px;
}

/* Notice / Callout Box */
.callout-box {
    background-color: #100D09;
    border-left: 3px solid #D97706;
    border-top: 1px solid #241A0E;
    border-right: 1px solid #241A0E;
    border-bottom: 1px solid #241A0E;
    border-radius: 0 8px 8px 0;
    padding: 12px 16px;
    margin: 14px 0 10px 0;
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
    font-size: 0.84rem;
    color: #D4D4D8;
    line-height: 1.5;
}

/* Observation Timeline Chips */
.timeline-section {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    margin-top: 14px;
    padding-top: 12px;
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

/* Meta Footer */
.assistant-footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 14px;
    padding-top: 10px;
    border-top: 1px solid #141418;
    font-size: 0.74rem;
    color: #52525B;
    font-family: 'JetBrains Mono', monospace;
}

/* Starter Prompts */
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

/* Expander */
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
        with httpx.Client(timeout=4.0) as client:
            resp = client.get(f"{API_BASE_URL}/cities")
            if resp.status_code == 200:
                return resp.json().get("cities", [])
    except Exception:
        pass
    return []


def auto_ingest_city_if_needed(question: str) -> None:
    """Detect if the user asks about an unindexed city and ingest it automatically."""
    known_cities = [c.lower() for c in fetch_available_cities()]
    matches = re.findall(
        r"\b(?:in|at|for|about|between|and)\s+([A-Za-z]+(?:\s+[A-Za-z]+)?)\b",
        question,
        re.IGNORECASE,
    )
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
        payload = {
            "question": question,
            "query": question,
            "conversation_history": history,
        }
        resp = client.post(f"{API_BASE_URL}/rag/query", json=payload)
        resp.raise_for_status()
        return resp.json()


# ------------------------------------------------------------------------------
# UI Helpers for Parsing & Formatting Assistant Content
# ------------------------------------------------------------------------------
def parse_content_and_note(text: str) -> Tuple[str, Optional[str]]:
    """Separate the main prose answer from the 'Data note:' staleness warning."""
    # Match 'Data note:' or 'Note:'
    match = re.search(r"\n*(?:Data note|Note):\s*(.*)", text, re.IGNORECASE | re.DOTALL)
    if match:
        main_part = text[: match.start()].strip()
        note_part = match.group(1).strip()
        return main_part, note_part
    return text.strip(), None


def format_timestamp_chips(timestamps: List[str]) -> List[str]:
    """Convert full UTC ISO timestamps into compact HH:MM chips."""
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
    st.markdown(
        """
        <div style='margin-bottom: 1.5rem;'>
            <div style='display:flex; align-items:center; gap:8px;'>
                <span style='font-size:1.4rem; font-weight:700; color:#FFFFFF; letter-spacing:-0.03em;'>Weather Intelligence AI</span>
                <span class='badge' style='background:#18181B; border:1px solid #2E2E36; color:#A1A1AA;'>RAG + Python Math</span>
            </div>
            <div style='font-size:0.84rem; color:#71717A; margin-top:3px;'>
                Grounded weather retrieval, deterministic analytics, and 20-minute freshness tracking.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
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

active_prompt = None
if "pending_prompt" in st.session_state and st.session_state.pending_prompt:
    active_prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if not st.session_state.messages and not active_prompt:
    st.markdown(
        "<div style='font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: #52525B; margin-bottom: 8px;'>Suggested Queries</div>",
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


# ------------------------------------------------------------------------------
# Render Conversation Feed
# ------------------------------------------------------------------------------
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(
            f"""
            <div class='user-msg-row'>
                <div class='user-bubble'>
                    {msg["content"]}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        details = msg.get("details", {})
        latency = details.get("latency_ms", 0)
        freshness = details.get("freshness", {})
        is_stale = freshness.get("is_stale", False)
        provenance = details.get("source_timestamps", []) or details.get("provenance_timestamps", [])
        analytics = details.get("analytics", {})
        qu = details.get("query_understanding", {})
        intent = (qu.get("intent") or details.get("intent") or "retrieval").upper()

        # Staleness Badge
        age_min = freshness.get("age_minutes")
        if is_stale:
            staleness_html = (
                f"<span class='badge badge-stale'>▲ STALE ({int(age_min)}m ago)</span>"
                if age_min is not None
                else "<span class='badge badge-stale'>▲ STALE (>20m)</span>"
            )
        else:
            staleness_html = "<span class='badge badge-fresh'>● FRESH (&le;20m)</span>"

        # Content parsing: separate main answer from data note
        raw_text = msg["content"]
        main_text, data_note = parse_content_and_note(raw_text)

        # Check for Hero KPI
        hero_kpi = extract_hero_kpi(details)
        hero_kpi_html = ""
        if hero_kpi:
            hero_kpi_html = f"""
            <div class='kpi-hero-box'>
                <div class='kpi-label'>{hero_kpi['label']}</div>
                <div class='kpi-value-row'>
                    <span class='kpi-number'>{hero_kpi['value']}</span>
                    <span class='kpi-unit'>{hero_kpi['unit']}</span>
                </div>
                <div class='kpi-subtext'>{hero_kpi['sub']}</div>
            </div>
            """

        # Callout note for staleness if present
        data_note_html = ""
        if data_note:
            data_note_html = f"""
            <div class='callout-box'>
                <div class='callout-title'>⚠ DATA TRANSPARENCY NOTICE</div>
                <div class='callout-content'>{data_note}</div>
            </div>
            """

        # Timeline chips for timestamps
        timeline_html = ""
        if provenance:
            chip_list = format_timestamp_chips(provenance)
            chips_rendered = "".join(f"<span class='timeline-chip'>{c}</span>" for c in chip_list[:12])
            timeline_html = f"""
            <div class='timeline-section'>
                <span class='timeline-title'>Observations:</span>
                {chips_rendered}
            </div>
            """

        st.markdown(
            f"""
            <div class='assistant-card'>
                <div class='assistant-header'>
                    <div class='agent-title-group'>
                        <div class='agent-avatar'>☁</div>
                        <span class='agent-name'>Weather Intelligence</span>
                        <span class='badge badge-intent'>{intent}</span>
                    </div>
                    <div style='display:flex; align-items:center; gap:8px;'>
                        {staleness_html}
                    </div>
                </div>

                {hero_kpi_html}

                <div class='assistant-body'>
                    {main_text}
                </div>

                {data_note_html}
                {timeline_html}

                <div class='assistant-footer'>
                    <span>Source: Open-Meteo &bull; Qdrant Vectorstore</span>
                    <span>⚡ {latency:.0f} ms</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Expander for Deep Technical Grounding
        if analytics or provenance or qu:
            with st.expander("Inspect Grounding, Arithmetic & Document IDs"):
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Deterministic Python Analytics:**")
                    if analytics:
                        st.json(analytics)
                    else:
                        st.markdown("<span style='color:#71717A; font-size:0.8rem;'>Direct observation retrieval (no aggregation required).</span>", unsafe_allow_html=True)
                with c2:
                    st.markdown("**Query Understanding Extraction:**")
                    st.json(qu)

                doc_ids = details.get("retrieved_document_ids", [])
                if doc_ids:
                    st.markdown("**Retrieved Qdrant Point UUIDs:**")
                    st.code("\n".join(doc_ids), language="text")


# ------------------------------------------------------------------------------
# Chat Input & Query Execution
# ------------------------------------------------------------------------------
user_input = st.chat_input("Ask any weather question (e.g. Average humidity in Bengaluru)...")
prompt_to_run = active_prompt or user_input

if prompt_to_run and prompt_to_run.strip():
    clean_prompt = prompt_to_run.strip()

    # Append user question
    st.session_state.messages.append({"role": "user", "content": clean_prompt})

    with st.spinner("Analyzing weather observations & computing analytics..."):
        try:
            # Auto-ingest city if mentioned and not currently indexed
            auto_ingest_city_if_needed(clean_prompt)

            # Format history
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]
            ]

            # Query backend
            response_data = query_rag_backend(clean_prompt, history)
            answer_text = response_data.get("answer", "No response generated.")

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
