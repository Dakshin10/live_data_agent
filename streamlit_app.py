"""Weather Metrics RAG Intelligence Platform - Streamlit UI.

Minimalist Black, Grey, and White monochrome interface for natural-language
weather querying, deterministic analytics, real-time weather monitoring,
and on-demand global city ingestion.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import httpx
import pandas as pd
import streamlit as st

# ------------------------------------------------------------------------------
# Page Configuration & Metadata
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Weather Metrics RAG",
    page_icon="☁",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

# ------------------------------------------------------------------------------
# Strict Black, Grey & White Monochrome Design System
# ------------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
/* Global Reset & Typography */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"], .main, .block-container, section[data-testid="stMain"] {
    background-color: #000000 !important;
    color: #FFFFFF !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background-color: #0A0A0C !important;
    border-right: 1px solid #1F1F23 !important;
}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #A1A1AA !important;
}

/* Header & Titles */
h1, h2, h3, h4, h5, h6 {
    color: #FFFFFF !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em !important;
}

/* Tabs Styling - Clean Monochrome Pills */
div[data-baseweb="tab-list"] {
    background-color: #0D0D11 !important;
    border: 1px solid #1F1F23 !important;
    border-radius: 10px !important;
    padding: 4px !important;
    gap: 4px !important;
}
button[data-baseweb="tab"] {
    background: transparent !important;
    color: #8E8E93 !important;
    font-size: 0.9rem !important;
    font-weight: 500 !important;
    padding: 8px 18px !important;
    border-radius: 8px !important;
    border: none !important;
    transition: all 0.2s ease !important;
}
button[data-baseweb="tab"]:hover {
    color: #FFFFFF !important;
    background-color: #17171C !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #000000 !important;
    background-color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* Cards & Containers */
.weather-card {
    background-color: #0E0E12;
    border: 1px solid #222228;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 16px;
    transition: border-color 0.2s ease, transform 0.2s ease;
}
.weather-card:hover {
    border-color: #383842;
}

.weather-metric-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.2rem;
    font-weight: 700;
    color: #FFFFFF;
    line-height: 1.1;
    margin: 8px 0;
}
.weather-metric-lbl {
    font-size: 0.8rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #71717A;
}

/* Badges */
.badge {
    display: inline-flex;
    align-items: center;
    padding: 3px 10px;
    border-radius: 9999px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.02em;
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
.badge-intent {
    background-color: #27272A;
    color: #F4F4F5;
    font-family: 'JetBrains Mono', monospace;
}

/* Inputs, Textarea, Selectbox */
input, textarea, [data-baseweb="select"] > div {
    background-color: #0E0E12 !important;
    border: 1px solid #27272A !important;
    color: #FFFFFF !important;
    border-radius: 8px !important;
}
input:focus, textarea:focus, [data-baseweb="select"] > div:focus-within {
    border-color: #FFFFFF !important;
    box-shadow: 0 0 0 1px #FFFFFF !important;
}

/* Buttons */
.stButton > button {
    background-color: #FFFFFF !important;
    color: #000000 !important;
    font-weight: 600 !important;
    border: 1px solid #FFFFFF !important;
    border-radius: 8px !important;
    padding: 0.5rem 1.2rem !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    background-color: #E4E4E7 !important;
    border-color: #E4E4E7 !important;
    color: #000000 !important;
}
.stButton > button:active {
    background-color: #D4D4D8 !important;
}

/* Secondary / Outline Button */
.btn-secondary .stButton > button {
    background-color: #121216 !important;
    color: #FFFFFF !important;
    border: 1px solid #27272A !important;
}
.btn-secondary .stButton > button:hover {
    background-color: #1F1F24 !important;
    border-color: #3F3F46 !important;
}

/* Monospace Code / Provenance Box */
.provenance-box {
    background-color: #0A0A0D;
    border: 1px solid #1F1F23;
    border-radius: 8px;
    padding: 12px 16px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    color: #D4D4D8;
    margin-top: 12px;
}

/* Tables */
div[data-testid="stDataFrame"] {
    border: 1px solid #1F1F23 !important;
    border-radius: 8px !important;
    background-color: #0A0A0D !important;
}

/* Alerts / Expanders */
div[data-testid="stExpander"] {
    background-color: #0A0A0C !important;
    border: 1px solid #1F1F23 !important;
    border-radius: 8px !important;
}
div[data-testid="stExpander"] details summary {
    color: #D4D4D8 !important;
}

/* Divider */
hr {
    border-color: #1F1F23 !important;
    margin: 1.5rem 0 !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------------------
# API Helpers
# ------------------------------------------------------------------------------
@st.cache_data(ttl=10)
def fetch_health(base_url: str) -> Dict[str, Any]:
    try:
        with httpx.Client(timeout=4.0) as client:
            resp = client.get(f"{base_url}/health")
            if resp.status_code == 200:
                return resp.json()
    except Exception as exc:
        return {"status": "error", "message": str(exc)}
    return {"status": "error", "message": "Non-200 status code"}


@st.cache_data(ttl=15)
def fetch_cities(base_url: str) -> List[str]:
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{base_url}/cities")
            if resp.status_code == 200:
                return resp.json().get("cities", [])
    except Exception:
        pass
    return []


@st.cache_data(ttl=30)
def fetch_current_weather(base_url: str, city: str) -> Optional[Dict[str, Any]]:
    try:
        with httpx.Client(timeout=6.0) as client:
            resp = client.get(f"{base_url}/weather/current", params={"city": city})
            if resp.status_code == 200:
                return resp.json()
    except Exception:
        pass
    return None


def execute_rag_query(base_url: str, query: str, history: List[Dict[str, str]]) -> Dict[str, Any]:
    with httpx.Client(timeout=60.0) as client:
        payload = {"query": query, "conversation_history": history}
        resp = client.post(f"{base_url}/rag/query", json=payload)
        resp.raise_for_status()
        return resp.json()


def trigger_ingest(base_url: str, city: str, past_days: int = 1, forecast_days: int = 1) -> Dict[str, Any]:
    with httpx.Client(timeout=45.0) as client:
        resp = client.post(
            f"{base_url}/ingest/{city}",
            params={"past_days": past_days, "forecast_days": forecast_days},
        )
        resp.raise_for_status()
        return resp.json()


def fetch_comparison(base_url: str, city1: str, city2: str, metric: str) -> Optional[Dict[str, Any]]:
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(
                f"{base_url}/analytics/compare",
                params={"city1": city1, "city2": city2, "metric": metric},
            )
            if resp.status_code == 200:
                return resp.json()
    except Exception:
        pass
    return None


def fetch_rankings(base_url: str, metric: str) -> Optional[Dict[str, Any]]:
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{base_url}/analytics/ranking", params={"metric": metric})
            if resp.status_code == 200:
                return resp.json()
    except Exception:
        pass
    return None


# ------------------------------------------------------------------------------
# Sidebar Navigation & Telemetry
# ------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Weather RAG Platform")
    st.markdown(
        "<span style='color:#71717A; font-size:0.85rem;'>Grounded Retrieval-Augmented Generation & Deterministic Analytics</span>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # API Connection Check
    health = fetch_health(API_BASE_URL)
    if health.get("status") == "healthy":
        st.markdown(
            f"""
            <div style='background-color:#0D0D11; border:1px solid #1F1F23; border-radius:8px; padding:12px; margin-bottom:15px;'>
                <div style='display:flex; align-items:center; justify-content:space-between;'>
                    <span style='font-size:0.8rem; color:#A1A1AA; text-transform:uppercase; letter-spacing:0.05em;'>Backend API</span>
                    <span class='badge badge-fresh'>● ONLINE</span>
                </div>
                <div style='margin-top:6px; font-size:0.75rem; color:#71717A; font-family:monospace;'>{API_BASE_URL}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div style='background-color:#140C0C; border:1px solid #361717; border-radius:8px; padding:12px; margin-bottom:15px;'>
                <div style='display:flex; align-items:center; justify-content:space-between;'>
                    <span style='font-size:0.8rem; color:#F87171; text-transform:uppercase;'>Backend API</span>
                    <span class='badge badge-stale'>● OFFLINE</span>
                </div>
                <div style='margin-top:6px; font-size:0.75rem; color:#A1A1AA;'>Make sure FastAPI is running on port 8000.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Indexed Cities Count
    available_cities = fetch_cities(API_BASE_URL)
    st.markdown(f"**Indexed Locations ({len(available_cities)})**")
    if available_cities:
        for c in available_cities:
            st.markdown(f"- `{c}`")
    else:
        st.markdown(
            "<span style='color:#71717A; font-size:0.8rem;'>No cities indexed yet. Use the On-Demand Ingest tab.</span>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    if st.button("↻ Refresh System Cache", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.markdown("---")
    st.markdown(
        """
        <div style='font-size:0.75rem; color:#52525B;'>
            <b>Architecture:</b><br>
            • Vectorstore: Qdrant Local<br>
            • Embeddings: BGE-small-en-v1.5<br>
            • LLM: Groq / Llama 3.3<br>
            • Data: Open-Meteo API<br>
            • Staleness Rule: 20-minute threshold
        </div>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------------------
# Main Application Content
# ------------------------------------------------------------------------------
tab_chat, tab_cards, tab_analytics, tab_ingest = st.tabs(
    ["💬 RAG Assistant", "📊 Current Weather", "⚖️ Comparison & Rankings", "🌍 On-Demand Ingest"]
)

# ==============================================================================
# TAB 1: RAG Weather Chat & Natural Language Intelligence
# ==============================================================================
with tab_chat:
    st.markdown("## Weather Intelligence Search")
    st.markdown(
        "<p style='color:#A1A1AA; font-size:0.95rem; margin-top:-8px;'>"
        "Ask natural-language questions across cities, time windows, and weather metrics. "
        "Retrieval is grounded in Qdrant; arithmetic is deterministically computed in Python."
        "</p>",
        unsafe_allow_html=True,
    )

    # Sample query prompts
    st.markdown("<span style='font-size:0.8rem; color:#71717A; text-transform:uppercase;'>Example Prompts:</span>", unsafe_allow_html=True)
    sample_cols = st.columns(4)
    sample_queries = [
        "What is the latest temperature in Chennai?",
        "Average humidity in Bengaluru over last 6 hours",
        "Compare temperature between Chennai and Mumbai",
        "Which city had the highest wind speed today?",
    ]

    selected_prompt = None
    for i, q in enumerate(sample_queries):
        with sample_cols[i]:
            if st.button(q, key=f"sample_{i}", use_container_width=True):
                selected_prompt = q

    # Session State for Conversation History
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Chat Input Box
    user_query = st.text_input(
        "Ask a weather question:",
        value=selected_prompt or "",
        placeholder="e.g., What was the average temperature in Chennai over the last 6 hours?",
        key="main_chat_input",
    )

    col_submit, col_clear = st.columns([1, 6])
    with col_submit:
        submit_btn = st.button("Ask Assistant", use_container_width=True)
    with col_clear:
        if st.button("Clear Conversation", use_container_width=False):
            st.session_state.messages = []
            st.rerun()

    # Process Query
    if submit_btn and user_query.strip():
        # Append User Message
        st.session_state.messages.append({"role": "user", "content": user_query.strip()})

        with st.spinner("Retrieving weather observations and calculating analytics..."):
            try:
                # Format history
                conv_history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[:-1]
                ]
                result = execute_rag_query(API_BASE_URL, user_query.strip(), conv_history)

                # Append Assistant Response with Metadata
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result.get("answer", "No answer generated."),
                        "details": result,
                    }
                )
            except Exception as err:
                st.error(f"Failed to query Weather RAG service: {err}")

    # Render Conversation Feed
    st.markdown("---")
    for msg in reversed(st.session_state.messages):
        if msg["role"] == "user":
            st.markdown(
                f"""
                <div style='background-color:#121216; border:1px solid #27272A; border-radius:10px; padding:14px 18px; margin-bottom:12px;'>
                    <span style='font-size:0.75rem; text-transform:uppercase; color:#71717A; font-weight:600;'>User Question</span>
                    <div style='font-size:1.05rem; color:#FFFFFF; margin-top:4px; font-weight:500;'>{msg["content"]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            details = msg.get("details", {})
            latency = details.get("latency_ms", 0)
            qu = details.get("query_understanding", {})
            freshness = details.get("freshness", {})
            analytics = details.get("analytics", {})
            provenance = details.get("provenance_timestamps", [])

            # Staleness Pill
            is_stale = freshness.get("is_stale", False)
            staleness_badge = (
                "<span class='badge badge-stale'>● STALE DATA (>20m)</span>"
                if is_stale
                else "<span class='badge badge-fresh'>● FRESH OBSERVATIONS</span>"
            )

            intent_name = qu.get("intent", "retrieval")
            cities_found = ", ".join(qu.get("cities", [])) or "All Indexed"

            st.markdown(
                f"""
                <div style='background-color:#0A0A0E; border:1px solid #1F1F24; border-radius:10px; padding:18px; margin-bottom:16px;'>
                    <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;'>
                        <div style='display:flex; gap:8px; align-items:center;'>
                            <span class='badge badge-intent'>{intent_name.upper()}</span>
                            <span style='font-size:0.8rem; color:#A1A1AA;'>City: <b style='color:#FFFFFF;'>{cities_found}</b></span>
                        </div>
                        <div style='display:flex; gap:8px; align-items:center;'>
                            {staleness_badge}
                            <span style='font-size:0.75rem; font-family:monospace; color:#71717A;'>{latency:.0f} ms</span>
                        </div>
                    </div>
                    <div style='font-size:1.05rem; line-height:1.6; color:#F4F4F5;'>
                        {msg["content"]}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Technical Inspection Dropdown
            with st.expander("Technical Grounding, Math & Source Provenance Details"):
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Deterministic Python Analytics:**")
                    if analytics:
                        st.json(analytics)
                    else:
                        st.markdown("<span style='color:#71717A; font-size:0.85rem;'>Direct latest observation / no aggregation required.</span>", unsafe_allow_html=True)
                with c2:
                    st.markdown("**Query Understanding Extraction:**")
                    st.json(qu)

                if provenance:
                    st.markdown("**Grounding Source Observation Timestamps (UTC):**")
                    st.code("\n".join(provenance), language="text")


# ==============================================================================
# TAB 2: Live City Weather Overview Cards
# ==============================================================================
with tab_cards:
    st.markdown("## Current Observations Across Indexed Cities")
    st.markdown(
        "<p style='color:#A1A1AA; font-size:0.95rem; margin-top:-8px;'>"
        "Latest recorded weather metrics retrieved directly via payload timestamp filtering (no vector cosine approximation)."
        "</p>",
        unsafe_allow_html=True,
    )

    if not available_cities:
        st.info("No cities are currently indexed. Go to the 'On-Demand Ingest' tab to add cities.")
    else:
        # Render a 3-column grid of cards
        cols_per_row = 3
        for i in range(0, len(available_cities), cols_per_row):
            row_cities = available_cities[i : i + cols_per_row]
            card_cols = st.columns(cols_per_row)
            for j, city_name in enumerate(row_cities):
                with card_cols[j]:
                    data = fetch_current_weather(API_BASE_URL, city_name)
                    if data and data.get("status") == "success":
                        obs = data.get("observation", {})
                        fresh = data.get("freshness", {})
                        is_stale = fresh.get("is_stale", False)
                        fresh_label = (
                            "<span class='badge badge-stale'>STALE</span>"
                            if is_stale
                            else "<span class='badge badge-fresh'>FRESH</span>"
                        )

                        temp = obs.get("temperature")
                        humidity = obs.get("humidity")
                        wind = obs.get("wind_speed")
                        rain = obs.get("rainfall", 0.0)
                        pressure = obs.get("pressure")
                        rec_at = obs.get("recorded_at_utc", "N/A")

                        st.markdown(
                            f"""
                            <div class='weather-card'>
                                <div style='display:flex; justify-content:space-between; align-items:flex-start;'>
                                    <div>
                                        <div style='font-size:1.3rem; font-weight:700; color:#FFFFFF;'>{city_name}</div>
                                        <div style='font-size:0.75rem; color:#71717A;'>Recorded: {rec_at}</div>
                                    </div>
                                    {fresh_label}
                                </div>
                                <div style='margin-top:14px;'>
                                    <div class='weather-metric-lbl'>Temperature</div>
                                    <div class='weather-metric-val'>{temp if temp is not None else 'N/A'} <span style='font-size:1.2rem; color:#71717A;'>°C</span></div>
                                </div>
                                <div style='display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-top:14px; border-top:1px solid #1F1F24; padding-top:12px;'>
                                    <div>
                                        <div class='weather-metric-lbl'>Humidity</div>
                                        <div style='font-family:monospace; font-size:1.1rem; color:#FFFFFF;'>{humidity if humidity is not None else 'N/A'}%</div>
                                    </div>
                                    <div>
                                        <div class='weather-metric-lbl'>Wind (10m)</div>
                                        <div style='font-family:monospace; font-size:1.1rem; color:#FFFFFF;'>{wind if wind is not None else 'N/A'} km/h</div>
                                    </div>
                                    <div>
                                        <div class='weather-metric-lbl'>Rainfall</div>
                                        <div style='font-family:monospace; font-size:1.1rem; color:#FFFFFF;'>{rain if rain is not None else '0.0'} mm</div>
                                    </div>
                                    <div>
                                        <div class='weather-metric-lbl'>Pressure</div>
                                        <div style='font-family:monospace; font-size:1.1rem; color:#FFFFFF;'>{pressure if pressure is not None else 'N/A'} hPa</div>
                                    </div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f"""
                            <div class='weather-card'>
                                <div style='font-size:1.2rem; font-weight:700; color:#FFFFFF;'>{city_name}</div>
                                <div style='color:#71717A; font-size:0.85rem; margin-top:10px;'>Observation unavailable</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )


# ==============================================================================
# TAB 3: Multi-City Analytics & Rankings
# ==============================================================================
with tab_analytics:
    st.markdown("## Deterministic Analytics & Leaderboard")
    st.markdown(
        "<p style='color:#A1A1AA; font-size:0.95rem; margin-top:-8px;'>"
        "Calculations computed strictly in Python to prevent LLM arithmetic hallucinations."
        "</p>",
        unsafe_allow_html=True,
    )

    if len(available_cities) < 2:
        st.warning("At least 2 cities must be indexed to perform comparisons and rankings.")
    else:
        an_col1, an_col2 = st.columns([1, 1], gap="large")

        # Section A: Head-to-Head Comparison
        with an_col1:
            st.markdown("### Side-by-Side City Comparison")
            c_sel1, c_sel2, m_sel = st.columns(3)
            with c_sel1:
                city_a = st.selectbox("City A", available_cities, index=0)
            with c_sel2:
                city_b = st.selectbox("City B", available_cities, index=min(1, len(available_cities) - 1))
            with m_sel:
                metric_cmp = st.selectbox("Metric", ["temperature", "humidity", "wind_speed", "precipitation"])

            if st.button("Compare Cities", use_container_width=True):
                cmp_result = fetch_comparison(API_BASE_URL, city_a, city_b, metric_cmp)
                if cmp_result and cmp_result.get("status") == "success":
                    diff = cmp_result.get("comparison", {})
                    v1 = diff.get("city1_value")
                    v2 = diff.get("city2_value")
                    delta = diff.get("absolute_difference")
                    pct = diff.get("percentage_difference")
                    higher = diff.get("higher_city", "Equal")

                    st.markdown(
                        f"""
                        <div class='weather-card' style='margin-top:15px;'>
                            <div style='display:flex; justify-content:space-between; align-items:center;'>
                                <div>
                                    <div class='weather-metric-lbl'>{city_a}</div>
                                    <div class='weather-metric-val'>{v1}</div>
                                </div>
                                <div style='font-size:1.5rem; color:#71717A;'>VS</div>
                                <div>
                                    <div class='weather-metric-lbl'>{city_b}</div>
                                    <div class='weather-metric-val'>{v2}</div>
                                </div>
                            </div>
                            <div style='margin-top:16px; border-top:1px solid #1F1F24; padding-top:12px;'>
                                <div style='display:flex; justify-content:space-between;'>
                                    <span style='color:#71717A; font-size:0.85rem;'>Absolute Differential:</span>
                                    <span style='font-family:monospace; color:#FFFFFF;'>{delta}</span>
                                </div>
                                <div style='display:flex; justify-content:space-between; margin-top:4px;'>
                                    <span style='color:#71717A; font-size:0.85rem;'>Percentage Difference:</span>
                                    <span style='font-family:monospace; color:#FFFFFF;'>{pct}%</span>
                                </div>
                                <div style='display:flex; justify-content:space-between; margin-top:4px;'>
                                    <span style='color:#71717A; font-size:0.85rem;'>Higher Value:</span>
                                    <span style='font-weight:600; color:#FFFFFF;'>{higher}</span>
                                </div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.error("Could not calculate comparison.")

        # Section B: Leaderboard Rankings
        with an_col2:
            st.markdown("### City Rankings Leaderboard")
            metric_rank = st.selectbox(
                "Rank by Metric",
                ["temperature", "humidity", "wind_speed", "precipitation"],
                key="rank_metric_select",
            )

            ranks_data = fetch_rankings(API_BASE_URL, metric_rank)
            if ranks_data and ranks_data.get("status") == "success":
                rank_list = ranks_data.get("rankings", [])
                if rank_list:
                    df = pd.DataFrame(rank_list)
                    # Clean columns for display
                    df.rename(
                        columns={
                            "rank": "#",
                            "city": "City",
                            "value": f"{metric_rank.capitalize()}",
                            "unit": "Unit",
                        },
                        inplace=True,
                    )

                    # Display clean monochrome table
                    st.dataframe(df, use_container_width=True, hide_index=True)

                    # Monochrome Bar Chart
                    chart_df = df.set_index("City")[[metric_rank.capitalize()]]
                    st.bar_chart(chart_df, color="#E4E4E7")
            else:
                st.info("Ranking data not currently available.")


# ==============================================================================
# TAB 4: On-Demand Global City Ingestion
# ==============================================================================
with tab_ingest:
    st.markdown("## Dynamic On-Demand Ingestion")
    st.markdown(
        "<p style='color:#A1A1AA; font-size:0.95rem; margin-top:-8px;'>"
        "Enter any city worldwide. The system resolves coordinates via the Open-Meteo Geocoding API, "
        "normalizes hourly observations, computes BGE embeddings, and indexes them into Qdrant idempotently."
        "</p>",
        unsafe_allow_html=True,
    )

    ing_col1, ing_col2 = st.columns([1, 1], gap="large")

    with ing_col1:
        st.markdown(
            """
            <div class='weather-card'>
                <div style='font-size:1.1rem; font-weight:600; margin-bottom:12px; color:#FFFFFF;'>Ingest New Location</div>
            """,
            unsafe_allow_html=True,
        )

        new_city = st.text_input("City Name", placeholder="e.g. Tokyo, London, Paris, New York, Dubai, Jaipur")

        col_p, col_f = st.columns(2)
        with col_p:
            past_d = st.slider("Past Days (Archive)", min_value=1, max_value=7, value=1)
        with col_f:
            forecast_d = st.slider("Forecast Days", min_value=1, max_value=5, value=1)

        ingest_btn = st.button("Ingest City Data", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        if ingest_btn:
            if not new_city.strip():
                st.error("Please enter a valid city name.")
            else:
                with st.spinner(f"Geocoding '{new_city}' and indexing vectors..."):
                    try:
                        res = trigger_ingest(API_BASE_URL, new_city.strip(), past_d, forecast_d)
                        st.success(
                            f"Successfully indexed **{res.get('city')}**, {res.get('country')} "
                            f"({res.get('documents_indexed')} hourly records)!"
                        )
                        st.cache_data.clear()
                        st.rerun()
                    except httpx.HTTPStatusError as h_err:
                        st.error(f"Failed to ingest: {h_err.response.text}")
                    except Exception as exc:
                        st.error(f"Ingestion failed: {exc}")

    with ing_col2:
        st.markdown(
            """
            <div class='weather-card'>
                <div style='font-size:1.1rem; font-weight:600; margin-bottom:12px; color:#FFFFFF;'>Ingestion Pipeline Protocol</div>
                <div style='font-size:0.85rem; color:#A1A1AA; line-height:1.6;'>
                    1. <b>Geocoding Resolution</b>: Queries Open-Meteo Geocoding to extract canonical country, latitude, and longitude.<br><br>
                    2. <b>Hourly Weather Fetch</b>: Retrieves temperature, relative humidity, wind speed, pressure, rain, and cloud cover.<br><br>
                    3. <b>Physical Normalization</b>: Converts timestamps to UTC epoch integers and checks physical atmospheric bounds (-90°C to +60°C).<br><br>
                    4. <b>LangChain Document Building</b>: Generates human-readable descriptions and deterministic UUIDv5 point IDs.<br><br>
                    5. <b>BGE-small Embedding</b>: Encodes 384-dimensional dense vectors and performs idempotent upsert into Qdrant.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
