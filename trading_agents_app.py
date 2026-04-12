import os
import sys
import threading
import queue
import time
from datetime import date, timedelta

import streamlit as st
from dotenv import load_dotenv

# Load environment variables from parent project .env
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

# Add TradingAgents to path
sys.path.insert(0, os.path.dirname(__file__))

from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="TradingAgents", page_icon="🤖", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #0a0e17; color: #f1f5f9; }
    .stApp p, .stApp li, .stApp span, .stApp label, .stApp div { color: #f1f5f9; }
    .stMarkdown, .stMarkdown p { color: #f1f5f9 !important; }
    h1, h2, h3, h4, h5, h6 { color: #ffffff !important; }
    /* Selectbox text */
    div[data-baseweb="select"] * { color: #f1f5f9 !important; }
    div[data-baseweb="select"] > div { background-color: #1e293b !important; border-color: #334155 !important; }
    /* Dropdown menu options */
    ul[data-baseweb="menu"] { background-color: #1e293b !important; }
    ul[data-baseweb="menu"] li { background-color: #1e293b !important; color: #f1f5f9 !important; }
    ul[data-baseweb="menu"] li:hover { background-color: #334155 !important; }
    section[data-testid="stSidebar"] { background-color: #0f1724; }
    .decision-box {
        border-radius: 8px; padding: 20px; margin: 12px 0;
        font-size: 1.1rem; font-weight: 600;
    }
    .buy  { background: #052e16; border: 1px solid #10b981; color: #10b981; }
    .sell { background: #2d0a0a; border: 1px solid #ef4444; color: #ef4444; }
    .hold { background: #2d2000; border: 1px solid #fbbf24; color: #fbbf24; }
    .neutral { background: #1e293b; border: 1px solid #3b82f6; color: #3b82f6; }
    /* Checkbox labels */
    .stCheckbox label { color: #f1f5f9 !important; }
</style>
""", unsafe_allow_html=True)

st.title("🤖 TradingAgents — Multi-Agent Stock Analyst")

ANALYST_OPTIONS = {
    "market":       "📈 Market Analyst       — technical indicators & price action",
    "social":       "💬 Social Media Analyst — sentiment from social signals",
    "news":         "📰 News Analyst         — recent news & macro events",
    "fundamentals": "🏦 Fundamentals Analyst — earnings, financials & valuation",
}

# ── Sidebar config ────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Configuration")

    ticker = st.text_input("Ticker Symbol", value="NVDA", max_chars=10).upper().strip()

    analysis_date = st.date_input(
        "Analysis Date",
        value=date.today() - timedelta(days=1),
        max_value=date.today(),
    )

    st.subheader("Analysts")
    st.caption("Select which analysts to run (fewer = faster, less likely to time out)")
    selected_analysts = []
    for key, label in ANALYST_OPTIONS.items():
        if st.checkbox(label, value=(key == "market"), key=f"analyst_{key}"):
            selected_analysts.append(key)

    st.subheader("Model Settings")
    deep_model = st.selectbox(
        "Deep Think LLM",
        ["claude-sonnet-4-6", "claude-opus-4-6", "claude-sonnet-4-5-20250929"],
        index=0,
    )
    quick_model = st.selectbox(
        "Quick Think LLM",
        ["claude-haiku-4-5-20251001", "claude-sonnet-4-6", "claude-sonnet-4-5-20250929"],
        index=0,
    )

    st.subheader("Debate Rounds")
    max_debate = st.slider("Max Debate Rounds", 1, 3, 1)

    st.subheader("Reliability")
    max_retries = st.slider("Max Retries on Connection Error", 1, 5, 3)
    timeout_sec = st.slider("Request Timeout (seconds)", 60, 600, 300, step=30)

    run_btn = st.button("▶ Run Analysis", type="primary", use_container_width=True)

# ── Main area ─────────────────────────────────────────────────────────────────
if not run_btn:
    st.info("Enter a ticker, choose analysts, and click **Run Analysis** in the sidebar.")
    st.stop()

if not ticker:
    st.warning("Please enter a ticker symbol.")
    st.stop()

if not selected_analysts:
    st.warning("Select at least one analyst to run.")
    st.stop()

date_str = analysis_date.strftime("%Y-%m-%d")
analyst_names = ", ".join(ANALYST_OPTIONS[a].split("—")[0].strip() for a in selected_analysts)
st.subheader(f"Analysis: {ticker}  ·  {date_str}")
st.caption(f"Running: {analyst_names}")

result_placeholder = st.container()

# ── Build config ──────────────────────────────────────────────────────────────
config = DEFAULT_CONFIG.copy()
config["llm_provider"] = "anthropic"
config["backend_url"] = None
config["deep_think_llm"] = deep_model
config["quick_think_llm"] = quick_model
config["max_debate_rounds"] = max_debate
config["timeout"] = timeout_sec
config["max_retries"] = max_retries
config["data_vendors"] = {
    "core_stock_apis": "yfinance",
    "technical_indicators": "yfinance",
    "fundamental_data": "yfinance",
    "news_data": "yfinance",
}

# ── Run with retry logic ──────────────────────────────────────────────────────
result_queue = queue.Queue()

def run_analysis():
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            ta = TradingAgentsGraph(
                selected_analysts=selected_analysts,
                debug=False,
                config=config,
            )
            final_state, signal = ta.propagate(ticker, date_str)
            result_queue.put(("ok", (final_state, signal)))
            return
        except Exception as e:
            last_err = e
            err_str = str(e).lower()
            is_transient = any(x in err_str for x in (
                "connection error", "connection reset", "timeout",
                "read timeout", "connect timeout", "remotedisconnected",
                "connectionerror", "429", "overloaded",
            ))
            if is_transient and attempt < max_retries:
                wait = 2 ** attempt
                result_queue.put(("retry", f"Attempt {attempt} failed ({e}). Retrying in {wait}s…"))
                time.sleep(wait)
            else:
                break
    result_queue.put(("err", str(last_err)))

status_box = st.empty()

with st.spinner(f"Running analysis for **{ticker}**…"):
    t = threading.Thread(target=run_analysis, daemon=True)
    t.start()

    while t.is_alive():
        try:
            msg_type, msg = result_queue.get(timeout=0.5)
            if msg_type == "retry":
                status_box.warning(msg)
            else:
                result_queue.put((msg_type, msg))
                break
        except queue.Empty:
            pass
    t.join()

status, payload = result_queue.get()
status_box.empty()

# ── Display result ────────────────────────────────────────────────────────────
if status == "err":
    st.error(f"Analysis failed after {max_retries} attempt(s): {payload}")
    st.stop()

final_state, signal_str = payload
decision_text = str(final_state.get("final_trade_decision") or signal_str or "")

upper = decision_text.upper()
if "BUY" in upper:
    signal = "buy"
elif "SELL" in upper:
    signal = "sell"
elif "HOLD" in upper:
    signal = "hold"
else:
    signal = "neutral"

signal_label = {"buy": "BUY", "sell": "SELL", "hold": "HOLD", "neutral": "ANALYSIS COMPLETE"}[signal]

with result_placeholder:
    st.markdown(
        f'<div class="decision-box {signal}">Final Decision: {signal_label}</div>',
        unsafe_allow_html=True,
    )

    # ── Analyst reports ───────────────────────────────────────────────────────
    report_sections = [
        ("market",       "📈 Market Analysis",       final_state.get("market_report")),
        ("social",       "💬 Social Media Analysis", final_state.get("sentiment_report")),
        ("news",         "📰 News Analysis",          final_state.get("news_report")),
        ("fundamentals", "🏦 Fundamentals Analysis",  final_state.get("fundamentals_report")),
    ]
    for key, title, content in report_sections:
        if key in selected_analysts and content:
            with st.expander(title, expanded=True):
                st.markdown(content)

    # ── Debate & decision chain ───────────────────────────────────────────────
    with st.expander("🐂 Bull vs 🐻 Bear Debate", expanded=False):
        debate = final_state.get("investment_debate_state", {})
        bull = debate.get("bull_history") or debate.get("history", "")
        bear = debate.get("bear_history", "")
        if bull:
            st.markdown("**Bull Case**")
            st.markdown(bull)
        if bear:
            st.markdown("**Bear Case**")
            st.markdown(bear)
        judge = debate.get("judge_decision", "")
        if judge:
            st.markdown("**Research Manager Decision**")
            st.markdown(judge)

    with st.expander("⚖️ Risk Debate", expanded=False):
        risk = final_state.get("risk_debate_state", {})
        for label, key in [("Aggressive", "aggressive_history"), ("Conservative", "conservative_history"), ("Neutral", "neutral_history")]:
            content = risk.get(key, "")
            if content:
                st.markdown(f"**{label}**")
                st.markdown(content)
        risk_judge = risk.get("judge_decision", "")
        if risk_judge:
            st.markdown("**Risk Judge Decision**")
            st.markdown(risk_judge)

    with st.expander("📋 Trader Investment Plan", expanded=False):
        plan = final_state.get("trader_investment_plan") or final_state.get("investment_plan", "")
        if plan:
            st.markdown(plan)

    st.markdown("### Final Decision")
    st.markdown(decision_text)
