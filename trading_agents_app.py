import io
import os
import re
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
from decision_label import has_tool_markup, read_rating

INVENTED_TOOLS_WARNING = "An agent invented tool results in this run. Do not rely on it."

# ── Word document builder ─────────────────────────────────────────────────────
def _md_to_doc(doc, text: str):
    """
    Write markdown text into a python-docx Document, handling the most
    common formatting produced by the LLM agents:
      ## / ### headings, **bold**, bullet lists (- / *), plain paragraphs,
      and markdown tables (| col | col |).
    """
    from docx.shared import Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    def _add_run_with_bold(para, line: str):
        """Render inline **bold** spans inside a paragraph."""
        parts = re.split(r"(\*\*[^*]+\*\*)", line)
        for part in parts:
            if part.startswith("**") and part.endswith("**"):
                run = para.add_run(part[2:-2])
                run.bold = True
            else:
                para.add_run(part)

    def _is_table_row(line: str) -> bool:
        return line.startswith("|") and line.endswith("|")

    def _is_separator_row(line: str) -> bool:
        return _is_table_row(line) and re.match(r"^\|[-| :]+\|$", line)

    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()

        # ── Heading 2
        if line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=2)

        # ── Heading 3
        elif line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=3)

        # ── Heading 1
        elif line.startswith("# "):
            doc.add_heading(line[2:].strip(), level=1)

        # ── Markdown table: collect all consecutive table lines
        elif _is_table_row(line):
            table_lines = []
            while i < len(lines) and _is_table_row(lines[i].rstrip()):
                table_lines.append(lines[i].rstrip())
                i += 1
            # filter out separator rows
            data_rows = [r for r in table_lines if not _is_separator_row(r)]
            if data_rows:
                cols = [c.strip() for c in data_rows[0].strip("|").split("|")]
                tbl = doc.add_table(rows=len(data_rows), cols=len(cols))
                tbl.style = "Table Grid"
                for row_idx, row_line in enumerate(data_rows):
                    cells = [c.strip() for c in row_line.strip("|").split("|")]
                    for col_idx, cell_text in enumerate(cells):
                        if col_idx < len(tbl.rows[row_idx].cells):
                            p = tbl.rows[row_idx].cells[col_idx].paragraphs[0]
                            _add_run_with_bold(p, cell_text)
                            if row_idx == 0:
                                for run in p.runs:
                                    run.bold = True
            continue  # i already advanced

        # ── Bullet point
        elif re.match(r"^[-*] ", line):
            para = doc.add_paragraph(style="List Bullet")
            _add_run_with_bold(para, line[2:])

        # ── Blank line → spacer
        elif line == "":
            doc.add_paragraph()

        # ── Plain paragraph
        else:
            para = doc.add_paragraph()
            _add_run_with_bold(para, line)

        i += 1


def build_word_doc(
    ticker: str,
    date_str: str,
    signal_label: str,
    report_sections: list,
    selected_analysts: list,
    debate_state: dict,
    risk_state: dict,
    investment_plan: str,
    decision_text: str,
    invented_tools: bool,
) -> bytes:
    """Build and return a Word document as bytes."""
    from docx import Document
    from docx.shared import Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    doc = Document()

    # Title
    title = doc.add_heading(f"TradingAgents Report: {ticker}", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    if invented_tools:
        warning = doc.add_paragraph()
        warning.alignment = WD_ALIGN_PARAGRAPH.CENTER
        warning_run = warning.add_run(INVENTED_TOOLS_WARNING)
        warning_run.bold = True
        warning_run.font.color.rgb = RGBColor.from_string("B91C1C")

    meta = doc.add_paragraph(f"Analysis Date: {date_str}    |    Signal: ")
    signal_run = meta.add_run(signal_label)
    signal_run.bold = True
    signal_run.font.color.rgb = RGBColor.from_string({
        "Buy": "047857", "Overweight": "0E7490", "Hold": "A16207",
        "Underweight": "C2410C", "Sell": "B91C1C",
    }.get(signal_label, "475569"))
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph()

    # Analyst reports
    for key, title_str, content in report_sections:
        if key in selected_analysts and content:
            doc.add_heading(re.sub(r"[^\w\s]", "", title_str).strip(), level=1)
            _md_to_doc(doc, content)
            doc.add_page_break()

    # Bull vs Bear debate
    bull = debate_state.get("bull_history") or debate_state.get("history", "")
    bear = debate_state.get("bear_history", "")
    judge = debate_state.get("judge_decision", "")
    if bull or bear or judge:
        doc.add_heading("Bull vs Bear Debate", level=1)
        if bull:
            doc.add_heading("Bull Case", level=2)
            _md_to_doc(doc, bull)
        if bear:
            doc.add_heading("Bear Case", level=2)
            _md_to_doc(doc, bear)
        if judge:
            doc.add_heading("Research Manager Decision", level=2)
            _md_to_doc(doc, judge)
        doc.add_page_break()

    # Risk debate
    aggressive = risk_state.get("aggressive_history", "")
    conservative = risk_state.get("conservative_history", "")
    neutral = risk_state.get("neutral_history", "")
    risk_judge = risk_state.get("judge_decision", "")
    if aggressive or conservative or neutral or risk_judge:
        doc.add_heading("Risk Debate", level=1)
        for label, content in [("Aggressive", aggressive), ("Conservative", conservative), ("Neutral", neutral)]:
            if content:
                doc.add_heading(label, level=2)
                _md_to_doc(doc, content)
        if risk_judge:
            doc.add_heading("Risk Judge Decision", level=2)
            _md_to_doc(doc, risk_judge)
        doc.add_page_break()

    # Investment plan
    if investment_plan:
        doc.add_heading("Trader Investment Plan", level=1)
        _md_to_doc(doc, investment_plan)
        doc.add_page_break()

    # Final decision
    doc.add_heading("Final Decision", level=1)
    _md_to_doc(doc, decision_text)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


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
    /* .decision-box.x outranks ".stApp div", which would turn the text white */
    .decision-box.buy         { background: #052e16; border: 1px solid #10b981; color: #10b981; }
    .decision-box.overweight  { background: #083344; border: 1px dashed #22d3ee; color: #22d3ee; }
    .decision-box.hold        { background: #2d2000; border: 1px solid #fbbf24; color: #fbbf24; }
    .decision-box.underweight { background: #3b1a06; border: 1px dashed #fb923c; color: #fb923c; }
    .decision-box.sell        { background: #2d0a0a; border: 1px solid #ef4444; color: #ef4444; }
    .decision-box.review      { background: #1e293b; border: 1px solid #cbd5e1; color: #cbd5e1; }
    /* Checkbox labels */
    .stCheckbox label { color: #f1f5f9 !important; }
    /* Button labels */
    .stButton > button { color: #ffffff !important; }
    .stButton > button p { color: #ffffff !important; }
    .stDownloadButton > button { color: #ffffff !important; }
    .stDownloadButton > button p { color: #ffffff !important; }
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
        ["claude-sonnet-4-6", "claude-opus-4-6"],
        index=0,
    )
    quick_model = st.selectbox(
        "Quick Think LLM",
        ["claude-haiku-4-5-20251001", "claude-sonnet-4-6"],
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
    # Polygon.io is primary for all categories; yfinance is the fallback.
    "core_stock_apis": "polygon,yfinance",
    "technical_indicators": "polygon,yfinance",
    "news_data": "polygon,yfinance",
    # get_fundamentals = Polygon company details + Finviz (Forward P/E, PEG)
    # get_balance_sheet / get_cashflow / get_income_statement = Polygon vX financials
    "fundamental_data": "polygon,yfinance",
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

signal_label = read_rating(final_state.get("final_trade_decision"))
invented_tools = has_tool_markup(final_state)

with result_placeholder:
    if invented_tools:
        st.error(INVENTED_TOOLS_WARNING)

    st.markdown(
        f'<div class="decision-box {signal_label.lower()}">Final Decision: {signal_label}</div>',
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

    # ── Download report ───────────────────────────────────────────────────────
    st.divider()
    report_sections_data = [
        ("market",       "📈 Market Analysis",       final_state.get("market_report")),
        ("social",       "💬 Social Media Analysis", final_state.get("sentiment_report")),
        ("news",         "📰 News Analysis",          final_state.get("news_report")),
        ("fundamentals", "🏦 Fundamentals Analysis",  final_state.get("fundamentals_report")),
    ]
    doc_bytes = build_word_doc(
        ticker=ticker,
        date_str=date_str,
        signal_label=signal_label,
        report_sections=report_sections_data,
        selected_analysts=selected_analysts,
        debate_state=final_state.get("investment_debate_state", {}),
        risk_state=final_state.get("risk_debate_state", {}),
        investment_plan=final_state.get("trader_investment_plan") or final_state.get("investment_plan", ""),
        decision_text=decision_text,
        invented_tools=invented_tools,
    )
    st.download_button(
        label="⬇ Download Report (.docx)",
        data=doc_bytes,
        file_name=f"TradingAgents_{ticker}_{date_str}.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        use_container_width=True,
    )
