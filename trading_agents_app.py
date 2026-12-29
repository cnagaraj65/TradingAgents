"""TradingAgents in the browser: streamlit run trading_agents_app.py

The page only starts runs and draws them. The work is done in stockai_app, on a
thread that never touches Streamlit.
"""

import re
from datetime import date

import pandas as pd
import streamlit as st

from stockai_app import models, report, runner
from stockai_config import STOCKAI_CONFIG

ANALYST_OPTIONS = {
    "market":       "📈 Market Analyst       — technical indicators & price action",
    "social":       "💬 Social Media Analyst — sentiment from social signals",
    "news":         "📰 News Analyst         — recent news & macro events",
    "fundamentals": "🏦 Fundamentals Analyst — earnings, financials & valuation",
}
PROGRESS_ICONS = {
    runner.WAITING: "⬜", runner.RUNNING: "🔄", runner.DONE: "✅",
    runner.SAVED: "✅", runner.FAILED: "❌", runner.NOT_RUN: "➖",
}
PAST_DATE_NOTE = "Past date: company overview, insider trades and prediction markets are not available."
PORTFOLIO_HELP = (
    'JSON, for example {"cash": 25000, "currency": "USD", "positions": '
    '[{"ticker": "NVDA", "quantity": 50, "average_price": 182.5}]}'
)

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
    .decision-box.no-trade    { background: #1e293b; border: 2px solid #fbbf24; color: #fbbf24; }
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

# What this browser tab shows. A plain dict, so that starting a run and keeping
# it is one step Streamlit cannot interrupt between.
if "page" not in st.session_state:
    st.session_state["page"] = {"run": None, "doc": None}
page = st.session_state["page"]
if page["run"] is None:
    page["run"] = runner.active_run()       # a reloaded page finds the run it left


def start(request: runner.RunRequest, resume: runner.Run | None = None) -> str | None:
    """Start or resume a run, replacing what the page shows; or say why it cannot."""
    try:
        page.update(run=runner.start(request, resume), doc=None)
    except runner.RunActiveError as exc:
        return str(exc)
    return None


# ── Sidebar config ────────────────────────────────────────────────────────────
problem = None      # why the last click did not start a run
busy = runner.active_run() is not None

with st.sidebar:
    st.header("Configuration")

    ticker = st.text_input("Ticker Symbol", value="NVDA", max_chars=10).upper().strip()

    today = date.today()
    analysis_date = st.date_input("Analysis Date", value=today, max_value=today)
    if analysis_date and analysis_date < today:
        st.caption(PAST_DATE_NOTE)

    st.subheader("Analysts")
    st.caption("Select which analysts to run (fewer = faster)")
    selected_analysts = tuple(
        key for key, label in ANALYST_OPTIONS.items() if st.checkbox(label, value=True, key=f"analyst_{key}")
    )

    st.subheader("Model Settings")
    st.caption("Prices are per million tokens, as of 2026-12-28.")
    def model_box(label: str, setting: str) -> str:
        configured = STOCKAI_CONFIG[setting]
        known = configured in models.OFFERED
        offered = list(models.OFFERED)
        shown = configured if known else models.DEFAULTS[setting]
        model = st.selectbox(label, offered, index=offered.index(shown), format_func=models.label)
        if not known:
            st.warning(f"{configured} (stockai_config.py) is not offered here.")
        return model

    deep_model = model_box("Deep Think LLM", "deep_think_llm")
    quick_model = model_box("Quick Think LLM", "quick_think_llm")
    st.caption("This model makes about 15 of the 17 calls, so a dearer model here raises the cost most.")

    st.subheader("Debate Rounds")
    max_debate = st.slider("Max Debate Rounds", 1, 3, 1)

    st.subheader("Portfolio")
    upload = st.file_uploader("Portfolio file (optional)", type="json", help=PORTFOLIO_HELP)
    portfolio = portfolio_error = None
    if upload is None:
        st.caption(report.NO_PORTFOLIO)
    else:
        try:
            portfolio = runner.read_portfolio(upload.name, upload.getvalue())
        except ValueError as exc:
            portfolio_error = str(exc)
            st.error(portfolio_error)

    request = runner.RunRequest(
        ticker=ticker,
        trade_date=analysis_date.strftime("%Y-%m-%d") if analysis_date else "",
        analysts=selected_analysts,
        config=runner.build_config(deep_model, quick_model, max_debate),
        portfolio=portfolio,
        portfolio_name=upload.name if upload else None,
    )
    if portfolio is not None:
        st.caption(report.portfolio_text(request))

    if st.button(
        "▶ Run Analysis", type="primary", width="stretch", disabled=busy,
        help="An interrupted run with the same settings continues from its checkpoint.",
    ):
        if not ticker:
            problem = "Please enter a ticker symbol."
        elif not request.trade_date:
            problem = "Please choose an analysis date."
        elif not selected_analysts:
            problem = "Select at least one analyst to run."
        elif portfolio_error:
            problem = f"The run was not started: {portfolio_error}"
        else:
            problem = start(request)
            if problem is None:
                st.rerun()


# ── Main area ─────────────────────────────────────────────────────────────────
def show_progress(run: runner.Run) -> None:
    steps = [(agent, status) for agent, status in run.progress() if status != runner.NOT_RUN]
    finished = sum(status in (runner.DONE, runner.SAVED) for _, status in steps)
    st.progress(finished / len(steps), text=f"{finished} of {len(steps)} steps finished")
    st.markdown("  \n".join(f"{PROGRESS_ICONS[status]} {agent} — {status}" for agent, status in run.progress()))


@st.fragment(run_every=1.0)
def follow_active_run() -> None:
    """Redraw the active run every second; redraw the whole page once it ends."""
    active = runner.active_run()
    if active is None:
        st.rerun()
    if active is page["run"]:
        st.markdown(f"Running analysis for **{active.request.ticker}**…")
        show_progress(active)
    else:
        st.info(f"A run for {active.request.ticker} is active in another tab. "
                "You can start one here when it finishes.")


def literal(text: str) -> str:
    """Text as it is: Streamlit would draw what stands between two dollar signs as a formula."""
    return re.sub(r"([\\$*_`~\[\]<>|])", r"\\\1", text)


def show_result(run: runner.Run) -> None:
    if report.has_tool_markup(run.final_state):
        st.error(report.INVENTED_TOOLS_WARNING)

    style = run.rating.lower().replace(" ", "-")
    st.markdown(
        f'<div class="decision-box {style}">Final Decision: {run.rating}</div>',
        unsafe_allow_html=True,
    )

    if reason := run.final_state.get("review_reason"):
        st.warning(literal(reason))
    if verdict := report.verdict_rows(run.final_state):
        (_, opinion), *details = verdict
        st.markdown(f"Agents' rating: **{literal(opinion)}**")
        with st.expander("⚖️ Verdict: rules, vetoes, size and levels", expanded=True):
            st.table(pd.DataFrame([[literal(cell) for cell in row] for row in details], columns=("Item", "Detail")))
    if dates := report.price_dates_text(run.final_state):
        check = run.final_state["price_check"]
        (st.warning if check["close_pending"] or check.get("history_note") else st.info)(literal(dates))

    facts = report.fact_rows(run)
    with st.expander(f"🔎 Fact Check: {report.fact_summary(run)}", expanded=any(row[0] != "OK" for row in facts)):
        if facts:
            st.table(pd.DataFrame([[literal(cell) for cell in row] for row in facts], columns=report.FACT_COLUMNS))
        else:
            st.caption(report.fact_summary(run))

    for title, text in report.analyst_reports(run):
        with st.expander(title, expanded=True):
            st.markdown(text)

    for title, parts in (("🐂 Bull vs 🐻 Bear Debate", report.debate_parts(run)),
                         ("⚖️ Risk Debate", report.risk_parts(run))):
        with st.expander(title, expanded=False):
            for label, text in parts:
                st.markdown(f"**{label}**")
                st.markdown(text)

    with st.expander("📋 Trader Investment Plan", expanded=False):
        st.markdown(report.trader_plan(run))

    with st.expander("⚙️ Run Settings", expanded=False):
        for name, value in report.settings_rows(run):
            st.text(f"{name}: {value}")

    st.markdown(f"### {report.decision_heading(run)}")
    if note := report.opinion_note(run):
        st.warning(note)
    st.markdown(report.decision_text(run))

    st.divider()
    if page["doc"] is None:
        page["doc"] = report.build_word_doc(run)
    st.download_button(
        label="⬇ Download Report (.docx)",
        data=page["doc"],
        file_name=f"TradingAgents_{run.request.ticker}_{run.request.trade_date}.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        width="stretch",
    )


if problem:
    st.warning(problem)

run = page["run"]
if run is None:
    st.info("Enter a ticker, choose analysts, and click **Run Analysis** in the sidebar.")
else:
    st.subheader(f"Analysis: {run.request.ticker}  ·  {run.request.trade_date}")
    names = ", ".join(ANALYST_OPTIONS[a].split("—")[0].strip() for a in run.request.analysts)
    st.caption(f"Analysts: {names}")
    st.caption(f"Portfolio: {report.portfolio_text(run.request)}")

if busy:
    follow_active_run()

if run is not None and not run.active:
    if run.error:
        st.error(f"Analysis failed: {run.error}")
        st.caption("The finished steps are saved. Resume continues from there with the same settings.")
        if st.button("↻ Resume", type="primary", disabled=busy):
            problem = start(run.request, resume=run)
            if problem is None:
                st.rerun()
            st.warning(problem)
        show_progress(run)
    else:
        show_result(run)
