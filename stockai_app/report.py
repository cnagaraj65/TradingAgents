"""What a finished run shows, on screen and in the Word report, so the two agree."""

import io
import re
from collections import Counter

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

from tradingagents.agents.fact_check import FAIL, OK, WARN
from tradingagents.agents.tool_markup import agents_that_invented_tools
from tradingagents.reporting import analyst_names, price_data_text, price_dates_text, verdict_rows

from .runner import Run

INVENTED_TOOLS_WARNING = "An agent invented tool results in this run. Do not rely on it."
NO_PORTFOLIO = "No portfolio supplied"
NOT_RUN = "Not run"
NO_REPORT = "No report was produced."

# (analyst, title, state key)
ANALYST_SECTIONS = (
    ("market", "📈 Market Analysis", "market_report"),
    ("social", "💬 Social Media Analysis", "sentiment_report"),
    ("news", "📰 News Analysis", "news_report"),
    ("fundamentals", "🏦 Fundamentals Analysis", "fundamentals_report"),
)

_RATING_COLORS = {
    "Buy": "047857", "Overweight": "0E7490", "Hold": "A16207",
    "Underweight": "C2410C", "Sell": "B91C1C",
}
# Characters a .docx file cannot hold.
_NOT_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def analyst_reports(run: Run) -> list[tuple[str, str]]:
    """(title, text) for all four analysts; one that did not run, or wrote nothing, says so."""
    return [
        (title, (run.final_state.get(key) or NO_REPORT) if analyst in run.request.analysts else NOT_RUN)
        for analyst, title, key in ANALYST_SECTIONS
    ]


def debate_parts(run: Run) -> list[tuple[str, str]]:
    debate = run.final_state.get("investment_debate_state") or {}
    return _written([
        ("Bull Case", debate.get("bull_history")),
        ("Bear Case", debate.get("bear_history")),
        ("Research Manager Decision", run.final_state.get("investment_plan")),
    ])


def risk_parts(run: Run) -> list[tuple[str, str]]:
    risk = run.final_state.get("risk_debate_state") or {}
    return _written([
        ("Aggressive", risk.get("aggressive_history")),
        ("Conservative", risk.get("conservative_history")),
        ("Neutral", risk.get("neutral_history")),
    ])


def _written(parts):
    return [(label, text) for label, text in parts if text]


def trader_plan(run: Run) -> str:
    return run.final_state.get("trader_investment_plan") or NO_REPORT


def decision_text(run: Run) -> str:
    return run.final_state.get("final_trade_decision") or NO_REPORT


def opinion_note(run: Run) -> str | None:
    """What the Portfolio Manager's text is when Python's verdict is another one; None when they agree."""
    agents = run.final_state.get("original_rating")
    if not agents or agents == run.rating:
        return None
    return f"The agents' opinion, not the decision. The final decision is {run.rating}."


def decision_heading(run: Run) -> str:
    return "Agents' Opinion" if opinion_note(run) else "Final Decision"


def has_tool_markup(final_state: dict) -> bool:
    """True if an agent that has no tools wrote tool-call markup: the results in it were invented."""
    return bool(agents_that_invented_tools(final_state))


FACT_COLUMNS = ("Result", "Check", "Agent", "Claim", "True value", "Source")
_FACT_WIDTHS = (0.5, 0.7, 0.75, 2.1, 1.15, 0.8)      # inches; they fill the page


def fact_rows(run: Run) -> list[tuple[str, ...]]:
    """The claims the fact checker compared, the failed ones first, in the order of FACT_COLUMNS."""
    return [tuple(row[key] for key in ("status", "check", "where", "claim", "actual", "source"))
            for row in run.final_state.get("fact_check") or []]


def fact_summary(run: Run) -> str:
    """How many claims failed, were doubtful and were right; or that there were none."""
    if run.final_state.get("fact_check") is None:
        return "No fact check is recorded for this run."
    count = Counter(row[0] for row in fact_rows(run))
    return ", ".join(f"{count[s]} {s}" for s in (FAIL, WARN, OK)) if count else "No claim that can be checked was found."


def portfolio_text(request) -> str:
    book = request.portfolio
    if book is None:
        return NO_PORTFOLIO
    cash = "cash not given" if book.cash is None else f"cash {book.cash:,.2f} {book.currency or ''}".strip()
    return f"{request.portfolio_name or 'supplied'}: {len(book.positions)} position(s), {cash}"


def settings_rows(run: Run) -> list[tuple[str, str]]:
    """What produced the run, as (setting, value)."""
    get = run.settings.get
    vendors = {**(get("data_vendors") or {}), **(get("tool_vendors") or {})}
    minutes, seconds = divmod(round(run.seconds), 60)
    resumed = f", resumed {run.attempts - 1} time(s)" if run.attempts > 1 else ""
    rows = [
        ("TradingAgents version", get("version")),
        ("Git commit", get("commit")),
        ("Deep think model", get("deep_think_llm")),
        ("Quick think model", get("quick_think_llm")),
        ("Analysts", ", ".join(analyst_names(get("analysts")))),
        ("Debate rounds", f"research {get('max_debate_rounds', '?')}, risk {get('max_risk_discuss_rounds', '?')}"),
        ("Data vendors", "\n".join(f"{kind}: {', '.join(v.strip() for v in names.split(','))}"
                                   for kind, names in vendors.items())),
        ("Price data served", price_data_text(run.final_state)),
        ("Memory log", run.final_state.get("memory_note")),
        ("Portfolio", portfolio_text(run.request)),
        ("Analysis date", run.request.trade_date),
        ("Price date", price_dates_text(run.final_state)),
        ("Run time", f"{run.started_at:%Y-%m-%d %H:%M:%S}, took {minutes} min {seconds} s{resumed}"),
    ]
    optional = ("Price data served", "Memory log", "Price date")
    return [(name, value or "not recorded") for name, value in rows if value or name not in optional]


# ── Word document builder ─────────────────────────────────────────────────────
def _add_run_with_bold(para, line: str):
    """Render inline **bold** spans inside a paragraph."""
    for part in re.split(r"(\*\*[^*]+\*\*)", line):
        if part.startswith("**") and part.endswith("**"):
            para.add_run(part[2:-2]).bold = True
        else:
            para.add_run(part)


def _is_table_row(line: str) -> bool:
    return line.startswith("|") and line.endswith("|")


def _add_table(doc, rows: list[list[str]]):
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    for row, cells in zip(table.rows, rows, strict=True):
        for cell, text in zip(row.cells, cells, strict=False):
            _add_run_with_bold(cell.paragraphs[0], text)
    return table


def _md_to_doc(doc, text: str):
    """
    Write markdown text into a python-docx Document, handling the most
    common formatting produced by the LLM agents:
      ## / ### headings, **bold**, bullet lists (- / *), plain paragraphs,
      and markdown tables (| col | col |).
    """
    lines = [line.rstrip() for line in _NOT_XML.sub("", text).splitlines()]
    i = 0
    while i < len(lines):
        line = lines[i]
        heading = re.match(r"(#{1,3}) (.*)", line)
        if heading:
            doc.add_heading(heading[2].strip(), level=len(heading[1]))
        elif _is_table_row(line):
            rows = []
            while i < len(lines) and _is_table_row(lines[i]):
                if not re.match(r"^\|[-| :]+\|$", lines[i]):     # the rule under the header
                    rows.append([c.strip() for c in lines[i].strip("|").split("|")])
                i += 1
            if rows:
                table = _add_table(doc, rows)
                for cell in table.rows[0].cells:
                    for run in cell.paragraphs[0].runs:
                        run.bold = True
            continue  # i already advanced
        elif re.match(r"^[-*] ", line):
            _add_run_with_bold(doc.add_paragraph(style="List Bullet"), line[2:])
        else:
            _add_run_with_bold(doc.add_paragraph(), line)
        i += 1


def build_word_doc(run: Run) -> bytes:
    """Build a finished run's Word report and return it as bytes."""
    doc = Document()

    title = doc.add_heading(f"TradingAgents Report: {run.request.ticker}", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    if has_tool_markup(run.final_state):
        warning = doc.add_paragraph()
        warning.alignment = WD_ALIGN_PARAGRAPH.CENTER
        warning_run = warning.add_run(INVENTED_TOOLS_WARNING)
        warning_run.bold = True
        warning_run.font.color.rgb = RGBColor.from_string("B91C1C")

    price_date = (run.final_state.get("price_check") or {}).get("price_date") or "none"
    meta = doc.add_paragraph(f"Run Date: {run.request.trade_date}    |    Price Date: {price_date}    |    Signal: ")
    signal_run = meta.add_run(run.rating)
    signal_run.bold = True
    signal_run.font.color.rgb = RGBColor.from_string(_RATING_COLORS.get(run.rating, "475569"))
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER

    check = run.final_state.get("price_check") or {}
    notes = (run.final_state.get("review_reason"), check.get("note"), check.get("history_note"))
    for note in filter(None, notes):
        doc.add_paragraph(_NOT_XML.sub("", note)).alignment = WD_ALIGN_PARAGRAPH.CENTER

    if verdict := verdict_rows(run.final_state):
        doc.add_heading("Verdict", level=1)
        _add_table(doc, [[label, _NOT_XML.sub("", text)] for label, text in verdict])

    doc.add_heading("Fact Check", level=1)
    doc.add_paragraph(fact_summary(run))
    if facts := fact_rows(run):
        table = _add_table(doc, [list(FACT_COLUMNS)] + [[_NOT_XML.sub("", cell) for cell in row] for row in facts])
        table.autofit = False
        for i, row in enumerate(table.rows):
            for cell, width in zip(row.cells, _FACT_WIDTHS, strict=True):
                cell.width = Inches(width)
                for text in cell.paragraphs[0].runs:
                    text.font.size = Pt(8)
                    text.bold = text.bold or i == 0

    doc.add_heading("Run Settings", level=1)
    _add_table(doc, [[name, _NOT_XML.sub("", value)] for name, value in settings_rows(run)])
    doc.add_page_break()

    for heading, text in analyst_reports(run):
        doc.add_heading(re.sub(r"[^\w\s]", "", heading).strip(), level=1)
        _md_to_doc(doc, text)
        doc.add_page_break()

    for heading, parts in (("Bull vs Bear Debate", debate_parts(run)), ("Risk Debate", risk_parts(run))):
        if parts:
            doc.add_heading(heading, level=1)
            for label, text in parts:
                doc.add_heading(label, level=2)
                _md_to_doc(doc, text)
            doc.add_page_break()

    doc.add_heading("Trader Investment Plan", level=1)
    _md_to_doc(doc, trader_plan(run))
    doc.add_page_break()

    doc.add_heading(decision_heading(run), level=1)
    if note := opinion_note(run):
        doc.add_paragraph().add_run(note).bold = True
    _md_to_doc(doc, decision_text(run))

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
