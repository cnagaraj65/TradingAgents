"""Reusable report-tree writer shared by the CLI and the programmatic API.

Writes a run's per-section markdown (analysts, research, trading, risk,
portfolio) plus a consolidated ``complete_report.md`` under ``save_path``. The
CLI and ``TradingAgentsGraph.save_reports`` both call this, so a headless / API
run produces the same on-disk report tree a CLI run does.
"""

from datetime import datetime
from pathlib import Path

from tradingagents.agents.rating import run_rating
from tradingagents.agents.verdict import veto_evidence

FACTS_NOT_CHECKED = "Facts not checked"


def analyst_names(keys) -> list[str]:
    """The analysts as users select them: the sentiment analyst's key is "social"."""
    return ["sentiment" if key == "social" else key for key in keys or []]


def rating_text(final_state: dict) -> str:
    """The rating for a reader, saying so when nothing compared the run's facts with its data."""
    return run_rating(final_state) + ("" if final_state.get("facts_checked") else f" ({FACTS_NOT_CHECKED})")


def verdict_rows(final_state: dict) -> list[tuple[str, str]]:
    """Python's verdict for a reader, as (label, text): the agents' rating, every rule, veto,
    warning, the size and the levels. Empty for a run without the verdict rules."""
    verdict = final_state.get("verdict")
    if not verdict:
        return []
    rows = [("Agents' rating", f"{verdict['agents_rating']} (opinion)")]
    if verdict["reason"]:
        rows.append(("Why", verdict["reason"]))
    for rule in verdict["rules"]:
        rows.append((f"Rule {rule['rule']}", f"{rule['result']}: {rule['reason'].rstrip('.')}. Inputs: {rule['inputs']}. "
                                             f"Limit: {rule['limit']}. Source: {rule['source']}."))
    for veto in verdict["vetoes"]:
        said = f", {veto['reason']}: {veto['claim']} {veto_evidence(veto)}" if veto["reason"] else ""
        no_effect = "; it does not apply to this rating" if veto["result"] in ("accepted", "data conflict") and not verdict["rules"] else ""
        rows.append((f"Veto {veto['result']}", f"{veto['agent']}{said} ({veto['why']}{no_effect})"))
    rows += [("Warning", warning) for warning in verdict["warnings"]]
    if size := verdict["size"]:
        parts = [f"no size. {size['reason']}" if size["shares"] is None
                 else f"{size['shares']:,} shares. {size['reason']}"]
        if top := size.get("max_price"):    # a run logged before there was one has none
            # In full when it has more than two decimals: rounded up, it would pass a limit.
            most = f"{top:,.2f}" if round(top, 2) == top else f"{top:,}"
            by = size.get("max_price_by")
            parts.append(f"Do not pay more than {most} a share" + (f", set by {by}." if by else "."))
        if size["account_value"] is not None:
            parts.append(f"Account value {size['account_value']:,.2f}.")
        parts += [f"{part['limit'].capitalize()}: {part['shares']:,} ({part['inputs']})." for part in size["limits"]]
        rows.append(("Size", " ".join(parts)))
    levels = {level["label"]: level for level in verdict["levels"]}
    rows += [("Level", level["text"] + (f", from the {level['agent']}" if level["agent"] and level["value"] is not None else ""))
             for label, level in levels.items() if label != "Price target"]
    if verdict["sizing"]:
        rows.append(("Trader's sizing", verdict["sizing"]))
    if target := levels.get("Price target"):
        rows.append(("Level", target["text"] + (f", from the {target['agent']}" if target["value"] is not None else "")))
    rows += [("For information", line) for line in verdict["info"]]
    return [(label, " ".join(text.split())) for label, text in rows]     # one line each, whatever an agent wrote


def price_data_text(final_state: dict) -> str | None:
    """The price source that served the run, or None for a state that does not record it."""
    served = final_state.get("price_data")
    if served is None:
        return None
    return "; ".join(
        f"{symbol} from {p['source']}, {p['adjustment']}, last bar {p['last_bar']}"
        + ("" if p["last_bar_final"] else " (not final)")
        # A run logged before the basis was recorded does not say.
        + ("" if "split_basis" not in p else f", split basis {p['split_basis'] or 'not known'}")
        for symbol, p in served.items()
    ) or "no source recorded"


def price_dates_text(final_state: dict) -> str | None:
    """The run date and the price date, why they differ, and whose the prices are; None for a state without them."""
    check = final_state.get("price_check")
    if not check:
        return None
    dates = f"Run date {check['run_date']}, price date {check['price_date'] or 'none'}."
    return " ".join(part for part in (dates, check["note"], check.get("history_note")) if part)


def _header(ticker: str, final_state: dict, settings: dict | None) -> str:
    """The report's title and what produced it: analysis date, version, models, analysts, vendors."""
    lines = [f"# Trading Analysis Report: {ticker}", ""]
    if final_state.get("trade_date"):
        lines.append(f"- Analysis date: {final_state['trade_date']}")
    if final_state.get("final_trade_decision"):
        lines.append(f"- Rating: {rating_text(final_state)}")
    if final_state.get("review_reason"):
        lines.append(f"- Review: {final_state['review_reason']}")
    lines += [f"- {label}: {text}" for label, text in verdict_rows(final_state)]
    if dates := price_dates_text(final_state):
        lines.append(f"- {dates}")
    lines.append(f"- Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    if settings:
        s = settings.get
        deep_provider = s("deep_think_provider") or s("llm_provider", "?")
        quick_provider = s("quick_think_provider") or s("llm_provider", "?")
        if deep_provider == quick_provider:
            models = f"{deep_provider}, deep {s('deep_think_llm', '?')}, quick {s('quick_think_llm', '?')}"
        else:   # each tier on its own provider (#1440)
            models = (f"deep {deep_provider} {s('deep_think_llm', '?')}, "
                      f"quick {quick_provider} {s('quick_think_llm', '?')}")
        lines.append(f"- TradingAgents {s('version', '?')}: {models}")
        lines.append(f"- Analysts: {', '.join(analyst_names(s('analysts')))}; "
                     f"research debate rounds {s('max_debate_rounds', '?')}, "
                     f"risk debate rounds {s('max_risk_discuss_rounds', '?')}")
        vendors = {**(s("data_vendors") or {}), **(s("tool_vendors") or {})}
        if vendors:
            lines.append("- Data vendors: " + ", ".join(f"{k} {v}" for k, v in vendors.items()))
    if price_data := price_data_text(final_state):
        lines.append(f"- Price data: {price_data}")
    if final_state.get("memory_note"):
        lines.append(f"- Memory log: {final_state['memory_note']}")
    return "\n".join(lines) + "\n\n"


# The report's sections in order: (heading, folder, [(agent, file, state path)]).
_SECTIONS = (
    ("I. Analyst Team Reports", "1_analysts", (
        ("Market Analyst", "market.md", ("market_report",)),
        ("Sentiment Analyst", "sentiment.md", ("sentiment_report",)),
        ("News Analyst", "news.md", ("news_report",)),
        ("Fundamentals Analyst", "fundamentals.md", ("fundamentals_report",)),
    )),
    ("II. Research Team Decision", "2_research", (
        ("Bull Researcher", "bull.md", ("investment_debate_state", "bull_history")),
        ("Bear Researcher", "bear.md", ("investment_debate_state", "bear_history")),
        ("Research Manager", "manager.md", ("investment_plan",)),
    )),
    ("III. Trading Team Plan", "3_trading", (
        ("Trader", "trader.md", ("trader_investment_plan",)),
    )),
    ("IV. Risk Management Team Decision", "4_risk", (
        ("Aggressive Analyst", "aggressive.md", ("risk_debate_state", "aggressive_history")),
        ("Conservative Analyst", "conservative.md", ("risk_debate_state", "conservative_history")),
        ("Neutral Analyst", "neutral.md", ("risk_debate_state", "neutral_history")),
    )),
    ("V. Portfolio Manager Decision", "5_portfolio", (
        ("Portfolio Manager", "decision.md", ("final_trade_decision",)),
    )),
)


def _report_parts(final_state: dict) -> list[tuple[str, str, list[tuple[str, str, str]]]]:
    """The sections with something to say: (heading, folder, [(agent, file, text)])."""
    parts = []
    for heading, folder, agents in _SECTIONS:
        written = []
        for agent, filename, path in agents:
            value = final_state
            for key in path:
                value = (value or {}).get(key)
            if value:
                written.append((agent, filename, value))
        if written:
            parts.append((heading, folder, written))
    return parts


def write_report_tree(final_state: dict, ticker: str, save_path, settings: dict | None = None,
                      html: bool = True) -> Path:
    """Save a completed run's reports to ``save_path``; return the complete-report path.

    ``settings`` (``TradingAgentsGraph.run_settings()``) adds what produced the run
    to the report's header. ``html`` also writes ``complete_report.html``, one
    self-contained page of the same report (#1419).
    Reusing a directory replaces the generated report files, removing sections
    absent from this run and disabled HTML. Other files and directories are kept.
    """
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    parts = _report_parts(final_state)
    sections = []
    for heading, folder, written in parts:
        (save_path / folder).mkdir(exist_ok=True)
        for _agent, filename, text in written:
            (save_path / folder / filename).write_text(text, encoding="utf-8")
        content = "\n\n".join(f"### {agent}\n{text}" for agent, _filename, text in written)
        sections.append(f"## {heading}\n\n{content}")

    (save_path / "complete_report.md").write_text(
        _header(ticker, final_state, settings) + "\n\n".join(sections), encoding="utf-8"
    )
    if html:
        from tradingagents.report_html import render_report

        (save_path / "complete_report.html").write_text(
            render_report(ticker, final_state, settings, parts), encoding="utf-8"
        )
    else:
        (save_path / "complete_report.html").unlink(missing_ok=True)

    # Reconcile only the filenames owned by this writer; never clear the tree,
    # since callers may keep notes or other artifacts alongside the reports.
    current_files = {
        (folder, filename)
        for _heading, folder, written in parts
        for _agent, filename, _text in written
    }
    for _heading, folder, agents in _SECTIONS:
        for _agent, filename, _path in agents:
            if (folder, filename) not in current_files:
                (save_path / folder / filename).unlink(missing_ok=True)
    return save_path / "complete_report.md"
