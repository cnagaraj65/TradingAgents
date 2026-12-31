"""The verdict, made in Python. No model is asked and none reads what is written here.

It starts from the agents' rating and can only take a buy away: a Buy or Overweight that
fails a rule, or that a debate agent rightly vetoed, becomes "No trade", and one that cannot
be judged, or whose reports contradict each other, becomes REVIEW. Every other rating stands
as it is, and nothing raises one.

The rules read the run's own prices, the levels in the agents' typed fields and the earnings
calendar, never prose. The limits are ``verdict`` in the config. ``_LIMITS`` lists them.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from datetime import date

from tradingagents.agents.data_conflict import why_no_conflict
from tradingagents.agents.rating import RATING_NO_TRADE, RATING_REVIEW
from tradingagents.agents.schemas import LEVEL_LABELS, VetoReason
from tradingagents.dataflows.date_window import is_historical
from tradingagents.dataflows.sessions import is_us_stock
from tradingagents.dataflows.symbols import normalize_symbol
from tradingagents.portfolio import PortfolioContext

PASS, FAIL, NOT_TESTED, NOT_APPLICABLE = "PASS", "FAIL", "NOT TESTED", "NOT APPLICABLE"
TREND, STOP, REWARD, EARNINGS = "1 Trend", "2 Stop", "3 Reward to risk", "6 Earnings"
ACCEPTED, NOT_ACCEPTED, WARNING_ONLY, CONFLICT, UNREAD = (
    "accepted", "not accepted", "would have vetoed", "data conflict", "could not be read")
PAST_RUN_SIZE = "My portfolio file is current, not from that date"

_LIMITS = ("fast_average_days", "slow_average_days", "month_days", "year_days", "max_stop_pct",
           "min_reward_risk", "earnings_days", "risk_per_trade_pct", "max_position_pct")
_BUYS = ("Buy", "Overweight")
_REPORTS = (("market report", "market_report"), ("sentiment report", "sentiment_report"),
            ("news report", "news_report"), ("fundamentals report", "fundamentals_report"))
_EPSILON = 1e-9     # so that a level written exactly at a limit is at it, not past it


def verdict_limits(verdict: dict | None, fact_check: dict | None) -> dict | None:
    """The rules' limits, or None when the rules are off. A missing one is refused before any call."""
    if not verdict:
        return None
    limits = {**verdict, "entry_pct": (fact_check or {}).get("entry_pct")}
    if missing := [name for name in (*_LIMITS, "entry_pct") if limits.get(name) is None]:
        raise ValueError(f"The verdict rules need these settings: {', '.join(missing)} "
                         "(entry_pct is under fact_check, the others under verdict)")
    return limits


# --- the rules ------------------------------------------------------------------


def _row(rule: str, result: str, inputs: str, limit: str, source: str, reason: str) -> dict:
    return {"rule": rule, "result": result, "inputs": inputs, "limit": limit, "source": source, "reason": reason}


def _average(closes: list[float], days: int) -> float:
    return math.fsum(closes[-days:]) / days


def _trend(facts: dict, limits: dict) -> dict:
    fast, slow, month = (limits[k] for k in ("fast_average_days", "slow_average_days", "month_days"))
    limit = (f"close above the {fast}-day and {slow}-day averages; {slow}-day average "
             f"not lower than {month} trading days ago")
    days, closes = list(facts["closes"]), list(facts["closes"].values())
    source = f"{facts['source']}, daily closes to {days[-1]}"
    if len(closes) < slow + month:
        return _row(TREND, NOT_TESTED, f"{len(closes)} daily bars", limit, source,
                    f"needs {slow + month} daily bars, only {len(closes)} exist")
    close, near, far, before = (closes[-1], _average(closes, fast), _average(closes, slow),
                                _average(closes[:-month], slow))
    wrong = [f"the close {close:.2f} is not above the {n}-day average {value:.2f}"
             for n, value in ((fast, near), (slow, far)) if close <= value + _EPSILON]
    if far < before - _EPSILON:
        wrong.append(f"the {slow}-day average {far:.2f} is lower than {month} trading days ago, {before:.2f}")
    return _row(TREND, FAIL if wrong else PASS,
                f"close {close:.2f}; {fast}-day average {near:.2f}; {slow}-day average {far:.2f}, "
                f"{month} trading days ago {before:.2f}", limit, source,
                "; ".join(wrong) or "the close is above both averages and the long one has not fallen")


def _money(value: float | None) -> str:
    return "not provided" if value is None else f"{value:.2f}"


def _long_levels(levels: dict) -> tuple[list[float | None], str]:
    """Entry, stop and target of a purchase, and why there are none when the Trader proposed no purchase."""
    if levels.get("action") != "Buy":
        said = levels.get("action") or "no readable action"
        return [None, None, None], f"the Trader's own action is {said}, so its levels are not those of a purchase"
    return [(levels.get(kind) or {}).get("value") for kind in ("entry", "stop", "target")], ""


def _stop(levels: dict, limits: dict) -> dict:
    (entry, stop, _), not_a_buy = _long_levels(levels)
    maximum = limits["max_stop_pct"]
    inputs, limit = f"entry {_money(entry)}; stop {_money(stop)}", f"below the entry, at most {maximum:g}% below it"
    source = "the Trader's entry and stop fields"
    if entry is None or stop is None:
        missing = " and ".join(name for name, value in (("entry", entry), ("stop", stop)) if value is None)
        return _row(STOP, FAIL, inputs, limit, source, not_a_buy or f"no {missing} was given")
    distance = (1 - stop / entry) * 100
    if stop >= entry:
        return _row(STOP, FAIL, inputs, limit, source, "the stop is not below the entry")
    far = distance > maximum + _EPSILON
    return _row(STOP, FAIL if far else PASS, inputs, limit, source,
                f"the stop is {distance:.2f}% below the entry" + (f", more than {maximum:g}%" if far else ""))


def _reward(levels: dict, close: float, limits: dict) -> dict:
    (entry, stop, target), not_a_buy = _long_levels(levels)
    minimum, reach = limits["min_reward_risk"], limits["entry_pct"]
    inputs = f"entry {_money(entry)}; stop {_money(stop)}; target {_money(target)}; close {close:.2f}"
    limit = f"at least {minimum:g} to 1; stop < entry < target; entry within {reach:g}% of the last close"
    source = "the Trader's entry and stop fields, the Portfolio Manager's target field"
    wrong = []
    if missing := [name for name, value in (("entry", entry), ("stop", stop), ("target", target)) if value is None]:
        wrong.append(not_a_buy or f"no {' and no '.join(missing)} was given")
    if entry is not None:
        distance = (entry / close - 1) * 100
        if abs(distance) > reach + _EPSILON:
            wrong.append(f"the entry is {abs(distance):.2f}% {'above' if distance > 0 else 'below'} the last close")
    ratio = None
    if not missing:
        if not stop < entry < target:
            wrong.append("the levels are not in the order stop, entry, target")
        else:
            ratio = (target - entry) / (entry - stop)
            if ratio < minimum - _EPSILON:
                wrong.append(f"reward to risk is {ratio:.2f} to 1, less than {minimum:g}")
    return _row(REWARD, FAIL if wrong else PASS, inputs, limit, source,
                "; ".join(wrong) or f"reward to risk is {ratio:.2f} to 1")


def _earnings(earnings: dict, run_date: str, limits: dict) -> tuple[dict, str | None]:
    """The earnings rule, and the warning a date nobody knows deserves."""
    window = limits["earnings_days"]
    limit = f"no report 0 to {window:g} calendar days after the run date"
    source, status = earnings.get("source") or "no calendar was read", earnings.get("status")
    if status == "not_applicable":
        return _row(EARNINGS, NOT_APPLICABLE, "not a company's stock", limit, source, "not applicable"), None
    if status != "known":
        warning = ("Earnings date not available for past runs" if status == "past_run"
                   else "Earnings date unknown: check it yourself before buying.")
        return _row(EARNINGS, NOT_TESTED, "no date", limit, source, warning), warning
    days = (date.fromisoformat(earnings["date"]) - date.fromisoformat(run_date)).days
    near = 0 <= days <= window
    return _row(EARNINGS, FAIL if near else PASS, f"next report {earnings['date']}; run date {run_date}", limit, source,
                f"the next report is {days} calendar day{'' if days == 1 else 's'} after the run date"), None


# --- vetoes ---------------------------------------------------------------------

_LISTED = re.compile(r"^\s*(?:>\s*)*(?:(?:[-+*•]|\d+[.)])\s+)?")
_LABEL = re.compile(r"\s*(\*\*|__)(?:(?!\1).)+(?::\1|\1\s?:)\s*")       # "**Data gap:** ", which a quote may leave out
_TABLE_RULE = re.compile(r"^\s*\|?[\s:|-]*-[\s:|-]*$")
_SAME = str.maketrans({"“": '"', "”": '"', "’": "'", "‘": "'", "–": "-", "—": "-", "−": "-", "\u00a0": " ",
                       "*": None, "`": None, "_": None, "\\": None, "…": "..."})


def _words(text: str) -> str:
    """Text without its markup, so that a copied quote matches however it was typed."""
    return " ".join(text.translate(_SAME).replace("|", " ").split()).lower()


def _bare(text: str) -> str:
    return text.strip(" \"'.,;:!?")


def _sentence(text: str) -> tuple[str, str]:
    """A sentence, and the same without the bold label it starts with, "" when nothing is left."""
    return _words(text), _words(_LABEL.sub("", text, count=1) if _LABEL.match(text) else text)


def _passages(report: str) -> list[list[tuple[str, str]]]:
    """The report as runs of whole sentences. A table row is a run by itself; headings are left out."""
    lines = report.splitlines()
    runs: list[list[tuple[str, str]]] = [[]]
    for line, following in zip(lines, [*lines[1:], ""], strict=False):
        plain = line.strip()
        if not plain or plain.startswith("#") or _TABLE_RULE.match(plain):
            runs.append([])
        elif plain.startswith("|"):
            if not _TABLE_RULE.match(following):        # a table's column names state nothing
                runs += [[(_words(plain), "")], []]
        else:
            text = _LISTED.sub("", line)
            if text.strip() != plain:
                runs.append([])
            runs[-1] += [_sentence(s) for s in re.split(r"(?<=[.!?])[\"')\]*”]*\s+(?![a-z])", text) if s.strip()]
    return [run for run in runs if run]


def _find(quote: str, reports: dict) -> tuple[str | None, str]:
    """The report that holds ``quote``, and its own text there with every label; (None, "") without one."""
    wanted = _bare(_words(_LISTED.sub("", quote or "")))
    if not wanted:
        return None, ""
    for name, key in _REPORTS:
        for run in _passages(reports.get(key) or ""):
            for start in range(len(run)):
                # Every reading so far that the quote could still go on from, labels kept or left out.
                texts, whole = {""}, ""
                for sentence in run[start:]:
                    whole = f"{whole} {sentence[0]}".strip()
                    texts = {f"{text} {way}".strip() for text in texts for way in sentence if way}
                    if any(_bare(text) == wanted for text in texts):
                        return name, whole
                    texts = {text for text in texts if len(text) <= len(wanted) + 10 and _bare(text) in wanted}
                    if not texts:
                        break
    return None, ""


def quote_found(quote: str, reports: dict) -> str | None:
    """The report that holds ``quote`` as whole sentences or a whole table row, or None."""
    return _find(quote, reports)[0]


def _judge_figures(figures: list[dict], state: dict) -> tuple[list[dict], str]:
    """The figures with the report each quote is in, and why they are no contradiction, or ""."""
    shown, compared = [], []
    for given in figures:
        figure = {key: str(given.get(key) or "").strip() for key in ("measure", "period", "number", "quote")}
        found, context = _find(figure["quote"], state)
        shown.append({**figure, "found_in": found})
        compared.append({**{key: _words(text) for key, text in figure.items()}, "found_in": found, "context": context})
    return shown, why_no_conflict(compared)


def veto_evidence(veto: dict) -> str:
    """A judged veto's quotes with their sources, for a reader."""
    if veto["figures"]:
        return " against ".join(
            f"{f['measure'] or 'no measure'}, {f['period'] or 'no period'}: {f['number'] or 'no number'}, "
            f"\"{f['quote']}\" ({f['found_in'] or 'not found in a report'})" for f in veto["figures"])
    return f"\"{veto['quote']}\" ({veto['found_in'] or 'not found in a report'})"


def _judge_vetoes(vetoes: list[dict], state: dict) -> list[dict]:
    """Every veto once, with what became of it."""
    rows, seen = [], set()
    for veto in vetoes:
        agent = veto["agent"]
        reason, claim, quote = (str(veto.get(k) or "").strip() for k in ("reason", "claim", "quote"))
        reason = reason.rstrip(".").lower()
        row = {"agent": agent, "reason": reason, "claim": claim, "quote": quote, "found_in": None, "figures": []}
        if (key := (agent, reason, quote, str(veto.get("figures") or ""), bool(veto.get("unread")))) in seen:
            continue
        seen.add(key)
        if veto.get("unread"):
            row.update(result=UNREAD, why="its answer did not have the form that holds a veto")
        elif reason not in list(VetoReason):
            row.update(result=NOT_ACCEPTED, why="this is not a reason for a veto")
        elif reason == VetoReason.DATA:
            figures, why = _judge_figures(veto.get("figures") or [], state)
            row.update(result=WARNING_ONLY if why else CONFLICT, figures=figures, found_in=quote_found(quote, state),
                       why=why or "two reports, or two places in one, give one measure and period different numbers")
        elif (found := quote_found(quote, state)) is None:
            row.update(result=NOT_ACCEPTED, why="its quote was not found as a whole sentence or table row "
                                                "in an analyst report")
        else:
            row.update(result=WARNING_ONLY if reason == VetoReason.FUNDAMENTALS else ACCEPTED, found_in=found,
                       why=f"its quote is in the {found}")
        rows.append(row)
    return rows


# --- the verdict ----------------------------------------------------------------


def _level_rows(levels: dict, close: float | None, buy: bool) -> list[dict]:
    """Each level under a label that says what it means for the Trader's own action."""
    labels = LEVEL_LABELS.get(levels.get("action") or "", ("Trader's price level", "Trader's stop level"))
    rows = []
    for kind, label in zip(("entry", "stop", "target"), (*labels, "Price target"), strict=True):
        level = levels.get(kind) or {}
        value = level.get("value")
        if kind == "target" and value is None and not buy:
            continue
        text = f"{label}: {_money(value)}"
        if value is not None and close:
            distance = (value / close - 1) * 100
            text = f"{label} {_money(value)} ({abs(distance):.1f}% {'below' if distance < 0 else 'above'} the last close)"
        rows.append({"label": label, "value": value, "agent": level.get("agent"), "text": text})
    return rows


def _information(levels: dict, facts: dict, limits: dict) -> list[str]:
    """What helps to judge a purchase's target. None of it blocks."""
    (entry, stop, target), _ = _long_levels(levels)
    close = list(facts["closes"].values())[-1]
    if target is None or entry is None:
        return []
    lines = [f"The target needs a {(target / entry - 1) * 100:.1f}% gain from the entry"]
    atr = facts["indicators"].get("atr")
    lines[0] += (f", {(target - entry) / atr:.1f} ATRs (ATR {atr:.2f})." if isinstance(atr, float) and atr > 0
                 else "; the ATR is not available.")
    year, highs = limits["year_days"], list((facts.get("highs") or {}).values())
    if len(highs) < year:
        lines.append(f"The 52-week high is not known: only {len(highs)} daily bars exist.")
    elif target > (high := max(highs[-year:])):
        lines.append(f"Warning: the target of {target:.2f} is above the 52-week high of {high:.2f}.")
    if stop is not None:
        lines.append(f"Bought at the last close of {close:.2f} instead, reward to risk is "
                     + (f"{(target - close) / (close - stop):.1f} to 1." if stop < close < target
                        else "not possible: the close is not between the stop and the target."))
    return lines


def decide(state: dict, facts: dict | None, limits: dict) -> dict:
    """The verdict and everything it rests on, as plain data for the page and the state log.

    ``state`` holds the agents' rating as ``original_rating`` and, as ``final_rating``, the
    rating after the fact check. ``facts`` comes from ``load_price_facts``.
    """
    facts = facts or {}
    agents_rating, start = state["original_rating"], state["final_rating"]
    levels, buy = state.get("levels") or {}, agents_rating in _BUYS
    priced = "closes" in facts
    close = list(facts["closes"].values())[-1] if priced else None
    vetoes = _judge_vetoes(state.get("vetoes") or [], state)
    result = {
        "verdict": start, "agents_rating": agents_rating, "start": start, "reason": "", "rules": [],
        "vetoes": vetoes, "info": [], "size": None, "sizing": levels.get("sizing"),
        "levels": _level_rows(levels, close, buy),
        "warnings": [f"{v['agent']}: {v['reason']}. {veto_evidence(v)}. It changes nothing."
                     for v in vetoes if v["result"] == WARNING_ONLY],
    }
    if not priced:
        return {**result, "verdict": RATING_REVIEW,
                "reason": f"No usable prices: {facts.get('problem', 'none were loaded')}"}
    if not buy:
        return result

    earnings, warning = _earnings(state.get("earnings") or {}, state["trade_date"], limits)
    result["rules"] = rules = [_trend(facts, limits), _stop(levels, limits), _reward(levels, close, limits), earnings]
    result["info"] = _information(levels, facts, limits)
    if warning:
        result["warnings"].append(warning)

    failed = [f"Rule {r['rule']} failed: {r['reason']}." for r in rules if r["result"] == FAIL]
    vetoed = [f"{v['agent']} vetoed it: {v['reason']}. \"{v['quote']}\" ({v['found_in']})."
              for v in vetoes if v["result"] == ACCEPTED]
    conflicts = [f"The reports contradict each other, as {v['agent']} says: {veto_evidence(v)}."
                 for v in vetoes if v["result"] == CONFLICT]
    untested = [f"Rule {TREND} could not be tested: {rules[0]['reason']}."] if rules[0]["result"] == NOT_TESTED else []
    agents = list(dict.fromkeys(v["agent"] for v in vetoes if v["result"] == UNREAD))
    unread = [f"Whether {', '.join(agents)} raised a veto could not be read."] if agents else []
    if start == RATING_REVIEW or untested:
        result["verdict"] = RATING_REVIEW
    elif failed:        # whatever the unread veto said, it could not have saved the buy
        result["verdict"] = RATING_NO_TRADE
    elif unread:
        result["verdict"] = RATING_REVIEW
    elif vetoed:
        result["verdict"] = RATING_NO_TRADE
    elif conflicts:
        result["verdict"] = RATING_REVIEW
    result["reason"] = " ".join(untested + failed + unread + vetoed + conflicts)
    return result


# --- the size -------------------------------------------------------------------


def _priced_in_dollars(symbol: str) -> bool:
    canonical = normalize_symbol(symbol)
    return is_us_stock(canonical) or canonical.endswith("-USD")


def _no_size(reason: str) -> dict:
    return {"shares": None, "reason": reason, "account_value": None, "max_price": None, "max_price_by": None,
            "limits": []}


def _highest_price(entry: float, limits: dict, sized: dict, stop: float, target: float) -> tuple[float, str]:
    """The most to pay for a share, rounded down to a cent, and which limit sets it.

    ``sized`` has the highest price each limit of the size allows. The stop and the target do not move
    with the price paid, so a higher one also brings rules 2 and 3 nearer. The entry passes them all.
    """
    share, ratio = 1 - limits["max_stop_pct"] / 100, limits["min_reward_risk"]
    highest = {
        **sized,
        "rule 2, the distance to the stop": stop / share if share > 0 else math.inf,
        "rule 3, reward to risk": (target + ratio * stop) / (1 + ratio),
    }
    top = min(highest.values())
    return (max(entry, math.floor(top * 100 + _EPSILON) / 100),
            " and ".join(name for name, price in highest.items() if price <= top + _EPSILON))


def position_size(state: dict, close: float, close_of: Callable[[str], float | None], limits: dict) -> dict:
    """How many shares a standing Buy or Overweight may add, or why that cannot be said.

    ``close`` is the stock's last close and ``close_of`` gives a holding's, None when it has none.
    """
    if state.get("portfolio") is None:
        return _no_size("No portfolio file was supplied.")
    if is_historical(state["trade_date"]):
        return _no_size(f"{PAST_RUN_SIZE}.")
    book, ticker = PortfolioContext.model_validate(state["portfolio"]), state["company_of_interest"]
    held = [p for p in book.positions if p.quantity]
    currency = (book.currency or "").strip().upper()
    if not currency:
        return _no_size("The portfolio file names no currency.")
    if currency != "USD":
        return _no_size(f"The portfolio file is in {currency}, another currency than the US dollar.")
    if foreign := [s for s in dict.fromkeys([ticker, *(p.ticker for p in held)]) if not _priced_in_dollars(s)]:
        return _no_size(f"Not listed in the US, so priced in another currency or in one not known here: "
                        f"{', '.join(foreign)}.")
    if short := [p.ticker for p in held if p.quantity < 0]:
        return _no_size(f"The portfolio file has a short position: {', '.join(short)}.")
    if book.cash is None:
        return _no_size("The portfolio file gives no cash.")

    own = {id(p) for p in book.positions_in(ticker)}
    prices = [close if id(p) in own else close_of(p.ticker) for p in held]
    if unpriced := [p.ticker for p, price in zip(held, prices, strict=True) if price is None]:
        return _no_size(f"No current close was found for {', '.join(unpriced)}, so the account value is not known.")

    entry, stop, target = (state["levels"][kind]["value"] for kind in ("entry", "stop", "target"))
    account = book.cash + math.fsum(p.quantity * price for p, price in zip(held, prices, strict=True))
    already = math.fsum(p.quantity * close for p in held if id(p) in own)
    risk, most = account * limits["risk_per_trade_pct"] / 100, account * limits["max_position_pct"] / 100

    def shares(money: float, each: float) -> int:
        return max(0, math.floor(money / each + _EPSILON))

    full = ("already at the maximum position" if already else "one share costs more than the maximum position")
    found = [
        ("the risk limit", shares(risk, entry - stop), "the risk limit is below one share",
         f"{limits['risk_per_trade_pct']:g}% of {account:,.2f} is {risk:,.2f}, at {entry - stop:.2f} a share"),
        ("the maximum position", shares(most - already, entry), full,
         f"{limits['max_position_pct']:g}% of {account:,.2f} is {most:,.2f}, less {already:,.2f} held, at {entry:.2f} a share"),
        ("cash", shares(book.cash, entry), "not enough cash", f"{book.cash:,.2f} at {entry:.2f} a share"),
    ]
    count = min(n for _, n, _, _ in found)
    reason = (f"Set by {' and '.join(name for name, n, _, _ in found if n == count)}." if count
              else f"0 shares: {'; '.join(why for _, n, why, _ in found if n == 0)}.")
    price = by = None
    if count:
        price, by = _highest_price(entry, limits, {
            # What is held counts at the last close, as it does above.
            "the risk limit": stop + risk / count,
            "the maximum position": (most - already) / count,
            "cash": book.cash / count,
        }, stop, target)
    return {"shares": count, "reason": reason, "account_value": round(account, 2),
            "max_price": price, "max_price_by": by,
            "limits": [{"limit": name, "shares": n, "inputs": inputs} for name, n, _, inputs in found]}
