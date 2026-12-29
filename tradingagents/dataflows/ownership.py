"""Whose bars a ticker's price history holds.

A vendor files bars under a ticker, and a ticker can pass from one security to another. The rule
here finds where today's security begins; ``prices`` applies it to a run's history and
``stockai_eval.universe`` to the draw. It cuts only where Massive gives two different FIGIs. A
list date, a jump or a gap says no more than where to ask: a company that moved its listing, was
halted or collapsed keeps its history.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator

import pandas as pd

from tradingagents.dataflows.errors import VendorError
from tradingagents.dataflows.sessions import is_session
from tradingagents.dataflows.splits import Split, new_for_old
from tradingagents.dataflows.vendors.yahoo.common import price_text

logger = logging.getLogger(__name__)

# A close more than this many times the one before it, or less than one part in it, is a jump.
_JUMP = 3
# More trading sessions in a row than this without a bar are a gap.
_GAP = 10

# What a name may gain or lose while the company stays the same: its legal form and the share's title.
_NOT_THE_NAME = {
    "the", "inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "sa", "nv", "ag",
    "llc", "lp", "holding", "holdings", "group", "common", "ordinary", "stock", "share", "shares", "class", "series",
    "a", "b", "c",
}

Bars = list[tuple[str, float]]      # (day, close), oldest first


def own_history(symbol: str, bars: Bars, security: Callable[[str], dict] | None,
                splits: Callable[[], list[Split]]) -> dict:
    """``own_from``, the first day that counts, and ``history_note``, why in words; {} when nothing is to be said.

    A note without ``own_from`` is a warning: bars were kept that may be another security's.
    ``security(day)`` is what the ticker named on ``day``, "" being today, as ``polygon.security``
    gives it; None when the vendor of the bars cannot say. ``splits()`` is asked only for a jump.
    """
    def ask(day: str) -> dict:
        try:
            return security(day) if security else {}
        except VendorError as exc:
            logger.warning("What %s named %s is not known: %s", symbol, f"on {day}" if day else "today", exc)
            return {}

    if cut := _before_list_date(symbol, bars, ask):
        return cut
    warning = ""
    for i, why in _places(bars, splits):
        before = ask(bars[i - 1][0])
        after = ask(bars[i][0]) if before.get("figi") else {}
        if not after.get("figi"):
            warning = warning or why
        elif before["figi"] != after["figi"]:
            cut = _cut(symbol, bars[i][0], before, after)
            return {**cut, "history_note": f"{cut['history_note']} {warning}".strip()}
    return {"history_note": warning} if warning else {}


def _before_list_date(symbol: str, bars: Bars, ask: Callable[[str], dict]) -> dict:
    """The cut at today's list date, when the last bar before it was another security's; else {}."""
    now = ask("")
    listed = now.get("list_date")
    older = sum(day < listed for day, _ in bars) if listed and now.get("figi") else 0
    if not older:
        return {}
    then = ask(bars[older - 1][0])
    if not then.get("figi") or then["figi"] == now["figi"]:
        return {}
    # A ticker that trades on the next session at a like price has not gone to somebody else.
    traded_on = older < len(bars) and not (
        _jumps(bars[older - 1][1], bars[older][1]) or _misses(bars[older - 1][0], bars[older][0], 0))
    return _cut(symbol, listed, then, now, traded_on)


def _cut(symbol: str, own_from: str, then: dict, now: dict, traded_on: bool = False) -> dict:
    same_filer = then.get("cik") and then.get("cik") == now.get("cik")
    if traded_on or same_filer or (_name(then) and _name(then) == _name(now)):
        note = f"Massive lists {symbol} as a new security since {own_from}, and earlier prices are not used."
    else:
        note = (f"Earlier prices under this ticker belong to {then.get('name') or 'another security'} "
                "and are not used.")
    return {"own_from": own_from, "history_note": note}


def _name(security: dict) -> list[str]:
    """The words of a security's name that tell companies apart."""
    words = re.findall(r"\w+", (security.get("name") or "").lower())
    return [word for word in words if word not in _NOT_THE_NAME]


def _jumps(before: float, after: float) -> bool:
    return after > _JUMP * before or _JUMP * after < before


def _misses(before: str, after: str, allowed: int) -> bool:
    """Whether more than ``allowed`` trading sessions lie between two days."""
    day, last, missed = pd.Timestamp(before), pd.Timestamp(after), 0
    if (last - day).days <= allowed:
        return False
    while missed <= allowed and (day := day + pd.Timedelta(days=1)) < last:
        missed += is_session(day)
    return missed > allowed


def _places(bars: Bars, splits: Callable[[], list[Split]]) -> Iterator[tuple[int, str]]:
    """Where the bars may change owner, newest first: the first bar after it, and the warning it is worth.

    That is a jump in the closes that no split of its day explains, or a gap in the bars.
    """
    pairs = [(i, *bars[i - 1], *bars[i]) for i in range(len(bars) - 1, 0, -1)]
    known, why = [], "with no split on record"
    if any(_jumps(before, after) for _, _, before, _, after in pairs):
        try:
            known = splits()
        except VendorError:
            why = "and the split history is unavailable"
    for i, last, before, first, after in pairs:
        if _jumps(before, after) and _jumps(before, after * new_for_old(s for s in known if last < s.day <= first)):
            yield i, (f"The close went from {price_text(before)} to {price_text(after)} on {first} {why}: "
                      "prices before that day may belong to another security.")
        elif _misses(last, first, _GAP):
            yield i, (f"There are no prices between {last} and {first}: "
                      "prices before that gap may belong to another security.")
