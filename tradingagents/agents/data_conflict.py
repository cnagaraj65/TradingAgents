"""Whether two quoted figures really contradict each other. No model is asked.

They do when both quotes are in a report, each number is in its own quote, the measure and the
period are the same, and the numbers differ by more than rounding. The agent names the measure
and the period; where the report's own words say that they differ, those words win.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal

_UNSTATED = {"", "none", "n a", "na", "null", "unknown", "unclear", "unspecified", "not stated", "not specified", "not given"}

# One spelling for each period, in lower-case text.
_PERIODS = [(re.compile(pattern), name) for pattern, name in (
    (r"\b(?:ttm|ltm|(?:trailing|last)[\s-](?:twelve|12)[\s-]months?|trailing)\b", "ttm"),
    (r"\b(?:ntm|next[\s-](?:twelve|12)[\s-]months?|forward)\b", "forward"),
    (r"\b(?:9m|(?:nine|9)[\s-]months?)\b", "9m"),
    (r"\b(?:6m|(?:six|6)[\s-]months?|first[\s-]half|h1)\b", "6m"),
    (r"\b(?:ytd|year[\s-]to[\s-]date)\b", "ytd"),
    (r"\b(?:q1|(?:first|1st)[\s-]quarter)\b", "q1"),
    (r"\b(?:q2|(?:second|2nd)[\s-]quarter)\b", "q2"),
    (r"\b(?:q3|(?:third|3rd)[\s-]quarter)\b", "q3"),
    (r"\b(?:q4|(?:fourth|4th)[\s-]quarter)\b", "q4"),
    (r"\b(?:fy|fiscal(?:\s+year)?)[\s']*(?:20)?(\d\d)\b", r"fy\1"),
)]
_ADJUSTED = re.compile(r"\b(?:non[\s-]?gaap|adjusted|normali[sz]ed|pro[\s-]forma)\b")
_GAAP = re.compile(r"(?<!non)(?<!non[\s-])\bgaap\b")

_DATE = re.compile(r"\b\d{4}-\d\d(?:-\d\d)?\b")
_NUMBER = re.compile(
    r"(?<![\w.,])(?P<minus>-\s?)?(?P<currency>(?:us|hk|c|a)?[$€£¥₹])?\s?(?P<minus2>-)?"
    r"(?P<digits>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?!\d|[.,]\d)"
    r"(?:\s?(?P<unit>%|(?:percent|thousand|million|billion|trillion|bn|mn|tn|[xkmbt])\b))?(?![a-z])")
_UNITS = {"%": ("percent", 1), "percent": ("percent", 1), "x": ("times", 1),
          "k": ("amount", 10**3), "thousand": ("amount", 10**3),
          "m": ("amount", 10**6), "mn": ("amount", 10**6), "million": ("amount", 10**6),
          "b": ("amount", 10**9), "bn": ("amount", 10**9), "billion": ("amount", 10**9),
          "t": ("amount", 10**12), "tn": ("amount", 10**12), "trillion": ("amount", 10**12)}


@dataclass(frozen=True)
class _Number:
    digits: Decimal             # as written, with its sign
    kind: str                   # percent, times or amount
    scale: int | None           # None when no unit is written
    currency: str

    @property
    def value(self) -> Decimal:
        return self.digits * (self.scale or 1)

    @property
    def rounding(self) -> Decimal:
        """Half of the last digit written: how far the exact number may be from this one."""
        return Decimal(5).scaleb(self.digits.as_tuple().exponent - 1) * (self.scale or 1)


def _numbers(text: str) -> list[_Number]:
    found = []
    for m in _NUMBER.finditer(_DATE.sub(" ", text)):
        unit, currency = m["unit"], (m["currency"] or "").removeprefix("us")
        if not unit and not currency and re.fullmatch(r"(?:19|20)\d\d", m["digits"]):
            continue        # a year
        kind, scale = _UNITS[unit] if unit else ("amount", None)
        digits = Decimal(m["digits"].replace(",", ""))
        found.append(_Number(-digits if m["minus"] or m["minus2"] else digits, kind, scale, currency))
    return found


def _in_quote(number: str, quote: str) -> _Number | None:
    """The one number of ``quote`` that ``number`` names, with the unit the quote gives it."""
    named = _numbers(number)
    if len(named) != 1:
        return None
    wanted = named[0]
    unit_written = wanted.scale is not None
    same = {n for n in _numbers(quote) if n.digits == wanted.digits
            and (not unit_written or (n.kind, n.scale) == (wanted.kind, wanted.scale))
            and (not wanted.currency or not n.currency or n.currency == wanted.currency)}
    return same.pop() if len(same) == 1 else None


def _name(text: str) -> str:
    text = text.lower()
    for pattern, period in _PERIODS:
        text = pattern.sub(period, text)
    name = " ".join(re.findall(r"[^\W_]+", text))
    return "" if name in _UNSTATED else name


def _periods(text: str) -> tuple[set[str], set[str]]:
    """The spans (a quarter, nine months, ...) and the fiscal years that ``text`` names."""
    found = {m.expand(name) for pattern, name in _PERIODS for m in pattern.finditer(text)}
    years = {p for p in found if p.startswith("fy")}
    return found - years, years


def _periods_differ(one: str, other: str) -> bool:
    (spans, years), (other_spans, other_years) = _periods(one), _periods(other)
    if one == other:
        return len(spans) > 1 or len(years) > 1         # one sentence about several periods
    if spans and other_spans:
        return not spans & other_spans or bool(years and other_years and not years & other_years)
    if (spans and other_years) or (other_spans and years):
        return True                                     # a part of a year against the whole of one
    return bool(years and other_years and not years & other_years)


def _bases_differ(one: str, other: str) -> bool:
    adjusted = bool(_ADJUSTED.search(one)), bool(_ADJUSTED.search(other))
    if one == other:
        return adjusted[0] and bool(_GAAP.search(one))
    return adjusted[0] != adjusted[1]


def why_no_conflict(figures: list[dict]) -> str:
    """What keeps ``figures`` from being a contradiction, or "" when they are one.

    Each holds ``measure``, ``period``, ``number``, ``quote``, ``found_in`` (a report or None)
    and ``context``, the report's own text of the quote. The texts are lower-case and unmarked.
    """
    if len(figures) != 2:
        return f"it must give two figures to compare and gave {len(figures) or 'none'}"
    missing = []
    if any(not f["found_in"] for f in figures):
        missing.append("a quote was not found as a whole sentence or table row in an analyst report")
    numbers = [_in_quote(f["number"], f["quote"]) for f in figures]
    if None in numbers:
        missing.append("a number does not appear, or not clearly, in its own quote")
    measures, periods = ([_name(f[key]) for f in figures] for key in ("measure", "period"))
    if not all(measures) or measures[0] != measures[1]:
        missing.append("the measure is not the same for both, or not given")
    elif _bases_differ(*(f["context"] or f["quote"] for f in figures)):
        missing.append("the measure is not shown to be the same: a quote speaks of an adjusted figure")
    if not all(periods) or periods[0] != periods[1]:
        missing.append("the period is not the same for both, or not given")
    elif _periods_differ(*(f["context"] or f["quote"] for f in figures)):
        missing.append("the period is not the same in the words of the quotes")
    if None not in numbers:
        one, other = numbers
        if one.kind != other.kind or (one.currency and other.currency and one.currency != other.currency) \
                or (one.scale is None) != (other.scale is None) and one.kind == "amount":
            missing.append("the two numbers are not written in units that can be compared")
        elif abs(one.value - other.value) <= max(one.rounding, other.rounding):
            missing.append("the two numbers agree after rounding")
    return "; ".join(missing)
