"""Stock splits, and how many of them a figure from a filing already counts.

A vendor restates every past price for each later split, while a filing keeps the per-share
figures of its day. The two meet only on the shares of one date, the run's: ``prices`` puts the
prices there, and ``ShareFigures`` the figures filed with the SEC.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction

# A company may count a split in a filing made shortly before the vendor's date for it, so a
# filing made this close before a split must show by its own figures whether it does.
_NEAR = timedelta(days=30)

# A share split has a small number on one side (3-for-2, 21-for-20 for a 5% stock dividend).
# Vendors also record a spin-off as a split, 1973-for-1000 say: it moves the price only.
_MOST_ON_ONE_SIDE = 20

# Two copies of one share count that differ by more than this are not on the same shares.
_JUMP = 1.4


@dataclass(frozen=True)
class Split:
    day: str        # the first day traded on the new shares, YYYY-MM-DD
    ratio: float    # new shares for one old

    @property
    def terms(self) -> tuple[int, int] | None:
        """(new, old) of a plain split; None when the ratio is not one."""
        size = max(self.ratio, 1 / self.ratio)
        near = Fraction(size).limit_denominator(_MOST_ON_ONE_SIDE)
        if abs(float(near) - size) > 1e-6 * size:
            return None
        large, small = near.numerator, near.denominator
        return (large, small) if self.ratio >= 1 else (small, large)

    def __str__(self) -> str:
        if self.terms is None:
            return f"{self.ratio:g} adjustment of {self.day}"
        new, old = self.terms
        return f"{new}-for-{old} {'' if new >= old else 'reverse '}split of {self.day}"


def new_for_old(splits: Iterable[Split]) -> float:
    """How many shares one share became over ``splits``."""
    return math.prod(s.ratio for s in splits)


def is_share_unit(unit: str) -> bool:
    return unit == "shares" or unit.endswith("/shares")


def _rounding(value: float) -> float:
    """Half the last digit a per-share figure was given to, which is a cent or finer."""
    return 0.5 * 10.0 ** -max(2, -Decimal(repr(value)).as_tuple().exponent)


def _over(value: float, unit: str, ratio: float) -> float:
    return value * ratio if unit == "shares" else value / ratio


def _same(before: float, unit: str, ratio: float, after: float) -> bool:
    """Whether ``after`` is ``before`` restated for ``ratio``, as far as rounding shows."""
    expected = _over(before, unit, ratio)
    slack = 0.01 * abs(expected)
    if unit != "shares":
        slack += _over(_rounding(before), unit, ratio) + _rounding(after)
    return abs(after - expected) <= slack


class ShareFigures:
    """The share counts and per-share figures of one filer, on the shares of the date ``basis``.

    ``us_gaap`` are EDGAR's facts, of which ``tags`` filed by ``filed_by`` are read. Which splits
    a figure counts is read from the filings, never assumed from the filing date alone:

    - a period that ended on or after a split counts it, and a filing made well before it does not;
    - else the figure is set against an earlier filing's copy of it: restated, or repeated;
    - else it is on the shares of the rest of its filing, if all of that is on the same ones.

    A figure that none of these place is withheld.
    """

    def __init__(self, us_gaap: dict, tags: Iterable[str], splits: list[Split], filed_by: str, basis: str):
        self.splits, self.basis = sorted(splits, key=lambda s: s.day), basis
        self._target = self._counted_by(basis)
        self._counts: dict[int, int] = {}   # id of a fact -> how many of ``splits`` it counts, oldest first
        # The last filing that restates share counts with no split to explain it: with the per-share
        # figures (a split is missing), or without them (the counts were tagged in the wrong scale).
        self._broken = self._rescaled = ""
        self._converted: set[Split] = set()
        self._unclear: set[str] = set()
        self._read(us_gaap, tags, filed_by)

    def _counted_by(self, day: str) -> int:
        return sum(s.day <= day for s in self.splits)

    def _read(self, us_gaap: dict, tags: Iterable[str], filed_by: str) -> None:
        filings = defaultdict(list)
        for tag in tags:
            for unit, facts in (us_gaap.get(tag) or {}).get("units", {}).items():
                for fact in facts if is_share_unit(unit) else ():
                    if fact["filed"] <= filed_by:
                        figure = (tag, unit, fact.get("start"), fact["end"])
                        filings[fact["filed"], fact.get("accn", "")].append((figure, fact))

        copies: dict[tuple, tuple[float, int]] = {}     # the last placed copy of a figure, and its count
        for (filed, _), figures in sorted(filings.items(), key=lambda item: item[0]):
            most = self._counted_by((date.fromisoformat(filed) + _NEAR).isoformat())
            again = [(figure, fact["val"], copies[figure]) for figure, fact in figures if figure in copies]
            if any(self._jumps(figure, value, copy, most) for figure, value, copy in again):
                if any(self._steady(figure, value, copy, most) for figure, value, copy in again):
                    self._rescaled = filed
                else:
                    self._counts.clear()
                    copies.clear()
                    self._broken = filed
            placed = [self._place(figure, fact["val"], copies.get(figure), most) for figure, fact in figures]
            told = {count for count in placed if count is not None}
            for (figure, fact), count in zip(figures, placed, strict=True):
                if count is None and len(told) == 1:
                    (count,) = told
                if count is not None:
                    self._counts[id(fact)] = count
                    copies[figure] = (fact["val"], count)

    def _possible(self, figure: tuple, copy: tuple[float, int] | None, most: int) -> range:
        least = max(self._counted_by(figure[-1]), copy[1] if copy else 0)
        return range(min(least, most), most + 1)

    def _place(self, figure: tuple, value: float, copy: tuple[float, int] | None, most: int) -> int | None:
        possible = self._possible(figure, copy, most)
        if len(possible) == 1:
            return most
        if copy is None:
            return None
        fits = [n for n in possible
                if _same(copy[0], figure[1], new_for_old(self.splits[copy[1]:n]), value)]
        return fits[0] if len(fits) == 1 else None

    def _steady(self, figure: tuple, value: float, copy: tuple[float, int], most: int) -> bool:
        """Whether a per-share figure was repeated, or restated for splits on record only."""
        return figure[1] != "shares" and value != 0 and any(
            _same(copy[0], figure[1], new_for_old(self.splits[copy[1]:n]), value)
            for n in self._possible(figure, copy, most))

    def _jumps(self, figure: tuple, value: float, copy: tuple[float, int], most: int) -> bool:
        """Whether a share count was restated by a factor that no split on record gives."""
        if figure[1] != "shares" or min(value, copy[0]) <= 0:
            return False
        off = [value / (copy[0] * new_for_old(self.splits[copy[1]:n])) for n in self._possible(figure, copy, most)]
        return all(not 1 / _JUMP < x < _JUMP for x in off)

    def restate(self, unit: str, fact: dict) -> float | None:
        """The fact's value on the shares of ``basis``; None when that cannot be told."""
        value = fact["val"]
        if not is_share_unit(unit) or value == 0:
            return value
        count = self._counts.get(id(fact))
        if unit == "shares" and fact["filed"] < self._rescaled:
            self._unclear.add(f"filings of {self._rescaled} restate share counts but not the per-share figures, so "
                              "share counts filed before may be in the wrong scale")
            return None
        if count is None:
            self._unclear.add(
                f"filings of {self._broken} restate the share count with no split on record, so figures filed "
                "before are on unknown shares" if fact["filed"] < self._broken
                else "the filings do not show which splits they already count")
            return None
        crossed = self.splits[min(count, self._target):max(count, self._target)]
        if odd := [s for s in crossed if s.terms is None]:
            self._unclear.update(f"the {s} is not a plain split (a spin-off is often recorded as one), so whether "
                                 "it applies to figures filed before it is not known" for s in odd)
            return None
        if count < self._target:
            self._converted.update(crossed)
            return _over(value, unit, new_for_old(crossed))
        return _over(value, unit, 1 / new_for_old(crossed))

    def notes(self) -> list[str]:
        """The basis, and what was converted or withheld. A split after ``basis`` is never named."""
        lines = [basis_note(self.basis)]
        if self._converted:
            done = ", ".join(str(s) for s in self.splits if s in self._converted)
            lines.append(f"Converted from the values filed, where a filing did not count it yet: {done}")
        return lines + [f"Withheld where marked: {reason}" for reason in sorted(self._unclear)]


def basis_note(basis: str) -> str:
    return (f"Per-share figures and share counts are on the split basis of {basis}: they count every split "
            "up to that date and none after it")
