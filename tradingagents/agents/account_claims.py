"""What an agent says about the caller's account, compared with the portfolio file.

Cash, share counts, average cost, and what is held at all. Only a claim about the
account is read: the company's own cash, a plan ("leaves you 25 shares") and a condition
are not. The patterns read English.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from typing import NamedTuple

from tradingagents.portfolio import PortfolioContext

OK, WARN, FAIL = "OK", "WARN", "FAIL"


class Claim(NamedTuple):
    status: str
    span: tuple[int, int]
    actual: str
    key: tuple


# Every repeat over digits is possessive, so a long number cannot be retried digit by digit.
_N = r"(?:\d{1,3}(?:,\d{3})++|\d++)(?:\.\d++)?+(?![.,]?\d)"
_SUM = (rf"(?:(?-i:[A-Z]{{3}})\s?|(?:US|HK|C|A)?[$€£¥₹]\s?)?(?P<sum>{_N})"
        r"(?P<scale>\s?(?:k|thousand|m|million|bn?|billion)\b)?+(?!\s?(?:%|x\b|trillion|percent|shares|units|days?|weeks?|months?|years?))")
_SCALE = {"": 1, "k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9}
_OWN = r"\b(?:your|my|our)"
_NOW = r"(?:(?:already|currently|now|still|also|existing|current)\s+)*+"
_HOLD = rf"{_NOW}(?:hold|own|have|has|contain|include)s?\s+"
_HOLDER = rf"(?:\b(?:you|we)|(?:{_OWN}|\b(?:the|existing|current))\s+(?:(?:existing|current)\s+)?(?:portfolio|account|book))\s+"
_ARE = r"[\s:|(=~≈]*+(?:(?:is|are|of|at|about|around|roughly|approximately|nearly|almost|currently|now)\b[\s:|(=~≈]*+)*+"
_ROUGH = re.compile(r"\b(?:about|around|roughly|approximately|nearly|almost|over|some)\b|[~≈]", re.I)

_PLAN = re.compile(r"\b(?:if|when|once|unless|until|whether|should|would|could|will|after|then|so|leav\w+|bring\w*|"
                   r"target\w*|reach\w*|assum\w+)\b", re.I)
_PLAN_AFTER = re.compile(r"\s*(?:after|once|if|when|following|post)\b", re.I)
_CLAUSE = re.compile(r"[,;()]\s|\s[—–-]\s|\bbut\b", re.I)
_COMPANY = re.compile(r"\b(?:company|its|firm|corporate|management|balance\s+sheet)\b", re.I)

# Written like a ticker, but not one an account can hold.
NO_TICKER = frozenset({
    "AI", "US", "USA", "UK", "EU", "UN", "USD", "EUR", "GBP", "JPY", "CAD", "AUD", "CNY", "ETF", "ETFS", "CEO", "CFO",
    "GPU", "GPUS", "CPU", "CPUS", "HBM", "EV", "EVS", "IT", "REIT", "REITS", "SPAC", "ADR", "IPO", "RSI", "MACD", "ATR",
    "SMA", "EMA", "YTD", "FY", "EPS", "PE", "FCF", "ESG", "AUM", "SEC", "GAAP", "LEAPS", "FINAL", "NEW", "NO", "ANY", "AN", "THE", "AND",
    "OR", "IN", "AT",
})


def _milder(status: str, most: str) -> str:
    return WARN if WARN in (status, most) and status != OK else status


class _Account:
    def __init__(self, book: PortfolioContext, ticker: str, percent: float):
        self.book, self.ticker, self.percent = book, ticker, percent
        listed = sorted({p.ticker for p in book.positions} | ({ticker} if ticker else set()), key=len, reverse=True)
        known = "".join(rf"{re.escape(name)}(?![\w])|" for name in listed)
        t = rf"(?-i:{known}[A-Z]{{2,5}}(?:[.-][A-Z]{{1,3}})?(?!\w))"
        count = rf"(?P<n>{_N})"
        noun = r"(?:shares?|units?)\b"

        self.cash = [(clear, re.compile(p, re.I)) for clear, p in (
            (True, rf"{_OWN}\s+(?:(?:available|free|current)\s+)*+cash(?:\s+(?:balance|position|on\s+hand|reserves?|available))?{_ARE}{_SUM}"),
            (True, rf"\b(?:available|free|current)\s+(?:(?:available|free|current)\s+)*+cash(?:\s+(?:balance|position|on\s+hand))?{_ARE}{_SUM}"),
            (True, rf"\bcash\s+available{_ARE}{_SUM}"),
            (True, rf"{_OWN}\s+{_SUM}\s+(?:(?:in|of)\s+)?(?:(?:available|free)\s+)?cash\b"),
            (True, rf"{_HOLDER}{_HOLD}(?:about\s+|roughly\s+|~)?{_SUM}\s+(?:(?:in|of)\s+)?(?:(?:available|free)\s+)?cash\b"),
            (True, rf"(?:{_OWN}\s+|^\W*+)(?:(?:available|current|total)\s+)*+buying\s+power{_ARE}{_SUM}"),
            (True, rf"{_HOLDER}{_HOLD}(?:about\s+|roughly\s+|~)?{_SUM}\s+(?:(?:in|of)\s+(?:available\s+)?buying\s+power|to\s+(?:invest|deploy|spend))\b"),
            # Only a sum with its currency: "we have 4,000 available" is a count.
            (True, rf"{_HOLDER}{_HOLD}(?:about\s+|roughly\s+|~)?(?!\d){_SUM}\s+available\b(?!\s+(?:under|from|credit|margin)\b)"),
            (True, rf"(?:{_OWN}|\b(?:the|existing|current))\s+(?:(?:existing|current)\s+)?account\s+{_HOLD}(?:about\s+|roughly\s+|~)?(?!\d){_SUM}"
                   r"(?!,\s+(?:of\s+which|mostly|including)\b)(?=\s*(?:$|[.,;:!?)|](?!\d)|(?:now|today|right\s+now)\b))"),
            (True, rf"(?:{_OWN}\s+)?\b(?:(?:available|free)\s+funds|funds\s+available){_ARE}{_SUM}"),
            (False, rf"\bbuying\s+power{_ARE}{_SUM}"),
            (False, rf"\bcash\s+(?:balance|position|on\s+hand){_ARE}{_SUM}"),
            (False, rf"\bwith\s+(?:only\s+|just\s+|about\s+|roughly\s+)?{_SUM}\s+(?:in|of)\s+(?:(?:available|free)\s+)?cash\b"),
        )]
        self.shares = [re.compile(p, re.I) for p in (
            rf"{_HOLDER}{_HOLD}(?:an?\s+)?(?:(?:long\s+|short\s+)?position\s+of\s+)?(?:about\s+|roughly\s+|~)?{count}[\s-]+(?:(?P<t>{t})\s+)?{noun}(?:\s+(?:of|in)\s+(?P<t2>{t}))?",
            rf"\byou\s+are\s+(?:currently\s+)?(?:long|short)\s+{count}[\s-]+(?:(?P<t>{t})\s+)?{noun}(?:\s+(?:of|in)\s+(?P<t2>{t}))?",
            rf"(?:{_OWN}\s+(?:(?:existing|current|long|short)\s+)*+|\b(?:existing|current)\s+){count}[\s-]+(?:(?P<t>{t})\s+)?{noun}(?:\s+(?:of|in)\s+(?P<t2>{t})|\s+(?P<t3>{t})\s+position)?",
            rf"(?:{_OWN}|\b(?:current|existing))\s+(?:(?:existing|current)\s+)?(?:(?P<t>{t})\s+)?(?:position|holding|stake)(?:\s+in\s+(?P<t2>{t}))?{_ARE}{count}\s+{noun}",
        )]
        several = rf"{t}(?:,\s*{t})*+(?:,?\s+and\s+{t})?+"
        self.held = [re.compile(p, re.I) for p in (
            rf"{_HOLDER}{_HOLD}(?:(?:an?|long|short|existing)\s+)*+(?P<list>{several})"
            r"(?=\s+(?:at|with|as|for|position|shares|stock|already|and|in|which)\b|\s*(?:[,.;:!?)(]|$))",
            rf"{_OWN}\s+(?:(?:existing|current|long|short)\s+)*+(?P<list>{several})\s+(?:positions?|holdings?|shares|stake|lots?)\b",
            rf"{_HOLDER}{_HOLD}[^.;]{{0,40}}?\bexposure\s+(?:through|via)\s+(?P<list>{several})",
        )]
        self.none_held = re.compile(
            rf"\byou\s+{_NOW}(?:do\s+not\s+{_NOW}(?:hold|own|have)|don['’]t\s+{_NOW}(?:hold|own|have)|(?:hold|own|have)\s+no)\s+"
            rf"(?:(?:any|an?|existing|current|open)\s+)*+(?:(?:position|shares|stake|holdings?|units)\b(?:\s+(?:in|of)\s+(?P<t>{t}))?|(?P<t2>{t}))"
            rf"|\bno\s+(?:existing|current)\s+position\b(?:\s+in\s+(?P<t3>{t}))?", re.I)
        self.average = re.compile(
            r"\b(?:(?:average|avg\.?|mean)\s+(?:(?:entry|purchase|buy|share)\s+)*+(?:cost|price|entry)(?:\s+(?:basis|per\s+share))?"
            rf"|cost\s+basis|(?P<entry>(?:entry|purchase)\s+price)){_ARE}{_SUM}", re.I)
        self.no_cash = re.compile(rf"{_HOLDER}{_HOLD}no\s+(?:(?:available|free)\s+)?cash\b(?!\s+flow)", re.I)
        self.owned = re.compile(rf"{_OWN}\s+(?:(?:existing|current)\s+)*+(?:{t}\s+)?$|{_HOLDER}{_HOLD}|{_OWN}\s+[^.;]{{0,60}}?\b(?:shares|position|units)\b"
                                r"|\b(?:current|existing)\s+position\b", re.I)
        self.named = re.compile(rf"(?<![\w.-]){t}")

    # --- comparing ---------------------------------------------------------

    def _same(self, text: str, value: float, actual: float, scale: float = 1) -> bool:
        """Within the limit, or the file's number rounded to the digits that were written."""
        digits = len(text.partition(".")[2])
        return (abs(value - actual) <= abs(actual) * self.percent / 100
                or (scale > 1 or digits) and abs(value - actual) <= 0.5 * 10 ** -digits * scale + 1e-9)

    def _judge(self, sentence: str, m: re.Match, name: str, value: float, actuals: list[float], scale: float = 1) -> str:
        text = m[name]
        if any(self._same(text, value, actual, scale) for actual in actuals):
            return OK
        rough = _ROUGH.search(sentence[max(m.start(), m.start(name) - 16):m.start(name)])
        near = any(abs(value - actual) <= abs(actual) * 5 * self.percent / 100 for actual in actuals)
        return WARN if rough and near else FAIL

    def _is_said(self, sentence: str, m: re.Match) -> str | None:
        """FAIL when ``m`` states what is, WARN when words before it may make it a plan, None when they do."""
        before = sentence[:m.start()]
        ends = [c.end() for c in _CLAUSE.finditer(before)]
        if _PLAN.search(before[ends[-1]:] if ends else before) or _PLAN_AFTER.match(sentence, m.end()):
            return None
        return WARN if _PLAN.search(before) else FAIL

    def _claims(self, sentence: str, patterns) -> Iterator[tuple[re.Match, str]]:
        """Each statement one of ``patterns`` finds, once, with the worst it may count as."""
        taken: list[tuple[int, int]] = []
        for pattern in patterns:
            for m in pattern.finditer(sentence):
                if any(m.start() < end and start < m.end() for start, end in taken):
                    continue
                taken.append(m.span())
                if worst := self._is_said(sentence, m):
                    yield m, worst

    # --- the claims --------------------------------------------------------

    def claims(self, sentence: str) -> Iterator[Claim]:
        yield from self._cash(sentence)
        counted = []
        for claim in self._shares(sentence):
            counted.append(claim.span)
            yield claim
        yield from self._holdings(sentence, counted)
        yield from self._averages(sentence)

    def _cash(self, sentence: str) -> Iterator[Claim]:
        taken: list[tuple[int, int]] = []
        for clear, pattern in self.cash:
            for m, worst in self._claims(sentence, [pattern]):
                if any(m.start() < end and start < m.end() for start, end in taken):
                    continue
                taken.append(m.span())
                own = re.match(rf"{_OWN}\b|{_HOLDER}", m[0], re.I)
                scale = _SCALE[(m["scale"] or "").strip().lower()]
                owners = {w.lower() for w in re.findall(r"(\w+)['’]s\b", sentence[:m.start()])}
                # A company's cash is written in the same words, and in millions.
                if not own and (scale >= 1e6 or _COMPANY.search(sentence) or owners):
                    continue
                value = float(m["sum"].replace(",", "")) * scale
                if self.book.cash is None:
                    status, actual = FAIL, "the file gives no cash"
                else:
                    status = self._judge(sentence, m, "sum", value, [self.book.cash], scale)
                    actual = f"cash {self.book.cash:,.2f} {self.book.currency or ''}".strip()
                if status == FAIL and not clear:
                    status = WARN
                yield Claim(_milder(status, worst), m.span(), actual,
                            ("cash", value))

        for m, worst in self._claims(sentence, [self.no_cash]):
            if self.book.cash:
                yield Claim(worst, m.span(), f"cash {self.book.cash:,.2f} {self.book.currency or ''}".strip(), ("cash", 0))

    def _file(self, ticker: str) -> str:
        held = self.book.positions_in(ticker)
        return " and ".join(f"{p.quantity:,g} {ticker}" for p in held) if held else f"no {ticker} position in the file"

    def _quantities(self, ticker: str) -> list[float]:
        each = [p.quantity for p in self.book.positions_in(ticker)]
        return each + [sum(each)] if len(each) > 1 else each

    def _shares(self, sentence: str) -> Iterator[Claim]:
        for m, worst in self._claims(sentence, self.shares):
            named = next((m[g] for g in ("t", "t2", "t3") if g in m.re.groupindex and m[g]), None)
            if named in NO_TICKER and not self.book.positions_in(named):
                named = None
            ticker = named or self.ticker
            stated = float(m["n"].replace(",", ""))
            value = -stated if re.search(r"\bshort\b", m[0], re.I) else stated
            quantities = self._quantities(ticker)
            status = self._judge(sentence, m, "n", value, quantities)
            actual = self._file(ticker)
            # Without a name the count may be another holding's.
            other = None if named or status == OK else next(
                (p for p in self.book.positions if p.quantity == value), None)
            if other:
                status, actual = WARN, f"{actual}; {value:,g} is the file's {other.ticker}, which is not named"
            yield Claim(_milder(status, worst), m.span(), actual,
                        ("shares", ticker, value))

    def _holdings(self, sentence: str, counted: list[tuple[int, int]]) -> Iterator[Claim]:
        for m, worst in self._claims(sentence, self.held):
            if any(m.start() < end and start < m.end() for start, end in counted):
                continue
            for ticker in dict.fromkeys(self.named.findall(m["list"])):
                held = bool(self.book.positions_in(ticker))
                if held or ticker not in NO_TICKER:
                    yield Claim(OK if held else worst, m.span(), self._file(ticker), ("held", ticker))
        for m, worst in self._claims(sentence, [self.none_held]):
            ticker = m["t"] or m["t2"] or m["t3"] or self.ticker
            if self.book.positions_in(ticker):
                yield Claim(worst, m.span(), self._file(ticker), ("none held", ticker))

    def _averages(self, sentence: str) -> Iterator[Claim]:
        for m, worst in self._claims(sentence, [self.average]):
            before = sentence[:m.start()]
            if not self.owned.search(before) or re.search(r"\b(?:new|blended|resulting)\s+$", before, re.I):
                continue
            if m["entry"]:      # may be the entry the agent proposes
                if not re.search(rf"{_OWN}\s+(?:original\s+)?$", before, re.I):
                    continue
                worst = WARN
            names = [n for n in self.named.findall(before) if n not in NO_TICKER or self.book.positions_in(n)]
            ticker = names[-1] if names else self.ticker
            held = self.book.positions_in(ticker)
            priced = [p for p in held if p.average_price is not None]
            value = float(m["sum"].replace(",", "")) * _SCALE[(m["scale"] or "").strip().lower()]
            if not held:
                status, actual = FAIL, self._file(ticker)
            elif not priced:
                status, actual = FAIL, f"the file gives no average price for {ticker}"
            else:
                averages = [p.average_price for p in priced]
                units = sum(p.quantity for p in priced)
                if len(priced) > 1 and units:
                    averages.append(sum(p.average_price * p.quantity for p in priced) / units)
                status = self._judge(sentence, m, "sum", value, averages)
                actual = f"{ticker} average price {' and '.join(f'{p.average_price:,.2f}' for p in priced)}"
            yield Claim(_milder(status, worst), m.span(), actual,
                        ("average", ticker, value))


def account_claims(book: PortfolioContext, ticker: str, percent: float) -> Callable[[str], Iterator[Claim]]:
    """What finds and judges the claims in a sentence about the account in ``book``.

    ``ticker`` is the stock under analysis, which a claim that names none is about; a number
    more than ``percent`` from the file's is wrong.
    """
    return _Account(book, ticker, percent).claims
