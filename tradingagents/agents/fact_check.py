"""What the agents state as fact, compared with the run's own prices. No model is asked.

It runs on the Portfolio Manager's step, before its rating reaches anyone. A FAIL turns
the rating into REVIEW; a WARN is shown beside it. The last close an agent used and the
levels in the Trader's fields are read from the fields. The rest is prose, and is matched
narrowly: a sentence that is not clearly a claim is left alone, and one that is unclear is
at most a WARN. Without prices to check against, the rating becomes REVIEW too.

The patterns read English. A report in another language is not checked by them.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import date

from tradingagents.agents.account_claims import FAIL, NO_TICKER, OK, WARN, account_claims
from tradingagents.agents.rating import parse_rating
from tradingagents.agents.schemas import LEVEL_LABELS
from tradingagents.agents.tool_markup import doubtful_tool_claims, invented_tool_calls
from tradingagents.portfolio import PortfolioContext

_ORDER = {FAIL: 0, WARN: 1, OK: 2}

_TRADER, _MANAGER = "Trader", "Portfolio Manager"
# The names of the Trader's two fields: older logs have the first, newer ones say what the level means.
_FIELDS = {"entry": ("Entry Price", *(entry for entry, _ in LEVEL_LABELS.values())),
           "stop": ("Stop Loss", *(stop for _, stop in LEVEL_LABELS.values()))}
_REPORTS = (("Market Analyst", "market_report"), ("Sentiment Analyst", "sentiment_report"),
            ("News Analyst", "news_report"), ("Fundamentals Analyst", "fundamentals_report"))

# --- numbers and words ---------------------------------------------------------

_SIGN = r"(?:(?:US|HK|C|A)?[$€£¥₹]|(?-i:\b(?:USD|EUR|GBP|JPY|CAD|AUD|HKD|CNY|INR|CHF)))"
# Not a date (12-24, 2026-12-24), and not a share, a multiple, a count or a sum in millions.
_DIGITS = (r"(?<![\d.,])(?!\d{4}-\d\d-\d\d|(?:0\d|1[0-2])-[0-3]\d\b)(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
           r"(?!\d|[.,]\d|\+|\s?(?:%|x\b|×|[BMKT]\b|bn\b|(?:b|m|tr)illion|thousand|percent|points?\b|pts\b|[-–—]\s?\d[\d.]*\s?(?:x\b|×|%)"
           r"|times\b|dollars\b|shares?\b|units?\b|per\s+(?!share)|-?\s?(?:day|week|month|year|period|session)s?\b))")
_NUM = rf"{_SIGN}?\s?({_DIGITS})"
_MONEY = rf"{_SIGN}\s?({_DIGITS})"
# A price written as money or with cents, so a bare "2" is not taken for one.
_LEVEL = rf"(?:{_SIGN}\s?(?={_DIGITS})|(?=\d[\d,]*\.\d))({_DIGITS})"
# The same, or a whole number where nothing after it makes it something else ("at 2024 lows", "at 4 p.m.").
_WHOLE = (r"(?:\d{1,3}(?:,\d{3})++|\d++)(?=\s*(?:$|[.,;!?)|](?!\d)|\s[—–-]\s|"
          r"(?:today|now|currently|(?:per|a)\s+share|and|but|with|while|as|after|on|in|above|below)\b))")
_LEVEL_OR_WHOLE = rf"(?:{_SIGN}\s?(?={_DIGITS})|(?=\d[\d,]*\.\d)|(?={_WHOLE}))({_DIGITS})"


def _range(number: str) -> str:
    return rf"{number}(?:\s?[-–—]\s?{_NUM})?"


# What may stand between a name and its number: "RSI at 55", "price (~$100)", "| Price | $100".
_GAP = (r"[\s:|(=~≈]*(?:(?:is|of|at|near|around|about|approximately|roughly|currently|now|still|sits|"
        r"stands|remains|reads|negative|positive)\b[\s:|(=~≈]*)*")

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
# Case matters: "may" is a verb.
_MONTH = (r"(?-i:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|"
          r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b\.?")
_DATE = rf"(?:\d{{4}}-\d\d-\d\d|(?:0\d|1[0-2])-[0-3]\d|{_MONTH}\s\d{{1,2}}(?:st|nd|rd|th)?)\b"

_IF = re.compile(r"\b(?:if|when|once|unless|until|whether)\b", re.I)
_CONDITION = re.compile(rf"{_IF.pattern}|\b(?:should|would|could)\b", re.I)
_PAST = re.compile(rf"\b(?:was|were|had|hit|reached|peaked|bottomed|earlier|previous(?:ly)?|prior|ago|from|"
                   rf"rose|fell|climbed|dropped|recovered|precedent|reflected|marked|preceded|drove|{_MONTH})\b", re.I)
_CLAUSE = re.compile(r"[,;()]|\s[—–-]\s|\bbut\b", re.I)

# --- a number beside the price that is not one ---------------------------------

_MULTIPLE = r"(?:PEG|P/?[ESB]|EV(?:/\w+)?|ratio|multiples?)\b"
_RATIO = re.compile(rf"\s*(?:of\s+(?:its|the|their|this|that|book|sales|fair)\b|(?:[—–-]+\s*)?\w+\s+times\b|times\b|"
                    rf"(?:(?:forward|trailing|next|expected|year['’]s)\s+)*(?:earnings|sales|book|revenues?|EBITDA|cash\s+flow|{_MULTIPLE}))", re.I)
_AWAY = re.compile(r"\s*(?:above|below|higher|lower|under|over|off|away|shy|short\s+of)\b", re.I)
_A_PRICE_SAID = re.compile(r"\b(?:at|of|near)\b|[:|=(]", re.I)

# --- a plain statement of the stock's price ------------------------------------
# "TEST trades at $450", "Price: $450", "Spot is $450". ``_Checker._statement`` and
# ``_label`` judge the words around it.

_ADVERBS = r"(?:(?:now|currently|still|already|also|just|last|today)\s+)*+"
_THE_STOCK = r"(?P<article>(?:the|its|this)\s+)?(?:(?:stock|share|market|closing)\s+price|stock|shares|price|spot(?:\s+price)?)"
_SUFFIX = r"(?:\s+(?:Inc|Corp|Corporation|Technologies|Technology|Group|Holdings|Co|Ltd|plc)\b\.?)*+"
_SESSION = r"(?:\s+(?:the|today['’]s)\s+(?:(?:regular|trading|latest)\s+)*(?:session|day))?"
_SAID = (rf"(?:{_ADVERBS}(?:trades?|sits?|stands?|changes?\s+hands|(?P<closes>closes?)|"
         rf"(?P<ended>(?:(?P<has>(?:has|have)\s+){_ADVERBS})?(?:(?:closed|finished|ended|settled){_SESSION}|(?<=last\s)traded)))"
         rf"\s+{_ADVERBS}(?:at|around|near)\b|{_ADVERBS}(?:(?:trades?|changes?\s+hands)|(?P<ended_for>(?<=last\s)traded)|"
         rf"(?:is|are)\s+{_ADVERBS}trading)\s+for\b|(?:is|are)\s+{_ADVERBS}(?:(?:trading|priced|quoted)\s+)?(?:at|around|near)\b"
         rf"|(?P<at>(?:trading\s+)?at\b)|(?P<is>(?:is|are)\s+{_ADVERBS}))")
_LABEL = re.compile(r"^\W*+(?:(?:stock|share|market|closing|close)\s+)?(?:price|close|spot(?:\s+price)?)\s*(?:\((?P<day>[^)]*)\)\s*)?"
                    rf"[:|=][\s:|=~≈]*(?P<level>{_range(_LEVEL)})", re.I)

_PART = re.compile(r"[,;:()]|\s[—–-]\s|\bbut\b", re.I)
_LINK_WORDS = re.compile(r"[\W\d]*(?:(?:and|so|as|because|since|while|yet|although|though|today|now|right|currently|still|here|"
                         r"also|at|the|last|close|on)\b[\W\d]*)*", re.I)
_OF = re.compile(r"\b(?:of|for|on|in|to|by|from|under|over|behind|than|against|into|watched|saw)\s*$|['’]s?\s*$", re.I)
_SUPPOSED = re.compile(r"\b(?:should|would|could|will|may|might|expect\w*|assum\w+|suppos\w+|imagin\w+|scenario|case|target\w*|"
                       r"forecast\w*|project(?:s|ed|ion)|impl(?:y|ies|ied)|fair\s+value|stop|entry|limit|alert)\b", re.I)
_REPORTED = re.compile(r"\b(?:says?|said|claim(?:s|ed)?|argu\w+|according|not|never|no\s+longer)\b|n['’]t\b|[\"“]", re.I)
# What follows the number and makes it a plan or a multiple.
_NOT_NOW = re.compile(r"\s*(?:(?:by|within|next|if|when|once|unless|until|whether)\b|\(?(?:\w+\s+)?(?:target|implied|discount|premium)\b"
                      r"|(?:(?:forward|trailing|next|times|on|its|expected|year['’]s)\s+)*(?:earnings|sales|book|revenues?|"
                      r"EBITDA|P/?E|EV|cash\s+flow|multiple)\b)", re.I)
# "in our bull case", "(bull case)": a price that is supposed.
_IN_A_CASE = re.compile(r"\s*(?:(?:in|under|for)\s+(?:(?:our|the|its|my|a)\s+)?|(?P<open>\())"
                        r"(?:bull(?:ish)?|bear(?:ish)?|base|best|worst|upside|downside|optimistic|pessimistic|stress)[\s-]+"
                        r"(?:case|scenario)\b(?(open)\s*\))", re.I)
_OLD_BASIS = re.compile(r"\s*\(?(?:on\s+an?\s+)?pre[\s-]?split\b", re.I)
# "Closed at $130, its 52-week high": it may be the day of the peak and not the last one. "A new high" is the last day's.
_PEAK = re.compile(r"[\s,(]*(?:at\s+)?(?=(?:its|the|their|52|all|recent|prior|previous|yearly|annual|record)\b)(?:(?:its|the|their)\s+)?"
                   r"(?:(?:52[\s-]week|all[\s-]time|recent|prior|previous|yearly|annual|record|closing|intraday)\s+)*+"
                   r"(?:high|low|peak|trough)\b(?=\s*(?:$|[.,;:!)|]|(?:in|on|from|of|for|since|during|this|last|back|reached|set|hit)\b))", re.I)
_BESIDE = re.compile(r"\s*(?:above|below|higher|lower|more|less|support|resistance|level|average)\b", re.I)
_ELSEWHEN = re.compile(rf"\b(?:ago|earlier|previous(?:ly)?|prior|before|yesterday|formerly|back\s+in|had|"
                       rf"last\s+(?:week|month|quarter|year|spring|summer|fall|autumn|winter)|(?:19|20)\d\d|"
                       rf"(?:in|since|through|during|late|early|mid)[\s-]+{_MONTH}|\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}|\d{{1,2}}/\d{{1,2}})", re.I)
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_WEEKDAY = re.compile("|".join(_WEEKDAYS))
# In a heading, or beside a labelled price: it is not today's, or may be another thing's.
_HYPOTHESIS = re.compile(r"\b(?:scenario|case|targets?|implied|forecast|estimated?|probability|support|resistance|entry|stop|if|when|by)\b", re.I)
_OTHER_LEVELS = re.compile(r"\b(?:peers?|compet\w+|compar\w+|sector|industry|plan|exit|orders?|levels?)\b", re.I)
_CAPITALS = NO_TICKER | {"BUY", "SELL", "HOLD", "REVIEW", "NYSE", "TTM", "QOQ", "YOY", "CPI", "GDP", "FOMC"}

# --- the names of the indicators in the snapshot -------------------------------


def _average(days: str, kind: str, word: str) -> str:
    period = rf"(?:{days}[\s-]?(?:day|period|d)?|{word}[\s-]day)"
    return (rf"(?:{period}[\s-]*(?:(?:simple|exponential)\s+)?(?:{kind}|D?MA|moving\s+average|average)(?!\s+(?:true|volume))"
            rf"|{kind}[\s_-]?\(?{days}\)?)")


_INDICATORS = {
    "close_10_ema": ("10-day EMA", _average("10", "EMA", "ten")),
    "close_50_sma": ("50-day average", _average("50", "SMA", "fifty")),
    "close_200_sma": ("200-day average", _average("200", "SMA", "two-hundred")),
    "boll_ub": ("upper Bollinger band", r"(?:upper\s+Bollinger|Bollinger\s+upper)(?:\s+bands?)?"),
    "boll_lb": ("lower Bollinger band", r"(?:lower\s+Bollinger|Bollinger\s+lower)(?:\s+bands?)?"),
    "boll": ("20-day average (Bollinger middle)",
             rf"(?:mid(?:dle)?\s+Bollinger|Bollinger\s+mid(?:dle|line|band)?)(?:\s+bands?)?|{_average('20', 'SMA', 'twenty')}"),
    "macdh": ("MACD histogram", r"MACD\s+hist(?:ogram)?"),
    "macds": ("MACD signal line", r"MACD\s+signal(?:\s+line)?"),
    "macd": ("MACD", r"MACD(?:\s+line)?(?!\s+(?:hist|signal|line|above|below))"),
    "rsi": ("RSI", r"RSI(?:\s?\(14(?:-day)?\)|-14)?+"),
    "atr": ("ATR", r"(?:ATR|average\s+true\s+range)"),
}
_BARE = {key: rf"(?:{pattern})(?!\w)" for key, (_label, pattern) in _INDICATORS.items()}
_NAME = {key: rf"(?<![\w.-]){pattern}" for key, pattern in _BARE.items()}
_AVERAGES = ("close_10_ema", "close_50_sma", "close_200_sma", "boll")
_BEFORE = r"(?:the\s+|its\s+|~|approx(?:\.|imately)?\s+)?"
_QUOTES = {
    key: (re.compile(rf"(?P<name>{name}){_GAP}(?:{_SIGN})?\s?(?P<sign>[-+]?)(?:{_SIGN})?(?P<n>{_DIGITS})", re.I),
          re.compile(rf"(?P<sign>)(?P<n>(?<=[$€£¥₹]){_DIGITS}|\b(?=\d[\d,]*\.\d){_DIGITS})\s*\(\s*{_BEFORE}(?P<name>{name})(?:\s+(?:support|resistance|level))*\s*\)", re.I),
          re.compile(rf"(?P<sign>)(?<=[$€£¥₹])(?P<n>{_DIGITS})\s+(?:daily\s+)?(?P<name>{name})", re.I))
    for key, name in _NAME.items()
}


def _value(text: str) -> float:
    return float(text.replace(",", ""))


def _within(stated: float, actual: float, percent: float) -> bool:
    return abs(stated - actual) <= abs(actual) * percent / 100


def _same(stated: str, number: float, actual: float, percent: float) -> bool:
    """Within ``percent``, or ``actual`` rounded to the digits that were written."""
    decimals = len(stated.partition(".")[2])
    return _within(number, actual, percent) or abs(number - actual) <= 0.5 * 10 ** -decimals + 1e-9


def _show(number: float) -> str:
    return f"{number:.4g}" if abs(number) < 1 else f"{number:.2f}"


def _plain(text: str) -> str:
    return re.sub(r"[*`]", "", text).replace("\u2212", "-")


def _sentences(text: str) -> Iterator[str]:
    for line in _plain(text).splitlines():
        yield from (part.strip() for part in re.split(r"(?<=[.!?;])\s+", line) if part.strip())


def _clause_before(sentence: str, start: int) -> str:
    """The words of the match's own clause that stand before it."""
    left = sentence[:start]
    ends = [m.end() for m in _CLAUSE.finditer(left)]
    return left[ends[-1]:] if ends else left


def _quote(sentence: str, start: int, end: int, width: int = 160) -> str:
    """The claim in its sentence, cut to ``width``."""
    if len(sentence) <= width:
        return sentence
    left = max(0, min(start - 40, len(sentence) - width))
    right = min(len(sentence), max(end, left + width))
    return ("…" if left else "") + sentence[left:right].strip() + ("…" if right < len(sentence) else "")


# --- the checker ---------------------------------------------------------------


class _Checker:
    def __init__(self, state: dict, facts: dict, limits: dict):
        self.state, self.facts, self.limits = state, facts, limits
        self.rows: list[dict] = []
        self._seen: dict = {}
        self.trader = state.get("trader_investment_plan") or ""
        self.decision = state.get("final_trade_decision") or ""
        self.rating = state.get("final_rating") or parse_rating(self.decision)
        ticker = state.get("company_of_interest") or ""
        company = re.search(r"\b(?:Company|Name): (\w+)", state.get("instrument_context") or "")
        names = [n for n in (ticker, company[1] if company else "") if n]
        self.own_names = {n.lower() for n in names}
        # Case matters: a ticker may be a word, such as ON or ALL.
        own = rf"(?-i:(?:{'|'.join(map(re.escape, names)) or '(?!)'})(?![\w.-]\w){_SUFFIX})"
        self.own = re.compile(rf"(?<![\w.-]){own}")
        self.stated = re.compile(
            rf"(?<![\w$'’.-])(?P<subject>(?:(?:the\s+)?(?:stock|shares)\s+(?:of|in)\s+)?"
            rf"(?P<own>{own})(?:\)|['’]s)?(?:\s+(?:stock|shares?))?(?:\s+price)?|(?P<it>it)|{_THE_STOCK})"
            rf",?\s+{_SAID}{_GAP}(?P<level>{_range(_LEVEL_OR_WHOLE)})", re.I)
        # The words these texts write small: any other word with a capital may be a name.
        self.words = set(re.findall(r"\b[a-z]\w+", " ".join(
            [self.trader, self.decision, *(state.get(key) or "" for _, key in _REPORTS)])))
        if "closes" in facts:
            days = list(facts["closes"])
            self.day, self.close = days[-1], facts["closes"][days[-1]]
            self.before = (days[-2], facts["closes"][days[-2]]) if len(days) > 1 else None
            self.close_source = f"{facts['source']}, {self.day} close"
            self.snapshot_source = f"{facts['source']}, verified snapshot of {(facts.get('live') or {}).get('date', self.day)}"

    def add(self, check: str, status: str, where: str, claim: str, actual: str, source: str, key=None) -> None:
        """One row; a claim the same agent repeats is listed once, as it is judged worst."""
        seen = (check, where, key if key is not None else claim)
        row = {"check": check, "status": status, "where": where, "claim": claim, "actual": actual, "source": source}
        if seen not in self._seen:
            self._seen[seen] = len(self.rows)
            self.rows.append(row)
        elif _ORDER[status] < _ORDER[self.rows[self._seen[seen]]["status"]]:
            self.rows[self._seen[seen]] = row

    def decisions(self) -> Iterator[tuple[str, str]]:
        for where, text in ((_TRADER, self.trader), (_MANAGER, self.decision)):
            for sentence in _sentences(text):
                yield where, sentence

    # 1. ----------------------------------------------------------------------

    def last_close_used(self) -> None:
        """The close each agent says it used. A log from before the agents were asked has none to miss."""
        stated = self.state.get("last_close_used")
        if stated is None:
            return
        percent, live = self.limits["price_pct"], self.facts.get("live")
        for where in (_TRADER, _MANAGER):
            value, actual = stated.get(where), _show(self.close)
            if value is None:
                self.add("last close used", WARN, where, "Last Close Used: not provided", actual, self.close_source)
                continue
            text = f"{value:g}"
            if _same(text, value, self.close, 0):
                status = OK
            elif self.before and _same(text, value, self.before[1], 0):
                status = WARN
                actual += f"; the claim is the {self.before[0]} close: one day old"
            elif _within(value, self.close, percent):
                status = OK
            elif live and _within(value, live["price"], percent):
                status = WARN
                actual += f"; the claim is the {live['date']} price of an open session, {_show(live['price'])}: not a close"
            else:
                status = FAIL
            self.add("last close used", status, where, f"Last Close Used: {_show(value)}", actual, self.close_source)

    def current_price(self) -> None:
        ticker = re.escape(self.state.get("company_of_interest") or "") or r"(?!)"
        clear = [re.compile(p, re.I) for p in (
            rf"\b(?:current|latest|last)\s+(?:(?:market|share|stock|closing)\s+)?(?:price|close)(?:\s+levels?)?(?:\s+was)?{_GAP}{_range(_NUM)}",
            rf"\b(?:is|are|now|currently)\s+(?:(?:now|currently|still)\s+)?(?:trading|trades|priced|quoted)\s+(?:at|around|near){_GAP}{_range(_NUM)}",
        )]
        unclear = [re.compile(p, re.I) for p in (
            rf"\bcurrent\s+levels?{_GAP}{_range(_LEVEL)}",
            rf"\b(?:price|stock|shares|{ticker})\s+(?:is\s+)?(?:now|currently)\s+at{_GAP}{_range(_LEVEL)}",
            rf"\bprice\s+\([~≈]?{_range(_LEVEL)}\)",
        )]
        for where, sentence in self.decisions():
            for patterns, wrong in ((clear, FAIL), (unclear, WARN)):
                for m in (m for p in patterns for m in p.finditer(sentence)):
                    if _IF.search(_clause_before(sentence, m.start())):
                        continue
                    if most := self._as_price(sentence, m, 1, wrong if self._is_this_stock(sentence, m) else WARN):
                        self._judge_price(where, _quote(sentence, *m.span()), _value(m[1]), _value(m[2]) if m[2] else None, most)
        for where, text in ((_TRADER, self.trader), (_MANAGER, self.decision)):
            lines = text.splitlines()
            for number, line in enumerate(lines):
                before = ""
                for sentence in _sentences(line):
                    for m, wrong in self._plain_prices(sentence, before, lines[:number]):
                        level = m.re.groupindex["level"]
                        low, high = m[level + 1], m[level + 2]
                        if most := self._as_price(sentence, m, level + 1, wrong):
                            self._judge_price(where, _quote(sentence, *m.span()), _value(low), _value(high) if high else None, most)
                    before = sentence

    def _as_price(self, sentence: str, m: re.Match, number: int, wrong: str) -> str | None:
        """``wrong``, or WARN when the number may be a ratio, a distance or on an old basis, or None when it is no price."""
        said, after = sentence[m.start():m.start(number)], sentence[m.end():]
        if _IN_A_CASE.match(after):
            return None
        if _OLD_BASIS.match(after):
            return WARN
        money = re.search(rf"{_SIGN}\s?$", said)
        if not money and _RATIO.match(after):
            return None         # "trading at 0.16 of its range"
        if _AWAY.match(after) and not (money and _A_PRICE_SAID.search(said)):
            # "The price is $5 below the average". One as large as a price may only lack its comma.
            return None if _value(m[number]) < self.close / 2 else WARN
        if not money and re.search(rf"\b{_MULTIPLE}", sentence[:m.start()], re.I):
            return WARN
        return wrong

    def _plain_prices(self, sentence: str, before: str, above: list[str]) -> Iterator[tuple[re.Match, str]]:
        """Each plain statement of this stock's price, and what it is if the price is wrong: FAIL, or WARN when unclear."""
        if sentence.endswith("?"):
            return
        if m := _LABEL.match(sentence):
            if wrong := self._label(sentence, m, above):
                yield m, wrong
            return
        for m in self.stated.finditer(sentence):
            if wrong := self._statement(sentence, m, before):
                yield m, wrong

    def _statement(self, sentence: str, m: re.Match, before: str) -> str | None:
        """How clearly ``m`` says what this stock costs now; None when it says something else."""
        lead, after = sentence[:m.start()], sentence[m.end():]
        ended = m["ended"] or m["ended_for"]
        peak = ended and _PEAK.match(after)
        whole = re.fullmatch(r"[\d,\s–—-]+", m["level"])
        parts = _PART.split(lead)
        clause = parts[-1]
        after = re.split(r"[,;|]|\s[—–-]\s|\bbut\b", re.sub(rf"({_DATE}),(?=\s+\d{{4}}\b)", r"\1", after))[0][:80]
        if _IF.search(lead) or _SUPPOSED.search(clause) or _NOT_NOW.match(after) or _OF.search(clause):
            return None
        linked = _LINK_WORDS.fullmatch(re.sub(_DATE, "", clause))
        generic = not (m["own"] or m["it"])
        if generic and not m["article"] and not linked and not m["at"]:
            return None         # "the oil price", "AMD shares"
        a_price = re.search(r"price|spot", m["subject"], re.I)
        if m["is"] and not a_price and (whole or not re.match(r"\s*(?:$|[.!]|(?:today|now|(?:per|a)\s+share)\b)", after)):
            return None         # "TEST is $5, or 5%, below its high"
        if m["at"]:             # "with the stock at $450"; "buy the stock at $450" is a plan
            return WARN if re.fullmatch(r"\W*with\s+", clause, re.I) and not _CONDITION.search(after) else None
        # "On December 1, the stock closed at": the date stands in a part of its own.
        when = (parts[-2] if len(parts) > 1 and not clause.strip() else "") + clause + " " + after
        if (elsewhen := self._another_day(when)) and ended:
            return None
        unclear = (elsewhen or peak or whole or m["it"] or m["closes"] or _WEEKDAY.search(when) or _BESIDE.match(after) or not linked
                   or _REPORTED.search(lead) or _SUPPOSED.search(lead)
                   # Without a currency sign a present price reads like a multiple.
                   or m["level"][0].isdigit() and not ended and not a_price
                   or m["has"] and re.search(r"\b(?:once|twice|times)\b", after)
                   or generic and self._names_another(f"{before} {lead}"))
        return WARN if unclear else FAIL

    def _label(self, sentence: str, m: re.Match, above: list[str]) -> str | None:
        """The same for "Price: $450", which may stand under a heading that makes it something else."""
        after = sentence[m.end():]
        cell = re.split(r"[;,|]", after)[0]
        heading = self._heading(above, in_table="|" in sentence)
        if _HYPOTHESIS.search(f"{cell} {heading}") or self._another_day(f"{m['day'] or ''} {cell} {heading}"):
            return None
        several = "|" in sentence and re.search(_LEVEL, after)
        return WARN if several or _PEAK.match(after) or _OTHER_LEVELS.search(heading) or self._names_another(heading) else FAIL

    @staticmethod
    def _heading(above: list[str], in_table: bool) -> str:
        """The nearest heading over a line, and the first row of the table it stands in."""
        rows, first = list(above), ""
        while in_table and rows and "|" in rows[-1]:
            first = _plain(rows.pop())
        for line in reversed(rows[-15:]):
            if line.lstrip().startswith("#") or _plain(line).rstrip().endswith(":") or re.fullmatch(r"\s*\*\*[^*]+\*\*\s*", line):
                return f"{_plain(line)} {first}"
        return first

    def _another_day(self, text: str) -> bool:
        """Whether ``text`` names a day or a time that is not the last close's."""
        year = self.day[:4]
        if any(self._date(day) != self.day or stated not in ("", year)
               for day, stated in re.findall(rf"({_DATE})(?:,?\s+(\d{{4}})\b)?", text, re.I)):
            return True
        if _ELSEWHEN.search(re.sub(rf"{_DATE}(?:,?\s+{year}\b)?", "", text, flags=re.I)):
            return True
        days = _WEEKDAY.findall(text)
        return bool(days) and _WEEKDAYS[date.fromisoformat(self.day).weekday()] not in days

    def _names_another(self, text: str) -> bool:
        """Whether ``text`` may be about another company or thing than this stock."""
        if self.own.search(text):
            return False
        # The first word of a sentence has a capital anyway: it is a name only as what the sentence is about.
        names = re.findall(r"(?<=[\w,] )[A-Z][a-z]\w+|\b[A-Z][a-z]\w+(?=['’]s|\s+(?:is|has|looks|trades?|shares|stock)\b)",
                           _WEEKDAY.sub("", text))
        return any(word not in _CAPITALS for word in re.findall(r"\b[A-Z]{2,5}\b", text)) or any(
            word.lower() not in self.words for word in names)

    def _is_this_stock(self, sentence: str, m: re.Match) -> bool:
        """Whether a price is clearly this stock's: a peer's or a commodity's is not a false one."""
        before = _clause_before(sentence, m.start())
        owners = re.findall(r"([\w.&]+)['’]s?\s", before) + re.findall(r"\b[A-Z]{2,5}\b", before)
        if any(owner.lower() not in self.own_names | {"it", "stock", "company"} for owner in owners):
            return False
        if re.match(r"(?:current|latest|last)\b.*(?:price|close)", m[0], re.I) or not sentence[:m.start()].strip():
            return True
        words = {word.lower() for word in re.findall(r"\w+", before)}
        return bool(words & (self.own_names | {"stock", "shares", "price", "it"}))

    def _judge_price(self, where: str, claim: str, low: float, high: float | None, wrong: str) -> None:
        percent = self.limits["price_pct"]

        def matches(price: float) -> bool:
            return _within(low, price, percent) if high is None or high < low else (
                low * (1 - percent / 100) <= price <= high * (1 + percent / 100))

        actual, live = _show(self.close), self.facts.get("live")
        if matches(self.close):
            status = OK
        elif self.before and matches(self.before[1]):
            status = WARN
            actual += f"; the claim is the {self.before[0]} close, {_show(self.before[1])}: one day old"
        elif live and matches(live["price"]):
            status = WARN
            actual += f"; the claim is the {live['date']} price of an open session, {_show(live['price'])}: not a close"
        else:
            status = wrong
            for key, value in self.facts["indicators"].items():
                if high is None and not isinstance(value, str) and key in _AVERAGES and _within(low, value, 0.05):
                    actual += f"; the claim is the {_INDICATORS[key][0]}, {_show(value)}"
        self.add("current price", status, where, claim, actual, self.close_source, key=(low, high))

    # 2. ----------------------------------------------------------------------

    def indicators(self) -> None:
        for where, sentence in self.decisions():
            for key, patterns in _QUOTES.items():
                for m in (m for p in patterns for m in p.finditer(sentence)):
                    self._judge_indicator(where, sentence, key, m)

    def _judge_indicator(self, where: str, sentence: str, key: str, m: re.Match) -> None:
        before = sentence[:m.start("name")]
        oscillator = key in ("rsi", "macd", "macds", "macdh")
        if key == "atr" and re.search(r"(?:\d\s?(?:x|×|times)?|\b(?:one|two|three|half))\s*(?:an?\s+)?$", before, re.I):
            return      # "2x ATR (~$10)" is a distance
        if oscillator and re.search(r"\b(?:above|below|over|under|past)\s+(?:an?\s+|the\s+)?$", before, re.I):
            return      # "stocks above RSI 85" is a rule
        number = _value(m["n"]) * (-1 if m["sign"] == "-" else 1)
        label, actual = _INDICATORS[key][0], self.facts["indicators"].get(key, "N/A")
        claim = _quote(sentence, *m.span())
        if isinstance(actual, str):
            self.add("indicator", WARN, where, claim, f"{label}: {actual}", self.snapshot_source, key=(key, number))
            return
        right = _same(m["n"], number, actual, self.limits["indicator_pct"])
        around = sentence[max(0, m.start() - 40):m.end() + 40]
        if not right and (_PAST.search(around) or _CONDITION.search(_clause_before(sentence, m.start()))):
            return      # another day's value, or one that may come
        self.add("indicator", OK if right else WARN, where, claim, f"{label} {_show(actual)}",
                 self.snapshot_source, key=(key, number))

    # 3, 4. -------------------------------------------------------------------

    def _field(self, kind: str) -> tuple[str, float | None]:
        """The name and the level of the Trader's own field, as ``render_trader_proposal`` writes it."""
        names = "|".join(_FIELDS[kind])
        found = re.findall(rf"^\*\*({names})\*\*: (-?\d[\d.]*(?:e[-+]?\d+)?\s*$)?", self.trader, re.M | re.I)
        levels = [(name, float(number)) for name, number in found if number]
        return levels[-1] if levels else (found[-1][0] if found else _FIELDS[kind][0], None)

    def _has_fields(self) -> bool:
        return all(re.search(rf"^\*\*(?:{names})\*\*: ", self.trader, re.M)
                   for names in ("|".join(_FIELDS["entry"]), "|".join(_FIELDS["stop"]), "Reasoning"))

    def _levels_in_prose(self, text: str) -> dict[str, list[tuple[float, str]]]:
        """Entries and stops an agent states in prose; of a range, the end nearer the last close."""
        patterns = {
            "entry": [rf"(?<![\w-])entry(?:\s+(?:price|point|level|zone|range)s?)?{_GAP}{_range(_LEVEL)}"],
            "stop": [rf"\bstop(?:[\s-]?loss)?(?:\s+on\s+(?:[a-z]+\s+){{0,2}}[a-z]+)?(?:\s+(?:set|placed|price|level))?{_GAP}{_range(_LEVEL)}",
                     rf"{_range(_MONEY)}\s+(?:(?:hard|trailing|protective)\s+)?stop\b"],
        }
        found: dict[str, list[tuple[float, str]]] = {"entry": [], "stop": []}
        for sentence in _sentences(text):
            for kind, forms in patterns.items():
                for m in (m for form in forms for m in re.finditer(form, sentence, re.I)):
                    ends = [_value(n) for n in (m[1], m[2]) if n]
                    level = min(ends, key=lambda price: abs(price - self.close))
                    if level not in [known for known, _ in found[kind]]:
                        found[kind].append((level, _quote(sentence, *m.span())))
        return found

    def levels(self) -> None:
        action = re.search(r"^\*\*Action\*\*: (\w+)", self.trader, re.M)
        proposals = re.findall(r"FINAL TRANSACTION PROPOSAL:\W*(BUY|HOLD|SELL)", self.trader, re.I)
        said = (action[1] if action else proposals[-1] if proposals else "").lower()
        buys = self.rating in ("Buy", "Overweight")
        # A Trader who sells or holds gave no purchase, whatever the final rating is.
        trader_buys = said == "buy" if said else buys

        for where, text, buying in ((_TRADER, self.trader, trader_buys), (_MANAGER, self.decision, buys)):
            if where == _TRADER and self._has_fields():
                levels = {kind: [(value, f"{name}: {_show(value)}")] if value is not None else []
                          for kind in _FIELDS for name, value in [self._field(kind)]}
                wrong = FAIL
            else:
                levels, wrong = self._levels_in_prose(text), WARN
            for kind, stated in levels.items():
                limit = self.limits[f"{kind}_pct"]
                for level, claim in stated:
                    distance = (level / self.close - 1) * 100
                    far = abs(distance) > limit
                    self.add("level distance", WARN if far else OK, where, claim,
                             f"{_show(self.close)}; {f'the {kind}' if buying else 'this level'} is {abs(distance):.1f}% {'above' if distance > 0 else 'below'} it"
                             + (f", the limit is {limit:g}%" if far else ""), self.close_source, key=(kind, level))
            # In prose, several levels do not say which stop belongs to which entry.
            if buying and len(levels["entry"]) == len(levels["stop"]) == 1:
                (entry, _), (stop, _) = levels["entry"][0], levels["stop"][0]
                self.add("stop side", wrong if stop > entry else OK, where,
                         f"entry {_show(entry)}, stop {_show(stop)}",
                         f"a buy's stop belongs below its entry; this one is {'above' if stop > entry else 'not above'} it",
                         f"{where}'s own levels; rating {self.rating}")

    # 5. ----------------------------------------------------------------------

    def portfolio(self) -> None:
        if self.state.get("portfolio") is not None:
            self._supplied_portfolio()
            return
        if self.state.get("portfolio_context"):
            return
        own = r"(?:your|my|our)"
        holds = r"(?:(?:already|currently)\s+)*(?:holds|owns|contains|includes|has)"
        clear = re.compile("|".join((
            rf"\b(?:{own}|current|available|remaining)\s+(?:(?:available|free|current)\s+)*cash(?:\s+(?:balance|position|on\s+hand))?{_GAP}{_MONEY}",
            rf"{_MONEY}\s+\([^)]*%\s+of\s+(?:(?:{own}|total)\s+)*(?:available\s+)?cash\b",
            rf"\b{own}\s+(?:(?:existing|current)\s+)?portfolio\s+{holds}\b",
            # A company has portfolios too: of products, of patents.
            rf"\b(?:the|existing|current)\s+portfolio\s+{holds}\b[^.;]{{0,40}}\b(?:exposure|positions?|shares|gains?)\b",
            r"\byou\s+(?:(?:already|currently|now)\s+)*(?:hold|own|have)\s+\d[\d,.]*\s+(?:shares|units|contracts)\b",
            rf"\b{own}\s+\d[\d,]*\s+shares\b",
            rf"\b{own}\s+(?:(?:unreali[sz]ed|existing|current|paper|open|total)\s+)*(?:gains?|profits?|loss(?:es)?)\s+(?:is|are|of)\s+{_SIGN}?\d",
            rf"\b{own}\s+(?:average|avg\.?)\s+(?:cost|entry|purchase|price)\b",
            rf"\b{own}\s+cost\s+basis\b",
            r"['\"]cash_balance['\"]",
        )), re.I)
        unclear = re.compile(rf"\b{own}\s+(?:existing|current)\s+(?:position|holdings?|stake|shares|exposure)\b"
                             r"|%\s+of\s+available\s+cash\b", re.I)
        not_a_claim = re.compile(
            r"\b(?:if|unless|whether|unknown|assum\w+|any\s+existing|"
            r"not\s+(?:been\s+)?(?:provided|supplied|given|known|available|stated)|no\s+(?:portfolio|holdings|cash))\b", re.I)
        # What is a claim beside a portfolio file is one without it too, and then nothing can bear it out.
        claims_in = account_claims(PortfolioContext(), self.state.get("company_of_interest") or "", self.limits["portfolio_pct"])
        for where, sentence in self.decisions():
            if not_a_claim.search(sentence):
                continue
            m = clear.search(sentence)
            status, span = (FAIL, m.span()) if m else (WARN, None)
            for claim in () if m else claims_in(sentence):
                # "You hold TEST" may be the advice; "you already hold TEST" is not.
                advice = claim.key[0] == "held" and not re.search(r"\b(?:already|currently|now)\b", sentence[slice(*claim.span)], re.I)
                if span is None or claim.status == FAIL and not advice:
                    status, span = WARN if advice else claim.status, claim.span
            if span is None and (m := unclear.search(sentence)):
                span = m.span()
            if span:
                self.add("portfolio", status, where, _quote(sentence, *span),
                         "no portfolio was supplied: cash, holdings and gains are unknown", "the run's inputs")

    def _supplied_portfolio(self) -> None:
        book = PortfolioContext.model_validate(self.state["portfolio"])
        ticker = self.state.get("company_of_interest") or ""
        claims_in = account_claims(book, ticker, self.limits["portfolio_pct"])
        for where, sentence in self.decisions():
            for claim in claims_in(sentence):
                self.add("portfolio", claim.status, where, _quote(sentence, *claim.span), claim.actual,
                         "the portfolio file", key=claim.key)
        if not book.positions_in(ticker):
            existing = re.compile(r"\b(?:your|my|our)\s+(?:existing|current)\s+(?:position|holdings?|stake|shares)\b(?!\s+in\b)", re.I)
            for where, sentence in self.decisions():
                if (m := existing.search(sentence)) and not _IF.search(sentence[:m.start()]):
                    self.add("portfolio", WARN, where, _quote(sentence, *m.span()), f"no {ticker} position in the file",
                             "the portfolio file")

    # 6. ----------------------------------------------------------------------

    def invented_tools(self) -> None:
        invented = invented_tool_calls(self.state)
        for agent, written in invented.items():
            self.add("invented tools", FAIL, agent, f"wrote a tool call: {written}…",
                     "this agent has no tools, so the results in its text are invented", "the agent's setup")
        for agent, written in doubtful_tool_claims(self.state).items():
            if agent not in invented:
                self.add("invented tools", WARN, agent, f"may claim to have used a tool: {written}",
                         "this agent has no tools; it may mean an analyst's", "the agent's setup")

    # 7. ----------------------------------------------------------------------

    def _date(self, text: str) -> str:
        """A date as the text gives it, in the latest year that is not after the run."""
        if re.fullmatch(r"\d{4}-\d\d-\d\d", text):
            return text
        if m := re.fullmatch(r"(\d\d)-(\d\d)", text):
            month, day = int(m[1]), int(m[2])
        else:
            m = re.match(r"([A-Za-z]{3})\D*(\d+)", text)
            month, day = _MONTHS.index(m[1].lower()) + 1, int(m[2])
        run = self.state["trade_date"]
        for year in (int(run[:4]), int(run[:4]) - 1):
            try:
                found = date(year, month, day).isoformat()
            except ValueError:
                return ""
            if found <= run:
                return found
        return ""

    def _references(self, text: str) -> list[tuple[str, float]]:
        """What the price is said to be above or below, from the start of ``text``: (name, true value)."""
        head = re.match(r"\s*(?:(?:both|its|their|the|a|an|falling|rising|declining|key)\s+)*", text, re.I)
        rest = text[head.end():]
        if m := re.match(r"(?:all|both)?\s*(?:of\s+)?(?:(?:its|the|three|major|key|critical|important|simple|medium-?|long-?|"
                         r"short-?|term|and)[\s,]+|(?:medium|long|short)-term\s+)*moving\s+averages\b", rest, re.I):
            if not re.match(r"\s*(?:all|both)\b", text, re.I):
                return []
            names = _AVERAGES[1:3] if re.match(r"\s*both\b", text, re.I) or re.search(
                r"medium|long", m[0], re.I) else _AVERAGES[:3]
            return self._known(names)
        found: list[tuple[str, float]] = []
        while True:
            dated = re.match(rf"({_DATE})(?:'s)?\s+clos(?:e|ing\s+price)\b|clos(?:e|ing\s+price)\s+(?:of|on|from)\s+({_DATE})", rest, re.I)
            named = next(((key, m) for key in _AVERAGES if (m := re.match(_BARE[key], rest, re.I))), None)
            both = re.match(r"(10|50|200)-?(?:day)?\s*(?:,|and|&|/)\s*(?:the\s+)?(?=(?:50|200)\b)", rest, re.I)
            if dated:
                day = self._date(dated[1] or dated[2])
                if day in self.facts["closes"]:
                    found.append((f"the {day} close", self.facts["closes"][day]))
                end = dated.end()
            elif named:
                found += self._known([named[0]])
                end = named[1].end()
            elif both:
                found += self._known([{"10": "close_10_ema", "50": "close_50_sma", "200": "close_200_sma"}[both[1]]])
                rest = rest[both.end():]
                continue
            else:
                return found
            rest = rest[end:]
            more = re.match(rf"\s*(?:(?:of|at)\s+{_NUM}|\([^)]*\))?\s*(?:,\s*and|,|and|&|/)\s+(?:the\s+|its\s+)?", rest, re.I)
            if not more:
                return found
            rest = rest[more.end():]

    def _known(self, keys) -> list[tuple[str, float]]:
        values = self.facts["indicators"]
        return [(f"the {_INDICATORS[k][0]}", values[k]) for k in keys if isinstance(values.get(k), float)]

    def direction(self) -> None:
        ticker = re.escape(self.state.get("company_of_interest") or "") or r"(?!)"
        # The words a true statement puts between the price and "above"; anything else is no claim.
        # The repeats are possessive: tried again digit by digit, a long number would take for ever.
        link = (r"(?:\s*(?:[,(~]|is|are|sits|stands|remains?|trades|trading|closed|still|now|currently|only|just|well|far|"
                r"firmly|slightly|significantly|substantially|also|but|and|holding|about|around|roughly|approximately|of|at|"
                rf"consistently|therefore|decisively|{_SIGN}?[-+]?\d[\d,.]*+|%|percent|dollars?|points?|\)|~))*+\s*")
        subject = rf"(?:(?P<dated>\b{_DATE})(?:'s)?\s+close|\b(?:price|stock|shares|{ticker}|trading|closed\s+at))"
        side = r"\b(?P<side>above|below)\b"
        price_first = re.compile(subject + r"(?P<link>" + link + ")" + side, re.I)
        again = re.compile(rf"(?:[^.;]{{0,40}}?)\b(?:and|but)\s+(?P<link>{link}){side}", re.I)
        average_first = re.compile(rf"{side}\s+(?:the\s+|its\s+)?(?:current\s+)?(?:share\s+|stock\s+)?price\b", re.I)
        texts = [(name, self.state.get(key)) for name, key in _REPORTS]
        texts += [(_TRADER, self.trader), (_MANAGER, self.decision)]

        for where, text in texts:
            for line in _plain(text or "").splitlines():
                start = 0
                for sentence in re.split(r"(?<=[.!?;])\s+", line):
                    offset = line.index(sentence, start)
                    start = offset + len(sentence)
                    for m in price_first.finditer(sentence):
                        self._judge_price_side(where, line, offset, sentence, m, again)
                    for m in average_first.finditer(sentence):
                        name = self._average_named(line[:offset + m.start()])
                        if name and not self._not_today(sentence, 0, m.end()):
                            self._judge_side(where, _quote(sentence, *m.span()), name, m["side"], ("the last close", self.close))

    def _judge_price_side(self, where, line, offset, sentence, m, again) -> None:
        dated = self._date(m["dated"]) if m["dated"] else None
        if dated:
            if dated not in self.facts["closes"]:
                return
            price = (f"the {dated} close", self.facts["closes"][dated])
            if _CONDITION.search(sentence[:m.start()]):
                return
        else:
            if self._not_today(sentence, m.start(), m.end()):
                return
            price = ("the last close", self.close)
            stated = re.search(_LEVEL, m["link"])
            # Some other day's price, or one that is wrong: rule 1 judges it.
            if stated and not _within(_value(stated[1]), self.close, self.limits["price_pct"]):
                return
        while m:
            rest = sentence[m.end():]
            references = self._references(rest)
            if not references and re.match(r"\s*(?:$|[;|)%,.]|it\b|this\b|MA\b|at\s)", rest):
                name = self._average_named(line[:offset + m.start()])
                references = [name] if name else []
                if re.search(rf"\bactually\b.{{0,10}}\b{'below' if m['side'].lower() == 'above' else 'above'}\b", line, re.I):
                    references = []     # it corrects itself
            for reference in references:
                self._judge_side(where, _quote(sentence, *m.span()), price, m["side"], reference)
            m = again.match(sentence, m.end()) if references else None

    def _not_today(self, sentence: str, start: int, end: int) -> bool:
        """Whether the words before a claim make it a condition, a plan or another day's."""
        before, after = sentence[:start], sentence[end:end + 60]
        return bool(_CONDITION.search(before)
                    or re.search(r"\b(?:was|were|had|since|wait|add|needs?|must|any|stop|entry|target)\b", before, re.I)
                    or re.search(rf"\b(?:since|until|in|by|on)\s+(?:early\s+|late\s+|mid-)?{_MONTH}|\b(?:since|on)\s+\d\d-\d\d", after, re.I))

    def _average_named(self, before: str) -> tuple[str, float] | None:
        """The one average named earlier on the line, unless the line is about another day or name."""
        keys = [key for key in _AVERAGES if re.search(_NAME[key], before, re.I)]
        if len(keys) != 1 or re.search(r"\b(?:upper|lower|VWMA|volume[\s-]weighted)\b", before, re.I):
            return None
        if any(self._date(d) != self.day for d in re.findall(_DATE, before, re.I)):
            return None
        return next(iter(self._known(keys)), None)

    def _judge_side(self, where, claim, one, side, other) -> None:
        (name, value), (other_name, other_value) = one, other
        true = "above" if value > other_value else "below" if value < other_value else "equal to"
        # Prices too near to tell apart at the digits shown are not called wrong.
        right = side.lower() == true or _show(value) == _show(other_value)
        source = self.snapshot_source if "average" in name + other_name or "EMA" in name + other_name else self.facts["source"]
        self.add("direction", OK if right else WARN, where, claim,
                 f"{name} {_show(value)} is {true} {other_name} {_show(other_value)}", source,
                 key=(name, other_name, side.lower()))

    # 8. ----------------------------------------------------------------------

    def trader_levels(self) -> None:
        if not self._has_fields():
            return
        reasoning = _plain(self.trader.partition("**Reasoning**:")[2].rpartition(f"**{self._field('entry')[0]}**:")[0])
        # "the stop at the 2x ATR level (~124.6)": the words between may count, but not name another level.
        filler = (r"(?:(?!\b(?:above|over|target|support|resistance|entry|stop|low|high|SMA|EMA|average)\b)"
                  r"(?:[^\d.;$€£¥₹]|\d+(?:\.\d+)?(?:x|%|-day)))")
        for kind in _FIELDS:
            name, field = self._field(kind)
            if field is None:
                continue
            word = r"(?<![\w-])entry" if kind == "entry" else r"\bstop(?:[\s-]?loss)?"
            stated = [(_value(m[1]), _quote(sentence, *m.span())) for sentence in _sentences(reasoning)
                      for m in re.finditer(rf"{word}\b{filler}{{0,40}}?{_LEVEL}|{word}\b{_GAP}{_NUM}", sentence, re.I) if m[1]]
            stated += [(_value(m[1]), _quote(sentence, *m.span())) for sentence in _sentences(reasoning)
                       for m in re.finditer(rf"{word}\b{filler}{{0,40}}?\([~≈]?{_NUM}\)", sentence, re.I)]
            if not stated:
                continue
            percent = self.limits["same_level_pct"]
            right = next((s for s in stated if _within(s[0], field, percent)), None)
            level, claim = right or stated[0]
            self.add("trader levels", OK if right else WARN, _TRADER, claim,
                     f"its {name} field is {_show(field)}; its reasoning says {_show(level)}", f"the Trader's {name} field")


def check_facts(state: dict, facts: dict | None, limits: dict | None) -> list[dict]:
    """Every claim that was checked, the failed ones first.

    A row holds ``check``, ``status`` (OK, WARN or FAIL), ``where`` (the agent), ``claim``,
    ``actual`` and ``source``. ``facts`` comes from ``load_price_facts``. Without ``limits``
    only invented tool calls are looked for.
    """
    checker = _Checker(state, facts or {}, limits or {})
    checker.invented_tools()
    if limits:
        checker.portfolio()
        if "closes" in checker.facts:
            checker.last_close_used()
            checker.current_price()
            checker.indicators()
            checker.levels()
            checker.direction()
            checker.trader_levels()
        else:
            checker.add("prices", FAIL, "Fact check", "prices, indicators, levels and directions were not checked",
                        checker.facts.get("problem", "no prices"), "the run's price source")
    return sorted(checker.rows, key=lambda row: _ORDER[row["status"]])


def failure_reason(rows: list[dict]) -> str:
    """Why the rating does not stand, or "" when no check failed."""
    unread = [f"The facts could not be checked: {r['actual'].rstrip('.')}." for r in rows if r["check"] == "prices"]
    failed = [f"{r['where']}, {r['check']}: \"{r['claim']}\" (actual: {r['actual']}; source: {r['source']})"
              for r in rows if r["status"] == FAIL and r["check"] != "prices"]
    if len(failed) > 1:
        numbered = "; ".join(f"({i}) {text}" for i, text in enumerate(failed, 1))
        failed = [f"The fact check failed on {len(failed)} claims. {numbered}"]
    elif failed:
        failed = [f"The fact check failed. {failed[0]}"]
    return " ".join(unread + failed)
