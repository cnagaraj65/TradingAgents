"""Pydantic schemas used by agents that produce structured output.

The framework's primary artifact is still prose: each agent's natural-language
reasoning is what users read in the saved markdown reports and what the
downstream agents read as context.  Structured output is layered onto the
three decision-making agents (Research Manager, Trader, Portfolio Manager)
so that:

- Their outputs follow consistent section headers across runs and providers
- Each provider's native structured-output mode is used (json_schema for
  OpenAI/xAI, response_schema for Gemini, tool-use for Anthropic)
- Schema field descriptions become the model's output instructions, freeing
  the prompt body to focus on context and the rating-scale guidance
- A render helper turns the parsed Pydantic instance back into the same
  markdown shape the rest of the system already consumes, so display,
  memory log, and saved reports keep working unchanged
"""

from __future__ import annotations

import json
import math
import re
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    WithJsonSchema,
    field_validator,
    model_validator,
)

# LLMs sometimes write a placeholder string ("None", "N/A", ...) into an optional
# numeric field instead of omitting it. Coerce those to None so the structured
# call validates instead of erroring (#1058). Pydantic still parses real numeric
# strings ("189.5") to float.
_NULLISH_FLOAT = {"", "none", "n/a", "na", "null", "nil", "-", "tbd", "unknown"}


def _coerce_optional_float(value):
    """Normalise an LLM-written optional numeric field before validation.

    Three shapes show up in practice: a placeholder string ("None", "N/A") in
    place of an omitted value (#1058); a percentage where a price was asked for
    ("15%", #1288); and a human-formatted price ("$1,234.50"). A percentage
    cannot be salvaged into an absolute level -- reading "15%" as 15 would put a
    stop at $15 on a $600 stock -- so it is dropped like a placeholder, leaving
    one bad field to null out instead of failing the whole proposal. A formatted
    price is reduced to its number.

    Anything that is not a single number is dropped the same way. A range
    ("150-160") or a hedge ("around 150") would otherwise reach pydantic, fail
    validation, and discard the whole decision, losing every field the model got
    right along with the price.
    """
    if not isinstance(value, str):
        return value
    text = value.strip()
    if text.lower() in _NULLISH_FLOAT or text.endswith("%"):
        return None
    cleaned = text.replace(",", "").lstrip("$€£¥").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# The close a decision rests on
# ---------------------------------------------------------------------------


def _last_close(value):
    number = _coerce_optional_float(value)
    return None if isinstance(number, float) and not math.isfinite(number) else number


# The model is told this number is required. An answer without a usable one keeps its
# other fields and counts as missing, which the fact checker reports.
LastClose = Annotated[
    float | None,
    BeforeValidator(_last_close),
    WithJsonSchema({"type": "number"}),
    Field(description=(
        "Required: the last close you based this on, as one number in the instrument's quote "
        "currency (e.g. 189.5). State the close you actually used, not a live price, an average "
        "or a target."
    )),
]
_LAST_CLOSE_LINE = re.compile(r"^\W*last close used\W*?:[\s*]*(.*)$", re.I | re.M)
_ONE_PRICE = re.compile(r"(?:[A-Z]{3}\s?|[A-Z]{0,2}[$€£¥₹]\s?)?(\d[\d,]*+(?:\.\d++)?+)(?!\s?[-–—/]\s?\d|\s?%|\s?to\s\d)")


def _allow_missing_last_close(data):
    return {"last_close_used": None, **data} if isinstance(data, dict) else data


def usable_level(value: float | None) -> float | None:
    """A price level as a positive number, or None."""
    return value if value is not None and math.isfinite(value) and value > 0 else None


def last_close_line(value: float | None) -> str:
    return f"**Last Close Used**: {value if value is not None else 'not provided'}"


def read_last_close(text: str) -> float | None:
    """The last close a free-text answer states on its own line, or None when that is not one number."""
    stated = {float(m[1].replace(",", "")) if (m := _ONE_PRICE.match(rest)) else None
              for rest in _LAST_CLOSE_LINE.findall(text or "")}
    return stated.pop() if len(stated) == 1 else None


# ---------------------------------------------------------------------------
# Shared rating types
# ---------------------------------------------------------------------------


class PortfolioRating(StrEnum):
    """5-tier rating used by the Research Manager and Portfolio Manager."""

    BUY = "Buy"
    OVERWEIGHT = "Overweight"
    HOLD = "Hold"
    UNDERWEIGHT = "Underweight"
    SELL = "Sell"


class TraderAction(StrEnum):
    """3-tier transaction direction used by the Trader.

    The Trader's job is to translate the Research Manager's investment plan
    into a concrete transaction proposal: should the desk execute a Buy, a
    Sell, or sit on Hold this round.  Position sizing and the nuanced
    Overweight / Underweight calls happen later at the Portfolio Manager.
    """

    BUY = "Buy"
    HOLD = "Hold"
    SELL = "Sell"


# ---------------------------------------------------------------------------
# Research Manager
# ---------------------------------------------------------------------------


class ResearchPlan(BaseModel):
    """Structured investment plan produced by the Research Manager.

    Hand-off to the Trader: the recommendation pins the directional view,
    the rationale captures which side of the bull/bear debate carried the
    argument, and the strategic actions translate that into concrete
    instructions the trader can execute against.
    """

    recommendation: PortfolioRating = Field(
        description=(
            "The investment recommendation. Exactly one of Buy / Overweight / "
            "Hold / Underweight / Sell. Conflicting arguments alone are not a "
            "reason to Hold: commit to the stronger side, sized by how "
            "decisively it wins. Choose Hold only when the evidence is still "
            "balanced after weighing, or too thin to support a call."
        ),
    )
    rationale: str = Field(
        description=(
            "Conversational summary of the key points from both sides of the "
            "debate, ending with which arguments led to the recommendation. "
            "Speak naturally, as if to a teammate."
        ),
    )
    strategic_actions: str = Field(
        description=(
            "Concrete steps for the trader to implement the recommendation, "
            "including sizing guidance relative to a standard allocation. The "
            "research team does not see the caller's holdings; the trader and "
            "portfolio manager apply the actual position."
        ),
    )


def render_research_plan(plan: ResearchPlan) -> str:
    """Render a ResearchPlan to markdown for storage and the trader's prompt context."""
    return "\n".join([
        f"**Recommendation**: {plan.recommendation.value}",
        "",
        f"**Rationale**: {plan.rationale}",
        "",
        f"**Strategic Actions**: {plan.strategic_actions}",
    ])


# ---------------------------------------------------------------------------
# Trader
# ---------------------------------------------------------------------------


# What the Trader's two price levels mean, by its action: (entry_price, stop_loss). A sale's
# levels are not those of a purchase, and must not be read as one.
LEVEL_LABELS = {
    "Buy": ("Buy at", "Stop for the new shares"),
    "Hold": ("Add only at", "Cut the shares held below"),
    "Sell": ("Sell or trim at", "Cut any shares kept below"),
}


class TraderProposal(BaseModel):
    """Structured transaction proposal produced by the Trader.

    The trader reads the Research Manager's investment plan and the analyst
    reports, then turns them into a concrete transaction: what action to
    take, the reasoning that justifies it, and the practical levels for
    entry, stop-loss, and sizing.
    """

    action: TraderAction = Field(
        description="The transaction direction. Exactly one of Buy / Hold / Sell.",
    )
    last_close_used: LastClose
    reasoning: str = Field(
        description=(
            "The case for this action, anchored in the analysts' reports and "
            "the research plan. Two to four sentences."
        ),
    )
    entry_price: float | None = Field(
        default=None,
        description=(
            "The price of your action. For a Buy, the price to buy at; for a Hold, the "
            "only price to add at; for a Sell, the price to sell or trim at. An absolute "
            "number in the instrument's quote currency (e.g. 189.5), never a percentage "
            "or a range. Omit it if you cannot state a specific level."
        ),
    )
    stop_loss: float | None = Field(
        default=None,
        description=(
            "The price at which the position is cut. For a Buy, the stop for the new "
            "shares; for a Hold, the price below which the shares held are cut; for a "
            "Sell, the price below which any shares kept are cut. An absolute price in "
            "the instrument's quote currency (e.g. 172.0), never a percentage. Convert a "
            "percentage distance to the price level it implies, or omit it."
        ),
    )
    position_sizing: str | None = Field(
        default=None,
        description="Optional sizing guidance, e.g. '5% of portfolio'.",
    )

    _last_close_may_be_missing = model_validator(mode="before")(_allow_missing_last_close)

    @field_validator("entry_price", "stop_loss", mode="before")
    @classmethod
    def _nullish_float_to_none(cls, v):
        return _coerce_optional_float(v)


def render_trader_proposal(proposal: TraderProposal) -> str:
    """Render a TraderProposal to markdown.

    The trailing ``FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL**`` line is
    preserved for backward compatibility with the analyst stop-signal text
    and any external code that greps for it.
    """
    parts = [
        f"**Action**: {proposal.action.value}",
        "",
        f"**Reasoning**: {proposal.reasoning}",
        "",
        last_close_line(proposal.last_close_used),
    ]
    # Named even when absent, so a reader can tell a level the trader chose not
    # to give from one the schema never asked for.
    entry, stop = LEVEL_LABELS[proposal.action.value]
    for label, value in ((entry, proposal.entry_price),
                         (stop, proposal.stop_loss),
                         ("Position Sizing", proposal.position_sizing)):
        parts.extend(["", f"**{label}**: {value if value is not None and value != '' else 'not provided'}"])
    parts.extend([
        "",
        f"FINAL TRANSACTION PROPOSAL: **{proposal.action.value.upper()}**",
    ])
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Portfolio Manager
# ---------------------------------------------------------------------------


class PortfolioDecision(BaseModel):
    """Structured output produced by the Portfolio Manager.

    The model fills every field as part of its primary LLM call; no separate
    extraction pass is required. Field descriptions double as the model's
    output instructions, so the prompt body only needs to convey context and
    the rating-scale guidance.
    """

    rating: PortfolioRating = Field(
        description=(
            "The final position rating. Exactly one of Buy / Overweight / Hold / "
            "Underweight / Sell, picked based on the analysts' debate. "
            "Conflicting arguments alone are not a reason to Hold: commit to the "
            "stronger side, sized by how decisively it wins. Choose Hold only "
            "when the evidence is still balanced after weighing, or too thin to "
            "support a call."
        ),
    )
    last_close_used: LastClose
    executive_summary: str = Field(
        description=(
            "A concise action plan covering entry strategy, position sizing, "
            "key risk levels, and time horizon. Two to four sentences."
        ),
    )
    investment_thesis: str = Field(
        description=(
            "Detailed reasoning anchored in specific evidence from the analysts' "
            "debate. If prior lessons are referenced in the prompt context, "
            "incorporate them; otherwise rely solely on the current analysis."
        ),
    )
    price_target: float | None = Field(
        description=(
            "Required for a Buy or Overweight: the price you expect within the time "
            "horizon, as one absolute number in the instrument's quote currency (e.g. "
            "210.0), never a percentage or a range. Null only for a Hold, Underweight or "
            "Sell without one."
        ),
    )
    time_horizon: str | None = Field(
        default=None,
        description="Optional recommended holding period, e.g. '3-6 months'.",
    )

    _last_close_may_be_missing = model_validator(mode="before")(_allow_missing_last_close)

    @model_validator(mode="before")
    @classmethod
    def _target_may_be_missing(cls, data):
        """An answer without a target keeps its other fields; the target counts as not given."""
        return {"price_target": None, **data} if isinstance(data, dict) else data

    @field_validator("price_target", mode="before")
    @classmethod
    def _nullish_float_to_none(cls, v):
        return _coerce_optional_float(v)


def render_pm_decision(decision: PortfolioDecision) -> str:
    """Render a PortfolioDecision back to the markdown shape the rest of the system expects.

    Memory log, CLI display, and saved report files all read this markdown,
    so the rendered output preserves the exact section headers (``**Rating**``,
    ``**Executive Summary**``, ``**Investment Thesis**``) that downstream
    parsers and the report writers already handle.
    """
    parts = [
        f"**Rating**: {decision.rating.value}",
        "",
        f"**Executive Summary**: {decision.executive_summary}",
        "",
        f"**Investment Thesis**: {decision.investment_thesis}",
        "",
        last_close_line(decision.last_close_used),
    ]
    # Named even when absent: a missing line reads as a field nobody asked for,
    # so a reader cannot tell "no target" from "target not reported".
    target = decision.price_target if decision.price_target is not None else "not provided"
    parts.extend(["", f"**Price Target**: {target}"])
    parts.extend(["", f"**Time Horizon**: {decision.time_horizon or 'not provided'}"])
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# The debate agents' vetoes
# ---------------------------------------------------------------------------


class VetoReason(StrEnum):
    """The reasons a debate agent can give for a veto."""

    DEAL = "a pending deal pins the price"
    DATA = "the input data is wrong"
    FUNDAMENTALS = "fundamentals are deteriorating"


def _text(value) -> str:
    return "" if value is None else str(value)


class Figure(BaseModel):
    """One of the two figures that contradict each other."""

    measure: Annotated[str, BeforeValidator(_text)] = Field(
        default="", description="What is measured, e.g. 'GAAP diluted EPS'. Word it the same way in both figures if it is the same.")
    period: Annotated[str, BeforeValidator(_text)] = Field(
        default="", description="The period the report gives for it, e.g. 'Q3 FY2027' or 'TTM'. Empty if the report gives none.")
    number: Annotated[str, BeforeValidator(_text)] = Field(
        default="", description="The number as the quote writes it, with its unit, e.g. '$5.1B'.")
    quote: Annotated[str, BeforeValidator(_text)] = Field(
        default="", description="The whole sentence or whole table row with this number, copied word for word from an analyst report.")


def _figures(value) -> list:
    """The figures that can be read. One that cannot must not lose the rest of the answer."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    if isinstance(value, dict):
        value = [value]
    return [f for f in value if isinstance(f, (dict, Figure))] if isinstance(value, list) else []


class Veto(BaseModel):
    """One veto, with its evidence."""

    # Any text is read, so that one odd reason does not lose the rest of the answer.
    reason: Annotated[str, BeforeValidator(_text), WithJsonSchema({"type": "string", "enum": [r.value for r in VetoReason]})] = Field(
        description="Exactly one of the listed reasons.",
    )
    claim: Annotated[str, BeforeValidator(_text)] = Field(
        default="", description="In one sentence, what is wrong.",
    )
    quote: Annotated[str, BeforeValidator(_text)] = Field(
        default="",
        description=(
            "The evidence: one whole sentence, or one whole table row, copied word for word "
            "from one of the analyst reports in this prompt. Not from the debate, and not shortened."
        ),
    )
    figures: Annotated[list[Figure], BeforeValidator(_figures)] = Field(
        default_factory=list,
        description=f"Only for \"{VetoReason.DATA}\": the two figures that contradict each other.",
    )


class DebateTurn(BaseModel):
    """One turn of a debate agent: its argument, and a veto when it has one."""

    argument: str = Field(min_length=1, description="Your full argument, as the instructions above ask for it.")
    vetoes: list[Veto] = Field(
        default_factory=list,
        description=(
            "Normally an empty list. Add an entry only when one of the listed reasons is true and an "
            "analyst report says so. An ordinary objection belongs in the argument."
        ),
    )

    @field_validator("vetoes", mode="before")
    @classmethod
    def _as_list(cls, v):
        """No veto is written in many ways, and one veto may come without its list or as JSON text."""
        if isinstance(v, str):
            v = None if v.strip().lower() in _NULLISH_FLOAT else json.loads(v)
        return [] if v is None else [v] if isinstance(v, dict) else v


# ---------------------------------------------------------------------------
# Sentiment Analyst
# ---------------------------------------------------------------------------


class SentimentBand(StrEnum):
    """Discrete sentiment direction produced by the Sentiment Analyst.

    Six tiers keep the signal granular enough to be actionable while remaining
    small enough for every provider to map reliably from its JSON output.
    """

    BULLISH = "Bullish"
    MILDLY_BULLISH = "Mildly Bullish"
    NEUTRAL = "Neutral"
    MIXED = "Mixed"
    MILDLY_BEARISH = "Mildly Bearish"
    BEARISH = "Bearish"


class SentimentReport(BaseModel):
    """Structured sentiment report produced by the Sentiment Analyst.

    Replaces the previous free-form prose output so downstream consumers
    (dashboards, audit logs, PDF renderers, other agents) can read
    ``overall_band`` and ``overall_score`` without maintaining fragile regex
    fallbacks that drift with every model release. ``narrative`` preserves the
    rich source-by-source analysis; ``render_sentiment_report`` prepends a
    deterministic header so the saved report stays human-readable.
    """

    overall_band: SentimentBand = Field(
        description=(
            "Overall sentiment direction. Exactly one of: "
            "Bullish / Mildly Bullish / Neutral / Mixed / Mildly Bearish / Bearish. "
            "Use Mixed when sources point in clearly different directions. "
            "Use Neutral only when all sources are genuinely silent or non-committal."
        ),
    )
    overall_score: float = Field(
        ge=0.0,
        le=10.0,
        description=(
            "Numeric sentiment intensity on a 0–10 scale. "
            "0 = maximally bearish, 5 = neutral, 10 = maximally bullish. "
            "Guideline for consistency with overall_band: "
            "Bullish ~6.5–10, Mildly Bullish ~5.5–6.4, Neutral/Mixed ~4.5–5.5, "
            "Mildly Bearish ~3.5–4.4, Bearish ~0–3.4. "
            "Only the 0–10 bounds are enforced."
        ),
    )
    confidence: Literal["low", "medium", "high"] = Field(
        description=(
            "Confidence in the assessment based on data quality and sample size. "
            "Use 'low' when one or more sources returned a placeholder or fewer "
            "than 5 data points; 'medium' when data is present but sparse; "
            "'high' when all three sources returned substantive data."
        ),
    )
    narrative: str = Field(
        description=(
            "Full sentiment report covering, in order: "
            "(1) source-by-source breakdown with specific evidence (cite message "
            "counts, ratios, notable posts); "
            "(2) cross-source divergences and alignments; "
            "(3) dominant narrative themes; "
            "(4) catalysts and risks surfaced by the data; "
            "(5) a markdown table summarising key sentiment signals, their "
            "direction, source, and supporting evidence. "
            "Keep it informative and substantive: develop each section thoroughly "
            "with concrete evidence so every point adds new signal for the trader."
        ),
    )


def render_sentiment_report(report: SentimentReport) -> str:
    """Render a SentimentReport to the markdown shape the rest of the system expects.

    The structured header (band + score + confidence) is prepended to the
    narrative so the saved report is both human-readable and machine-parseable
    without regex.
    """
    return "\n".join([
        f"**Overall Sentiment:** **{report.overall_band.value}** "
        f"(Score: {report.overall_score:.1f}/10)",
        f"**Confidence:** {report.confidence.capitalize()}",
        "",
        report.narrative,
    ])
