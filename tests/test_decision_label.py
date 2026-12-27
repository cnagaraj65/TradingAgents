"""Headline rating and invented-tool warning, checked against the real run logs.

No network and no LLM: the app tests replay saved logs through a fake graph.
Logs that are not on this machine are skipped by name, never counted as passes
(most of results/ is git-ignored).
"""

import json
import re
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from decision_label import LABELS, REVIEW, has_tool_markup, read_rating

# (ticker, date, expected rating, expected invented-tools warning)
EXPECTED = [
    ("MRVL", "2026-04-09", "Underweight", False),
    ("AAOI", "2026-04-10", "Sell", False),
    ("LUNR", "2026-04-10", "Underweight", False),
    ("ADTN", "2026-04-14", "Sell", False),
    ("MAC", "2026-04-14", "Hold", False),
    ("MRVL", "2026-04-14", "Sell", False),
    ("NVDA", "2026-04-14", "Sell", False),
    ("AEHR", "2026-04-15", "Hold", False),
    ("MRVL", "2026-04-15", "Overweight", True),
    ("MDU", "2026-05-07", "Sell", False),
    ("OPLN", "2026-05-07", "Underweight", False),
    ("DELL", "2026-05-09", "Hold", False),
    ("MKL", "2026-05-09", "Underweight", False),
    ("MRVL", "2026-05-25", "Underweight", False),
    ("ANT", "2026-12-25", "Sell", True),
    ("DELL", "2026-12-26", "Hold", True),
]
WARNING = "An agent invented tool results in this run. Do not rely on it."


def load_log(ticker, day):
    path = ROOT / "results" / ticker / "TradingAgentsStrategy_logs" / f"full_states_log_{day}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if "final_trade_decision" in data else data[day]


class ReadRatingTests(unittest.TestCase):
    def check(self, cases):
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(read_rating(text), expected)

    def test_labelled_formats(self):
        self.check([
            ("## Rating: **Sell**", "Sell"),
            ("# X\n\n## 1. Rating: **Hold**\n\nbody", "Hold"),
            ("## 1. Rating\n\n**Hold**\n\n---", "Hold"),
            ("## 1. Rating\r\n\r\n\r\n**Underweight**\r\n", "Underweight"),
            ("1. **Rating**: Overweight", "Overweight"),
            ("**Rating:** Hold (existing positions only)", "Hold"),
            ("**Rating: Underweight | LUNR | Stop: $18.61**", "Underweight"),
            ("**Final Rating: Buy.**", "Buy"),
            ("## RATING: SELL", "Sell"),
        ])

    def test_body_text_never_decides(self):
        self.check([
            ("## Rating: **Sell**\n\nDo not buy. Buy, buy, buy. Hold off.", "Sell"),
            ("We could buy here, or sell, or hold.", REVIEW),
            ("FINAL TRANSACTION PROPOSAL: **BUY**", REVIEW),
            ("The Hold rating reflects a judgment.", REVIEW),
            ("Rating agencies say buy", REVIEW),
            ("Previous rating: Buy", REVIEW),
            ("## 1. Rating\n\nI considered a Buy but it is close.\n\n**Hold**", REVIEW),
            ("## 1. Rating\n\n## 2. Summary\n\n**Hold**", REVIEW),
        ])

    def test_unclear_label_is_review(self):
        self.check([
            ("", REVIEW),
            (None, REVIEW),
            ("## Rating:", REVIEW),
            ("## Rating: Strong conviction", REVIEW),
            ("## Rating: Not Sell", REVIEW),
            ("## Rating: Buy or Sell", REVIEW),
            ("## Rating: Buy / Overweight / Hold / Underweight / Sell", REVIEW),
            ("## Rating: Buy | Hold | Sell", REVIEW),
            ("## Rating: Buyback", REVIEW),
            ("## Rating: **Buy**\n\n**Final Rating: Sell**", REVIEW),
        ])

    def test_any_unreadable_label_is_review(self):
        self.check([
            ("## Rating: Sell with high conviction\n\nBody text.\n\n**Rating: Buy**", REVIEW),
            ("## Rating: Buy or Sell\n\nBody text.\n\n**Rating: Buy**", REVIEW),
            ("## Rating: **Buy**\n\nBody text.\n\nRating: Sell with high conviction", REVIEW),
            ("## Rating: **Buy**\n\nBody text.\n\n## Rating", REVIEW),
        ])

    def test_hyphenated_body_text_is_not_a_label(self):
        self.check([
            ("## Rating: **Sell**\n\nRating-sensitive holders may exit.", "Sell"),
            ("Rating - Hold", "Hold"),
        ])


class ToolMarkupTests(unittest.TestCase):
    def test_each_marker_in_each_place(self):
        for marker in ("<tool_call>", "<tool_response>", "<function_calls>", '<invoke name="x">'):
            for state in (
                {"trader_investment_plan": marker},
                {"trader_investment_decision": marker},  # name used in saved logs
                {"final_trade_decision": marker},
                {"investment_debate_state": {"bear_history": marker}},
                {"risk_debate_state": {"neutral_history": marker}},
            ):
                with self.subTest(state=state):
                    self.assertTrue(has_tool_markup(state))

    def test_ordinary_text_is_clean(self):
        self.assertFalse(has_tool_markup({}))
        self.assertFalse(has_tool_markup({
            "trader_investment_plan": "Every tool call returned errors; P/E < 20. Invoke the stop.",
            "investment_debate_state": {"history": "tool_call", "count": 2},
            "risk_debate_state": None,
        }))


class ModelCatalogTests(unittest.TestCase):
    def test_retired_model_is_gone_from_the_catalog(self):
        from tradingagents.llm_clients.model_catalog import MODEL_OPTIONS

        for mode, options in MODEL_OPTIONS["anthropic"].items():
            with self.subTest(mode=mode):
                self.assertNotIn("claude-sonnet-4-5-20250929", [value for _, value in options])


class RealLogTests(unittest.TestCase):
    def test_ratings_and_warnings(self):
        for ticker, day, rating, warns in EXPECTED:
            with self.subTest(log=f"{ticker} {day}"):
                state = load_log(ticker, day)
                if state is None:
                    self.skipTest(f"{ticker} {day}: log not on this machine")
                self.assertEqual(read_rating(state["final_trade_decision"]), rating)
                self.assertEqual(has_tool_markup(state), warns)


def run_app(ticker, day, state):
    """Run the real app on a saved state. Returns (AppTest, Word report paragraphs)."""
    import datetime
    from docx.document import Document
    from streamlit.testing.v1 import AppTest

    live = dict(state)
    if "trader_investment_decision" in live:  # logs rename this key when saving
        live["trader_investment_plan"] = live.pop("trader_investment_decision")

    class FakeGraph:
        def __init__(self, **kwargs):
            pass

        def propagate(self, *_):
            return live, "BUY"  # the LLM-extracted signal must never be used

    package = types.ModuleType("tradingagents.graph")
    package.__path__ = []
    module = types.ModuleType("tradingagents.graph.trading_graph")
    module.TradingAgentsGraph = FakeGraph
    saved = []
    real_save = Document.save

    def save(doc, target):
        saved.append(doc.paragraphs)
        real_save(doc, target)

    fakes = {package.__name__: package, module.__name__: module}
    with patch.dict(sys.modules, fakes), patch("dotenv.load_dotenv"), patch.object(Document, "save", save):
        at = AppTest.from_file(str(ROOT / "trading_agents_app.py"), default_timeout=30).run()
        at.text_input[0].set_value(ticker)
        at.date_input[0].set_value(datetime.date.fromisoformat(day))
        at.button[0].click().run()
    return at, saved[-1] if saved else []


def headline(at):
    """(badge label, badge css class, warning shown above the badge)"""
    warned = False
    for element in at.main:
        if element.type == "error" and element.value == WARNING:
            warned = True
        found = re.search(r'class="decision-box (\w+)">Final Decision: ([^<]+)<', str(getattr(element, "value", "")))
        if found:
            return found[2], found[1], warned
    return None, None, warned


def word_signal(paragraphs):
    """(Signal label, red warning directly above the Signal line, times the warning appears)"""
    i = next(n for n, p in enumerate(paragraphs) if "Signal: " in p.text)
    above = paragraphs[i - 1]
    red = above.text == WARNING and all(str(run.font.color.rgb) == "B91C1C" for run in above.runs)
    return paragraphs[i].text.split("Signal: ")[1], red, sum(p.text == WARNING for p in paragraphs)


class AppTests(unittest.TestCase):
    def test_badge_word_report_and_warning_on_real_logs(self):
        for ticker, day, rating, warns in EXPECTED:
            with self.subTest(log=f"{ticker} {day}"):
                state = load_log(ticker, day)
                if state is None:
                    self.skipTest(f"{ticker} {day}: log not on this machine")
                at, word = run_app(ticker, day, state)
                self.assertFalse(at.exception)
                label, _, warned = headline(at)
                self.assertEqual(label, rating)
                self.assertEqual(word_signal(word), (rating, warns, int(warns)))
                self.assertEqual(warned, warns)

    def test_all_six_labels_have_their_own_style(self):
        source = (ROOT / "trading_agents_app.py").read_text(encoding="utf-8")
        styles = {}
        for label in LABELS:
            text = "no label, buy" if label == REVIEW else f"## Rating: **{label}**"
            at, word = run_app("TEST", "2026-04-10", {"final_trade_decision": text})
            shown, css, _ = headline(at)
            self.assertEqual(shown, label)
            self.assertEqual(word_signal(word)[0], label)
            # .decision-box.x is needed to beat the page-wide ".stApp div" text colour
            rule = re.search(r"\.decision-box\.%s\s*\{([^}]*)\}" % css, source)
            self.assertIsNotNone(rule, css)
            styles[label] = " ".join(rule[1].split())
        self.assertEqual(len(set(styles.values())), 6, styles)

    def test_missing_decision_is_review_not_the_llm_signal(self):
        at, _ = run_app("TEST", "2026-04-10", {"final_trade_decision": ""})
        self.assertEqual(headline(at)[0], REVIEW)

    def test_retired_model_is_gone_from_both_menus(self):
        at, _ = run_app("TEST", "2026-04-10", {"final_trade_decision": ""})
        self.assertEqual(len(at.selectbox), 2)
        for menu in at.selectbox:
            self.assertNotIn("claude-sonnet-4-5-20250929", menu.options)


if __name__ == "__main__":
    unittest.main()
