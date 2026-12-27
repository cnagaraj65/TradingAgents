"""``reddit_enabled``: off means no request and no wait, and the report says so."""

import copy

import pytest

import tradingagents.agents.analysts.sentiment_analyst as sentiment
import tradingagents.dataflows.vendors.reddit as reddit
from tradingagents.agents.schemas import SentimentReport
from tradingagents.dataflows.config import set_config
from tradingagents.default_config import DEFAULT_CONFIG

STATE = {"company_of_interest": "DELL", "trade_date": "2026-12-24", "messages": []}


class _FakeLLM:
    """Answers with a report that does not mention Reddit, and keeps its prompt."""

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        self.prompt = messages[0].content
        return SentimentReport(
            overall_band="Neutral", overall_score=5.0, confidence="low", narrative="Quiet week."
        )


@pytest.fixture
def requests_and_waits(monkeypatch):
    made = []

    def refuse(request, **kwargs):
        made.append(request.full_url)
        raise OSError("no network in tests")

    monkeypatch.setattr(reddit, "urlopen", refuse)
    monkeypatch.setattr(reddit.time, "sleep", made.append)
    return made


@pytest.fixture
def other_sources(monkeypatch):
    monkeypatch.setattr(sentiment.get_news, "func", lambda *a, **k: "news")
    monkeypatch.setattr(sentiment, "fetch_stocktwits_messages", lambda *a, **k: "messages")


def test_reddit_is_on_by_default(requests_and_waits):
    assert DEFAULT_CONFIG["reddit_enabled"] is True
    reddit.fetch_reddit_posts("DELL")
    assert len(requests_and_waits) == 1


def test_off_makes_no_request_and_does_not_wait(requests_and_waits):
    set_config({"reddit_enabled": False})
    block = reddit.fetch_reddit_posts("DELL")
    assert requests_and_waits == []
    assert block.startswith("<Reddit unavailable: turned off")
    assert "not an absence of discussion" in block


def test_the_report_says_reddit_is_unavailable_even_if_the_model_does_not(requests_and_waits, other_sources):
    set_config({"reddit_enabled": False})
    llm = _FakeLLM()
    report = sentiment.create_sentiment_analyst(llm)(copy.deepcopy(STATE))["sentiment_report"]
    assert requests_and_waits == []
    assert "<Reddit unavailable: turned off" in llm.prompt
    assert "Quiet week." in report
    assert "Reddit was unavailable" in report


def test_the_report_carries_no_such_note_when_reddit_is_on(requests_and_waits, other_sources, monkeypatch):
    monkeypatch.setattr(sentiment, "fetch_reddit_posts", lambda *a, **k: "posts")
    report = sentiment.create_sentiment_analyst(_FakeLLM())(copy.deepcopy(STATE))["sentiment_report"]
    assert "Reddit was unavailable" not in report
