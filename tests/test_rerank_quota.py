"""A used-up monthly Cohere quota must not cost every search a minute of retries; other failures retry as before."""
from types import SimpleNamespace

import pytest

from ml_researcher import rerank


class Limit(Exception):
    status_code = 429

    def __init__(self, per: str):
        self.body = {"message": f"You are using a Trial key, which is limited to 1000 API calls / {per}."}


@pytest.fixture
def cohere(monkeypatch):
    """Answers are taken from `script` in turn; `log` records pacing, sleeps and calls."""
    script, log, clock = [], [], SimpleNamespace(now=1000.0)

    def call(**kw):
        log.append("call")
        step = script.pop(0)
        if isinstance(step, Exception):
            raise step
        return SimpleNamespace(results=[SimpleNamespace(index=1, relevance_score=0.9)])
    monkeypatch.setattr(rerank, "_quota_until", 0.0)
    monkeypatch.setattr(rerank, "_pace", lambda: log.append("pace"))
    monkeypatch.setattr(rerank, "_cohere", lambda: SimpleNamespace(rerank=call))
    monkeypatch.setattr(rerank, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=lambda s: log.append(s)))
    return script, log, clock


def test_monthly_limit_stops_retries_and_calls_for_a_while(cohere):
    script, log, clock = cohere
    script += [Limit("month"), "ok"]
    assert rerank.rerank("q", ["a", "b"], 1) is None and log == ["pace", "call"]
    assert rerank.rerank("q", ["a", "b"], 1) is None and log == ["pace", "call"]        # no second call
    clock.now += rerank.QUOTA_PAUSE_S + 1
    assert rerank.rerank("q", ["a", "b"], 1) == [(1, 0.9)]                              # asks again by itself
    assert log == ["pace", "call"] * 2


def test_minute_limit_still_retries_with_pacing(cohere):
    script, log, _ = cohere
    script += [Limit("minute"), Limit("minute"), "ok"]
    assert rerank.rerank("q", ["a", "b"], 1) == [(1, 0.9)]
    assert log == ["pace", "call", 5, "pace", "call", 10, "pace", "call"]
