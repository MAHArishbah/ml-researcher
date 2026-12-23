"""Long conversations: a failed history summary costs detail, never the turn."""
import logging

from langchain_core.messages import AIMessage, HumanMessage

from ml_researcher import graph as g
from tests.conftest import FakeLLM


def _long_chat(turns: int = 8, chars: int = 20_000) -> list:
    messages = []
    for i in range(turns):
        messages += [HumanMessage(f"QUESTION{i} " + "q" * 200), AIMessage(f"REPLY{i} " + "a" * chars)]
    return [*messages, HumanMessage("and what about now?")]


def _answer(monkeypatch, state: dict, summariser):
    """Run the answer node; returns (its update, the system prompt, every message the model was sent)."""
    sent = {}

    def invoke(llm, system, prefix, tail, key, ttl, *a, **k):
        sent.update(system=system, messages=[*prefix, *tail])
        return AIMessage("the answer")
    monkeypatch.setattr(g.cache, "invoke", invoke)
    monkeypatch.setattr(g, "LONG_LLM", summariser)
    return g.answer(state), sent["system"], sent["messages"]


def test_failed_summary_still_answers_and_saves_nothing(monkeypatch, caplog):
    messages = _long_chat()
    assert g._tokens(messages) > 30_000
    with caplog.at_level(logging.WARNING, logger="ml_researcher.graph"):
        out, system, sent = _answer(monkeypatch, {"messages": messages}, FakeLLM(RuntimeError("Google stalled")))
    assert out["messages"][0].content == "the answer"
    assert "history_summary" not in out and "summary_upto" not in out          # the next turn retries the summary
    assert any(getattr(r, "json_fields", {}).get("event") == "history_summary_failed" for r in caplog.records)
    assert [m.content for m in sent] == [m.content for m in messages[-7:]]      # last 3 turns + question, untouched
    assert all(f"QUESTION{i}" in system and f"REPLY{i}" in system for i in range(5))
    assert len(system) < len(g.ANSWER_PROMPT) + len(g.about_residual()) + g.SUMMARY_FALLBACK_CHARS + 1000


def test_fallback_keeps_the_previous_summary_and_the_latest_brief(monkeypatch):
    messages = _long_chat()
    brief = messages[7].content                                     # turn 3's reply: older than the last 3 turns
    state = {"messages": messages, "brief": brief, "history_summary": "OLD SUMMARY", "summary_upto": 2}
    out, system, sent = _answer(monkeypatch, state, FakeLLM(RuntimeError("Google stalled")))
    assert "OLD SUMMARY" in system and "REPLY1" in system and "REPLY0" not in system
    assert brief in [m.content for m in sent] and set(out) == {"messages"}

    out, system, _ = _answer(monkeypatch, state, FakeLLM(AIMessage("NEW SUMMARY")))      # next turn: retried
    assert out["history_summary"] == "NEW SUMMARY" and out["summary_upto"] == 6 and "NEW SUMMARY" in system


def test_fallback_stays_within_its_budget_for_very_many_messages():
    messages = [HumanMessage(f"m{i} " + "x" * 500) for i in range(1000)]
    text = g._summary_fallback("OLD SUMMARY", messages)
    assert len(text) < g.SUMMARY_FALLBACK_CHARS + 1000
    assert "OLD SUMMARY" in text and "m999 " in text and "970 older messages" in text
