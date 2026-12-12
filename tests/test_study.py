"""Spaced repetition: question extraction, SM-2 scheduling, answers written once, cleanup on delete."""
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from ml_researcher import study
from tests.conftest import FakeLLM

BRIEF = """## Core idea
Natural gradient...

## Self-test

1. **Invariance:** Why is the natural gradient invariant to
   reparametrisation of the model?
2. Derive the Fisher information of a Bernoulli with parameter $p$.
3) What does K-FAC approximate?

## Checks
Computed something.
"""


@pytest.fixture
def conn(tmp_path):
    return study.connect(tmp_path / "study.sqlite")


def test_questions_are_extracted_until_the_next_section():
    qs = study.questions(BRIEF)
    assert len(qs) == 3
    assert qs[0].endswith("reparametrisation of the model?")            # a question may wrap lines
    assert qs[2] == "What does K-FAC approximate?"
    assert study.questions("## Core idea\nno self-test here") == []


def test_add_brief_is_idempotent(conn):
    assert study.add_brief(conn, "t", "natural gradient", BRIEF) == 3
    assert study.add_brief(conn, "t", "natural gradient", BRIEF) == 0
    assert study.stats(conn)["due"] == 3


def test_sync_reads_every_brief_in_a_conversation(conn, saver_graph):
    _saver, graph = saver_graph
    msgs = [HumanMessage("q1"), AIMessage(BRIEF), HumanMessage("q2"), AIMessage("follow-up answer, no quiz")]
    graph.invoke({"messages": msgs}, {"configurable": {"thread_id": "A"}})
    assert study.sync(conn, graph, ["A"]) == 3
    study.forget_thread(conn, "A")
    assert study.stats(conn)["total"] == 0


def test_sm2_schedule():
    card = {"ease": 2.5, "reps": 0, "interval": 0, "lapses": 0}
    now = 1_000_000.0
    good = study.schedule(card, "good", now)
    assert good["interval"] == 1 and good["due"] == now + study.DAY
    good2 = study.schedule(good, "good", now)
    assert good2["interval"] == 6
    good3 = study.schedule(good2, "good", now)
    assert good3["interval"] == pytest.approx(6 * good2["ease"], rel=0.01)
    again = study.schedule(good3, "again", now)
    assert again["reps"] == 0 and again["lapses"] == 1 and again["due"] == now + study.AGAIN_SECS
    assert again["ease"] < good3["ease"] and again["ease"] >= 1.3
    easy = study.schedule(card, "easy", now)
    assert easy["interval"] == 3 and easy["ease"] > 2.5


def test_grade_moves_the_card_out(conn):
    study.add_brief(conn, "t", "topic", BRIEF)
    card = study.due(conn)[0]
    study.grade(conn, card["id"], "easy")
    assert len(study.due(conn)) == 2
    study.suspend(conn, study.due(conn)[0]["id"])
    assert len(study.due(conn)) == 1


def test_model_answer_is_written_once_from_the_brief(conn):
    study.add_brief(conn, "t", "topic", BRIEF)
    card = study.due(conn)[0]
    llm = FakeLLM(AIMessage("Because the Fisher metric is a tensor."))
    assert study.model_answer(conn, card, llm) == "Because the Fisher metric is a tensor."
    assert "Natural gradient" in llm.calls[0][1].content                 # the brief was the context
    again = study.due(conn)[0]
    assert study.model_answer(conn, again, llm) == "Because the Fisher metric is a tensor."
    assert len(llm.calls) == 1


def test_check_answer(conn, monkeypatch):
    from ml_researcher import llm as llm_module
    study.add_brief(conn, "t", "topic", BRIEF)
    card = study.due(conn)[0]
    card["answer"] = "reference"
    verdict = study.Check(verdict="partly correct", feedback="Missing the metric.", suggested_grade="hard")
    monkeypatch.setattr(llm_module, "structured", lambda m, s: m)
    assert study.check_answer(conn, card, "my try", FakeLLM(verdict))["suggested_grade"] == "hard"
