"""The assistant knows it is Residual, who made it, and which agents and pages the app has."""
from langchain_core.messages import AIMessage, HumanMessage

from ml_researcher import graph as g
from ml_researcher.agents import AGENTS


def _fresh_about(monkeypatch, developer=None):
    monkeypatch.setattr(g, "_ABOUT", None)
    if developer is not None:
        monkeypatch.setattr(g, "RESIDUAL_DEVELOPER", developer)
    return g.about_residual()


def test_about_names_residual_developer_gemini_and_every_agent(monkeypatch):
    about = _fresh_about(monkeypatch)
    assert "you are Residual" in about
    assert f"developed by {g.RESIDUAL_DEVELOPER}" in about
    assert "Gemini" in about and "never introduce yourself as Gemini" in about
    for page in ("Researcher", "Agents page", "Nightly Lab", "Review page", "Dashboard page"):
        assert page in about
    for spec in AGENTS.values():                         # read from the code, so a new agent shows up by itself
        assert f"{spec.icon} {spec.name}: {spec.description}" in about
    assert "{" not in about and "}" not in about         # every placeholder filled


def test_developer_name_comes_from_config(monkeypatch):
    about = _fresh_about(monkeypatch, developer="Ada")
    assert "developed by Ada" in about and "claim that Ada trained" in about


def test_answer_sends_about_in_the_system_prompt(monkeypatch):
    _fresh_about(monkeypatch)
    seen = {}

    def fake_invoke(llm, system, prefix, tail, key, ttl):
        seen["system"] = system
        return AIMessage(content="I'm Residual.")

    monkeypatch.setattr(g.cache, "invoke", fake_invoke)
    out = g.answer({"messages": [HumanMessage("who are you?")]})
    assert text_of_reply(out) == "I'm Residual."
    assert seen["system"].startswith(g.ANSWER_PROMPT)
    assert g.about_residual() in seen["system"]

    out = g.answer({"messages": [HumanMessage("/memory what do you know")], "memory_context": "MEMORY: likes JAX"})
    assert g.about_residual() in seen["system"] and seen["system"].endswith("MEMORY: likes JAX")


def text_of_reply(out: dict) -> str:
    return out["messages"][-1].content
