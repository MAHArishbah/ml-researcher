"""A second research turn knows what the previous brief covered: headings and links, never its text."""
from langchain_core.messages import AIMessage, HumanMessage

from ml_researcher import audit
from ml_researcher import graph as g
from tests.conftest import FakeLLM

PAPER, REPO = "https://arxiv.org/abs/2210.02747", "https://github.com/facebookresearch/flow_matching"
BRIEF = f"""## Core idea
SECRETBODY flow matching regresses a vector field.
### Derive the conditional path
```python
## not a heading, see https://example.com/in-code
```
## Papers
- [Flow Matching]({PAPER}) and {REPO}.
"""
PLAN = g.SearchPlan(arxiv="a", local="l", github="g", youtube="y", code="c")


def _state(**extra) -> dict:
    return {"messages": [HumanMessage("now rectified flow")], "topic": "rectified flow", "arxiv_findings": "A",
            "local_findings": "L", "code_findings": "C", "github_findings": "G", "youtube_findings": "Y",
            "search_plan": PLAN.model_dump(), **extra}


def _planner_input(monkeypatch, state: dict) -> str:
    llm = FakeLLM(PLAN)
    monkeypatch.setattr(g, "FAST_LLM", llm)
    monkeypatch.setattr(g, "structured", lambda m, s: m)
    g.planner(state)
    return llm.calls[0][1].content


def test_prompts_are_unchanged_without_an_earlier_brief(monkeypatch):
    parts = (("PAPERS", "A"), ("MY NOTES", "L"), ("MY CODE", "C"), ("GITHUB REPOS", "G"), ("VIDEOS", "Y"))
    findings = "\n\n".join(f"{label}:\n<findings>\n{text}\n</findings>" for label, text in parts)
    for state in (_state(), _state(brief="")):
        assert g._first_pass(state) == ("TOPIC: rectified flow\n\nUSER'S REQUEST (answer every part of it):\n"
                                        f"now rectified flow\n\n{findings}")
        assert _planner_input(monkeypatch, state) == ("Topic: rectified flow\nUser's request:\nnow rectified flow")


def test_planner_reviewer_and_synthesizer_see_headings_and_links_only(monkeypatch):
    state, sent = _state(brief=BRIEF), []

    def invoke(llm, system, prefix, tail, key, ttl, schema=None):
        sent.append((prefix[0].content, key))
        return g.Review(done=True, reason="ok") if schema else AIMessage(f"new brief {PAPER} https://evil.example/x")
    monkeypatch.setattr(g.cache, "invoke", invoke)
    monkeypatch.setattr(g.cache, "drop", lambda key: None)
    g.reviewer(state)
    out = g.synthesizer(state)
    assert sent[0] == sent[1]                                            # still one shared cached prefix
    for text in (sent[0][0], _planner_input(monkeypatch, state)):
        assert "Derive the conditional path" in text and PAPER in text and f"- {REPO}\n" in text
        assert "SECRETBODY" not in text and "not a heading" not in text and "in-code" not in text
        assert "not a source" in " ".join(text.split()) and "If the topic is new, ignore it" in text
    assert PAPER in out["brief"] and "evil.example" not in out["brief"]   # verified last turn: kept; new ones: not


def test_outline_is_bounded_and_never_cuts_a_link():
    brief = "\n".join([*(f"### Heading number {i} {'h' * 40}" for i in range(60)),
                       *(f"[Paper {i}](https://arxiv.org/abs/2401.{i:05d})" for i in range(60))])
    block = g._already_covered({"brief": brief})
    inside = block.split("<already_covered>")[1].split("</already_covered>")[0]
    assert len(block) <= g.COVERED_CHARS and "Heading number 0" in inside
    links = g.find_urls(inside)
    assert len(links) > 5 and all(u in g.find_urls(brief) for u in links)


def test_audit_does_not_use_the_audited_brief_as_evidence():
    state = _state(brief=BRIEF)
    assert PAPER not in audit.findings_of(state) and "ALREADY COVERED" not in audit.findings_of(state)
