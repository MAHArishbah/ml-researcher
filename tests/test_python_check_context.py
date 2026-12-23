"""What a Python check gets to read: the topic, the follow-ups and a fair share of every report."""
from types import SimpleNamespace

from langchain_core.messages import HumanMessage

from ml_researcher import graph as g

REPORTS = {"arxiv_findings": "PAPERFACT", "local_findings": "NOTEFACT", "code_findings": "CODEFACT",
           "github_findings": "REPOFACT", "youtube_findings": "VIDEOFACT"}


def _state(**extra) -> dict:
    reports = {key: f"{word} " + "x" * (6000 - len(word) - 1) for key, word in REPORTS.items()}
    return {"messages": [HumanMessage("explain score matching")], "topic": "denoising score matching", **reports,
            "pending": [{"source": "python", "query": "check sigma", "reason": "r", "key": "k", "round": 2}], **extra}


def _sent_to_sandbox(monkeypatch, state: dict) -> str:
    """Run the check the way the graph does (after_review -> followup) and return the text the sandbox got."""
    sent = []

    def run(system, text):
        sent.append(text)
        return SimpleNamespace(code="print(1)", output="1", prose="Result: 1")
    monkeypatch.setattr(g, "SANDBOX", SimpleNamespace(run=run))
    [send] = g.after_review(state)
    g.followup(send.arg)
    return sent[0].split("Context:\n", 1)[1]


def _entry(query: str, text: str, rnd: int = 1) -> dict:
    return {"source": "notes", "query": query, "reason": "gap", "key": query, "round": rnd, "text": text,
            "result_keys": [query]}


def test_python_check_sees_the_followup_and_part_of_every_report(monkeypatch):
    context = _sent_to_sandbox(monkeypatch, _state(followups=[_entry("sigma schedule", "SIGMA_IS_0.37")]))
    assert "SIGMA_IS_0.37" in context and "denoising score matching" in context
    assert all(word in context for word in REPORTS.values())
    assert len(context) <= g.MAX_PYTHON_CONTEXT


def test_python_check_context_order_and_closed_tags(monkeypatch):
    state = _state(followups=[_entry("older", "OLDER " + "y" * 9000), _entry("newer", "NEWER " + "z" * 9000, 2)],
                   web_findings="WEBFACT " + "w" * 9000, page_findings="ARTICLEFACT " + "a" * 9000)
    context = _sent_to_sandbox(monkeypatch, state)
    order = [context.index(word) for word in ("denoising score matching", "NEWER", "OLDER", *REPORTS.values())]
    assert order == sorted(order)                                    # topic, follow-ups newest first, then reports
    assert "WEBFACT" in context and "ARTICLEFACT" in context
    assert context.count("<findings>") == context.count("</findings>") == 9     # cut text still marked as data
    assert len(context) <= g.MAX_PYTHON_CONTEXT


def test_reviewer_and_synthesizer_prefix_is_not_trimmed():
    state = _state(followups=[_entry("sigma schedule", "SIGMA_IS_0.37")])
    assert all(state[key] in g._first_pass(state) for key in REPORTS)
    assert g._findings(state).startswith(g._first_pass(state))
