"""Oversized tool results: shortened as valid JSON with a notice, and the evals score that same text."""
import copy
import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from ml_researcher import evaluate, realistic
from ml_researcher import graph as g
from tests.test_review_fixes import _scripted_llm

LATEX = 'Let $\\nabla \\log p$ be "the score".\n'              # escapes grow in JSON, so text length != JSON length


def _hits(n: int = 5, chars: int = 6000, tail: str = "") -> list:
    return [{"id": f"f{i}:0", "name": f"n{i}.pdf", "path": f"/notes/n{i}.pdf", "chunk": 0,
             "text": (f"START{i} " + LATEX * (chars // len(LATEX))) + tail} for i in range(n)]


def _run(monkeypatch, results: list) -> dict:
    """The researcher loop over a stub notes search that returns `results` one by one."""
    left = list(results)

    def search_local_notes(query: str) -> dict:
        """Search."""
        return left.pop(0)
    agent = g.make_researcher(search_local_notes, "notes", "report")
    monkeypatch.setattr(g, "RESEARCH_LLM", _scripted_llm(
        [("search_local_notes", {"query": f"q{i}"}) for i in range(len(results))]))
    return agent.invoke({"messages": [HumanMessage("t")], "task": "t", "attempts": [], "repeats": 0, "stop": False})


def _tool_json(message) -> str:
    return message.content.split("\n", 1)[1].rsplit("\n", 1)[0]          # without the <tool_result> wrapper


def test_oversized_hits_stay_valid_json_with_every_hit():
    result = {"status": "ok", "hits": [*_hits(4), {"name": "s.md", "path": "/notes/s.md", "text": "short one"}]}
    before = copy.deepcopy(result)
    shown, text = g.shown_result(result)
    assert result == before                                             # the caller's dict is untouched
    assert len(text) <= g.MAX_TOOL_TEXT and json.loads(text) == shown
    assert [h["path"] for h in shown["hits"]] == [h["path"] for h in result["hits"]]
    assert shown["hits"][-1] == result["hits"][-1]                      # only the longest texts are cut
    assert all(h["text"].startswith(f"START{i}") and "narrower query" in h["notice"]
               for i, h in enumerate(shown["hits"][:4]))
    assert len(text) > 0.95 * g.MAX_TOOL_TEXT                           # and no more than needed


def test_small_results_are_unchanged():
    result = {"status": "ok", "hits": _hits(2, 500)}
    shown, text = g.shown_result(result)
    assert shown == result and text == json.dumps(result, ensure_ascii=False)


def test_results_without_hits_get_a_visible_notice():
    result = {"status": "ok", "sections": [{"text": "x" * 50_000}]}
    shown, text = g.shown_result(result)
    assert shown is result and len(text) == g.MAX_TOOL_TEXT and "cut at the size limit" in text[-200:]


def test_researcher_uses_full_result_for_guards_and_shortened_one_for_sources(monkeypatch):
    first = {"status": "ok", "hits": _hits()}
    second = {"status": "ok", "hits": _hits(tail="a different ending")}       # differs only in the part cut off
    second["hits"][4]["url"] = "https://arxiv.org/abs/2210.02747"
    out = _run(monkeypatch, [first, second])
    assert out["repeats"] == 0 and out["attempts"][0]["result"] == g.digest(first)
    assert out["attempts"][1]["urls"] == ["https://arxiv.org/abs/2210.02747"]
    messages = [m for m in out["messages"] if m.type == "tool"]
    for attempt, message in zip(out["attempts"], messages, strict=True):
        seen = json.loads(attempt["text"])["hits"]
        assert json.loads(_tool_json(message))["hits"] == seen and len(seen) == 5
        assert [h["text"] for h in attempt["hits"]] == [h["text"][:g.SOURCE_HIT_CHARS] for h in seen]


def test_generation_eval_answers_from_what_the_notes_tool_shows(monkeypatch):
    hits, asked = _hits(), []
    monkeypatch.setattr(evaluate.store_chroma, "search", lambda *a, **k: hits)
    monkeypatch.setattr(evaluate, "_answerer", lambda: SimpleNamespace(
        invoke=lambda messages: asked.append(messages[1].content) or AIMessage("a")))
    out = evaluate._answer({"question": "q"}, 5)
    shown = [h["text"] for h in g.shown_result({"status": "ok", "hits": hits})[0]["hits"]]
    assert out["contexts"] == shown and shown != [h["text"] for h in hits]
    assert all(text in asked[0] for text in shown) and hits[0]["text"] not in asked[0]


def test_realistic_eval_scores_the_widened_passages_as_shown(monkeypatch, tmp_path):
    quote = "the marginal vector field is a posterior average"
    row = {"qid": "r1", "source": "user", "query": "q", "covered": True, "labels": [{"grade": 2, "quote": quote}]}
    saved = []
    monkeypatch.setattr(realistic, "_load", lambda path: [copy.deepcopy(row)])
    monkeypatch.setattr(realistic, "_use_index", lambda name: None)
    monkeypatch.setattr(realistic, "_search", lambda *a, **k: _hits(tail=quote))
    monkeypatch.setattr(realistic, "_run_dir", lambda kind: tmp_path)
    monkeypatch.setattr(realistic, "_save", lambda run, rows, summary, cfg: saved.append(rows[0]))
    monkeypatch.setattr(realistic.ratelimit, "batch_mode", lambda: None)
    for neighbors in (2, 0):
        realistic.evaluate(SimpleNamespace(index="main", modes="vector", neighbors=neighbors))
    assert [r["hit@1"] for r in saved] == [0.0, 1.0]     # widened: the quote was cut off; plain chunks: scored whole


@pytest.mark.parametrize("kind", ["http", "connection"])
def test_failed_youtube_search_never_shows_the_key(monkeypatch, caplog, kind):
    from googleapiclient import discovery, errors

    from ml_researcher import graph, tools
    key = "fake-youtube-key-123"
    url = f"https://youtube.googleapis.com/youtube/v3/search?q=x&key={key}&alt=json"

    def build(*a, **k):
        if kind == "connection":
            raise ConnectionError(f"no route to {url}")
        resp = SimpleNamespace(status=403, reason="Forbidden")
        raise errors.HttpError(resp, b'{"error": {"message": "quota exceeded"}}', uri=url)
    monkeypatch.setattr(discovery, "build", build)
    monkeypatch.setattr(tools, "YOUTUBE_API_KEY", key)
    result = tools.youtube_search("x")
    assert result["status"] == "error" and key not in result["message"]
    assert ("quota exceeded" if kind == "http" else "no route") in result["message"]

    # second layer: the log line drops a key from any tool's error
    with caplog.at_level("INFO"):
        graph._log_tool("youtube_search", {"query": "x"}, {"status": "error", "message": f"failed: {url}"})
    assert key not in str(caplog.records[-1].json_fields) and "failed" in caplog.records[-1].json_fields["error"]
