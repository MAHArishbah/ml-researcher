"""Graph pieces that need no model: export route, image blocks for the reply model, runner with a fake graph."""
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage

from ml_researcher import graph as g
from ml_researcher import runner
from tests.conftest import FakeLLM


def test_export_route_is_wired():
    nodes = g.build_graph().get_graph().nodes
    assert "export_help" in nodes
    out = g.export_help({})["messages"][0]
    assert "Copy / PDF" in out.content and "⬇ PDF" in out.content


def _route(monkeypatch, action, topic=""):
    monkeypatch.setattr(g, "FAST_LLM", FakeLLM(g.Route(action=action, topic=topic)))
    monkeypatch.setattr(g, "structured", lambda m, s: m)
    hist = [HumanMessage("explain natural gradient"), AIMessage("brief"), HumanMessage("give me a pdf")]
    return g.router({"messages": hist, "topic": "natural gradient", "brief": "brief"})


def test_export_keeps_the_topic(monkeypatch):
    r = _route(monkeypatch, "export")
    assert r["route"] == "export" and r["topic"] == "natural gradient"


def test_research_sets_a_new_topic(monkeypatch):
    r = _route(monkeypatch, "research", "Fisher information")
    assert r["route"] == "research" and r["topic"] == "Fisher information"


def test_router_failure_falls_back_to_answer_after_a_brief(monkeypatch):
    monkeypatch.setattr(g, "_notice", lambda m: None)                # no stream writer outside a graph run
    monkeypatch.setattr(g, "structured", lambda m, s: m)
    monkeypatch.setattr(g, "FAST_LLM", FakeLLM(RuntimeError("Google busy")))
    hist = [HumanMessage("x"), AIMessage("brief"), HumanMessage("and then?")]
    r = g.router({"messages": hist, "topic": "t", "brief": "brief"})
    assert r["route"] == "answer"


def test_image_blocks_only_for_this_turn(tmp_path):
    img = tmp_path / "a.jpg"
    img.write_bytes(b"\xff\xd8 fake jpeg")
    q = HumanMessage("explain", additional_kwargs={"images": [str(img), str(tmp_path / "gone.jpg")]})
    blocks = g._image_blocks({"messages": [q]})
    assert len(blocks) == 1 and blocks[0]["mime_type"] == "image/jpeg"     # the missing file is skipped
    msg = g._with_images(q, blocks)
    assert [b["type"] for b in msg.content] == ["text", "text", "image"]
    assert g._image_blocks({"messages": [q, AIMessage("a"), HumanMessage("next")]}) == []   # a later turn
    assert g._with_images(HumanMessage("x"), []).content == "x"


class FakeGraph:
    def __init__(self, route="answer"):
        self.sent, self.route = None, route

    def stream(self, inp, cfg, stream_mode):
        self.sent = inp["messages"][0]
        return iter([])

    def get_state(self, cfg):
        return SimpleNamespace(values={"messages": [self.sent, AIMessage("reply")], "route": self.route})


def test_runner_appends_image_transcripts(monkeypatch):
    import ml_researcher.vision as v
    monkeypatch.setattr(v, "describe_image", lambda p: f"transcript of {p}")
    monkeypatch.setattr(runner, "MEMORY_AUTO", False)
    fg, steps = FakeGraph(), []
    assert runner.run_turn(fg, "t", "explain", on_step=lambda n, s: steps.append(n), images=["a.jpg"]) == "reply"
    assert steps == ["vision"]
    assert fg.sent.content == "explain\n\n<attached_image n=1>\ntranscript of a.jpg\n</attached_image>"
    assert fg.sent.additional_kwargs == {"images": ["a.jpg"], "typed": "explain"}
    runner.run_turn(fg, "t", "plain")
    assert fg.sent.additional_kwargs == {}


def test_runner_skips_memory_on_export(monkeypatch):
    started = []
    monkeypatch.setattr(runner, "MEMORY_AUTO", True)
    monkeypatch.setattr(runner.threading, "Thread", lambda **kw: SimpleNamespace(start=lambda: started.append(1)))
    runner.run_turn(FakeGraph(route="export"), "t", "give me a pdf")
    assert started == []
    runner.run_turn(FakeGraph(route="answer"), "t", "explain more")
    assert started == [1]


def test_sources_found():
    res = {"allowed_urls": ["https://arxiv.org/abs/1", "https://arxiv.org/abs/1"],
           "source_hits": [{"name": "n.pdf"}, {"name": "n.pdf"}, {"name": "t.py", "rel_path": "p/t.py", "symbol": "fit"}]}
    assert runner.sources_found(res) == {"links": ["https://arxiv.org/abs/1"], "files": ["n.pdf", "p/t.py :: fit"]}
    assert runner.sources_found({"arxiv_findings": "text"}) == {}
