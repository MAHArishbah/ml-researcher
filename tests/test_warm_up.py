"""Background loading while the planner thinks must never break or block a turn."""
from ml_researcher import tools


def test_warm_search_never_raises(monkeypatch):
    calls = []

    class Broken:
        @staticmethod
        def warm():
            calls.append("broken")
            raise RuntimeError("database is locked")

    class Fine:
        @staticmethod
        def warm():
            calls.append("fine")
    monkeypatch.setattr(tools, "vectordb", Broken)
    monkeypatch.setattr(tools, "codeindex", Fine)
    tools.warm_search()
    assert calls == ["broken", "fine"]
    monkeypatch.setattr(tools, "vectordb", object())                   # RAG Engine: nothing to warm
    tools.warm_search()
