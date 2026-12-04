"""Shared fixtures. No test may reach the network: an autouse fixture makes every socket connect fail, so a test
that would call Gemini, Cohere or GitHub errors instead of quietly spending quota."""
import socket
import sqlite3

import pytest


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("tests must not use the network (mock the model call instead)")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def uploads(tmp_path, monkeypatch):
    """vision.py pointed at an empty uploads folder and caption cache under tmp_path."""
    import ml_researcher.vision as v
    monkeypatch.setattr(v, "UPLOADS", tmp_path / "uploads")
    monkeypatch.setattr(v, "CACHE", tmp_path / "captions.json")
    monkeypatch.setattr(v, "_cache", {})
    (tmp_path / "uploads").mkdir()
    return v


@pytest.fixture
def saver_graph():
    """An in-memory SqliteSaver and a one-node message graph, enough to store conversations."""
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.graph import END, START, MessagesState, StateGraph
    saver = SqliteSaver(sqlite3.connect(":memory:", check_same_thread=False))
    g = StateGraph(MessagesState)
    g.add_node("n", lambda s: {})
    g.add_edge(START, "n")
    g.add_edge("n", END)
    return saver, g.compile(checkpointer=saver)


class FakeLLM:
    """Stands in for a chat model: .invoke returns `reply` (or raises it if it's an exception) and records
    what it was sent. Works for structured(...) too when reply is the parsed object."""
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def invoke(self, messages, *args, **kwargs):
        self.calls.append(messages)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

    def with_structured_output(self, *args, **kwargs):
        return self
