"""Shared fixtures. No test may reach the network: an autouse fixture makes every socket connect fail, so a test
that would call Gemini, Cohere or GitHub errors instead of quietly spending quota."""
import atexit
import os
import shutil
import socket
import sqlite3
import tempfile
from pathlib import Path

import pytest

# Cloud Logging talks gRPC through its own C sockets, which the socket patch below can't block: turn it off before
# ml_researcher.config reads .env (load_dotenv never overrides a variable that is already set). Also route file logs
# to a temporary folder so simulated errors in tests never pollute ~/.ml_researcher/logs/agent.jsonl.
os.environ["LOG_TO_GCP"] = "false"
_TEST_LOG_DIR = Path(tempfile.mkdtemp(prefix="ml_researcher_test_logs_"))
os.environ["LOG_DIR"] = str(_TEST_LOG_DIR)
atexit.register(shutil.rmtree, _TEST_LOG_DIR, True)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("tests must not use the network (mock the model call instead)")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    from ml_researcher import logging_config, pdfworker, ratelimit  # in case config was imported before this file
    monkeypatch.setattr(pdfworker, "use", lambda: None)  # a UI test must not switch it on for the tests after it
    monkeypatch.setattr(ratelimit, "SHARED", _TEST_LOG_DIR / "pacer.slot")      # never the running app's pace files
    monkeypatch.setattr(logging_config, "LOG_TO_GCP", False)
    monkeypatch.setattr(logging_config, "LOG_DIR", _TEST_LOG_DIR)
    monkeypatch.setattr(logging_config, "LOG_FILE", _TEST_LOG_DIR / "agent.jsonl")


@pytest.fixture
def uploads(tmp_path, monkeypatch):
    """vision.py, attachments.py and imagegen.py pointed at empty folders under tmp_path
    (never touch real ~/.ml_researcher)."""
    import ml_researcher.attachments as att
    import ml_researcher.imagegen as ig
    import ml_researcher.vision as v
    monkeypatch.setattr(v, "UPLOADS", tmp_path / "uploads")
    monkeypatch.setattr(v, "CACHE", tmp_path / "captions.json")
    monkeypatch.setattr(v, "_cache", {})
    monkeypatch.setattr(att, "DOC_DIR", tmp_path / "tmp_files")
    monkeypatch.setattr(att, "DOC_CACHE", tmp_path / "doc_extracts.json")
    monkeypatch.setattr(att, "_cache", {})
    monkeypatch.setattr(ig, "GENERATED_DIR", tmp_path / "generated")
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
