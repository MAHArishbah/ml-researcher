"""The MCP server: read-only searches over stdin/stdout, no Cohere, no open port, a worker that comes and goes."""
import json
import os
import subprocess
import sys

import pytest

from ml_researcher import mcp_server, rerank, store_chroma, tools
from ml_researcher.mcp_server import ROOT, Worker

ECHO = """
import json, os, sys
for line in sys.stdin:
    r = json.loads(line)
    if r["tool"] == "crash": os._exit(1)
    print(json.dumps({"id": r["id"], "result": {"pid": os.getpid(), "args": r["args"]}}), flush=True)
    if r["tool"] == "last": os._exit(0)
"""


@pytest.fixture
def echo():
    w = Worker([sys.executable, "-c", ECHO])
    yield w
    if w._proc:
        w._proc.kill()


def test_search_never_reranks_and_keeps_only_useful_fields(monkeypatch):
    monkeypatch.setattr(store_chroma, "RERANK", True)
    monkeypatch.setattr(rerank, "rerank", lambda *a: pytest.fail("Cohere was called"))
    seen = []

    def search(query, top_k, file_type):
        seen.append(store_chroma.RERANK)
        return {"status": "ok", "hits": [{"id": "x:1", "name": "a.md", "path": "/n/a.md", "chunk": 1,
                                         "keyword_hit": True, "text": 'api_key = "abcd1234efgh5678" ' + "x" * 50_000}]}
    monkeypatch.setattr(tools, "search_local_notes", search)
    out = mcp_server.run_search("search_notes", {"query": "q", "top_k": 5, "file_type": ""})
    assert seen == [False]
    hit = out["hits"][0]
    assert set(hit) == {"name", "path", "chunk", "text"}
    assert "abcd1234" not in hit["text"] and hit["text"].endswith(mcp_server.CUT)
    assert len(hit["text"]) <= mcp_server.MAX_TEXT + len(mcp_server.CUT)


def test_an_error_message_never_carries_a_key(monkeypatch):
    def fail(**kw):
        raise RuntimeError("refused: AIza" + "b" * 35)
    monkeypatch.setattr(tools, "find_in_my_code", fail)
    out = mcp_server.run_search("find_in_code", {"text": "x"})
    assert out["status"] == "error" and "AIza" not in out["message"]


def test_worker_is_kept_between_calls_and_replaced_when_it_ends(echo):
    first = echo.call("a", {"q": "é"})
    assert first["args"] == {"q": "é"} and echo.call("last", {})["pid"] == first["pid"]
    assert echo.call("a", {})["pid"] != first["pid"]


def test_a_crashing_search_is_reported_not_repeated_forever(echo):
    assert echo.call("crash", {})["status"] == "error"
    assert "pid" in echo.call("a", {})


def test_a_slow_search_answers_before_the_app_gives_up(monkeypatch):
    monkeypatch.setattr(mcp_server, "WAIT_S", 0.3)
    w = Worker([sys.executable, "-c", "import sys; sys.stdin.read()"])
    assert "Try again" in w.call("a", {})["message"]
    slow = w._proc
    monkeypatch.setattr(mcp_server, "STUCK_S", 0)
    w.call("a", {})
    assert slow.wait(timeout=10) != 0 and w._proc is not slow            # a stuck worker is replaced
    w._proc.kill()


def test_a_real_app_can_list_and_use_the_tools(tmp_path):
    """The whole path: MCP handshake, server process, worker process, a file on disk. No model is needed for it."""
    pytest.importorskip("mcp")
    code = tmp_path / "code"
    code.mkdir()
    (code / "rope.py").write_text("def apply_rope(x):\n    return x\n")
    env = {**os.environ, "HOME": str(tmp_path), "CODE_DIRS": str(code), "CHROMA_DIR": str(tmp_path / "chroma"),
           "PYTHONPATH": str(ROOT), "COHERE_API_KEY": ""}
    p = subprocess.Popen([sys.executable, "-m", "ml_researcher.mcp_server"], cwd=ROOT, env=env, text=True,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def ask(n, method, params):
        p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": n, "method": method, "params": params}) + "\n")
        p.stdin.flush()
        return json.loads(p.stdout.readline())["result"]
    try:
        ask(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                              "clientInfo": {"name": "test", "version": "1"}})
        p.stdin.write('{"jsonrpc": "2.0", "method": "notifications/initialized"}\n')
        listed = ask(2, "tools/list", {})["tools"]
        assert {t["name"] for t in listed} == {"search_notes", "search_code", "find_in_code"}
        assert all(t["annotations"]["readOnlyHint"] for t in listed)
        reply = ask(3, "tools/call", {"name": "find_in_code", "arguments": {"text": "apply_rope"}})
        found = json.loads(reply["content"][0]["text"])
        assert found["total_matches"] == 1 and found["hits"][0]["symbol"] == "apply_rope"
    finally:
        p.stdin.close()                                                  # how an app ends its servers
        assert p.wait(timeout=30) == 0
