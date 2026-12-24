"""Shared Google sign-in credentials: one lock, bounded timeout + retries, no leaked secrets."""
import datetime
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import google.auth
import pytest
from google.auth.credentials import Credentials
from google.auth.exceptions import TransportError

from ml_researcher import embeddings, llm

ROOT = Path(__file__).resolve().parent.parent

# Subprocess harness: local stand-in server on 127.0.0.1 only (blocks any non-local socket).
_STANDIN = r'''
import datetime, json, os, socket, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_real_connect = socket.socket.connect
def _only_local(sock, addr):
    if isinstance(addr, tuple) and addr[0] not in ("127.0.0.1", "::1", "localhost"):
        raise OSError(f"blocked non-local connect: {addr[0]}")
    return _real_connect(sock, addr)
socket.socket.connect = _only_local

mode = sys.argv[1]
timeout_s = float(sys.argv[2])
lock = threading.Lock()
counts = {"token": 0, "model": 0, "embed": 0}
seen_auth = []
block_hang = threading.Event()

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *args):
        pass
    def do_POST(self):
        length = int(self.headers.get("content-length") or 0)
        if length:
            self.rfile.read(length)
        if "/token" in self.path:
            with lock:
                counts["token"] += 1
                i = counts["token"]
            hang = (
                (mode in ("hang_once", "five_researchers_hang_once") and i == 1)
                or mode == "hang_always"
            )
            if hang:
                block_hang.wait(timeout_s + 2.0)
                return
            body = {"access_token": f"tok-secret-{i}", "expires_in": 3600, "token_type": "Bearer"}
        elif "predict" in self.path or "embed" in self.path:
            with lock:
                counts["embed"] += 1
                seen_auth.append(self.headers.get("Authorization", ""))
            body = {"predictions": [{"embeddings": {"values": [1.0, 0.0]}}]}
        else:
            with lock:
                counts["model"] += 1
                seen_auth.append(self.headers.get("Authorization", ""))
            body = {
                "candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
            }
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
srv.daemon_threads = True
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_port}"
os.environ.update(
    GOOGLE_VERTEX_BASE_URL=base,
    GOOGLE_CLOUD_PROJECT="fake-project",
    GCP_PROJECT="fake-project",
    LOG_TO_GCP="false",
)

import google.auth
import google.oauth2.credentials as oauth_creds
google.auth.default = lambda *a, **k: (
    oauth_creds.Credentials(
        None,
        refresh_token="refresh-secret-xyz",
        token_uri=f"{base}/token",
        client_id="client-id",
        client_secret="client-secret-xyz",
        scopes=k.get("scopes"),
    ),
    "fake-project",
)

from ml_researcher import graph, llm
llm.AUTH_TIMEOUT = timeout_s
llm.AUTH_RETRIES = 3

t0 = time.monotonic()
out = {"mode": mode}
try:
    if mode == "hang_once":
        reply = llm.FAST_LLM.invoke("hi")
        out["reply"] = llm.text_of(reply)
    elif mode == "hang_always":
        try:
            llm.FAST_LLM.invoke("hi")
            out["error"] = None
        except Exception as e:
            out["error_type"] = type(e).__name__
            out["error"] = str(e)
    elif mode == "expire_during_chat":
        r1 = llm.FAST_LLM.invoke("turn 1")
        creds = llm.google_credentials()
        creds.expiry = datetime.datetime(2000, 1, 1)
        r2 = llm.MAIN_LLM.invoke("turn 2")
        out["replies"] = [llm.text_of(r1), llm.text_of(r2)]
    elif mode in ("five_researchers", "five_researchers_hang_once"):
        results = {}
        def run(k):
            text, *_ = graph.run_researcher(graph.SOURCES[k][0], "topic", "query")
            results[k] = text
        threads = [threading.Thread(target=run, args=(k,)) for k in ("notes", "code", "github", "youtube", "arxiv")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        out["results"] = results
finally:
    block_hang.set()
    out["elapsed"] = round(time.monotonic() - t0, 3)
    out["counts"] = counts
    out["seen_auth"] = seen_auth
    srv.shutdown()
print(json.dumps(out))
'''


def _run_standin(mode: str, tmp_path: Path, timeout_s: float = 0.4) -> dict:
    done = subprocess.run(
        [sys.executable, "-c", _STANDIN, mode, str(timeout_s)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "LOG_DIR": str(tmp_path), "LOG_TO_GCP": "false"},
    )
    assert done.returncode == 0, done.stdout[-1000:] + "\n" + done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_all_google_clients_share_one_credentials_object_and_anthropic_is_unchanged(monkeypatch):
    monkeypatch.setattr(llm, "PROJECT", "fake-project", raising=False)
    monkeypatch.setattr(llm, "require_gcp_project", lambda: "fake-project")
    monkeypatch.setattr(embeddings, "require_gcp_project", lambda: "fake-project")
    monkeypatch.setattr(llm, "_creds", None)
    monkeypatch.setattr(embeddings, "_client", None)

    kw_google = llm._provider_kwargs("google_genai", "low")
    kw_anthropic = llm._provider_kwargs("anthropic", "low")
    assert "credentials" not in kw_anthropic
    shared = kw_google["credentials"]
    assert shared is llm.google_credentials()
    assert llm.genai_client()._api_client._credentials is shared
    assert embeddings.client()._api_client._credentials is shared
    assert llm.AUTH_TIMEOUT == 10.0 and llm.AUTH_RETRIES == 3


@pytest.mark.parametrize("answer", ["ok", "connection lost"])
def test_a_token_is_never_seen_with_another_ones_expiry(answer, monkeypatch):
    """While a refresh is half done, readers get the old pair, and get it at once."""
    past, future = (datetime.datetime(year, 1, 1) for year in (2020, 2099))
    half_done, go_on = threading.Event(), threading.Event()

    class Slow(Credentials):
        def refresh(self, request):
            self.token = "new"
            half_done.set()
            assert go_on.wait(20)
            if answer != "ok":
                raise TransportError(answer)
            self.expiry = future
    loaded = Slow()
    loaded.token, loaded.expiry = "old", past
    monkeypatch.setattr(google.auth, "default", lambda scopes: (loaded, "project"))
    creds = llm._make_shared_credentials()

    def seen():
        creds.apply(headers := {})
        return creds.token, creds.expiry, creds.valid, creds.expired, headers["authorization"]
    old = ("old", past, False, True, "Bearer old")
    with ThreadPoolExecutor(2) as ex:
        refreshing = ex.submit(creds.refresh)
        try:
            assert half_done.wait(20)
            assert ex.submit(seen).result(timeout=5) == old         # a reader that waits for the lock would time out
        finally:
            go_on.set()
        if answer == "ok":
            refreshing.result(20)
            assert seen() == ("new", future, True, False, "Bearer new")
        else:
            with pytest.raises(TransportError, match="3 tries"):
                refreshing.result(20)
            assert seen() == old


def test_token_request_unanswered_once_then_works(tmp_path):
    res = _run_standin("hang_once", tmp_path, timeout_s=0.5)
    assert res["reply"] == "ok"
    assert res["counts"]["token"] == 2
    assert res["counts"]["model"] == 1
    assert 0.45 <= res["elapsed"] < 3.0
    assert res["seen_auth"] == ["Bearer tok-secret-2"]


def test_token_request_unanswered_every_time_fails_after_three_tries_without_leaking_secrets(tmp_path):
    res = _run_standin("hang_always", tmp_path, timeout_s=0.35)
    assert res["counts"]["token"] == 3
    assert res["counts"]["model"] == 0
    assert res["error_type"] == "TransportError"
    assert "3 tries" in res["error"] and "sign-in" in res["error"].lower()
    for secret in ("refresh-secret-xyz", "client-secret-xyz", "tok-secret"):
        assert secret not in res["error"]
    assert 0.9 <= res["elapsed"] < 4.0


def test_token_expiring_during_chat_refreshes_cleanly(tmp_path):
    res = _run_standin("expire_during_chat", tmp_path, timeout_s=0.5)
    assert res["replies"] == ["ok", "ok"]
    assert res["counts"]["token"] == 2
    assert res["counts"]["model"] == 2
    assert res["seen_auth"] == ["Bearer tok-secret-1", "Bearer tok-secret-2"]


def test_five_researchers_starting_together_share_one_sign_in_and_survive_one_hang(tmp_path):
    clean = _run_standin("five_researchers", tmp_path, timeout_s=0.5)
    assert clean["counts"]["token"] == 1
    assert clean["counts"]["model"] == 5
    assert all(v == "ok" for v in clean["results"].values())

    hang = _run_standin("five_researchers_hang_once", tmp_path, timeout_s=0.5)
    assert hang["counts"]["token"] == 2
    assert hang["counts"]["model"] == 5
    assert all(v == "ok" for v in hang["results"].values())
    assert 0.45 <= hang["elapsed"] < 3.5


def test_load_libraries_signs_in_early_without_delaying_page_and_recovers_after_offline_launch(tmp_path):
    """Background warm-up fetches the Google token once; if offline at launch, it still finishes and works once back."""
    code = r'''
import ast, contextlib, json, os, socket, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

_real_connect = socket.socket.connect
def _only_local(sock, addr):
    if isinstance(addr, tuple) and addr[0] not in ("127.0.0.1", "::1", "localhost"):
        raise OSError("blocked")
    return _real_connect(sock, addr)
socket.socket.connect = _only_local

offline = True
counts = {"token": 0, "model": 0}
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_POST(self):
        self.rfile.read(int(self.headers.get("content-length") or 0))
        if "/token" in self.path:
            counts["token"] += 1
            if offline:
                self.close_connection = True
                return
            body = {"access_token": f"tok-{counts['token']}", "expires_in": 3600, "token_type": "Bearer"}
        else:
            counts["model"] += 1
            body = {"candidates": [{"content": {"role": "model", "parts": [{"text": "back online"}]},
                                    "finishReason": "STOP"}],
                    "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2}}
        d = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(d)))
        self.end_headers()
        self.wfile.write(d)

srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
srv.daemon_threads = True
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_port}"
os.environ.update(GOOGLE_VERTEX_BASE_URL=base, GOOGLE_CLOUD_PROJECT="fake", LOG_TO_GCP="false")

import google.auth, google.oauth2.credentials as oc
google.auth.default = lambda *a, **k: (
    oc.Credentials(None, refresh_token="r", token_uri=f"{base}/token", client_id="i", client_secret="s"),
    "fake",
)

from ml_researcher import llm
llm.AUTH_TIMEOUT = 0.25
llm.AUTH_RETRIES = 2

page = Path("app_pages/researcher.py")
fn = next(n for n in ast.parse(page.read_text(encoding="utf-8")).body
          if isinstance(n, ast.FunctionDef) and n.name == "load_libraries")
fn.decorator_list = []

done = threading.Event()
scope = {
    "threading": threading, "contextlib": contextlib, "importlib": __import__("importlib"),
    "remember_loaded_modules": lambda: True,
    "gc": SimpleNamespace(collect=lambda: 0, freeze=lambda: done.set()),
    "llm": llm,
}
exec(compile(ast.Module([fn], []), str(page), "exec"), scope)

# 1) Offline launch: load_libraries returns immediately and completes cleanly without raising
t0 = time.monotonic()
ev = scope["load_libraries"]()
launch_ms = (time.monotonic() - t0) * 1000
ev.set()
assert done.wait(5), "background load did not finish offline"
offline_tokens = counts["token"]

# 2) Connection comes back: first question succeeds
offline = False
r1 = llm.text_of(llm.FAST_LLM.invoke("hello"))

# 3) Fresh online launch: background warm-up fetches the token before the first question
llm._creds = None
llm.FAST_LLM._real = llm.MAIN_LLM._real = llm.RESEARCH_LLM._real = None
counts["token"] = counts["model"] = 0
done.clear()
ev2 = scope["load_libraries"]()
ev2.set()
assert done.wait(5), "background load did not finish online"
tokens_after_warmup = counts["token"]
r2 = llm.text_of(llm.FAST_LLM.invoke("hello again"))
tokens_after_question = counts["token"]
srv.shutdown()
print(json.dumps({
    "launch_ms": round(launch_ms, 1),
    "offline_tokens": offline_tokens,
    "r1": r1,
    "tokens_after_warmup": tokens_after_warmup,
    "tokens_after_question": tokens_after_question,
    "r2": r2,
}))
'''
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "LOG_DIR": str(tmp_path), "LOG_TO_GCP": "false"},
    )
    assert done.returncode == 0, done.stdout[-1000:] + "\n" + done.stderr[-2000:]
    res = json.loads(done.stdout.strip().splitlines()[-1])
    assert res["launch_ms"] < 200
    assert res["offline_tokens"] == 2
    assert res["r1"] == "back online"
    assert res["tokens_after_warmup"] == 1
    assert res["tokens_after_question"] == 1       # first question reused the pre-fetched token
    assert res["r2"] == "back online"

