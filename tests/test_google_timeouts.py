"""A Google connection that never opens: a finished answer doesn't wait for it, and embeddings and caches get past it.
The embeddings client is the real SDK client; only the layer that would send its requests is replaced."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from google.auth.credentials import Credentials
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables.config import var_child_runnable_config

from ml_researcher import cache, embeddings, llm, logging_config
from ml_researcher import graph as g
from tests.conftest import FakeLLM

STATE = {"messages": [HumanMessage("flow matching?")], "topic": "flow matching", "arxiv_findings": "papers"}
PREFIX = [HumanMessage("x" * cache.MIN_CACHE_CHARS)]


class SignedIn(Credentials):
    valid, expired = True, False

    def __init__(self):
        super().__init__()
        self.token = "t"

    def refresh(self, request):
        raise AssertionError("already signed in")


@pytest.fixture
def google(monkeypatch):
    """.sent: the requests that reached the network; .answers: what they get, in order (an exception is raised);
    .paced: how often the shared pacer was asked, from ratelimit.wait() and from a client's own hook alike."""
    fake = SimpleNamespace(sent=[], answers=[], paced=0, slept=[])

    def send(transport, request):
        fake.sent.append(request)
        answer = fake.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(200, content=json.dumps(answer).encode(), request=request)

    def acquire(*args, **kwargs):
        fake.paced += 1
        return True
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    monkeypatch.setattr(llm.PACER, "acquire", acquire)
    monkeypatch.setattr(embeddings.time, "sleep", fake.slept.append)
    monkeypatch.setattr(embeddings, "google_credentials", SignedIn)
    monkeypatch.setattr(embeddings, "require_gcp_project", lambda: "project")
    monkeypatch.setattr(embeddings, "EMBED_MODEL", "gemini-embedding-2")
    monkeypatch.setattr(embeddings, "_client", None)
    monkeypatch.setattr(embeddings, "_query_cache", {})
    monkeypatch.setattr(cache, "_caches", {})
    monkeypatch.setattr(cache, "_failed", {})
    return fake


def _drop_and_wait(key: str) -> None:
    """cache.drop(), then wait for the thread it started."""
    before = set(threading.enumerate())
    cache.drop(key)
    for t in set(threading.enumerate()) - before:
        t.join(20)
        assert not t.is_alive()


@pytest.mark.parametrize("stuck", ["delete", "pacing"])
def test_the_synthesizer_does_not_wait_for_the_cache_delete(stuck, monkeypatch):
    key = cache.key_for("research", g.BRIEF_SYSTEM, [HumanMessage(g._first_pass(STATE))])
    started, let_go, order, daemon = threading.Event(), threading.Event(), [], []

    def step(name):
        def run(**kwargs):
            if name == stuck:
                daemon.append(threading.current_thread().daemon)
                started.set()
                let_go.wait(20)                       # a waiting synthesizer returns only after this
            order.append((name, *kwargs.values()))
        return run
    monkeypatch.setattr(cache, "_caches", {key: ("cachedContents/1", 9e12), "chat:other": ("cachedContents/2", 9e12)})
    monkeypatch.setattr(cache.ratelimit, "wait", step("pacing"))
    monkeypatch.setattr(embeddings, "_client", SimpleNamespace(caches=SimpleNamespace(delete=step("delete"))))
    monkeypatch.setattr(g, "MAIN_LLM", FakeLLM(AIMessage("the brief")))
    before = set(threading.enumerate())
    try:
        out = g.synthesizer(STATE)
        assert out["brief"] == "the brief"
        assert ("delete", "cachedContents/1") not in order        # the answer is there, the delete isn't finished
        assert list(cache._caches) == ["chat:other"]              # but nothing can use that cache any more
        assert started.wait(20) and daemon == [True]              # and it can't keep the app from closing
    finally:
        let_go.set()
        for t in set(threading.enumerate()) - before:
            t.join(20)
    assert order == [("pacing",), ("delete", "cachedContents/1")]


def test_a_cache_delete_is_one_paced_request_with_a_time_limit(google):
    google.answers = [{}]
    cache._caches["k"] = ("cachedContents/1", 9e12)
    _drop_and_wait("k")
    _drop_and_wait("k")                                           # already gone: no second request
    assert [(r.method, r.url.path.rsplit("/", 2)[-2:]) for r in google.sent] == [("DELETE", ["cachedContents", "1"])]
    assert google.paced == 1
    assert set(google.sent[0].extensions["timeout"].values()) == {30}


def test_a_failed_cache_delete_is_a_warning_tagged_with_its_turn(google, caplog):
    google.answers = [httpx.ConnectTimeout("timed out")]
    cache._caches["k"] = ("cachedContents/1", 9e12)
    caplog.handler.addFilter(logging_config.TurnIds())
    token = var_child_runnable_config.set({"configurable": {"request_id": "r1", "thread_id": "RAG"}})
    try:
        with caplog.at_level("WARNING", "ml_researcher.cache"):
            _drop_and_wait("k")
    finally:
        var_child_runnable_config.reset(token)
    (rec,) = caplog.records
    assert rec.levelname == "WARNING"
    assert rec.json_fields == {"event": "cache_error", "key": "k", "error": "ConnectTimeout: timed out",
                               "request_id": "r1", "thread_id": "RAG"}
    assert google.paced == len(google.sent) == 1                  # best effort: not tried again


def test_a_cache_delete_that_gets_no_thread_does_not_lose_the_answer(google, monkeypatch, caplog):
    def no_thread(self):
        raise RuntimeError("can't start new thread")
    monkeypatch.setattr(threading.Thread, "start", no_thread)
    cache._caches["k"] = ("cachedContents/1", 9e12)
    with caplog.at_level("WARNING", "ml_researcher.cache"):
        cache.drop("k")
    assert [r.json_fields["event"] for r in caplog.records] == ["cache_error"] and not google.sent


@pytest.mark.parametrize("timeout", [httpx.ConnectTimeout, httpx.ReadTimeout])
def test_an_embedding_that_times_out_is_sent_again(timeout, google):
    google.answers = [timeout("timed out"), timeout("timed out"), {"embedding": {"values": [3.0, 4.0]}}]
    assert np.allclose(embeddings.embed("flow matching", "query"), [0.6, 0.8])
    assert len(google.sent) == google.paced == 3                  # each try paced once, and none sent by the SDK itself
    assert google.slept == [1, 2]
    assert all(set(r.extensions["timeout"].values()) == {30} for r in google.sent)
    pool = embeddings.client()._api_client._httpx_client._transport._pool
    assert pool._keepalive_expiry == llm.FRESH_CONNECTIONS.keepalive_expiry == 20


def test_an_embedding_that_always_times_out_gives_up_after_five_tries(google):
    google.answers = [httpx.ConnectTimeout("timed out") for _ in range(9)]
    with pytest.raises(RuntimeError, match="after 5 attempts"):
        embeddings.embed("flow matching", "query")
    assert len(google.sent) == google.paced == 5


def test_a_cache_that_times_out_falls_back_to_the_plain_call_and_can_be_created_later(google):
    google.answers = [httpx.ConnectTimeout("timed out"), {"name": "cachedContents/7"}]
    model = SimpleNamespace(model="gemini-3.8-flash", invoke=lambda messages: len(messages))
    assert cache._gemini_invoke(model, "system", PREFIX, [HumanMessage("task")], "k", 600, None) == 3   # all of it
    assert not cache._failed and not cache._caches
    assert cache.get_or_create("gemini-3.8-flash", "k", "system", PREFIX, 600) == "cachedContents/7"
    assert len(google.sent) == google.paced == 2
    assert set(google.sent[0].extensions["timeout"].values()) == {30}


@pytest.fixture
def slow_create(monkeypatch):
    """Creating a cache for a prefix that starts with "slow" gets no answer until .answer is set; .created: every
    request, by the first word of its prefix."""
    s = SimpleNamespace(created=[], asked=threading.Event(), answer=threading.Event())

    def create(model, config):
        word = config.contents[0].parts[0].text.split()[0]
        s.created.append(word)
        if word == "slow":
            s.asked.set()
            assert s.answer.wait(20)
        return SimpleNamespace(name=f"cachedContents/{word}", usage_metadata=None)
    caches = SimpleNamespace(create=create, delete=lambda name: None)
    monkeypatch.setattr(embeddings, "client", lambda: SimpleNamespace(caches=caches))
    monkeypatch.setattr(cache.ratelimit, "wait", lambda: None)
    monkeypatch.setattr(cache, "_caches", {"done": ("cachedContents/done", 9e12)})
    monkeypatch.setattr(cache, "_failed", {})
    yield s
    s.answer.set()


def _create(word: str, key: str) -> str | None:
    return cache.get_or_create("gemini-3.8-flash", key, "system", [HumanMessage(f"{word} " + PREFIX[0].content)], 600)


def test_a_slow_cache_of_another_conversation_holds_nobody_up(slow_create):
    other = next(k for k in map(str, range(1000)) if hash(k) % 64 != hash("slow") % 64)
    with ThreadPoolExecutor(2) as ex:
        slow = ex.submit(_create, "slow", "slow")
        assert slow_create.asked.wait(10)

        def meanwhile():
            cache.drop("done")                                   # a finished answer
            return _create("quick", other)                       # another conversation's next question
        try:
            assert ex.submit(meanwhile).result(timeout=5) == "cachedContents/quick"
            assert "done" not in cache._caches and not slow.done()
        finally:
            slow_create.answer.set()
        assert slow.result(timeout=10) == "cachedContents/slow"


def test_calls_with_the_same_prefix_still_create_one_cache(slow_create):
    with ThreadPoolExecutor(3) as ex:
        calls = [ex.submit(_create, "slow", "slow") for _ in range(3)]
        assert slow_create.asked.wait(10)
        slow_create.answer.set()
        assert [c.result(timeout=10) for c in calls] == ["cachedContents/slow"] * 3
    assert slow_create.created == ["slow"]
