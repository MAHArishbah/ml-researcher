"""Better logs: redacted researcher errors and per-stage timing for notes searches."""
import json
import time
from types import SimpleNamespace

import chromadb
import numpy as np
import pytest

from ml_researcher import graph, llm, store_chroma


def test_researcher_failure_logs_error_type_and_redacted_short_text(caplog, monkeypatch):
    api_key = "AIzaSyA1234567890abcdefghijklmnopqrstuvwx"
    bearer = "ya29.super_secret_access_token_123456789"
    long_msg = f"HTTP 401 with key {api_key} and Bearer {bearer} " + ("x" * 500)

    class BrokenAgent:
        def invoke(self, *a, **kw):
            raise TimeoutError(long_msg)

    agent = BrokenAgent()
    monkeypatch.setitem(graph.SOURCES, "notes", (agent, "local", "local_findings"))
    with caplog.at_level("WARNING", "ml_researcher.graph"):
        text, keys, urls, calls, hits = graph.run_researcher(agent, "topic", "query")

    assert text.startswith("(no results:") and (keys, urls, calls, hits) == ([], [], [], [])
    rec = [r for r in caplog.records if getattr(r, "json_fields", {}).get("event") == "researcher_error"]
    assert len(rec) == 1
    fields = rec[0].json_fields
    assert fields["source"] == "notes"
    assert fields["error_type"] == "TimeoutError"
    assert len(fields["error"]) <= 300
    assert api_key not in fields["error"] and api_key not in rec[0].getMessage()
    assert bearer not in fields["error"] and bearer not in rec[0].getMessage()
    assert "<redacted>" in fields["error"]


@pytest.mark.parametrize("secret", ["abc.DEF-123_x/y+z==", "x7"])
@pytest.mark.parametrize("header", ["Authorization: Bearer {}", "Authorization: Basic {}", "Authorization: Token {}",
                                    "Bearer {}", "bearer: {}", "bearer={}"])
def test_no_form_of_an_authorization_header_leaves_its_token(header, secret):
    header = header.format(secret)
    name, _, value = header.partition(": ")
    headers = {name: value} if value else {"Authorization": header}
    for text in (header, str(headers), json.dumps(headers), json.dumps(headers, separators=(",", ":"))):
        cleaned = graph._clean_error(RuntimeError(f"HTTP 401 for {text}, retry later"))
        assert secret not in cleaned and cleaned.count("<redacted>") == 1, cleaned
        assert cleaned.startswith("HTTP 401 for ") and cleaned.endswith(", retry later")


def test_notes_search_logs_stage_timings(tmp_path, monkeypatch, caplog):
    client = chromadb.PersistentClient(str(tmp_path / "chroma"))
    monkeypatch.setattr(store_chroma, "_chroma", lambda: client)
    monkeypatch.setattr(store_chroma, "CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr(store_chroma, "HYBRID", True)
    monkeypatch.setattr(store_chroma, "RERANK", True)
    monkeypatch.setattr(store_chroma, "embed_batch", lambda texts, kind: [np.array([1.0, 0.0])] * len(texts))

    index = store_chroma.ChromaIndex(
        "notes",
        pieces=lambda p: [("alpha flow matching", {}), ("beta score matching", {})],
        title=lambda p, t, m: t,
    )
    index.upsert_file(tmp_path / "n.md", 1.0)

    def fake_embed(q, kind):
        time.sleep(0.02)
        llm._auth_local.wait_s = getattr(llm._auth_local, "wait_s", 0.0) + 0.015
        time.sleep(0.015)
        return np.array([1.0, 0.0])

    monkeypatch.setattr(store_chroma, "embed", fake_embed)
    monkeypatch.setattr(store_chroma, "reranker", SimpleNamespace(
        available=lambda: True,
        rerank=lambda q, docs, top_n: (time.sleep(0.015), [(0, 0.9), (1, 0.4)])[1],
    ))

    with caplog.at_level("INFO", "ml_researcher.store_chroma"):
        hits = index.search("flow matching", top_k=2)

    assert len(hits) == 2
    rec = [r for r in caplog.records if getattr(r, "json_fields", {}).get("event") == "notes_search"]
    assert len(rec) == 1
    f = rec[0].json_fields
    for key in ("auth_ms", "embed_ms", "index_load_ms", "keyword_ms", "rerank_ms", "total_ms"):
        assert key in f and isinstance(f[key], int) and f[key] >= 0
    assert f["auth_ms"] >= 10
    assert f["embed_ms"] >= 10
    assert f["rerank_ms"] >= 10
    assert f["hits"] == 2
