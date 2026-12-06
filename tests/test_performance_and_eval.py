"""Group 2 tests: batched embeddings, prompt-cache resilience, DeepEval retry/resume, slim BM25, incremental logs,
and lazy model/client initialization."""
import json
from pathlib import Path
from types import SimpleNamespace

import chromadb
import numpy as np
import pytest
from google.genai import errors
from langchain_core.messages import AIMessage, HumanMessage

from ml_researcher import cache, config, embeddings, evaluate, graph, llm, log_data, store_chroma


def test_pack_batches_and_embed_batch_splits_on_400(monkeypatch):
    assert embeddings._pack_batches(["aa", "bb", "cc", "dd", "ee"], max_items=2, max_chars=100) == [
        ["aa", "bb"], ["cc", "dd"], ["ee"]]
    assert embeddings._pack_batches(["aaaa", "bbbb", "c"], max_items=10, max_chars=6) == [["aaaa"], ["bbbb", "c"]]

    calls = []

    def fake_embed_content(*, model, contents, config):
        calls.append(list(contents))
        if len(contents) > 2:                                      # simulate Vertex 400 token-limit error on big batch
            raise errors.APIError(400, {"error": {"message": "too many tokens", "status": "INVALID_ARGUMENT"}})
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[float(i + 1), 0.0]) for i in range(len(contents))])

    fake_client = SimpleNamespace(models=SimpleNamespace(embed_content=fake_embed_content))
    monkeypatch.setattr(embeddings, "_client", fake_client)
    monkeypatch.setattr(embeddings.ratelimit, "wait", lambda: None)
    monkeypatch.setattr(embeddings, "EMBED_BATCH", 4)
    monkeypatch.setattr(embeddings, "EMBED_WORKERS", 1)

    vecs = embeddings.embed_batch(["c1", "c2", "c3", "c4"], kind="doc")
    assert len(vecs) == 4
    assert all(np.isclose(np.linalg.norm(v), 1.0) for v in vecs)
    # first attempt tried all 4, hit 400, then split into two 2-item batches
    assert calls == [["c1", "c2", "c3", "c4"], ["c1", "c2"], ["c3", "c4"]]


def test_embed_batch_falls_back_to_single_texts_when_model_merges_a_batch(monkeypatch):
    calls = []

    def merging_embed_content(*, model, contents, config):       # like gemini-embedding-2: N texts -> 1 vector
        calls.append(list(contents))
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[float(len(calls)), 1.0])])

    monkeypatch.setattr(embeddings, "_client", SimpleNamespace(models=SimpleNamespace(
        embed_content=merging_embed_content)))
    monkeypatch.setattr(embeddings.ratelimit, "wait", lambda: None)
    monkeypatch.setattr(embeddings, "_batching", {"ok": True})
    monkeypatch.setattr(embeddings, "EMBED_BATCH", 4)
    monkeypatch.setattr(embeddings, "EMBED_WORKERS", 1)

    vecs = embeddings.embed_batch(["c1", "c2", "c3"], kind="doc")
    assert len(vecs) == 3 and len({tuple(v) for v in vecs}) == 3      # one distinct vector per text
    assert calls == [["c1", "c2", "c3"], ["c1"], ["c2"], ["c3"]]     # one wasted batch, then singles
    assert embeddings._batching["ok"] is False

    calls.clear()                                                    # later files: no batch attempt at all
    assert len(embeddings.embed_batch(["d1", "d2"], kind="doc")) == 2
    assert calls == [["d1"], ["d2"]]


def test_upsert_file_batches_embeddings_and_slim_bm25_invalidates_same_count(tmp_path, monkeypatch):
    client = chromadb.PersistentClient(str(tmp_path / "chroma"))
    monkeypatch.setattr(store_chroma, "_chroma", lambda: client)
    monkeypatch.setattr(store_chroma, "CHROMA_DIR", tmp_path / "chroma")

    batch_calls = []

    def fake_batch(texts, kind="doc"):
        batch_calls.append(list(texts))
        return [np.array([1.0, 0.0], dtype=np.float32) for _ in texts]

    monkeypatch.setattr(store_chroma, "embed_batch", fake_batch)
    monkeypatch.setattr(store_chroma, "embed", lambda q, kind: np.array([0.0, 1.0], dtype=np.float32))
    monkeypatch.setattr(store_chroma, "HYBRID", True)
    monkeypatch.setattr(store_chroma, "RERANK", False)

    note = tmp_path / "lecture.md"
    content = {"chunks": ["alpha fokker planck", "beta score matching", "gamma langevin"]}
    idx = store_chroma.ChromaIndex("t_bm25", pieces=lambda p: [(c, {}) for c in content["chunks"]],
                                   title=lambda p, t, e: f"title: {p.name} | text: {t}")

    assert idx.upsert_file(note, 1.0) == 3
    assert len(batch_calls) == 1 and len(batch_calls[0]) == 3      # 1 batched call instead of 3 individual calls

    _kw, exts = idx.keyword_index()
    assert all(isinstance(v, str) and v == "md" for v in exts.values())   # slim store: only extensions, not full docs

    # Force a BM25-only hit by shrinking Chroma vector pool to 1 while BM25 finds chunk 2 ("langevin")
    orig_query = idx.collection().query
    monkeypatch.setattr(idx.collection(), "query",
                        lambda **kw_args: orig_query(**{**kw_args, "n_results": 1}))
    hits = idx.search("langevin", top_k=2, file_type="md")
    assert any("langevin" in h["text"] and h["keyword_hit"] for h in hits)
    assert idx.search("langevin", top_k=2, file_type="pdf") == []

    # Same chunk count (3 -> 3), edited text: BM25 must rebuild instead of serving stale index
    content["chunks"] = ["alpha fokker planck", "beta score matching", "gamma wasserstein"]
    assert idx.upsert_file(note, 2.0) == 3
    assert idx.search("langevin", top_k=2) == [] or all("langevin" not in h["text"] for h in idx.search("langevin", 2))
    assert any("wasserstein" in h["text"] for h in idx.search("wasserstein", top_k=2))

    # Writes to another collection in the same database (long-term memory, every turn) must not rebuild BM25
    kw_before = idx.keyword_index()[0]
    other = client.get_or_create_collection("memories_t", embedding_function=None)
    other.add(ids=["m1"], embeddings=[[1.0, 0.0]], documents=["a memory"])
    other.update(ids=["m1"], metadatas=[{"last_accessed": 1.0}])
    assert idx.keyword_index()[0] is kw_before


def test_cache_transient_vs_permanent_errors_and_synthesizer_finally(monkeypatch):
    monkeypatch.setattr(cache, "_caches", {})
    monkeypatch.setattr(cache, "_failed", {})
    monkeypatch.setattr(cache.ratelimit, "wait", lambda: None)

    state = {"err": errors.APIError(429, {"error": {"message": "busy", "status": "RESOURCE_EXHAUSTED"}}), "creates": 0}

    def fake_create(model, config):
        state["creates"] += 1
        if state["err"] is not None:
            raise state["err"]
        return SimpleNamespace(name="cachedContents/123", usage_metadata=SimpleNamespace(total_token_count=5000))

    deleted = []
    fake_client = SimpleNamespace(caches=SimpleNamespace(create=fake_create, delete=lambda name: deleted.append(name)))
    monkeypatch.setattr(embeddings, "_client", fake_client)

    big_prefix = [HumanMessage("x" * (cache.MIN_CACHE_CHARS + 100))]
    # 1) Transient 429: returns None, NOT added to _failed, so next call succeeds
    assert cache.get_or_create("gemini-3.8-flash", "k1", "sys", big_prefix, 600) is None
    assert "k1" not in cache._failed
    state["err"] = None
    assert cache.get_or_create("gemini-3.8-flash", "k1", "sys", big_prefix, 600) == "cachedContents/123"

    # 2) Permanent 400 INVALID_ARGUMENT: added to _failed, not retried
    state["err"] = errors.APIError(400, {"error": {"message": "too small", "status": "INVALID_ARGUMENT"}})
    assert cache.get_or_create("gemini-3.8-flash", "k2", "sys", big_prefix, 600) is None
    assert "k2" in cache._failed
    before = state["creates"]
    assert cache.get_or_create("gemini-3.8-flash", "k2", "sys", big_prefix, 600) is None
    assert state["creates"] == before

    # 3) Expired entries are evicted automatically
    cache._caches["stale"] = ("cachedContents/old", 1.0)
    cache.get_or_create("gemini-3.8-flash", "k1", "sys", big_prefix, 600)
    assert "stale" not in cache._caches

    # 4) synthesizer drops the turn's findings cache even if synthesis raises
    dropped = []
    monkeypatch.setattr(cache, "drop", lambda k: dropped.append(k))
    monkeypatch.setattr(graph, "_busy_retry", lambda step, call: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        graph.synthesizer({"messages": [HumanMessage("q")], "topic": "t", "arxiv_findings": "papers"})
    assert len(dropped) == 1 and dropped[0].startswith("research:")


def test_evaluate_judge_backoff_and_resume_retries_failed_metrics(tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(graph.time, "sleep", lambda s: waits.append(s))
    monkeypatch.setattr(graph, "_notice", lambda m: None)

    class FlakyJudgeLLM:
        model = "gemini-judge"

        def __init__(self):
            self.calls = 0

        def with_structured_output(self, schema, **kw):
            return self

        def invoke(self, prompt):
            self.calls += 1
            if self.calls == 1:
                raise errors.APIError(429, {"error": {"message": "RESOURCE_EXHAUSTED"}})
            return AIMessage("ok")

    flaky = FlakyJudgeLLM()
    monkeypatch.setattr(evaluate, "JUDGE", flaky)
    judge = evaluate._deepeval_judge()
    assert judge.generate("score this") == "ok"
    assert waits == [10] and flaky.calls == 2

    # Exhausted 429 in schema mode must raise instead of firing a second un-schemed invoke
    class AlwaysBusyLLM:
        model = "gemini-judge"
        raw_calls = 0

        def with_structured_output(self, schema, **kw):
            err = errors.APIError(429, {"error": {"message": "RESOURCE_EXHAUSTED"}})
            return SimpleNamespace(invoke=lambda p: (_ for _ in ()).throw(err))

        def invoke(self, prompt):
            self.raw_calls += 1
            return AIMessage("should not run")

    busy = AlwaysBusyLLM()
    monkeypatch.setattr(evaluate, "JUDGE", busy)
    judge2 = evaluate._deepeval_judge()
    with pytest.raises(errors.APIError):
        judge2.generate("score this", schema=dict)
    assert busy.raw_calls == 0

    # --resume: complete rows stay skipped; rows with any None metric are retried (reusing answer + good metrics)
    golden_file = tmp_path / "golden.jsonl"
    items = [
        {"qid": "q001", "type": "single", "question": "Q1?", "reference_answer": "A1"},
        {"qid": "q002", "type": "multi_hop", "question": "Q2?", "reference_answer": "A2"},
    ]
    golden_file.write_text("\n".join(json.dumps(it) for it in items) + "\n", encoding="utf-8")

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    prior_rows = [
        {"qid": "q001", "type": "single", "question": "Q1?", "contexts": ["c1"], "answer": "ans1",
         "faithfulness": 1.0, "answer_relevancy": 1.0, "answer_correctness": 0.9},
        {"qid": "q002", "type": "multi_hop", "question": "Q2?", "contexts": ["c2"], "answer": "ans2",
         "faithfulness": None, "faithfulness_reason": "error: 429",
         "answer_relevancy": 1.0, "answer_relevancy_reason": "good",
         "answer_correctness": 0.8, "answer_correctness_reason": "solid"},
    ]
    (run_dir / "per_query.jsonl").write_text("\n".join(json.dumps(r) for r in prior_rows) + "\n", encoding="utf-8")

    measured = []

    class FakeMetric:
        def __init__(self, name, score):
            self.name, self.score, self.reason = name, score, f"{name} ok"

        def measure(self, case, _show_indicator=False):
            measured.append((self.name, case.input))

    answer_calls = []
    monkeypatch.setattr(evaluate, "_deepeval_judge", lambda: "fake_judge")
    monkeypatch.setattr(evaluate, "_answer", lambda item, k: answer_calls.append(item["qid"]) or {})
    monkeypatch.setattr(evaluate, "_metrics", lambda j: {
        "faithfulness": FakeMetric("faithfulness", 0.95),
        "answer_relevancy": FakeMetric("answer_relevancy", 1.0),
        "answer_correctness": FakeMetric("answer_correctness", 0.85),
    })

    args = SimpleNamespace(golden=str(golden_file), limit=None, neighbors=0, resume=str(run_dir), top_k=5, workers=1)
    evaluate.generation(args)

    assert answer_calls == []                                      # q001 skipped; q002 reused its saved answer
    assert measured == [("faithfulness", "Q2?")]                   # ONLY the failed metric on q002 was re-measured
    saved = [json.loads(line) for line in (run_dir / "per_query.jsonl").read_text().splitlines()]
    assert [r["qid"] for r in saved] == ["q001", "q002"]           # no duplicate qids
    assert saved[1]["faithfulness"] == 0.95 and saved[1]["answer_correctness"] == 0.8


def test_incremental_log_loading_and_rotation(tmp_path, monkeypatch):
    active = tmp_path / "agent.jsonl"
    rotated = tmp_path / "agent.jsonl.1"
    monkeypatch.setattr(log_data, "LOG_FILE", active)
    log_data.reset_cache()

    rotated.write_text(json.dumps({
        "ts": "2026-12-01T10:00:00Z", "event": "request", "request_id": "r0", "route": "research",
        "status": "ok", "main_model": "m1", "latency_ms": 1000, "ttft_ms": 200
    }) + "\n", encoding="utf-8")
    active.write_text(json.dumps({
        "ts": "2026-12-01T10:05:00Z", "event": "request", "request_id": "r1", "route": "answer",
        "status": "ok", "main_model": "m1", "latency_ms": 500, "ttft_ms": 100
    }) + "\n", encoding="utf-8")

    d1 = log_data.load()
    assert list(d1["requests"]["request_id"]) == ["r0", "r1"]
    offset_after_r1 = log_data._active["offset"]
    assert offset_after_r1 > 0

    # Rotated file must never be re-read when unchanged; appending to active reads only the new tail
    monkeypatch.setattr(Path, "read_text",
                        lambda self, *a, **kw: (_ for _ in ()).throw(AssertionError(f"re-read {self}")))
    with active.open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "ts": "2026-12-01T10:06:00Z", "event": "step", "request_id": "r1", "node": "math_check",
            "duration_ms": 300, "status": "ok"
        }) + "\n")
    d2 = log_data.load()
    assert log_data._active["offset"] > offset_after_r1
    assert list(d2["steps"]["phase"]) == ["write"]                 # math_check maps to "write"


def test_lazy_chat_model_and_missing_gcp_project(monkeypatch):
    inits = []
    monkeypatch.setattr(llm, "chat_model", lambda spec, **kw: inits.append((spec, kw)) or SimpleNamespace(
        invoke=lambda m: f"ran:{spec}"))
    lazy = llm.LazyChatModel(lambda: "anthropic:claude-sonnet-5-5", effort="low")
    assert inits == []
    assert llm.provider_of(lazy) == "anthropic"
    assert inits == []                                             # provider_of doesn't force initialization
    assert lazy.invoke("hi") == "ran:anthropic:claude-sonnet-5-5"
    assert len(inits) == 1

    monkeypatch.setattr(config, "PROJECT", "")
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with pytest.raises(RuntimeError, match="GOOGLE_CLOUD_PROJECT"):
        config.require_gcp_project()
