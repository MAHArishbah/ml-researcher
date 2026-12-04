"""Pure retrieval helpers: BM25 tokens, RRF fusion, chunk merging, neighbors, query cache, rewrites."""
import numpy as np

from ml_researcher import embeddings, expand
from ml_researcher.hybrid import KeywordIndex, rrf, tokenize
from ml_researcher.store_chroma import _merge
from tests.conftest import FakeLLM


def test_tokenize_splits_hyphens_and_lowercases():
    assert tokenize("Fokker-Planck SDE") == ["fokker", "planck", "sde"]


def test_rrf_rewards_agreement():
    fused = rrf([["a", "b", "c"], ["b", "c", "a"], ["b"]])
    assert fused[0] == "b"
    assert set(fused) == {"a", "b", "c"}


def test_keyword_index_only_returns_matches():
    kw = KeywordIndex(["1", "2", "3"], ["natural gradient descent", "fisher information", "cooking recipes"])
    assert kw.top("fisher", 3) == ["2"]
    assert KeywordIndex([], []).top("x", 3) == []


def test_merge_drops_the_overlap():
    a = "intro text " + "shared overlap part " * 3
    b = "shared overlap part " * 3 + "continuation"
    assert _merge(a, b) == "intro text " + "shared overlap part " * 3 + "continuation"
    assert _merge("first", "second") == "first\nsecond"                # nothing shared: joined


def test_query_embeddings_are_cached(monkeypatch):
    calls = []
    monkeypatch.setattr(embeddings, "_embed", lambda t, k: calls.append(t) or np.ones(3, dtype=np.float32))
    monkeypatch.setattr(embeddings, "_query_cache", {})
    v1 = embeddings.embed("q", "query")
    v1[0] = 99                                                         # callers can't corrupt the cache
    v2 = embeddings.embed("q", "query")
    embeddings.embed("doc", "doc")
    embeddings.embed("doc", "doc")
    assert calls == ["q", "doc", "doc"]                                # documents are never cached
    assert v2[0] == 1


def test_rewrites_dedupe_and_fail_soft(monkeypatch):
    from ml_researcher import llm
    expand.rewrites.cache_clear()
    fake = FakeLLM(expand.Rewrites(queries=["Fisher information matrix", "fisher info", "  FIM  ", "x" * 400]))
    monkeypatch.setattr(llm, "FAST_LLM", fake)
    monkeypatch.setattr(llm, "structured", lambda m, s: m)
    out = expand.rewrites("fisher info", 2)
    assert out == ("Fisher information matrix", "FIM")                 # the original wording is dropped
    expand.rewrites.cache_clear()
    monkeypatch.setattr(llm, "FAST_LLM", FakeLLM(RuntimeError("busy")))
    assert expand.rewrites("anything", 2) == ()                       # search then runs on the original only
    assert expand.rewrites("anything", 0) == ()


def test_cited_files_match_whole_names_only():
    from ml_researcher import sources
    names = sources.name_index(["/n/3routestoFisher.pdf", "/a/model.py", "/b/model.py", "/c/x.py", "/d/notes"])
    assert "x.py" not in names and "notes" not in names                   # too short / no extension
    text = "See (3routestoFisher.pdf) and model.py :: fit, but not my_model.py or model.pyc."
    assert sources.cited(text, names) == [("3routestoFisher.pdf", ["/n/3routestoFisher.pdf"]),
                                          ("model.py", ["/a/model.py", "/b/model.py"])]
    assert sources.cited("only my_model.py here", names) == []


def test_passages_dedupe_and_filter():
    from ml_researcher import sources
    hits = [{"path": "/a", "chunk": 1, "text": "x"}, {"path": "/a", "chunk": 1, "text": "x"},
            {"path": "/b", "chunk": 2, "text": "y"}]
    assert sources.passages(hits, ["/a"]) == [hits[0]]
    assert sources.passages(None, ["/a"]) == []


def test_source_hits_are_compact():
    from ml_researcher.graph import SOURCE_HIT_CHARS, _source_hits
    res = {"status": "ok", "hits": [{"name": "n.pdf", "path": "/n.pdf", "chunk": 3, "text": "z" * 9000,
                                     "vector_similarity": 0.8}, {"no": "path"}]}
    out = _source_hits(res)
    assert out == [{"name": "n.pdf", "path": "/n.pdf", "chunk": 3, "text": "z" * SOURCE_HIT_CHARS}]
    assert _source_hits({"status": "ok", "papers": []}) == [] and _source_hits("text") == []


def test_neighbors_of_adjacent_hits(tmp_path, monkeypatch):
    """Two top hits next to each other share a neighbour: it must be fetched once (Chroma rejects duplicates)."""
    import chromadb

    from ml_researcher import store_chroma
    client = chromadb.PersistentClient(str(tmp_path))
    monkeypatch.setattr(store_chroma, "_chroma", lambda: client)
    idx = store_chroma.ChromaIndex("t", pieces=None, title=None)
    texts = ["aaaa shared-ab", "shared-ab bbbb shared-bc", "shared-bc cccc shared-cd", "shared-cd dddd"]
    idx.collection().add(ids=[f"f:{j}" for j in range(4)], embeddings=[[1.0, float(j)] for j in range(4)],
                         documents=texts, metadatas=[{"path": "/f", "chunk": j} for j in range(4)])
    hits = [{"id": "f:1", "chunk": 1, "text": texts[1]}, {"id": "f:2", "chunk": 2, "text": texts[2]}]
    out = idx.with_neighbors(hits, 2)
    assert out[0]["passage"] == [0, 2] and out[1]["passage"] == [1, 3]
    assert out[0]["text"].startswith("aaaa") and out[1]["text"].endswith("dddd")
