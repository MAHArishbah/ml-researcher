"""The compact keyword index must score exactly like rank_bm25, and a saved copy must never outlive a write."""
import random

import chromadb
import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from ml_researcher import bm25, hybrid, store_chroma


@pytest.mark.parametrize("n_docs", [1, 2, 3, 40, 400])
def test_scores_are_identical_to_rank_bm25(n_docs):
    rng = random.Random(n_docs)
    vocab = [f"w{i}" for i in range(60)]
    docs = [[rng.choice(vocab[:rng.randint(2, 60)]) for _ in range(rng.randint(1, 50))] for _ in range(n_docs)]
    ours, theirs = bm25.Bm25Arrays.build(iter(docs)), BM25Okapi(docs)
    for _ in range(40):
        q = [rng.choice([*vocab, "missing"]) for _ in range(rng.randint(1, 8))]      # repeats count twice
        assert ours.get_scores(q).tolist() == theirs.get_scores(q).tolist()          # to the last bit
        assert ours.overlaps(set(q)).tolist() == [sum(t in set(q) for t in d) for d in docs]


def test_saved_copy_is_the_same_and_only_for_its_key(tmp_path):
    arrays = bm25.Bm25Arrays.build([["a", "b"], [], ["b", "b", "c"]])
    bm25.save(tmp_path / "i", "5:3", arrays, ["x", "y", "z"], ["pdf", "", "md"])
    got, ids, exts = bm25.load(tmp_path / "i", "5:3")
    assert (ids, exts) == (["x", "y", "z"], ["pdf", "", "md"])
    assert got.get_scores(["b", "c"]).tolist() == arrays.get_scores(["b", "c"]).tolist()
    assert bm25.load(tmp_path / "i", "6:3") is None
    bm25.save(tmp_path / "i", "6:3", arrays, ["x", "y", "z"], ["pdf", "", "md"])
    assert len(list((tmp_path / "i").glob("v*"))) == 1                                # old versions are removed


def test_damaged_copy_is_ignored(tmp_path):
    bm25.save(tmp_path, "k", bm25.Bm25Arrays.build([["a"]]), ["x"], [""])
    next(tmp_path.glob("v*/post_tf.npy")).write_bytes(b"")
    assert bm25.load(tmp_path, "k") is None
    (tmp_path / "current").write_text("{")
    assert bm25.load(tmp_path, "k") is None


def test_restart_uses_the_saved_index_until_something_is_written(tmp_path, monkeypatch):
    client = chromadb.PersistentClient(str(tmp_path / "chroma"))
    monkeypatch.setattr(store_chroma, "_chroma", lambda: client)
    monkeypatch.setattr(store_chroma, "CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr(store_chroma, "embed_batch", lambda texts, kind: [np.array([1.0, 0.0])] * len(texts))
    chunks = ["alpha one", "beta two", "gamma three"]

    def fresh():                                                       # what a new app process would have
        return store_chroma.ChromaIndex("notes", pieces=lambda p: [(c, {}) for c in chunks], title=lambda p, t, m: t)
    fresh().upsert_file(tmp_path / "n.md", 1.0)
    builds = []
    build = bm25.Bm25Arrays.build.__func__
    monkeypatch.setattr(bm25.Bm25Arrays, "build",
                        classmethod(lambda cls, toks: builds.append(1) or build(cls, toks)))
    kw, exts = fresh().keyword_index()
    again, exts_again = fresh().keyword_index()
    assert len(builds) == 1 and kw.top("beta", 3) == again.top("beta", 3) != [] and exts == exts_again
    chunks[1] = "delta two"                                            # same number of chunks, other words
    fresh().upsert_file(tmp_path / "n.md", 2.0)
    kw, _ = fresh().keyword_index()
    assert len(builds) == 2 and not kw.top("beta", 3) and kw.top("delta", 3)


def test_empty_index():
    assert hybrid.KeywordIndex([], []).top("anything", 5) == []
