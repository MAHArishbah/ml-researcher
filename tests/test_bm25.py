"""The compact keyword index must score exactly like rank_bm25, and a saved copy must never outlive a write."""
import json
import os
import random
from pathlib import Path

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


def _index(tmp_path, monkeypatch):
    """(new app process, list that grows with every build) over a small index of its own."""
    client = chromadb.PersistentClient(str(tmp_path / "chroma"))
    monkeypatch.setattr(store_chroma, "_chroma", lambda: client)
    monkeypatch.setattr(store_chroma, "CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr(store_chroma, "embed_batch", lambda texts, kind: [np.array([1.0, 0.0])] * len(texts))

    def fresh():
        return store_chroma.ChromaIndex("notes", title=lambda p, t, m: t, pieces=lambda p: [
            (c, {}) for c in ("alpha one", "beta two two", "gamma three")])
    fresh().upsert_file(tmp_path / "n.md", 1.0)
    builds, build = [], bm25.Bm25Arrays.build.__func__
    monkeypatch.setattr(bm25.Bm25Arrays, "build",
                        classmethod(lambda cls, toks: builds.append(1) or build(cls, toks)))
    return fresh, builds


def _change_a_number(folder):
    """Same size, same header, one other value: it loads without an error, so only a checksum can tell."""
    file = next(folder.glob("v*/post_tf.npy"))
    before, numbers = file.read_bytes(), np.load(file)
    numbers[0] += 1
    np.save(file, numbers)
    after = file.read_bytes()
    assert after != before and len(after) == len(before) and after[:128] == before[:128]


def _change_an_id(folder):
    file = next(folder.glob("v*/ids.json"))
    before = json.loads(file.read_text())
    file.write_text(json.dumps({**before, "ids": before["ids"][::-1]}))         # valid, and as many ids as before


def _edit_current(change):
    def damage(folder):
        current = json.loads((folder / "current").read_text())
        (folder / "current").write_text(json.dumps(change(current)))
    return damage


DAMAGE = {
    "changed numbers": _change_a_number,
    "changed ids.json": _change_an_id,
    "one checksum missing": _edit_current(lambda c: {**c, "sha256": {k: v for k, v in c["sha256"].items()
                                                                     if k != "idf.npy"}}),
    "all checksums missing": _edit_current(lambda c: {k: v for k, v in c.items() if k != "sha256"}),
    "saved before checksums": _edit_current(lambda c: {"format": 1, "key": c["key"], "dir": c["dir"]}),
    "current is a list": _edit_current(lambda c: [c]),
}


@pytest.mark.parametrize("damage", ["none", *DAMAGE])
def test_a_changed_copy_is_rebuilt_once_and_an_undamaged_one_never(tmp_path, monkeypatch, damage):
    fresh, builds = _index(tmp_path, monkeypatch)
    kw, exts = fresh().keyword_index()
    if damage != "none":
        DAMAGE[damage](next((tmp_path / "chroma").glob("*.bm25")))
    for _ in range(2):                                                  # the second start uses the repaired copy
        again, exts_again = fresh().keyword_index()
        assert len(builds) == (1 if damage == "none" else 2)
        assert (again.ids, exts_again) == (kw.ids, exts)
        assert again.bm25.get_scores(["two", "one"]).tolist() == kw.bm25.get_scores(["two", "one"]).tolist()


def test_every_file_is_on_the_disk_before_current_points_at_it(tmp_path, monkeypatch):
    synced, when_replaced, fsync, replace = set(), [], os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: (fsync(fd), synced.add(os.fstat(fd).st_ino)))

    def replacing(new, old):
        when_replaced.append({p.name for p in Path(new).parent.iterdir() if p.stat().st_ino in synced})
        replace(new, old)
    monkeypatch.setattr(os, "replace", replacing)
    bm25.save(tmp_path, "k", bm25.Bm25Arrays.build([["a", "b"]]), ["x:0"], ["md"])
    assert when_replaced == [{*bm25.FILES, "current"}]


def test_empty_index():
    assert hybrid.KeywordIndex([], []).top("anything", 5) == []


def test_empty_and_wordless_corpora_have_no_errors_warnings_or_nan(tmp_path):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        empty = bm25.Bm25Arrays.build([])
        assert empty.size == 0
        assert empty.get_scores(["a"]).tolist() == []
        assert empty.overlaps({"a"}).tolist() == []
        assert not np.isnan(empty._norm).any()

        wordless = bm25.Bm25Arrays.build([[], []])
        assert wordless.size == 2
        assert wordless.get_scores(["a"]).tolist() == [0.0, 0.0]
        assert wordless.overlaps({"a"}).tolist() == [0, 0]
        assert not np.isnan(wordless._norm).any()

        kw = hybrid.KeywordIndex(["a", "b"], ["...", "!!!"])
        assert kw.top("hello", 5) == []

        bm25.save(tmp_path / "empty", "k0", empty, [], [])
        got_empty = bm25.load(tmp_path / "empty", "k0")
        assert got_empty is not None and got_empty[0].size == 0

        bm25.save(tmp_path / "wordless", "k2", wordless, ["a", "b"], ["md", "md"])
        got_wordless = bm25.load(tmp_path / "wordless", "k2")
        assert got_wordless is not None and got_wordless[0].get_scores(["a"]).tolist() == [0.0, 0.0]


def test_non_ascii_terms_use_encoded_byte_lengths():
    docs = [["café", "naïve", "λ"], ["café", "αβγ"]]
    ours, theirs = bm25.Bm25Arrays.build(docs), BM25Okapi(docs)
    for q in (["café"], ["naïve", "λ"], ["αβγ"], ["missing"]):
        assert ours.get_scores(q).tolist() == theirs.get_scores(q).tolist()

