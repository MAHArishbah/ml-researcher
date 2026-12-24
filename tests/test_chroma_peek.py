"""The SQL shortcuts must say exactly what Chroma says, and step aside when they can't."""
import subprocess
import sys
from pathlib import Path

import chromadb
import numpy as np
import pytest

from ml_researcher import chroma_peek, memory, store_chroma


@pytest.fixture
def notes(tmp_path, monkeypatch):
    """A real ChromaIndex over a database in tmp_path; edit `chunks` to change what a file contains."""
    folder = tmp_path / "chroma"
    client = chromadb.PersistentClient(str(folder))
    monkeypatch.setattr(store_chroma, "_chroma", lambda: client)
    monkeypatch.setattr(store_chroma, "CHROMA_DIR", folder)
    monkeypatch.setattr(store_chroma, "embed_batch", lambda texts, kind: [np.array([1.0, 0.0])] * len(texts))
    chunks = ["alpha beta", "beta gamma"]
    index = store_chroma.ChromaIndex("notes", pieces=lambda p: [(c, {}) for c in chunks], title=lambda p, t, m: t)
    return index, chunks, folder


def from_chroma(index) -> dict:
    return {m["path"]: m["mtime"] for m in index.get_all(["metadatas"])["metadatas"]}


def test_same_answers_as_chroma(notes, tmp_path):
    index, _, folder = notes
    for n, mtime in ((1, 10.5), (2, 1766000000.123456), (3, 7.0)):
        index.upsert_file(tmp_path / f"n{n}.md", mtime)
    index.upsert_file(tmp_path / "n1.md", 11.25)                       # re-indexed: moves to the end, new mtime
    index.delete_paths([str(tmp_path / "n3.md")])
    want = from_chroma(index)
    got = chroma_peek.files(folder, index.name)
    assert got == want and list(got) == list(want) and len(got) == 2
    assert chroma_peek.count(folder, index.name) == index.collection().count() == 4
    data = index.get_all(["documents", "metadatas"])
    assert chroma_peek.chunks(folder, index.name) == [
        (i, m["ext"], d) for i, m, d in zip(data["ids"], data["metadatas"], data["documents"], strict=True)]


def test_version_changes_with_every_write_even_at_the_same_count(notes, tmp_path):
    index, chunks, folder = notes
    seen = set()
    for text in ("one", "two", "three"):
        chunks[0] = text
        index.upsert_file(tmp_path / "n.md", 1.0)
        seen.add(chroma_peek.version(folder, index.name))
    assert len(seen) == 3 and None not in seen


def test_collections_do_not_mix(notes, tmp_path):
    index, _, folder = notes
    index.upsert_file(tmp_path / "n.md", 1.0)
    before = chroma_peek.version(folder, index.name)
    other = store_chroma.ChromaIndex("code", pieces=lambda p: [("x", {})], title=lambda p, t, m: t)
    other.upsert_file(tmp_path / "c.py", 2.0)
    assert list(chroma_peek.files(folder, index.name)) == [str(tmp_path / "n.md")]
    assert chroma_peek.version(folder, index.name) == before


def test_none_when_it_cannot_answer(tmp_path):
    assert chroma_peek.count(tmp_path, "x") is None                    # no database, and none is created
    assert not list(tmp_path.iterdir())
    (tmp_path / "chroma.sqlite3").write_bytes(b"not a database at all")
    for ask in (chroma_peek.count, chroma_peek.version, chroma_peek.files, chroma_peek.chunks, chroma_peek.records):
        assert ask(tmp_path, "x") is None


def test_falls_back_to_chroma(notes, tmp_path, monkeypatch):
    index, _, _ = notes
    index.upsert_file(tmp_path / "n.md", 3.5)
    monkeypatch.setattr(chroma_peek, "_query", lambda *a: None)
    assert index.count() == 2 and index.indexed_files() == {str(tmp_path / "n.md"): 3.5}


def test_records_keep_types(tmp_path):
    col = chromadb.PersistentClient(str(tmp_path)).get_or_create_collection(memory.COLLECTION, embedding_function=None)
    metas = [{"kind": "fact", "importance": 7, "created": 1766000000.5, "pinned": True}, {"kind": "goal", "zero": 0}]
    col.upsert(ids=["b", "a"], embeddings=[[1.0, 0.0], [0.0, 1.0]], documents=["first", "second"], metadatas=metas)
    got = col.get(include=["documents", "metadatas"])
    rows = chroma_peek.records(tmp_path, memory.COLLECTION)
    assert rows == list(zip(got["ids"], got["documents"], got["metadatas"], strict=True))
    assert rows[0][2]["pinned"] is True and type(rows[0][2]["importance"]) is int


def test_chroma_is_imported_only_when_needed():
    code = "import sys, ml_researcher.store_chroma, ml_researcher.memory; print('chromadb' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parent.parent,
                          capture_output=True, text=True, timeout=180)
    assert done.stdout.strip().endswith("False"), done.stderr[-2000:]
