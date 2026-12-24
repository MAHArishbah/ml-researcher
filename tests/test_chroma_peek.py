"""The SQL shortcuts must say exactly what Chroma says, and step aside when they can't."""
import contextlib
import json
import os
import sqlite3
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


OPENED = None                       # a list while a test wants to know which files this process opens


def _watch(event: str, args: tuple) -> None:
    if OPENED is not None and event in ("open", "sqlite3.connect"):
        OPENED.append(f"{event}: {args[0]}")


sys.addaudithook(_watch)            # can't be removed again, so it does nothing while OPENED is None


@contextlib.contextmanager
def opened_files():
    global OPENED
    OPENED = []
    try:
        yield OPENED
    finally:
        OPENED = None


def test_this_process_never_opens_the_database(notes, tmp_path, monkeypatch):
    """Two copies of SQLite in one process (Python's and Chroma's) break each other's locks and froze the app."""
    index, _, folder = notes
    index.upsert_file(tmp_path / "n.md", 1.0)
    monkeypatch.setattr(memory, "CHROMA_DIR", folder)
    monkeypatch.setattr(memory, "_col", None)
    chromadb.PersistentClient(str(folder)).get_or_create_collection(memory.COLLECTION, embedding_function=None)
    with opened_files() as seen:
        assert chroma_peek.count(folder, index.name) == 2
        assert chroma_peek.version(folder, index.name)
        assert chroma_peek.files(folder, index.name) == {str(tmp_path / "n.md"): 1.0}
        assert len(chroma_peek.chunks(folder, index.name)) == 2
        assert chroma_peek.records(folder, memory.COLLECTION) == []
        assert index.count() == 2 and index.indexed_files() and index.keyword_index()[0]
        assert memory.all_memories() == []
    assert [f for f in seen if "chroma.sqlite3" in f] == []
    with opened_files() as seen:                                       # and the check does notice both ways
        (folder / "chroma.sqlite3").open("rb").close()
        sqlite3.connect(f"file:{folder}/chroma.sqlite3?mode=ro", uri=True).close()
    assert len([f for f in seen if "chroma.sqlite3" in f]) >= 2


@pytest.fixture
def asked(monkeypatch):
    """The questions for which a helper process was started."""
    seen, run = [], chroma_peek._run
    monkeypatch.setattr(chroma_peek, "_run", lambda f, n, question: seen.append(question) or run(f, n, question))
    return seen


def test_answers_are_kept_until_the_database_changes(notes, tmp_path, asked):
    index, _, folder = notes
    index.upsert_file(tmp_path / "n.md", 1.0)
    for _ in range(3):
        got = chroma_peek.files(folder, index.name)
        assert got == {str(tmp_path / "n.md"): 1.0}
        got.clear()                                                    # a caller's change stays the caller's
    assert asked == ["files"]
    index.upsert_file(tmp_path / "m.md", 2.0)
    assert len(chroma_peek.files(folder, index.name)) == 2 and asked == ["files"] * 2


def test_the_write_ahead_log_counts_as_a_change(notes, tmp_path, asked):
    index, _, folder = notes
    index.upsert_file(tmp_path / "n.md", 1.0)
    wal = folder / "chroma.sqlite3-wal"
    chroma_peek.count(folder, index.name)
    wal.write_bytes(b"")
    os.utime(wal, (1, 1))
    chroma_peek.count(folder, index.name)
    chroma_peek.count(folder, index.name)
    assert len(asked) == 2                                             # it appeared; then nothing changed
    os.utime(wal)
    chroma_peek.count(folder, index.name)
    chroma_peek.count(folder, index.name)
    assert len(asked) == 4                                             # just written: not remembered yet


@pytest.mark.parametrize("helper", ["import sys; sys.exit(3)", "import time; time.sleep(60)", "print('nonsense')",
                                    "print('{\"rows\": 2}'); print(1)", "import os; os.kill(os.getpid(), 9)", None])
def test_chroma_is_asked_when_the_helper_fails(notes, tmp_path, monkeypatch, helper):
    index, _, _ = notes
    index.upsert_file(tmp_path / "n.md", 3.5)
    script = tmp_path / "helper.py"
    if helper:
        script.write_text(helper)
    monkeypatch.setattr(chroma_peek, "HELPER", script)
    monkeypatch.setattr(chroma_peek, "TIMEOUT", dict.fromkeys(("count", "version", "files", "chunks", "records"), 1))
    assert index.count() == 2 and index.indexed_files() == {str(tmp_path / "n.md"): 3.5}
    assert index.keyword_index()[0].top("gamma", 1)


def test_helper_lets_go_of_the_database_before_it_answers(tmp_path):
    """Its answer can be larger than a pipe holds, and the app can't read while Chroma waits to write."""
    file = tmp_path / "chroma.sqlite3"
    db = sqlite3.connect(file, isolation_level=None, timeout=0)        # the tables the question needs
    db.executescript("""CREATE TABLE collections(id, name); INSERT INTO collections VALUES('c', 'x');
        CREATE TABLE segments(id, collection, scope); INSERT INTO segments VALUES('s', 'c', 'METADATA');
        CREATE TABLE embeddings(id, segment_id, embedding_id); INSERT INTO embeddings VALUES(1, 's', 'a:0');
        CREATE TABLE embedding_metadata(id, key, string_value);""")
    db.execute("INSERT INTO embedding_metadata VALUES(1, 'chroma:document', ?)", ("é\n" * 1_000_000,))
    helper = subprocess.Popen([sys.executable, "-I", "-S", str(chroma_peek.HELPER), f"{file.as_uri()}?mode=ro", "x",
                               "chunks"], stdout=subprocess.PIPE)
    try:
        first = helper.stdout.read(1)                                  # it has started to answer, and is now stuck
        db.execute("BEGIN EXCLUSIVE")                                  # "database is locked" if it still reads
        db.execute("COMMIT")
        assert helper.poll() is None
        lines = (first + helper.stdout.read()).splitlines()
    finally:
        helper.kill()
        helper.communicate()
        db.close()
    assert json.loads(lines[0]) == {"rows": 1} and json.loads(lines[1]) == [["a:0", None, "é\n" * 1_000_000]]


def test_loaded_index_searches_after_memory_write_start_no_helper(notes, tmp_path, monkeypatch, asked):
    index, _, folder = notes
    monkeypatch.setattr(store_chroma, "HYBRID", True)
    monkeypatch.setattr(store_chroma, "RERANK", False)
    monkeypatch.setattr(store_chroma, "embed", lambda q, kind: np.array([1.0, 0.0]))
    index.upsert_file(tmp_path / "n.md", 1.0)
    index.warm()
    asked.clear()

    # Write to the separate memory collection in the same chroma.sqlite3 (modifies the WAL)
    mem_col = chromadb.PersistentClient(str(folder)).get_or_create_collection(
        memory.COLLECTION, embedding_function=None)
    mem_col.upsert(ids=["m1"], embeddings=[[1.0, 0.0]], documents=["remember"], metadatas=[{"created": 1.0}])

    assert index.search("alpha", top_k=2)
    assert index.count() == 2
    assert asked == []


def test_click_during_index_loading_does_not_wait_for_chroma(notes, tmp_path, monkeypatch, asked):
    import threading
    index, _, _ = notes
    index.upsert_file(tmp_path / "n.md", 1.0)
    fresh = store_chroma.ChromaIndex("notes", pieces=index.pieces, title=index.title)
    real_col = fresh.collection()                       # handle exists, but first load call hasn't completed yet
    entered, release = threading.Event(), threading.Event()
    real_count = real_col.count

    def slow_count():
        entered.set()
        release.wait(10)
        return real_count()

    monkeypatch.setattr(real_col, "count", slow_count)
    asked.clear()
    loader = threading.Thread(target=fresh.warm, daemon=True)
    loader.start()
    assert entered.wait(5)
    # While warm() is still inside the first col.count(), a UI click calling count() must use the helper and not block
    assert fresh.count() == 2 and asked == ["count"]
    release.set()
    loader.join(10)
    assert not loader.is_alive() and fresh._loaded is True
    monkeypatch.setattr(real_col, "count", real_count)
    asked.clear()
    assert fresh.count() == 2 and asked == []


def test_loaded_count_reflects_writes_from_another_process(notes, tmp_path, asked):
    index, _, folder = notes
    index.upsert_file(tmp_path / "n.md", 1.0)
    index.warm()
    asked.clear()
    assert index.count() == 2 and asked == []

    code = (
        "import chromadb; "
        f"c = chromadb.PersistentClient({str(folder)!r}); "
        f"col = c.get_or_create_collection({index.name!r}, embedding_function=None); "
        "col.upsert(ids=['other:0', 'other:1'], embeddings=[[0.0, 1.0], [1.0, 0.0]], "
        "documents=['x', 'y'], metadatas=[{'path': 'o.md', 'mtime': 2.0, 'ext': 'md'}] * 2)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-2000:]
    assert index.count() == 4 and asked == []

