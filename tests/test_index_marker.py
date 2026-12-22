"""The keyword index notices ingests by other processes, once per run and never because of memory writes."""
import os
import signal
import sys
import time
from types import SimpleNamespace

import chromadb
import numpy as np
import pytest

from ml_researcher import ingest, store_chroma


@pytest.fixture
def index(tmp_path, monkeypatch):
    """index(kind) -> (ChromaIndex, its editable chunks), over one database in tmp_path."""
    client = chromadb.PersistentClient(str(tmp_path / "chroma"))
    monkeypatch.setattr(store_chroma, "_chroma", lambda: client)
    monkeypatch.setattr(store_chroma, "CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr(store_chroma, "embed_batch", lambda texts, kind: [np.array([1.0, 0.0])] * len(texts))
    monkeypatch.setattr(store_chroma, "embed", lambda q, kind: np.array([0.0, 1.0]))
    monkeypatch.setattr(store_chroma, "HYBRID", True)
    monkeypatch.setattr(store_chroma, "RERANK", False)

    def make(kind="t_marker"):
        chunks = ["alpha fokker planck", "beta score matching", "gamma langevin"]
        return store_chroma.ChromaIndex(kind, pieces=lambda p: [(c, {}) for c in chunks],
                                        title=lambda p, t, e: t), chunks
    make.client = client
    return make


def _keyword_hits(idx, word: str) -> list:
    return [h["text"] for h in idx.search(word, top_k=3) if h["keyword_hit"]]


def test_same_count_edit_by_another_index_is_found_after_the_run(index, tmp_path):
    (writer, chunks), (reader, _) = index(), index()
    note = tmp_path / "lecture.md"
    writer.upsert_file(note, 1.0)
    assert _keyword_hits(reader, "langevin") == ["gamma langevin"]
    before = reader.keyword_index()[0]

    chunks[2] = "gamma wasserstein"
    assert writer.upsert_file(note, 2.0) == 3
    assert reader.keyword_index()[0] is before                        # not per file: a long ingest would be slow
    writer.mark_ingested()
    assert _keyword_hits(reader, "wasserstein") == ["gamma wasserstein"]
    after = reader.keyword_index()[0]
    assert after is not before and reader.keyword_index()[0] is after       # one rebuild per run


def test_memory_writes_and_other_collections_do_not_rebuild(index, tmp_path):
    (idx, _), (other, _) = index(), index("t_other")
    idx.upsert_file(tmp_path / "lecture.md", 1.0)
    before = idx.keyword_index()[0]
    memories = index.client.get_or_create_collection("ml_memory_t", embedding_function=None)
    memories.add(ids=["m1"], embeddings=[[1.0, 0.0]], documents=["a memory"])
    memories.update(ids=["m1"], metadatas=[{"last_accessed": 1.0}])
    other.mark_ingested()
    assert idx.keyword_index()[0] is before


@pytest.mark.parametrize("event", ["finishes", "file fails", "ctrl-c"])
def test_ingest_marks_the_run_once_even_when_interrupted(tmp_path, monkeypatch, event):
    for n in range(3):
        (tmp_path / f"n{n}.md").write_text("text", encoding="utf-8")
    events = []

    def upsert(path, mtime):
        events.append("file")
        if event == "file fails" and len(events) == 2:
            raise RuntimeError("unreadable file")
        if event == "ctrl-c" and len(events) == 1:
            os.kill(os.getpid(), signal.SIGINT)                       # reaches the main thread, like a real Ctrl-C
            time.sleep(0.5)
            events.append("file stored")
        return 1
    store = SimpleNamespace(indexed_files=dict, upsert_file=upsert, delete_paths=lambda paths: None,
                            count=lambda: 3, mark_ingested=lambda: events.append("marked"))
    monkeypatch.setattr(ingest, "STORE", store)
    monkeypatch.setattr(ingest, "setup_logging", lambda app: None)
    monkeypatch.setattr(ingest.ratelimit, "batch_mode", lambda: None)
    monkeypatch.setattr(sys, "argv", ["ingest", str(tmp_path)])
    if event == "ctrl-c":
        old = signal.signal(signal.SIGINT, signal.default_int_handler)     # a shell's background job ignores SIGINT
        try:
            with pytest.raises(KeyboardInterrupt):
                ingest.main()
        finally:
            signal.signal(signal.SIGINT, old)
    else:
        ingest.main()
    assert events.count("marked") == 1 and events[-1] == "marked"        # after the files still being stored
