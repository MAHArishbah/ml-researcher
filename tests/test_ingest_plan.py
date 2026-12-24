"""An unchanged file is never embedded again, and a changed one always is."""
import math
from types import SimpleNamespace

from ml_researcher import ingest


def test_only_new_and_really_changed_files_are_indexed(tmp_path, monkeypatch):
    now = 1787139771.1106687
    stored = {"same": now, "last_digit_up": math.nextafter(now, math.inf), "last_digit_down": math.nextafter(now, 0),
              "edited_1ms_later": now - 0.001, "restored_older": now + 3600}
    files = []
    for name in (*stored, "new"):
        (tmp_path / name).write_text("x")
        files.append({"path": str(tmp_path / name), "mtime": now})
    monkeypatch.setattr(ingest, "STORE", SimpleNamespace(
        indexed_files=lambda: {str(tmp_path / n): t for n, t in stored.items()}))
    state = {"files": files, "roots": [str(tmp_path)]}
    out = ingest.plan(state)
    assert {f["path"].rsplit("/", 1)[-1] for f in out["todo"]} == {"edited_1ms_later", "restored_older", "new"}
    assert out["skipped"] == 3 and out["gone"] == []
    assert len(ingest.plan({**state, "force": True})["todo"]) == 6


def test_noop_ingest_never_loads_vector_index_and_rebuilds_deleted_bm25(tmp_path, monkeypatch):
    import shutil
    import sys

    import chromadb
    import numpy as np

    from ml_researcher import bm25, chroma_peek, store_chroma

    chroma_dir = tmp_path / "chroma"
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    note = notes_dir / "paper.md"
    note.write_text("# Flow Matching\n" + "Vector fields and ODEs. " * 20)

    client = chromadb.PersistentClient(str(chroma_dir))
    monkeypatch.setattr(store_chroma, "_chroma", lambda: client)
    monkeypatch.setattr(store_chroma, "CHROMA_DIR", chroma_dir)
    monkeypatch.setattr(store_chroma, "embed_batch", lambda texts, kind: [np.array([1.0, 0.0])] * len(texts))

    seed = store_chroma.notes_index("notes", False)
    seed.upsert_file(note, note.stat().st_mtime)
    seed.keyword_index()
    bm25_dir = chroma_dir / f"{seed.name}.bm25"
    version = chroma_peek.version(chroma_dir, seed.name)
    assert version and bm25.load(bm25_dir, version) is not None

    def run_noop():
        fresh = store_chroma.notes_index("notes", False)
        monkeypatch.setattr(fresh, "collection", lambda: (_ for _ in ()).throw(AssertionError("loaded vector index")))
        monkeypatch.setattr(ingest, "STORE", fresh)
        monkeypatch.setattr(ingest, "setup_logging", lambda app: None)
        monkeypatch.setattr(ingest.ratelimit, "batch_mode", lambda: None)
        monkeypatch.setattr(ingest.pdfworker, "use", lambda: None)
        monkeypatch.setattr(sys, "argv", ["ingest", str(notes_dir)])
        ingest.main()
        assert fresh._col is None

    # 1) No changes and saved BM25 is intact -> never loads the vector index
    run_noop()

    # 2) Delete the saved BM25 copy and run ingest again with no file changes -> rebuilds it without loading HNSW
    shutil.rmtree(bm25_dir)
    assert bm25.load(bm25_dir, version) is None
    run_noop()
    rebuilt = bm25.load(bm25_dir, version)
    assert rebuilt is not None and len(rebuilt[1]) > 0

