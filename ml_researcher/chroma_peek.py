"""Read-only shortcuts into Chroma's SQLite file, for questions that don't need the vector index.

Any call on a Chroma collection, even count(), first loads its whole HNSW index (~7 s and ~400 MB for the notes), and
reading the metadata of 44k chunks through the API takes ~40 s. The same facts take milliseconds in SQL.
This relies on Chroma's table layout (checked with chromadb 1.5), so every function returns None when anything looks
different, and the caller then asks Chroma itself. The file is opened read-only: nothing here can change the index."""
import contextlib
import logging
import sqlite3
from pathlib import Path

log = logging.getLogger("ml_researcher.chroma_peek")
_SEGMENT = ("SELECT s.id FROM segments s JOIN collections c ON s.collection = c.id "
            "WHERE c.name = ? AND s.scope = 'METADATA'")


def _query(folder: Path, name: str, sql: str, args: tuple = ()) -> list | None:
    """Rows of `sql`, whose first parameter is the collection's metadata segment id; None if it can't be answered."""
    file = Path(folder) / "chroma.sqlite3"
    if not file.is_file():
        return None
    try:
        with contextlib.closing(sqlite3.connect(f"{file.resolve().as_uri()}?mode=ro", uri=True, timeout=5)) as conn:
            segments = conn.execute(_SEGMENT, (name,)).fetchall()
            if len(segments) != 1:                      # not created yet, or the same name in two databases
                return None
            return conn.execute(sql, (segments[0][0], *args)).fetchall()
    except sqlite3.Error as e:
        log.info("chroma peek failed, asking Chroma instead: %s", e)
        return None


def count(folder: Path, name: str) -> int | None:
    rows = _query(folder, name, "SELECT COUNT(*) FROM embeddings WHERE segment_id = ?")
    return rows[0][0] if rows else None


def version(folder: Path, name: str) -> str | None:
    """Changes with every write to this collection, by any process: its last write number + its chunk count."""
    rows = _query(folder, name, "SELECT m.seq_id, (SELECT COUNT(*) FROM embeddings WHERE segment_id = m.segment_id) "
                                "FROM max_seq_id m WHERE m.segment_id = ?")
    if not rows or rows[0][0] is None:
        return None
    seq = rows[0][0]
    return f"{int.from_bytes(seq, 'big') if isinstance(seq, bytes) else seq}:{rows[0][1]}"


def files(folder: Path, name: str) -> dict | None:
    """path -> mtime of every indexed file, from each file's first chunk (all chunks of a file carry the same)."""
    rows = _query(folder, name, """
        SELECT p.string_value, t.float_value, t.int_value FROM embeddings e
        JOIN embedding_metadata p ON p.id = e.id AND p.key = 'path'
        JOIN embedding_metadata t ON t.id = e.id AND t.key = 'mtime'
        WHERE e.segment_id = ? AND e.embedding_id LIKE '%:0' ORDER BY e.id""")      # Chroma's own order
    if not rows or any(p is None or (f is None and i is None) for p, f, i in rows):
        return None                                      # empty is worth asking Chroma about too
    return {p: i if f is None else f for p, f, i in rows}


def chunks(folder: Path, name: str) -> list | None:
    """[(chunk id, file extension, text)] of every chunk, in Chroma's own order."""
    rows = _query(folder, name, """
        SELECT e.embedding_id, x.string_value, d.string_value FROM embeddings e
        JOIN embedding_metadata d ON d.id = e.id AND d.key = 'chroma:document'
        LEFT JOIN embedding_metadata x ON x.id = e.id AND x.key = 'ext'
        WHERE e.segment_id = ? ORDER BY e.id""")
    if not rows or any(d is None for _, _, d in rows):
        return None
    return rows


def records(folder: Path, name: str) -> list | None:
    """[(id, document, metadata)] of a small collection (long-term memory)."""
    rows = _query(folder, name, """
        SELECT e.embedding_id, m.key, m.string_value, m.int_value, m.float_value, m.bool_value FROM embeddings e
        JOIN embedding_metadata m ON m.id = e.id WHERE e.segment_id = ? ORDER BY e.id""")
    if rows is None:
        return None
    out: dict = {}
    for i, key, s, n, f, b in rows:
        rec = out.setdefault(i, {})
        rec[key] = next((v for v in (s, n, f, None if b is None else bool(b)) if v is not None), None)
    return [(i, rec.pop("chroma:document", None), rec) for i, rec in out.items()]
