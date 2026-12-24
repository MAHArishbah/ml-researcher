"""Answers one read-only question about Chroma's SQLite file, prints it as JSON lines and exits.

Started by chroma_peek.py as `python -I -S chroma_peek_helper.py <file URI> <collection> <question>`, never imported:
it uses only the standard library and none of the app. See chroma_peek.py for why this is a process of its own.
Output: {"rows": number of lines that follow} and then the answer, or {"error": text}. No lines: the tables look
different from what is expected here, so Chroma itself must be asked."""
import json
import sqlite3
import sys

BUSY_SECS = 5                       # wait this long for another program that is just writing
ROWS_PER_LINE = 500
_SEGMENT = ("SELECT s.id FROM segments s JOIN collections c ON s.collection = c.id "
            "WHERE c.name = ? AND s.scope = 'METADATA'")


def count(ask) -> list:
    return [ask("SELECT COUNT(*) FROM embeddings WHERE segment_id = ?")[0][0]]


def version(ask) -> list:
    rows = ask("SELECT m.seq_id, (SELECT COUNT(*) FROM embeddings WHERE segment_id = m.segment_id) "
               "FROM max_seq_id m WHERE m.segment_id = ?")
    if not rows or rows[0][0] is None:
        return []
    seq = rows[0][0]
    return [f"{int.from_bytes(seq, 'big') if isinstance(seq, bytes) else seq}:{rows[0][1]}"]


def files(ask) -> list:
    rows = ask("""
        SELECT p.string_value, t.float_value, t.int_value FROM embeddings e
        JOIN embedding_metadata p ON p.id = e.id AND p.key = 'path'
        JOIN embedding_metadata t ON t.id = e.id AND t.key = 'mtime'
        WHERE e.segment_id = ? AND e.embedding_id LIKE '%:0' ORDER BY e.id""")      # Chroma's own order
    if not rows or any(p is None or (f is None and i is None) for p, f, i in rows):
        return []                                        # empty is worth asking Chroma about too
    return [{p: i if f is None else f for p, f, i in rows}]


def chunks(ask) -> list:
    rows = ask("""
        SELECT e.embedding_id, x.string_value, d.string_value FROM embeddings e
        JOIN embedding_metadata d ON d.id = e.id AND d.key = 'chroma:document'
        LEFT JOIN embedding_metadata x ON x.id = e.id AND x.key = 'ext'
        WHERE e.segment_id = ? ORDER BY e.id""")
    if any(d is None for _, _, d in rows):
        return []
    return [rows[i:i + ROWS_PER_LINE] for i in range(0, len(rows), ROWS_PER_LINE)]


def records(ask) -> list:
    rows = ask("""
        SELECT e.embedding_id, m.key, m.string_value, m.int_value, m.float_value, m.bool_value FROM embeddings e
        JOIN embedding_metadata m ON m.id = e.id WHERE e.segment_id = ? ORDER BY e.id""")
    out: dict = {}
    for i, key, s, n, f, b in rows:
        rec = out.setdefault(i, {})
        rec[key] = next((v for v in (s, n, f, None if b is None else bool(b)) if v is not None), None)
    return [[(i, rec.pop("chroma:document", None), rec) for i, rec in out.items()]]


QUESTIONS = {f.__name__: f for f in (count, version, files, chunks, records)}


def answer(uri: str, name: str, question: str) -> list:
    conn = sqlite3.connect(uri, uri=True, timeout=BUSY_SECS)
    try:
        segments = conn.execute(_SEGMENT, (name,)).fetchall()
        if len(segments) != 1:                           # not created yet, or the same name in two databases
            return []
        return QUESTIONS[question](lambda sql: conn.execute(sql, segments[0]).fetchall())
    finally:
        conn.close()


def main() -> None:
    try:
        lines = answer(*sys.argv[1:4])
        lines = [{"rows": len(lines)}, *lines]
    except sqlite3.Error as e:
        lines = [{"error": f"{type(e).__name__}: {e}"}]
    # The database is closed by now. That matters: the app can only read this pipe while none of its threads is
    # inside a Chroma write, and such a write may be waiting for us to let go of the database.
    for line in lines:
        sys.stdout.buffer.write(json.dumps(line, ensure_ascii=False).encode() + b"\n")


if __name__ == "__main__":
    main()
