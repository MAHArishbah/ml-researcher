"""Read-only shortcuts into Chroma's SQLite file, for questions that don't need the vector index.

Any call on a Chroma collection, even count(), first loads its whole HNSW index (~7 s and ~400 MB for the notes), and
reading the metadata of 44k chunks through the API takes ~40 s. The same facts take milliseconds in SQL.
This relies on Chroma's table layout (checked with chromadb 1.5), so every function returns None when anything looks
different, and the caller then asks Chroma itself. The file is opened read-only: nothing here can change the index.

The SQL runs in a small process of its own (chroma_peek_helper.py), and this process must never open chroma.sqlite3,
not even to read it. Chroma brings its own copy of SQLite, and two copies in one process break each other's file locks
(sqlite.org/howtocorrupt.html). A read here could also freeze the app: a Chroma write keeps Python's global lock while
it waits for another program's write, that program waited for our read to end, and our read for the global lock.
Answers are remembered until the size or modified time of the database changes, which only needs a stat()."""
import json
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path

log = logging.getLogger("ml_researcher.chroma_peek")
HELPER = Path(__file__).with_name("chroma_peek_helper.py")
TIMEOUT = {"chunks": 120}           # s; every other question gets 30. After that the helper is stopped
_answers: dict = {}                 # (file, collection, question) -> (stamp, the helper's answer, still as JSON)
_locks: dict = {}                   # the same key -> Lock: several searches at once start one helper, not several


def _stamp(file: Path) -> tuple | None:
    """(size, modified time) of the database and of its write-ahead log, if there is one. Opens neither."""
    try:
        db = file.stat()
    except OSError:
        return None
    try:
        wal = file.with_name(file.name + "-wal").stat()
    except OSError:
        return db.st_size, db.st_mtime_ns, None, None
    return db.st_size, db.st_mtime_ns, wal.st_size, wal.st_mtime_ns


def _run(file: Path, name: str, question: str) -> list | None:
    """The helper's answer as JSON lines ([] = the tables look different); None if it failed or took too long."""
    try:
        done = subprocess.run([sys.executable, "-I", "-S", str(HELPER), f"{file.resolve().as_uri()}?mode=ro", name,
                               question], stdin=subprocess.DEVNULL, capture_output=True,
                              timeout=TIMEOUT.get(question, 30))
        lines = done.stdout.splitlines() if done.returncode == 0 else []
        head = json.loads(lines[0]) if lines else {"error": f"exit code {done.returncode}"}
        if head.get("rows") == len(lines) - 1:
            return lines[1:]
        why = head.get("error", "incomplete answer")
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        why = f"{type(e).__name__}"
    log.info("chroma peek failed, asking Chroma instead: %s", why)
    return None


def _query(folder: Path, name: str, question: str) -> list | None:
    """The answer as a list of decoded lines, new objects on every call; None if it can't be answered."""
    file = Path(folder) / "chroma.sqlite3"
    key = (str(file), name, question)
    with _locks.setdefault(key, threading.Lock()):
        stamp = _stamp(file)                             # before asking: a write in between only costs a second look
        if stamp is None:
            return None
        kept = _answers.get(key)
        if kept and kept[0] == stamp:
            lines = kept[1]
        else:
            _answers.pop(key, None)
            lines = _run(file, name, question)
            if lines is None:
                return None
            # Not kept: the text of all chunks (~50 MB, only needed to build the keyword index), and anything read
            # just after a write to a write-ahead log, which is modified a moment before readers can see the write.
            if question != "chunks" and (stamp[3] is None or time.time_ns() - stamp[3] > 5e9):
                _answers[key] = (stamp, lines)
    return [json.loads(line) for line in lines] or None


def count(folder: Path, name: str) -> int | None:
    got = _query(folder, name, "count")
    return got[0] if got else None


def version(folder: Path, name: str) -> str | None:
    """Changes with every write to this collection, by any process: its last write number + its chunk count."""
    got = _query(folder, name, "version")
    return got[0] if got else None


def files(folder: Path, name: str) -> dict | None:
    """path -> mtime of every indexed file, from each file's first chunk (all chunks of a file carry the same)."""
    got = _query(folder, name, "files")
    return got[0] if got else None


def chunks(folder: Path, name: str) -> list | None:
    """[(chunk id, file extension, text)] of every chunk, in Chroma's own order."""
    got = _query(folder, name, "chunks")
    return [tuple(row) for part in got for row in part] if got else None


def records(folder: Path, name: str) -> list | None:
    """[(id, document, metadata)] of a small collection (long-term memory)."""
    got = _query(folder, name, "records")
    return [tuple(row) for row in got[0]] if got else None
