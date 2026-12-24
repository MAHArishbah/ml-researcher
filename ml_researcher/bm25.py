"""Compact BM25: the same scores as rank_bm25.BM25Okapi, bit for bit, from an inverted index in numpy arrays.

rank_bm25 keeps one dict per chunk and walks all of them for every query word. Here each word points at the chunks
that hold it, so a query touches only those, and the whole index is a few flat arrays that can be saved and
memory-mapped (a restart then loads it instead of re-reading and re-tokenizing every chunk)."""
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
from array import array
from pathlib import Path

import numpy as np

K1, B, EPSILON = 1.5, 0.75, 0.25            # rank_bm25's defaults
FORMAT = 2                                  # 2: `current` also holds a checksum of every other file
ABANDONED_SECS = 3600                       # a save takes seconds: a folder this old is left over from one cut off


class Bm25Arrays:
    """arrays: terms (sorted ascii words, joined), term_at (offsets), idf, post_at (offsets), post_doc, post_tf,
    doc_len"""

    def __init__(self, arrays: dict):
        self.__dict__.update(arrays)
        self.size = len(self.doc_len)
        total_len = int(self.doc_len.sum()) if self.size else 0
        if self.size and total_len:
            # computed exactly as rank_bm25 does, once instead of per query word
            avgdl = total_len / self.size
            self._norm = K1 * (1 - B + B * np.asarray(self.doc_len, dtype=np.int64) / avgdl)
        else:
            self._norm = np.zeros(self.size, dtype=np.float64)

    @classmethod
    def build(cls, token_lists) -> "Bm25Arrays":
        """token_lists may be a generator: the tokens of only one chunk are in memory at a time."""
        ids, docs, tfs, term_of, doc_len = {}, array("i"), array("i"), array("i"), array("i")
        for n, toks in enumerate(token_lists):
            doc_len.append(len(toks))
            freq = {}
            for w in toks:
                freq[w] = freq.get(w, 0) + 1
            for w, f in freq.items():
                term_of.append(ids.setdefault(w, len(ids)))       # numbered by first appearance, like rank_bm25
                docs.append(n)
                tfs.append(f)
        size = len(doc_len)
        term_of, docs, tfs = (np.frombuffer(a, dtype=np.int32) if a else np.empty(0, np.int32)
                              for a in (term_of, docs, tfs))
        nd = np.bincount(term_of, minlength=len(ids))
        # same operations in the same order as BM25Okapi._calc_idf, so the floats are identical
        logs = {}
        idf, total = [], 0
        for f in nd.tolist():
            if f not in logs:
                logs[f] = math.log(size - f + 0.5) - math.log(f + 0.5)
            idf.append(logs[f])
            total += logs[f]
        eps = EPSILON * (total / len(idf)) if idf else 0.0
        idf = np.array([eps if x < 0 else x for x in idf], dtype=np.float64)
        words = [w.encode() for w in ids]
        order = sorted(range(len(words)), key=words.__getitem__)
        rank = np.empty(len(words), np.int32)
        rank[order] = np.arange(len(words), dtype=np.int32)
        by_term = np.argsort(rank[term_of], kind="stable")        # stable: chunks stay in order within a word
        at = lambda lens: np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        return cls({"terms": np.frombuffer(b"".join(words[i] for i in order), dtype=np.uint8),
                    "term_at": at([len(words[i]) for i in order]), "idf": idf[order],
                    "post_at": at(nd[order]), "post_doc": docs[by_term], "post_tf": tfs[by_term],
                    "doc_len": np.frombuffer(doc_len, dtype=np.int32) if doc_len else np.empty(0, np.int32)})

    NAMES = ("terms", "term_at", "idf", "post_at", "post_doc", "post_tf", "doc_len")

    def _find(self, word: str) -> int:
        w, lo, hi = word.encode(), 0, len(self.term_at) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            t = self.terms[self.term_at[mid]:self.term_at[mid + 1]].tobytes()
            if t < w:
                lo = mid + 1
            elif t == w:
                return mid
            else:
                hi = mid
        return -1

    def postings(self, word: str):
        i = self._find(word)
        if i < 0:
            return None
        a, b = self.post_at[i], self.post_at[i + 1]
        return self.idf[i], self.post_doc[a:b], self.post_tf[a:b]

    def get_scores(self, query: list) -> np.ndarray:
        score = np.zeros(self.size)
        for q in query:
            if (p := self.postings(q)) is not None:
                idf, docs, tf = p
                f = np.asarray(tf, dtype=np.int64)
                score[docs] += idf * (f * (K1 + 1) / (f + self._norm[docs]))
        return score

    def overlaps(self, query: set) -> np.ndarray:
        """Per chunk: how many of its tokens are in the query (repeats counted)."""
        out = np.zeros(self.size, dtype=np.int64)
        for q in query:
            if (p := self.postings(q)) is not None:
                out[p[1]] += p[2]
        return out


FILES = (*(f"{n}.npy" for n in Bm25Arrays.NAMES), "ids.json")


@contextlib.contextmanager
def _synced(path: Path):
    """A new file, flushed and fsynced at the end: `current` must never point at data a power cut can still lose."""
    with path.open("wb") as f:
        yield f
        f.flush()
        os.fsync(f.fileno())


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _version_in_use(folder: Path) -> Path | None:
    """The folder that `current` points at. None if there is none, or if load() could never use it."""
    try:
        return _version(folder, json.loads((folder / "current").read_text())["dir"])
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return None


def _version(folder: Path, name: str) -> Path:
    """The version folder of this name. Only a plain name that save() can have made, never a path to somewhere else."""
    if not re.fullmatch(r"v\w+", name, re.ASCII) or (folder / name).is_symlink():
        raise ValueError(f"not a version folder: {name!r}")
    return folder / name


def _remove_abandoned(folder: Path) -> None:
    """What saves left behind that were cut off, or failed before save() cleaned up. A folder that changed lately may
    be another process's, still being written."""
    with contextlib.suppress(OSError):                      # `current` can't be read right now: delete nothing
        in_use = _version_in_use(folder)
        for d in folder.glob("v*"):
            with contextlib.suppress(OSError):
                changed = max(p.stat().st_mtime for p in (d, *d.iterdir()))
                if d != in_use and time.time() - changed > ABANDONED_SECS:
                    shutil.rmtree(d, ignore_errors=True)


def save(folder: Path, key: str, arrays: Bm25Arrays, ids: list, exts: list) -> None:
    """Write one .npy per array into a fresh folder, then point `current`, which also holds the checksum of each
    file, at it (atomic: readers see old or new). If that fails, the fresh folder is deleted and the old one stays."""
    folder.mkdir(parents=True, exist_ok=True)
    _remove_abandoned(folder)                     # first: this save may need the space
    new = Path(tempfile.mkdtemp(prefix="v", dir=folder))
    try:
        for n in Bm25Arrays.NAMES:
            with _synced(new / f"{n}.npy") as f:
                np.save(f, getattr(arrays, n))
        with _synced(new / "ids.json") as f:
            f.write(json.dumps({"ids": ids, "exts": exts}).encode())
        current = {"format": FORMAT, "key": key, "dir": new.name,
                   "sha256": {name: _sha256(new / name) for name in FILES}}
        tmp = new / "current"
        with _synced(tmp) as f:
            f.write(json.dumps(current).encode())
        old = _version_in_use(folder)
        os.replace(tmp, folder / "current")
    except BaseException:                         # also Ctrl+C, which can come just after `current` was replaced
        with contextlib.suppress(OSError):
            if _version_in_use(folder) != new:
                shutil.rmtree(new, ignore_errors=True)
        raise
    if old and old != new:                        # a process that still maps the old version keeps it until it exits
        shutil.rmtree(old, ignore_errors=True)


def load(folder: Path, key: str):
    """(arrays, ids, exts) saved under exactly this key, else None. Every file must match its checksum: changed
    numbers would otherwise load without an error and quietly change the ranking."""
    try:
        cur = json.loads((folder / "current").read_text())
        if cur["format"] != FORMAT or cur["key"] != key:
            return None
        d = _version(folder, cur["dir"])
        if any(_sha256(d / name) != cur["sha256"][name] for name in FILES):
            return None
        arrays = {n: np.load(d / f"{n}.npy", mmap_mode="r", allow_pickle=False) for n in Bm25Arrays.NAMES}
        meta = json.loads((d / "ids.json").read_text())
        if len(meta["ids"]) != len(arrays["doc_len"]) or len(meta["exts"]) != len(meta["ids"]):
            return None
        return Bm25Arrays(arrays), meta["ids"], meta["exts"]
    except (OSError, EOFError, ValueError, KeyError, TypeError):      # missing or damaged: build it again
        return None
