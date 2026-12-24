"""Local backend: ChromaDB (HNSW, cosine) + optional BM25 hybrid search + Cohere rerank.

One Chroma database (CHROMA_DIR), one collection per index:
  NOTES  ml_notes_<model>_<dim>  your notes and books   (module functions below: count, search, ...)
  code   ml_code_<model>_<dim>   your own code          (codeindex.py builds a second ChromaIndex)
Each index has its own BM25 keyword index, so code and notes never compete for the same top-k slots.
"""
import contextlib
import hashlib
import logging
import threading
import time
from pathlib import Path

from . import bm25, chroma_peek
from . import rerank as reranker
from .config import (
    CHROMA_DIR,
    CONTEXT_HEADERS,
    EMBED_DIM,
    EMBED_MODEL,
    HNSW_EF_SEARCH,
    HYBRID,
    RERANK,
    RERANK_CANDIDATES,
    read_json,
    write_json,
)
from .context import doc_summary, embed_text
from .embeddings import embed, embed_batch
from .hybrid import KeywordIndex, rrf, tokenize
from .llm import auth_wait_s
from .readers import read_sections, section_chunks

log = logging.getLogger("ml_researcher.store_chroma")
GET_PAGE = 5000                   # one unpaged get() fails past ~32k chunks (SQLite "too many SQL variables")
EXTRA_FIELDS = ("symbol", "line", "lang", "rel_path")   # optional per-chunk metadata (code index) returned by search
_client, _client_lock = None, threading.Lock()


def _chroma():
    global _client
    with _client_lock:
        if _client is None:
            import chromadb  # ~3 s: only when the vector index is needed
            _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _client


class ChromaIndex:
    """One collection + its BM25 index.
    pieces(path) -> [(text, extra metadata)] decides how a file is split; title(path, text, extra) is the
    document prefix that is embedded (the model places a query near the passage that answers it)."""

    def __init__(self, kind: str, pieces, title):
        self.name = f"ml_{kind}_{EMBED_MODEL}_{EMBED_DIM}"          # new model/dim -> new collection
        self.pieces, self.title = pieces, title
        self._col, self._loaded, self._kw, self._gen = None, False, None, 0   # col; index loaded; kw; writes
        self._col_lock, self._kw_lock = threading.Lock(), threading.Lock()

    def collection(self):
        with self._col_lock:
            if self._col is None:
                self._col = _chroma().get_or_create_collection(
                    name=self.name,
                    configuration={"hnsw": {"space": "cosine", "ef_construction": 200,
                                            "max_neighbors": 16, "ef_search": HNSW_EF_SEARCH}},
                    embedding_function=None)                        # we supply Gemini vectors
                with contextlib.suppress(Exception):
                    self._col.modify(configuration={"hnsw": {"ef_search": HNSW_EF_SEARCH}})
        return self._col

    def count(self) -> int:
        if self._loaded and self._col is not None:
            return self._col.count()
        n = chroma_peek.count(CHROMA_DIR, self.name)
        if n is not None:
            return n
        n = self.collection().count()
        self._loaded = True
        return n

    def get_all(self, include: list) -> dict:
        """col.get() of every chunk, fetched in pages. Returns {"ids": [...], <field>: [...] for each include}."""
        col, out, offset = self.collection(), {"ids": [], **{f: [] for f in include}}, 0
        while True:
            page = col.get(include=include, limit=GET_PAGE, offset=offset)
            for f in out:
                out[f].extend(page[f])
            if len(page["ids"]) < GET_PAGE:
                return out
            offset += GET_PAGE

    def indexed_files(self) -> dict:
        """path -> mtime for every stored file."""
        if (files := chroma_peek.files(CHROMA_DIR, self.name)) is not None:
            return files
        return {m["path"]: m["mtime"] for m in self.get_all(["metadatas"])["metadatas"]}

    def delete_paths(self, paths) -> None:
        paths = list(paths)
        if paths:
            self.collection().delete(where={"path": {"$in": paths}})
            self._loaded = True
            with self._kw_lock:
                self._gen += 1
                self._kw = None

    def upsert_file(self, p: Path, mtime: float) -> int:
        """(Re)index one file. Returns chunks stored; 0 means no extractable text."""
        pieces = list(self.pieces(p))
        vecs = [v.tolist() for v in embed_batch([self.title(p, *tx) for tx in pieces], kind="doc")] if pieces else []
        col = self.collection()
        col.delete(where={"path": str(p)})
        with self._kw_lock:
            self._gen += 1
            self._kw = None
        if not pieces:
            return 0
        fid = hashlib.sha1(str(p).encode()).hexdigest()[:16]
        col.upsert(
            ids=[f"{fid}:{j}" for j in range(len(pieces))],
            embeddings=vecs,
            documents=[t for t, _ in pieces],
            metadatas=[{"path": str(p), "name": p.name, "ext": p.suffix.lower().lstrip("."), "chunk": j,
                        "mtime": mtime, **extra} for j, (_, extra) in enumerate(pieces)])
        self._loaded = True
        with self._kw_lock:                     # a search between delete and upsert may have cached the gap
            self._gen += 1
            self._kw = None
        return len(pieces)

    def warm(self) -> None:
        """Load the vector and keyword indexes now, so the first search doesn't wait for them."""
        n = self.collection().count()
        self._loaded = True
        if n and HYBRID:
            self.keyword_index()

    def _marker(self) -> Path:
        return CHROMA_DIR / f"{self.name}.ingested.json"

    def mark_ingested(self) -> None:
        """Tell other processes that an ingest run changed this collection: their next search rebuilds BM25.
        Call it once per run, not per file: a rebuild takes ~13 s, so a long ingest would slow every search."""
        write_json(self._marker(), {"finished_ns": time.time_ns()})

    def keyword_index(self):
        """BM25 over all stored chunks + {id: ext}; rebuilt when the chunk count changes, this process wrote to the
        collection, or an ingest run finished anywhere (an edited file can keep the same count). Not keyed on the
        database file: long-term memory writes to the same Chroma database on every turn, which would force a
        ~13 s rebuild of the 44k-chunk index on the next search."""
        with self._kw_lock:
            stamp = (read_json(self._marker()).get("finished_ns"), self.count(), self._gen)   # before the chunks
            if self._kw is None or self._kw[0] != stamp:
                self._kw = (stamp, *self._load_keywords())
            return self._kw[1], self._kw[2]

    def _load_keywords(self) -> tuple:
        """(KeywordIndex, {id: ext}) from the copy saved next to the database if nothing was written to this
        collection since (any process), else built from the stored chunks and saved for the next start."""
        folder, version = CHROMA_DIR / f"{self.name}.bm25", chroma_peek.version(CHROMA_DIR, self.name)
        if version and (saved := bm25.load(folder, version)):
            arrays, ids, exts = saved
            return KeywordIndex.of(ids, arrays), dict(zip(ids, exts, strict=True))
        if (rows := chroma_peek.chunks(CHROMA_DIR, self.name)) is None:
            data = self.get_all(["documents", "metadatas"])
            rows = [(i, m.get("ext", ""), d) for i, m, d in zip(data["ids"], data["metadatas"], data["documents"],
                                                               strict=True)]
        ids, exts = [r[0] for r in rows], [r[1] or "" for r in rows]
        if not ids:
            return KeywordIndex([], []), {}
        arrays = bm25.Bm25Arrays.build(tokenize(r[2]) for r in rows)
        if version:
            with contextlib.suppress(OSError):               # a full or read-only disk only costs the shortcut
                bm25.save(folder, version, arrays, ids, exts)
        return KeywordIndex.of(ids, arrays), dict(zip(ids, exts, strict=True))

    def search(self, query: str, top_k: int = 5, file_type: str = "", alternates: tuple = (),
               neighbors: int = 0) -> list:
        """Vector + BM25 (RRF-fused) -> top RERANK_CANDIDATES -> Cohere rerank -> top_k full chunks.
        Without a Cohere key (or if the rerank call fails) the fused order is kept.
        alternates: other wordings of the query (expand.rewrites); each adds a vector and a BM25 ranking to
        the fusion, and the reranker still judges against the original query.
        neighbors: the best `neighbors` hits also get the chunks just before and after them (see with_neighbors).
        HYBRID / RERANK are read from this module on every call (the eval switches them)."""
        t_total = time.monotonic()
        auth_s = embed_s = index_load_s = keyword_s = rerank_s = 0.0
        t0 = time.monotonic()
        col = self.collection()
        ext = file_type.lower().lstrip(".")
        use_rerank = RERANK and reranker.available()
        n_cands = max(top_k, RERANK_CANDIDATES) if use_rerank else top_k
        n_items = col.count()
        self._loaded = True
        pool = min(max(n_cands * 2, 20), n_items)                   # candidates per retriever before fusion
        index_load_s += time.monotonic() - t0
        if pool == 0:
            self._log_search(0, auth_s, embed_s, index_load_s, keyword_s, rerank_s, time.monotonic() - t_total)
            return []
        rankings, lookup, sims, kw_ids = [], {}, {}, []
        for n, q in enumerate((query, *alternates)):
            a0, te = auth_wait_s(), time.monotonic()
            q_vec = embed(q, kind="query").tolist()
            a_delta = auth_wait_s() - a0
            auth_s += a_delta
            embed_s += max(0.0, (time.monotonic() - te) - a_delta)
            res = col.query(query_embeddings=[q_vec],
                            n_results=pool, where={"ext": ext} if ext else None,
                            include=["documents", "metadatas", "distances"])
            ids = res["ids"][0]
            rankings.append(ids)
            lookup.update({i: (d, m) for i, d, m in zip(ids, res["documents"][0], res["metadatas"][0], strict=True)})
            if n == 0:                                              # similarity to the user's own wording
                sims = {i: round(1 - dist, 3) for i, dist in zip(ids, res["distances"][0], strict=True)}
            if HYBRID:
                tk0 = time.monotonic()
                kw, exts = self.keyword_index()
                index_load_s += time.monotonic() - tk0
                tk1 = time.monotonic()
                # with a file type, rank the whole index THEN filter (BM25 scores every chunk anyway): filtering
                # only the global top `pool` came back empty whenever other file types filled it
                ranked_kw = kw.top(q, len(kw.ids) if ext else pool)
                q_kw = [i for i in ranked_kw if not ext or exts.get(i) == ext][:pool]
                keyword_s += time.monotonic() - tk1
                rankings.append(q_kw)
                kw_ids += q_kw
        ranked = (rrf(rankings) if len(rankings) > 1 else rankings[0])[:n_cands]
        missing = [i for i in ranked if i not in lookup]            # BM25-only hits not already returned by col.query
        if missing:
            got = col.get(ids=missing, include=["documents", "metadatas"])
            lookup.update({i: (d, m) for i, d, m in zip(got["ids"], got["documents"], got["metadatas"], strict=True)})
            ranked = [i for i in ranked if i in lookup]

        scores = {}
        if use_rerank and len(ranked) > 1:
            tr0 = time.monotonic()
            order = reranker.rerank(query, [f"{lookup[i][1]['name']}\n{lookup[i][0]}" for i in ranked], top_k)
            rerank_s += time.monotonic() - tr0
            if order:
                scores = {ranked[j]: s for j, s in order}
                ranked = [ranked[j] for j, _ in order]
        ranked = ranked[:top_k]

        kw_set = set(kw_ids)
        hits = [{"id": i, "name": lookup[i][1]["name"], "path": lookup[i][1]["path"], "chunk": lookup[i][1]["chunk"],
                 **{f: lookup[i][1][f] for f in EXTRA_FIELDS if f in lookup[i][1]},
                 "vector_similarity": sims.get(i), "keyword_hit": i in kw_set, "rerank_score": scores.get(i),
                 "text": lookup[i][0]} for i in ranked]
        out = self.with_neighbors(hits, neighbors) if neighbors else hits
        self._log_search(len(out), auth_s, embed_s, index_load_s, keyword_s, rerank_s, time.monotonic() - t_total)
        return out

    def _log_search(self, hits: int, auth_s: float, embed_s: float, index_load_s: float,
                    keyword_s: float, rerank_s: float, total_s: float) -> None:
        ms = lambda s: round(s * 1000)
        fields = {
            "event": "notes_search" if self.name.startswith("ml_notes") else "index_search",
            "index": self.name, "hits": hits,
            "auth_ms": ms(auth_s), "embed_ms": ms(embed_s), "index_load_ms": ms(index_load_s),
            "keyword_ms": ms(keyword_s), "rerank_ms": ms(rerank_s), "total_ms": ms(total_s),
        }
        log.info(
            "search %s hits=%d auth_ms=%d embed_ms=%d index_load_ms=%d keyword_ms=%d rerank_ms=%d total_ms=%d",
            self.name, hits, fields["auth_ms"], fields["embed_ms"], fields["index_load_ms"],
            fields["keyword_ms"], fields["rerank_ms"], fields["total_ms"],
            extra={"json_fields": fields},
        )

    def with_neighbors(self, hits: list, n: int) -> list:
        """Small-to-big: search matched small chunks, but the best n hits are returned with the chunk before and
        after them (same file), merged without the 300-character overlap, so the model gets the whole passage
        (the definition before a formula, the end of a derivation). Local reads only, no model calls.
        "text" becomes the wider passage; "chunk" stays the matched chunk (the eval scores ids, not text)."""
        top = hits[:n]
        want = []
        for h in top:
            fid, j = h["id"].rsplit(":", 1)
            want += [f"{fid}:{int(j) - 1}", f"{fid}:{int(j) + 1}"]
        want = list(dict.fromkeys(want))          # adjacent hits share a neighbour; Chroma rejects duplicate ids
        got = self.collection().get(ids=want, include=["documents"]) if want else {"ids": [], "documents": []}
        near = dict(zip(got["ids"], got["documents"], strict=True))
        out = []
        for rank, h in enumerate(hits):
            if rank < n:
                fid, j = h["id"].rsplit(":", 1)
                j = int(j)
                before, after = near.get(f"{fid}:{j - 1}"), near.get(f"{fid}:{j + 1}")
                text = h["text"]
                if before:
                    text = _merge(before, text)
                if after:
                    text = _merge(text, after)
                h = {**h, "text": text, "passage": [j - 1 if before else j, j + 1 if after else j]}
            out.append(h)
        return out


def _merge(first: str, second: str, max_overlap: int = 600) -> str:
    """first + second without the text they share (chunks overlap by ~300 characters)."""
    for k in range(min(max_overlap, len(first), len(second)), 20, -1):
        if first.endswith(second[:k]):
            return first + second[k:]
    return f"{first}\n{second}"


# ---------- the notes index, with the module-level API the rest of the code (and the eval) uses ----------
def plain_pieces(p: Path) -> list:
    return [(t, {"section": sec} if sec else {}) for t, sec in section_chunks(read_sections(p))]


def context_pieces(p: Path) -> list:
    """Chunks with structural section breadcrumbs plus the document's summary (context.py)."""
    secs = read_sections(p)
    parts = list(section_chunks(secs))
    summary = doc_summary(p.name, "\n\n".join(x for _, x in secs)) if parts else ""
    out = []
    for t, sec in parts:
        meta = {}
        if sec:
            meta["section"] = sec
        if summary:
            meta["context"] = summary
        out.append((t, meta))
    return out


def plain_title(p: Path, t: str, extra: dict) -> str:
    return embed_text(p.name, t, section=extra.get("section", ""))


def context_title(p: Path, t: str, extra: dict) -> str:
    return embed_text(p.name, t, extra.get("context", ""), section=extra.get("section", ""))


def notes_index(kind: str, contextual: bool) -> ChromaIndex:
    return ChromaIndex(kind, pieces=context_pieces if contextual else plain_pieces,
                       title=context_title if contextual else plain_title)


# CONTEXT_HEADERS uses its own collection (ml_notes_ctx_...): switching it on builds a new index next to the old
# one (the next ingest fills it), and switching it off goes straight back to the old one.
NOTES = notes_index("notes_ctx" if CONTEXT_HEADERS else "notes", CONTEXT_HEADERS)


def _collection():
    return NOTES.collection()


def count() -> int:
    return NOTES.count()


def get_all(include: list) -> dict:
    return NOTES.get_all(include)


def indexed_files() -> dict:
    return NOTES.indexed_files()


def delete_paths(paths) -> None:
    NOTES.delete_paths(paths)


def upsert_file(p: Path, mtime: float) -> int:
    return NOTES.upsert_file(p, mtime)


def mark_ingested() -> None:
    NOTES.mark_ingested()


def warm() -> None:
    NOTES.warm()


def keyword_index():
    return NOTES.keyword_index()


def _keyword_index():
    return NOTES.keyword_index()


def search(query: str, top_k: int = 5, file_type: str = "", alternates: tuple = (), neighbors: int = 0) -> list:
    return NOTES.search(query, top_k, file_type, alternates, neighbors)
