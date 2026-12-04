"""Local backend: ChromaDB (HNSW, cosine) + optional BM25 hybrid search + Cohere rerank.

One Chroma database (CHROMA_DIR), one collection per index:
  NOTES  ml_notes_<model>_<dim>  your notes and books   (module functions below: count, search, ...)
  code   ml_code_<model>_<dim>   your own code          (codeindex.py builds a second ChromaIndex)
Each index has its own BM25 keyword index, so code and notes never compete for the same top-k slots.
"""
import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chromadb

from . import rerank as reranker
from .config import (CHROMA_DIR, CONTEXT_HEADERS, EMBED_DIM, EMBED_MODEL, EMBED_WORKERS, HNSW_EF_SEARCH, HYBRID,
                     RERANK, RERANK_CANDIDATES)
from .context import doc_summary, embed_text
from .embeddings import embed
from .hybrid import KeywordIndex, rrf
from .readers import chunks, read_file

GET_PAGE = 5000                   # one unpaged get() fails past ~32k chunks (SQLite "too many SQL variables")
EXTRA_FIELDS = ("symbol", "line", "lang", "rel_path")   # optional per-chunk metadata (code index) returned by search
_client, _client_lock = None, threading.Lock()


def _chroma():
    global _client
    with _client_lock:
        if _client is None:
            _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _client


class ChromaIndex:
    """One collection + its BM25 index.
    pieces(path) -> [(text, extra metadata)] decides how a file is split; title(path, text, extra) is the
    document prefix that is embedded (the model places a query near the passage that answers it)."""

    def __init__(self, kind: str, pieces, title):
        self.name = f"ml_{kind}_{EMBED_MODEL}_{EMBED_DIM}"          # new model/dim -> new collection
        self.pieces, self.title = pieces, title
        self._col, self._kw = None, None                            # collection; (count, KeywordIndex, store)
        self._col_lock, self._kw_lock = threading.Lock(), threading.Lock()

    def collection(self):
        with self._col_lock:
            if self._col is None:
                self._col = _chroma().get_or_create_collection(
                    name=self.name,
                    configuration={"hnsw": {"space": "cosine", "ef_construction": 200,
                                            "max_neighbors": 16, "ef_search": HNSW_EF_SEARCH}},
                    embedding_function=None)                        # we supply Gemini vectors
                try:
                    self._col.modify(configuration={"hnsw": {"ef_search": HNSW_EF_SEARCH}})
                except Exception:
                    pass
        return self._col

    def count(self) -> int:
        return self.collection().count()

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
        return {m["path"]: m["mtime"] for m in self.get_all(["metadatas"])["metadatas"]}

    def delete_paths(self, paths) -> None:
        paths = list(paths)
        if paths:
            self.collection().delete(where={"path": {"$in": paths}})
            self._kw = None

    def upsert_file(self, p: Path, mtime: float) -> int:
        """(Re)index one file. Returns chunks stored; 0 means no extractable text."""
        pieces = list(self.pieces(p))
        if pieces:
            with ThreadPoolExecutor(EMBED_WORKERS) as ex:
                vecs = list(ex.map(lambda tx: embed(self.title(p, *tx), kind="doc").tolist(), pieces))
        col = self.collection()
        col.delete(where={"path": str(p)})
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
        return len(pieces)

    def keyword_index(self):
        """BM25 over all stored chunks; rebuilt only when the chunk count changes."""
        col = self.collection()
        with self._kw_lock:
            n = col.count()
            if self._kw is None or self._kw[0] != n:
                data = self.get_all(["documents", "metadatas"])
                store = dict(zip(data["ids"], zip(data["documents"], data["metadatas"], strict=True), strict=True))
                self._kw = (n, KeywordIndex(data["ids"], data["documents"]), store)
            return self._kw[1], self._kw[2]

    def search(self, query: str, top_k: int = 5, file_type: str = "", alternates: tuple = (),
               neighbors: int = 0) -> list:
        """Vector + BM25 (RRF-fused) -> top RERANK_CANDIDATES -> Cohere rerank -> top_k full chunks.
        Without a Cohere key (or if the rerank call fails) the fused order is kept.
        alternates: other wordings of the query (expand.rewrites); each adds a vector and a BM25 ranking to
        the fusion, and the reranker still judges against the original query.
        neighbors: the best `neighbors` hits also get the chunks just before and after them (see with_neighbors).
        HYBRID / RERANK are read from this module on every call (the eval switches them)."""
        col = self.collection()
        ext = file_type.lower().lstrip(".")
        use_rerank = RERANK and reranker.available()
        n_cands = max(top_k, RERANK_CANDIDATES) if use_rerank else top_k
        pool = min(max(n_cands * 2, 20), col.count())              # candidates per retriever before fusion
        if pool == 0:
            return []
        rankings, lookup, sims, kw_ids = [], {}, {}, []
        for n, q in enumerate((query, *alternates)):
            res = col.query(query_embeddings=[embed(q, kind="query").tolist()],
                            n_results=pool, where={"ext": ext} if ext else None,
                            include=["documents", "metadatas", "distances"])
            ids = res["ids"][0]
            rankings.append(ids)
            lookup.update({i: (d, m) for i, d, m in zip(ids, res["documents"][0], res["metadatas"][0], strict=True)})
            if n == 0:                                              # similarity to the user's own wording
                sims = {i: round(1 - dist, 3) for i, dist in zip(ids, res["distances"][0], strict=True)}
            if HYBRID:
                kw, store = self.keyword_index()
                q_kw = [i for i in kw.top(q, pool) if not ext or store[i][1]["ext"] == ext]
                for i in q_kw:
                    lookup.setdefault(i, store[i])
                rankings.append(q_kw)
                kw_ids += q_kw
        ranked = (rrf(rankings) if len(rankings) > 1 else rankings[0])[:n_cands]

        scores = {}
        if use_rerank and len(ranked) > 1:
            order = reranker.rerank(query, [f"{lookup[i][1]['name']}\n{lookup[i][0]}" for i in ranked], top_k)
            if order:
                scores = {ranked[j]: s for j, s in order}
                ranked = [ranked[j] for j, _ in order]
        ranked = ranked[:top_k]

        kw_set = set(kw_ids)
        hits = [{"id": i, "name": lookup[i][1]["name"], "path": lookup[i][1]["path"], "chunk": lookup[i][1]["chunk"],
                 **{f: lookup[i][1][f] for f in EXTRA_FIELDS if f in lookup[i][1]},
                 "vector_similarity": sims.get(i), "keyword_hit": i in kw_set, "rerank_score": scores.get(i),
                 "text": lookup[i][0]} for i in ranked]
        return self.with_neighbors(hits, neighbors) if neighbors else hits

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
    return [(t, {}) for t in chunks(read_file(p))]


def context_pieces(p: Path) -> list:
    """Chunks plus the document's summary (context.py), stored in each chunk's metadata as "context"."""
    text = read_file(p)
    parts = list(chunks(text))
    summary = doc_summary(p.name, text) if parts else ""
    return [(t, {"context": summary} if summary else {}) for t in parts]


def plain_title(p: Path, t: str, extra: dict) -> str:
    return f"title: {p.name} | text: {t}"


def context_title(p: Path, t: str, extra: dict) -> str:
    return embed_text(p.name, t, extra.get("context", ""))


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


def _keyword_index():
    return NOTES.keyword_index()


def search(query: str, top_k: int = 5, file_type: str = "", alternates: tuple = (), neighbors: int = 0) -> list:
    return NOTES.search(query, top_k, file_type, alternates, neighbors)
