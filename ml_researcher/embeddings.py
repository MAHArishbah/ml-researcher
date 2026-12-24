import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np

from . import ratelimit
from .config import EMBED_BATCH, EMBED_DIM, EMBED_MODEL, EMBED_WORKERS, LOCATION, require_gcp_project
from .lazy import lazy
from .llm import FRESH_CONNECTIONS, google_credentials

genai, errors = lazy("google.genai"), lazy("google.genai.errors")

EMBED_BATCH_CHARS = 48_000        # ~12k tokens/request, safely under Vertex AI's 20k-token embed_content cap
QUERY_CACHE_MAX = 2048
TIMEOUT = 30                      # s: longest wait for a connection or a reply (also sent to Google as deadline)

log = logging.getLogger("ml_researcher.embeddings")
# Some models (gemini-embedding-2 on Vertex) treat a list of texts as the parts of ONE input and return a single
# vector. The first batch that comes back with the wrong count turns batching off for the rest of the process.
_batching = {"ok": True}

_client = None
_client_lock = threading.Lock()
_cache_lock = threading.Lock()
_query_cache: dict[str, np.ndarray] = {}   # query text -> vector: repeated searches cost no request


def client() -> "genai.Client":
    """Shared Vertex AI genai.Client (embeddings + explicit context caches), created on first use.
    It neither paces nor retries by itself: callers call ratelimit.wait() before every request."""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                _client = genai.Client(vertexai=True, project=require_gcp_project(), location=LOCATION,
                                       credentials=google_credentials(), http_options=genai.types.HttpOptions(
                                           timeout=TIMEOUT * 1000, client_args={"limits": FRESH_CONNECTIONS}))
    return _client


def _is_retryable(e: Exception) -> bool:
    if isinstance(e, errors.APIError):
        return e.code == 429 or e.code >= 500
    return isinstance(e, httpx.TransportError)


def _pack_batches(texts: list[str], max_items: int = EMBED_BATCH,
                  max_chars: int = EMBED_BATCH_CHARS) -> list[list[str]]:
    """Group texts in order without exceeding max_items or max_chars per request."""
    batches, cur, chars = [], [], 0
    limit = max(1, max_items)
    for t in texts:
        if cur and (len(cur) >= limit or chars + len(t) > max_chars):
            batches.append(cur)
            cur, chars = [], 0
        cur.append(t)
        chars += len(t)
    if cur:
        batches.append(cur)
    return batches


def _batching_unsupported(sent: int, got: int) -> None:
    if _batching["ok"]:
        _batching["ok"] = False
        log.warning("%s returned %d vector(s) for %d texts: embedding one text per request from now on",
                    EMBED_MODEL, got, sent, extra={"json_fields": {
                        "event": "embed_batch_unsupported", "model": EMBED_MODEL, "sent": sent, "got": got}})


def _embed_batch(batch: list[str]) -> list[np.ndarray]:
    """Send one multi-text embed_content request; halves the batch if Vertex rejects its token count (400).
    If the model doesn't return one vector per text, it falls back to one text per request (and stays there)."""
    if len(batch) > 1 and not _batching["ok"]:
        return [v for t in batch for v in _embed_batch([t])]
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            ratelimit.wait()                    # every attempt, retries included, counts against the pace
            resp = client().models.embed_content(
                model=EMBED_MODEL,
                contents=batch,
                config=genai.types.EmbedContentConfig(output_dimensionality=EMBED_DIM),
            )
            if len(batch) > 1 and resp.embeddings and len(resp.embeddings) != len(batch):
                _batching_unsupported(len(batch), len(resp.embeddings))
                return [v for t in batch for v in _embed_batch([t])]
            if not resp.embeddings or len(resp.embeddings) != len(batch):
                raise ValueError("empty or mismatched embedding response")
            out = []
            for emb in resp.embeddings:
                if emb.values is None:
                    raise ValueError("empty embedding vector")
                v = np.asarray(emb.values, dtype=np.float32)
                out.append(v / (np.linalg.norm(v) + 1e-12))
            return out
        except Exception as e:
            if len(batch) > 1 and isinstance(e, errors.APIError) and e.code == 400:
                mid = len(batch) // 2
                return _embed_batch(batch[:mid]) + _embed_batch(batch[mid:])
            if not _is_retryable(e):
                raise
            last_err = e
            if attempt < 4:
                time.sleep(2 ** attempt)
    raise RuntimeError("embedding failed after 5 attempts") from last_err


def _embed(text: str, kind: str) -> np.ndarray:
    payload = f"task: search result | query: {text}" if kind == "query" else text
    return _embed_batch([payload])[0]


def embed(text: str, kind: str) -> np.ndarray:
    """kind = 'doc' (text already prefixed with title) or 'query'. Returns a unit-norm vector.
    Query vectors are cached in memory (documents are embedded once at ingest anyway)."""
    if kind == "query":
        with _cache_lock:
            if text in _query_cache:
                return _query_cache[text].copy()
    v = _embed(text, kind)
    if kind == "query":
        with _cache_lock:
            if len(_query_cache) >= QUERY_CACHE_MAX and text not in _query_cache:
                _query_cache.pop(next(iter(_query_cache)))   # drop the oldest
            _query_cache[text] = v
    return v.copy()


def embed_batch(texts: list[str], kind: str = "doc") -> list[np.ndarray]:
    """Embed many texts in batched requests (order preserved), cutting ingest HTTP calls by ~50x."""
    if not texts:
        return []
    if kind == "query":
        return [embed(t, "query") for t in texts]
    batches = _pack_batches(texts) if _batching["ok"] else [[t] for t in texts]
    if len(batches) == 1 or EMBED_WORKERS <= 1:
        groups = [_embed_batch(b) for b in batches]
    else:
        with ThreadPoolExecutor(min(EMBED_WORKERS, len(batches))) as ex:
            groups = list(ex.map(_embed_batch, batches))
    return [v.copy() for g in groups for v in g]
