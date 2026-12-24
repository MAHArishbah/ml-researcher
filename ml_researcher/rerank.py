"""Cohere reranker: re-orders the fused vector + BM25 candidates by query/passage relevance."""
import logging
import threading
import time

from .config import COHERE_API_KEY, COHERE_RPM, RERANK_MODEL

log = logging.getLogger("ml_researcher.rerank")
_client, _lock = None, threading.Lock()
RETRIES = 4
QUOTA_PAUSE_S = 900               # after "monthly limit reached", use the fused order this long before asking again
_quota_until = 0.0


def available() -> bool:
    return bool(COHERE_API_KEY)


def _cohere():
    global _client
    with _lock:
        if _client is None:
            import cohere
            import httpx

            from .llm import FRESH_CONNECTIONS  # don't reuse idle connections WSL may have dropped
            _client = cohere.ClientV2(api_key=COHERE_API_KEY, timeout=30,
                                      httpx_client=httpx.Client(timeout=30, limits=FRESH_CONNECTIONS))
    return _client


def _is_retryable(e: Exception) -> bool:
    code = getattr(e, "status_code", None)
    return code == 429 or (code is not None and code >= 500) or code is None   # None = network/timeout


_next_slot, _pace_lock = 0.0, threading.Lock()


def _pace() -> None:
    """Space Cohere calls COHERE_RPM per minute apart (a Trial key allows 10/min; past that calls fail with 429
    and search silently falls back to the fused order)."""
    global _next_slot
    if COHERE_RPM <= 0:
        return
    with _pace_lock:
        now = time.monotonic()
        start = max(now, _next_slot)
        _next_slot = start + 60 / COHERE_RPM
    if start > now:
        time.sleep(start - now)


def _monthly_limit(e: Exception) -> bool:
    """The Trial key's calls for this month are used up: retrying can't help, unlike the per-minute limit."""
    return getattr(e, "status_code", None) == 429 and "/ month" in str(getattr(e, "body", None) or e)


def rerank(query: str, docs: list, top_n: int) -> list | None:
    """[(index into docs, relevance score)] best first, or None if reranking failed (caller keeps its order)."""
    global _quota_until
    if time.monotonic() < _quota_until:
        return None
    last_err = None
    for attempt in range(RETRIES):
        _pace()                                     # every attempt, retries included
        try:
            res = _cohere().rerank(model=RERANK_MODEL, query=query, documents=docs, top_n=top_n)
            return [(r.index, round(r.relevance_score, 4)) for r in res.results]
        except Exception as e:
            last_err = e
            if _monthly_limit(e):
                _quota_until = time.monotonic() + QUOTA_PAUSE_S
                break
            if not _is_retryable(e) or attempt == RETRIES - 1:
                break
            time.sleep(2 ** attempt * (5 if getattr(e, "status_code", None) == 429 else 1))
    err = f"{getattr(last_err, 'status_code', None) or type(last_err).__name__}: {getattr(last_err, 'body', last_err)}"
    log.warning("rerank failed, using fused order: %s", err[:300],
                extra={"json_fields": {"event": "rerank_error", "error": err[:300]}})
    return None
