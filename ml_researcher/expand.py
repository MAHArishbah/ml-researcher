"""Multi-query search (MULTI_QUERY=n): one model call rewrites a notes search n ways (synonyms, acronyms spelled
out, textbook wording); every wording is searched and the rankings are fused, then reranked against the
original. Helps when the notes use different words than the question.

Cost per notes search: 1 fast model call + n extra query embeddings (both paced). Rewrites are cached per query
for the life of the process, so a researcher repeating a search doesn't pay twice.
"""
import functools
import logging

from pydantic import BaseModel, Field

from .prompts import prompt

log = logging.getLogger("ml_researcher.expand")


class Rewrites(BaseModel):
    queries: list[str] = Field(description="the rewritten searches")


@functools.lru_cache(maxsize=512)
def rewrites(query: str, n: int) -> tuple:
    """n other wordings of query (fewer, or none, if the model call fails: search then runs on the original)."""
    if n <= 0 or not query.strip():
        return ()
    from .llm import FAST_LLM, structured
    try:
        out = structured(FAST_LLM, Rewrites).invoke(prompt("QUERY_REWRITE", n=n, query=query))
    except Exception as e:
        log.warning("query rewrite failed: %s", e, extra={"json_fields": {
            "event": "query_rewrite_error", "error": f"{type(e).__name__}: {str(e)[:200]}"}})
        return ()
    seen, out_q = {query.strip().lower()}, []
    for q in out.queries:
        q = " ".join(q.split())[:300]
        if q and q.lower() not in seen:
            seen.add(q.lower())
            out_q.append(q)
    return tuple(out_q[:n])
