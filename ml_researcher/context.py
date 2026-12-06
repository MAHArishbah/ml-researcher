"""Contextual chunk headers (CONTEXT_HEADERS=true): each document gets a 1-2 sentence summary, written once by
the researcher model, and every chunk is embedded as "title | context: <summary> | text: <chunk>".

A chunk like "the second term vanishes because the score has mean zero" says nothing about Fisher information
on its own; with the document's summary in front, its vector lands near questions about it.
Only the embedding changes: the stored text, BM25 and the reranker still see the chunk itself.

Cost: one model call per document (not per chunk), cached in ~/.ml_researcher/doc_context.json by the hash of
the document's text, so re-indexing an unchanged file never asks again.
"""
import hashlib
import logging
import threading

from .config import DATA_DIR, RESEARCHER_MODEL, read_json, write_json
from .llm import text_of
from .prompts import prompt

log = logging.getLogger("ml_researcher.context")
CACHE = DATA_DIR / "doc_context.json"
HEAD_CHARS, SAMPLES, SAMPLE_CHARS = 6000, 4, 1200     # the opening + 4 samples from the rest (books are long)
_lock = threading.Lock()
_cache: dict | None = None
FAILURES: list = []               # (file name, error) of summaries that failed (a batch job can stop on them)
_llm = None


def _load() -> dict:
    global _cache
    if _cache is None:
        _cache = read_json(CACHE)
    return _cache


def _model():
    global _llm
    if _llm is None:
        from .llm import chat_model
        _llm = chat_model(RESEARCHER_MODEL, effort="low")      # paced and retried like every model call
    return _llm


def excerpt(text: str) -> str:
    """The opening of the document plus evenly spaced samples from the rest."""
    if len(text) <= HEAD_CHARS + SAMPLES * SAMPLE_CHARS:
        return text
    rest = text[HEAD_CHARS:]
    step = len(rest) // SAMPLES
    samples = [rest[i * step:i * step + SAMPLE_CHARS] for i in range(SAMPLES)]
    return text[:HEAD_CHARS] + "".join(f"\n[...]\n{s}" for s in samples)


def doc_summary(name: str, text: str) -> str:
    """1-2 sentence summary of a document; "" if the model call fails (the chunk is then embedded without it)."""
    if not text.strip():
        return ""
    key = hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()
    with _lock:
        if key in _load():
            return _cache[key]
    try:
        summary = " ".join(text_of(_model().invoke(prompt("DOC_CONTEXT", file=name, excerpt=excerpt(text))))
                           .split())[:600]
    except Exception as e:
        FAILURES.append((name, f"{type(e).__name__}: {str(e)[:300]}"))
        log.warning("document summary failed for %s: %s", name, e, extra={"json_fields": {
            "event": "doc_context_error", "file": name, "error": f"{type(e).__name__}: {str(e)[:200]}"}})
        return ""
    with _lock:
        _load()[key] = summary
        write_json(CACHE, _cache)
    return summary


def embed_text(name: str, chunk: str, summary: str = "", *, section: str = "") -> str:
    """What gets embedded for one chunk: structural breadcrumb (0 LLM calls) + optional document summary."""
    head = f"{name} > {section}" if section else name
    return f"title: {head} | context: {summary} | text: {chunk}" if summary else f"title: {head} | text: {chunk}"
