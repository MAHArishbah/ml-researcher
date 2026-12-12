"""Regression tests for the /code-review findings and the follow-up list (2026-12-11): researcher refusals, kept
attachments, study backfill, first-turn retrieval, trace saving, Anki escaping, theme, Review page warning,
idle threads after edits, job status races, SQLite pragmas, urlreader hardening, FTS queries, URL dot segments,
GitHub path injection, agent 429 back-off, memory lock, card grading, PDF cache, rate limiter, extract cache cap
and math delimiters."""
import asyncio
import os
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from ml_researcher import (
    agents,
    attachments,
    conversations,
    export,
    guards,
    jobs,
    memory,
    ratelimit,
    runner,
    study,
    tools,
    urlreader,
)
from ml_researcher import graph as g
from tests.test_review_fixes import _scripted_llm

# ------------------------------------------------------------------ researcher refusals (CR1 / P8)

def test_refused_reads_end_the_loop_and_keep_earlier_results(monkeypatch):
    ran = []

    def arxiv_search(query: str) -> dict:
        """Search."""
        ran.append(query)
        return {"status": "ok", "papers": [{"title": "T", "url": "https://arxiv.org/abs/2210.02747"}]}

    def arxiv_read_paper(arxiv_id: str) -> dict:
        """Read."""
        ran.append(arxiv_id)
        return {"status": "ok"}

    agent = g.make_researcher([arxiv_search, arxiv_read_paper], "arXiv", "report")
    # the model keeps asking to read a paper search never returned (refused by the allow-list guard)
    monkeypatch.setattr(g, "RESEARCH_LLM", _scripted_llm(
        [("arxiv_search", {"query": "flow"})]
        + [("arxiv_read_paper", {"arxiv_id": f"1999.0000{i}"}) for i in range(9)]))
    report, _, urls, tools_run, _ = g.run_researcher(agent, "flow matching", "flow")
    assert report == "final report" and not report.startswith("(no results")
    assert ran == ["flow"] and tools_run == ["arxiv_search"]
    assert urls == ["https://arxiv.org/abs/2210.02747"]                   # the successful search is kept


# ------------------------------------------------------------------ attachments (CR2, CR5, P15)

def _long_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_textbox(pymupdf.Rect(40, 40, 570, 760), text, fontsize=9)
    blob = doc.tobytes()
    doc.close()
    return blob


def test_old_attached_doc_still_answers_follow_ups(uploads, saver_graph, monkeypatch):
    from ml_researcher import readers
    monkeypatch.setattr(readers, "MIN_TEXT", 0)
    monkeypatch.setattr(attachments, "DOC_DIRECT_CHARS", 1500)
    saver, graph = saver_graph
    pages = [f"Background prose page {i} on stochastic processes and estimators. " * 12 for i in range(1, 9)]
    pages.append("Lemma C.4: the Wasserstein contraction constant kappa equals 0.8731.")
    meta = attachments.save_doc_upload(_long_pdf(pages), "long.pdf")
    _, meta_full = attachments.prepare_document_block(meta, 1, query="Summarise")
    graph.invoke({"messages": [HumanMessage("Summarise", additional_kwargs={"typed": "Summarise",
                                                                          "files": [meta_full]}),
                               AIMessage("Overview.")]}, {"configurable": {"thread_id": "T"}})
    three_days_ago = time.time() - 3 * 86400
    os.utime(meta["path"], (three_days_ago, three_days_ago))
    assert conversations.sweep_uploads(saver.conn, saver, min_age_s=86400) == 0   # still referenced: kept
    assert Path(meta["path"]).exists()
    assert "0.8731" in attachments.search_attached_files([meta_full], "what is kappa in the lemma?")


def test_same_document_attached_twice_is_searched_once(uploads, monkeypatch):
    from ml_researcher import readers
    monkeypatch.setattr(readers, "MIN_TEXT", 0)
    monkeypatch.setattr(attachments, "DOC_DIRECT_CHARS", 1500)
    pages = [f"Background prose page {i} on stochastic processes and estimators. " * 12 for i in range(1, 9)]
    pages.append("Lemma C.4: the Wasserstein contraction constant kappa equals 0.8731.")
    meta = attachments.save_doc_upload(_long_pdf(pages), "long.pdf")
    _, meta_full = attachments.prepare_document_block(meta, 1, query="Summarise")
    once = attachments.search_attached_files([meta_full], "what is kappa in the lemma?")
    thrice = attachments.search_attached_files([meta_full, dict(meta_full), dict(meta_full)], "what is kappa?")
    assert thrice.count("<attached_file_passages") == 1 and thrice.count("0.8731") == once.count("0.8731")


def test_broad_first_question_condenses_instead_of_random_passages(uploads, monkeypatch):
    from ml_researcher import readers
    monkeypatch.setattr(readers, "MIN_TEXT", 0)
    monkeypatch.setattr(attachments, "DOC_DIRECT_CHARS", 1500)
    pages = [f"This paper studies method {i} for the problem; the paper shows results. " * 12 for i in range(1, 9)]
    meta = attachments.save_doc_upload(_long_pdf(pages), "paper.pdf")
    _, out = attachments.prepare_document_block(meta, 1, query="Summarize this paper for me")
    assert "matched to your question" not in out["coverage"]


def test_extract_cache_is_capped_lru(uploads, monkeypatch):
    monkeypatch.setattr(attachments, "DOC_CACHE_MAX_CHARS", 25)
    with attachments._cache_lock:
        attachments._cache_put("a", "x" * 10)
        attachments._cache_put("b", "y" * 10)
        assert attachments._cache_get("a") == "x" * 10          # a is now most recently used
        attachments._cache_put("c", "z" * 10)                   # over 25 chars: evict least recently used (b)
        assert list(attachments._extract_cache()) == ["a", "c"]
    assert set(attachments.read_json(attachments.DOC_CACHE)) == {"a", "c"}


# ------------------------------------------------------------------ study (CR4, CR8, P12, P3)

def test_self_test_cards_stay_self_test_after_answers(tmp_path):
    path = tmp_path / "study.sqlite"
    conn = study.connect(path)
    study.add_brief(conn, "agent-flow-ab12cd", "Flow", "## Self-test\n1. Why is the CFM loss unbiased?")
    cid = study.list_cards(conn)[0]["id"]
    conn.execute("UPDATE cards SET answer = 'stored by Show answer' WHERE id = ?", (cid,))
    conn.commit()
    conn.close()
    conn = study.connect(path)                                   # e.g. the next agent worker or an app restart
    assert study.list_cards(conn)[0]["kind"] == "self_test"
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 30000
    assert study.grade(conn, "no-such-card", "good") is None        # deleted in another tab: no crash
    conn.close()


def test_anki_export_escapes_html_and_keeps_currency():
    tsv = study.to_anki_tsv([
        {"question": "When use List<int> or the <|endoftext|> token?", "answer": "If a<b & c, costs $5 and $10."},
        {"question": "Inline math?", "answer": "Yes: $x^2$ and $$\\frac{a}{b}$$"},
    ])
    assert "List&lt;int&gt;" in tsv and "&lt;|endoftext|&gt;" in tsv and "a&lt;b &amp; c" in tsv
    assert "costs $5 and $10" in tsv
    assert "\\(x^2\\)" in tsv and "\\[\\frac{a}{b}\\]" in tsv


# ------------------------------------------------------------------ runner trace (CR6)

def test_trace_save_failure_is_only_a_warning():
    class LockedGraph:
        def get_state(self, cfg):
            raise sqlite3.OperationalError("database is locked")

    runner._save_trace(LockedGraph(), {"configurable": {}}, [], [], [], {"request_id": "r", "thread_id": "t"})


# ------------------------------------------------------------------ UI (CR9, CR10)

def test_theme_is_one_app_wide_setting(tmp_path, monkeypatch):
    import streamlit as st

    from app_pages import shared
    monkeypatch.setattr(shared, "PREFS_FILE", tmp_path / "ui_prefs.json")
    shared.save_theme("light")
    st.session_state["ui_theme"] = "dark"                      # a stale per-session copy is ignored
    assert shared.current_theme() == "light"


def test_review_jump_has_no_default_plus_session_state_warning(tmp_path, monkeypatch):
    from streamlit.elements.lib import policies
    from streamlit.testing.v1 import AppTest

    import app_pages.shared as shared
    monkeypatch.setattr(shared, "CHECKPOINT_DB", tmp_path / "ckpt.sqlite")
    shared.backend.clear()
    monkeypatch.setattr(study, "_conn", study.connect(tmp_path / "study.sqlite"))
    monkeypatch.setattr(policies, "_shown_default_value_warning", False)
    warned = []
    monkeypatch.setattr(policies._LOGGER, "warning", lambda msg, *a, **k: warned.append(msg % a))
    page = Path(__file__).resolve().parent.parent / "app_pages" / "review.py"
    at = AppTest.from_file(page, default_timeout=30)
    at.session_state["review_jump_kind"] = "flashcard"
    at = at.run()
    assert not at.exception
    assert not [w for w in warned if "review_kind_pick" in w]
    shared.backend.clear()


# ------------------------------------------------------------------ conversations (P1, P5)

def test_removed_messages_leave_thread_idle():
    saver = SqliteSaver(sqlite3.connect(":memory:", check_same_thread=False))
    saver.lock = threading.RLock()
    jobs._save_result_thread(saver, "t-edit", "topic", "prompt", "## report", {"links": [], "source_hits": []})
    graph = g.build_graph(checkpointer=saver)
    cfg = {"configurable": {"thread_id": "t-edit"}}
    conversations.remove_messages(graph, cfg, [1])
    state = graph.get_state(cfg)
    assert state.next == () and len(state.values["messages"]) == 1


def test_fts_query_never_produces_invalid_syntax(saver_graph):
    assert conversations._fts_query('""') == ""
    assert conversations._fts_query('"  " word') == '"word"'
    assert conversations._fts_query('"C++ "quoted') in ('"C" "quoted"', '"C quoted"', '"C"')
    saver, graph = saver_graph
    graph.invoke({"messages": [HumanMessage("flow matching"), AIMessage("ok")]}, {"configurable": {"thread_id": "s"}})
    conversations.sync(saver.conn, graph)
    assert conversations.search(saver.conn, graph, '""') == []
    assert conversations.search(saver.conn, graph, '"flow matching"')


# ------------------------------------------------------------------ jobs (P2)

def test_worker_cannot_overwrite_a_reaped_status(tmp_path, monkeypatch):
    conn = jobs.connect(tmp_path / "jobs.sqlite")
    saver = SqliteSaver(sqlite3.connect(":memory:", check_same_thread=False))
    saver.lock = threading.RLock()

    def runner_reaped_midway(params, ctx):
        # the reaper settles the job (time limit) while the worker is finishing its last step
        conn.execute("UPDATE agent_jobs SET status = 'failed', error = 'Stopped: exceeded' WHERE id = ?",
                     (ctx.job_id,))
        conn.commit()
        return {"topic": "t", "report": "## r", "summary": "s"}

    spec = agents.AgentSpec(id="x", name="X", icon="x", description="", runner=runner_reaped_midway)
    monkeypatch.setitem(agents.AGENTS, "x", spec)
    j = jobs.create_job(conn, "x", "race", {})
    out = jobs.run_job(j["id"], conn=conn, saver=saver, study_conn=study.connect(tmp_path / "s.sqlite"))
    assert out["status"] == "failed" and out["error"] == "Stopped: exceeded"
    conn.close()


# ------------------------------------------------------------------ urlreader (P4)

class _Resp:
    def __init__(self, status=200, headers=None, body=b""):
        self.status, self.headers, self._body, self.released = status, headers or {}, body, False
        self._mlr_pool = SimpleNamespace(closed=False)
        self._mlr_pool.close = lambda: setattr(self._mlr_pool, "closed", True)

    def stream(self, n):
        yield self._body

    def release_conn(self):
        self.released = True


def test_urlreader_hardening(monkeypatch):
    monkeypatch.setattr(urlreader, "_check_host", lambda url: "203.0.113.7")
    calls = []

    def redirect_without_location(url, ip):
        calls.append(url)
        return _Resp(302)

    monkeypatch.setattr(urlreader, "_get", redirect_without_location)
    with pytest.raises(urlreader.ReadError, match="without a Location"):
        urlreader._download("https://example.org/a")
    assert len(calls) == 1                                              # fails fast, no redirect loop

    resp = _Resp(200, {"Content-Type": "text/html", "Content-Length": "abc"}, b"<p>hello world text</p>")
    monkeypatch.setattr(urlreader, "_get", lambda url, ip: resp)
    assert urlreader._download("https://example.org/b")[1] == b"<p>hello world text</p>"   # bad length tolerated
    assert resp.released and resp._mlr_pool.closed                       # connection AND pool closed

    with pytest.raises(urlreader.ReadError, match="unreadable HTML"):
        urlreader._html_text(b"")


# ------------------------------------------------------------------ guards and tools (P6, P7)

def test_dot_segments_cannot_escape_an_allowed_repo():
    allowed = ["https://github.com/org/repo"]
    for bad in ("https://github.com/org/repo/../../evil/repo", "https://github.com/org/repo/%2e%2e/%2e%2e/evil/x",
                "https://github.com/org/repo/..%5c..%5cevil"):
        _, removed = guards.filter_urls(f"see {bad} now", allowed)
        assert removed, bad
    _, removed = guards.filter_urls("see https://github.com/org/repo/blob/main/model.py", allowed)
    assert removed == []


def test_github_read_file_blocks_query_injection(monkeypatch):
    seen = []
    monkeypatch.setattr(tools.requests, "get", lambda url, **kw: seen.append(url) or SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: {"type": "file", "size": 4, "content": "", "path": "x"}))
    for bad in ("model.py?ref=attacker", "model.py#frag", "a%2f..%2fsecret"):
        assert tools.github_read_file("o/r", bad)["status"] == "error"
    assert seen == []
    tools.github_read_file("o/r", "src/my model.py")
    assert seen == ["https://api.github.com/repos/o/r/contents/src/my%20model.py"]


# ------------------------------------------------------------------ agents (P9)

def test_agent_model_calls_back_off_on_429(monkeypatch):
    monkeypatch.setattr(g, "BUSY_WAITS", (0, 0))
    monkeypatch.setattr(g, "_is_busy", lambda e: "429" in str(e))
    attempts = []

    class Flaky:
        def invoke(self, messages):
            attempts.append(1)
            if len(attempts) < 3:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return AIMessage("ok")

    ctx = SimpleNamespace(check_cancel=lambda: None)
    assert agents._invoke(ctx, Flaky(), []).content == "ok" and len(attempts) == 3


# ------------------------------------------------------------------ memory (P10)

def test_recall_embeds_without_holding_the_memory_lock(monkeypatch):
    col = SimpleNamespace(
        count=lambda: 1,
        query=lambda **k: {"ids": [["m1"]], "documents": [["fact"]], "distances": [[0.1]],
                           "metadatas": [[{"last_accessed": time.time(), "importance": 5, "kind": "fact",
                                           "created": time.time()}]]},
        update=lambda **k: None,
    )
    monkeypatch.setattr(memory, "_collection", lambda: col)
    free = []

    def probe():                                   # another thread: can it take the lock right now?
        ok = memory._lock.acquire(timeout=1)
        if ok:
            memory._lock.release()
        free.append(ok)

    def fake_embed(text, kind="query"):
        t = threading.Thread(target=probe)
        t.start()
        t.join()
        import numpy as np
        return np.zeros(4)

    monkeypatch.setattr(memory, "embed", fake_embed)
    assert memory.recall("question")[0]["text"] == "fact"
    assert free == [True]


# ------------------------------------------------------------------ export (P13)

def test_pdf_failures_are_not_cached(monkeypatch):
    results = iter([(b"note", False), (b"%PDF-ok", True), (b"never", True)])
    monkeypatch.setattr(export, "_render_pdf", lambda md, title: next(results))
    monkeypatch.setattr(export, "_pdf_cache", type(export._pdf_cache)())
    assert export.to_pdf("# x", "t") == b"note"          # transient failure
    assert export.to_pdf("# x", "t") == b"%PDF-ok"       # retried, not stuck on the note
    assert export.to_pdf("# x", "t") == b"%PDF-ok"       # success is cached


# ------------------------------------------------------------------ rate limiter (P14)

def test_pacer_honours_non_blocking(monkeypatch):
    monkeypatch.setattr(ratelimit, "LLM_RPS", 0)
    pacer = ratelimit.Pacer(1.0)
    assert pacer.acquire(blocking=False) is True
    assert pacer.acquire(blocking=False) is False       # next slot is 1 s away: no wait, no booking
    assert asyncio.run(pacer.aacquire(blocking=False)) is False


# ------------------------------------------------------------------ math check (P16)

def test_math_section_never_double_wraps_delimiters():
    sec = g.math_section([("VERIFIED", "$x^2 + 1$", ""), ("WRONG", r"\(a=b\)", "should be a=2b"),
                          ("VERIFIED", "y", "")])
    assert "$x^2 + 1$" in sec and "$$" not in sec and "$a=b$" in sec and "$y$" in sec
