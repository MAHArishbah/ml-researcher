"""Regression tests for the 2026-12-11 review fixes: PDF column order, table/vision gating, follow-up and snapshot
relevance, researcher tool budget, job store robustness (deadlock, reaper, start race), agent input budgets,
GitHub/paper selection, Lecture-to-Notes without captions, Deep Verifier evidence coverage, weak-card selection,
optional-call budgeting, API pacing and theme-switch failure handling."""
import os
import sqlite3
import subprocess
import threading
import time
from types import SimpleNamespace

import pymupdf
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from ml_researcher import agents, attachments, jobs, readers, study, tools
from ml_researcher import graph as g
from tests.conftest import FakeLLM
from tests.test_all_ten_upgrades import _build_table_pdf


def _ctx(max_llm_calls: int = 6):
    """A minimal agent context (same interface as jobs.JobContext) that records steps."""
    state = {"calls": 0, "steps": []}

    def consume(n=1):
        state["calls"] += n
        if state["calls"] > max_llm_calls:
            raise RuntimeError("budget")

    return SimpleNamespace(
        check_cancel=lambda: None,
        step=lambda label, status="ok", detail="": state["steps"].append((label, status, detail)),
        consume_llm_budget=consume,
        has_llm_budget=lambda reserve=0: state["calls"] + 1 + reserve <= max_llm_calls,
        state=state,
    )


# ------------------------------------------------------------------ PDF reading

def _two_column_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    left = [(60, 80, "A1 left column first paragraph."), (60, 260, "A2 left column second paragraph."),
            (60, 440, "A3 left column third paragraph.")]
    right = [(320, 120, "B1 right column first paragraph."), (320, 300, "B2 right column second paragraph."),
             (320, 480, "B3 right column third paragraph.")]
    for x, y, t in left + right:                       # content stream: whole left column, then right column
        page.insert_textbox(pymupdf.Rect(x, y, x + 230, y + 60), t, fontsize=10)
    blob = doc.tobytes()
    doc.close()
    return blob


def test_two_column_pdf_keeps_reading_order(tmp_path, monkeypatch):
    monkeypatch.setattr(readers, "MIN_TEXT", 0)
    monkeypatch.setattr(readers, "caption", lambda *a, **k: pytest.fail("no vision call expected"))
    p = tmp_path / "two_col.pdf"
    p.write_bytes(_two_column_pdf())
    text = "\n".join(body for _, body in readers.read_sections(p))
    order = [text.index(tag) for tag in ("A1", "A2", "A3", "B1", "B2", "B3")]
    assert order == sorted(order), "paragraphs of the left column must not be interleaved with the right one"
    assert readers.pdf_page_text(p, 1).index("A3") < readers.pdf_page_text(p, 1).index("B1")


def test_find_tables_runs_only_on_table_like_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(readers, "MIN_TEXT", 0)
    calls = []
    real = pymupdf.Page.find_tables
    monkeypatch.setattr(pymupdf.Page, "find_tables", lambda self, *a, **k: calls.append(1) or real(self, *a, **k))

    plain = pymupdf.open()
    for i in range(3):
        plain.new_page().insert_text((60, 80), f"Plain prose page {i} about stochastic calculus.")
    captioned = plain.new_page()
    captioned.insert_text((60, 80), "Table 2: ablation results on CIFAR-10.")
    p_plain = tmp_path / "plain.pdf"
    p_plain.write_bytes(plain.tobytes())
    plain.close()
    readers.read_sections(p_plain)
    assert len(calls) == 1                                  # only the page with a 'Table N' caption

    calls.clear()
    p_grid = tmp_path / "grid.pdf"
    p_grid.write_bytes(_build_table_pdf())                  # ruled grid, no caption
    body = "\n".join(t for _, t in readers.read_sections(p_grid))
    assert len(calls) == 1 and "| FlowMatch | 215 | 20 |" in body


def test_garbled_math_vision_is_capped_and_transcribes(tmp_path, monkeypatch):
    monkeypatch.setattr(readers, "MIN_TEXT", 0)
    monkeypatch.setattr(readers, "has_garbled_math", lambda text, min_hits=None: True)
    seen = []
    monkeypatch.setattr(readers, "caption", lambda png, mime, ctx="", ocr=False: seen.append(ocr) or "EQ $x^2$")
    doc = pymupdf.open()
    for i in range(readers.GARBLED_VISION_MAX + 3):
        doc.new_page().insert_text((60, 80), f"Page {i} prose with broken glyphs.")
    p = tmp_path / "garbled.pdf"
    p.write_bytes(doc.tobytes())
    doc.close()
    readers.read_sections(p)                                  # notes indexing: never sends garbled pages to vision
    assert seen == []
    body = "\n".join(t for _, t in readers.read_sections(p, repair_garbled=True))   # chat uploads do
    assert seen == [True] * readers.GARBLED_VISION_MAX        # capped per document, OCR-style transcription
    assert body.count("transcribed from the page image") == readers.GARBLED_VISION_MAX
    assert f"Page {readers.GARBLED_VISION_MAX + 2} prose" in body   # later pages keep their own text


# ------------------------------------------------------------------ attachments: follow-ups and page snapshots

def test_followup_retrieval_needs_a_distinctive_word():
    pages = [f"[Page {i}]\nThe model and the method are described in this section of the paper. " * 12
             for i in range(1, 12)]
    pages.insert(6, "[Page 99]\nLemma C.4: the Wasserstein contraction constant kappa equals 0.8731.")
    raw = "\n\n".join(pages)
    _, _, matched = attachments.retrieve_document_passages(raw, "thanks, can you say that again?", strict=True)
    assert not matched
    _, _, matched = attachments.retrieve_document_passages(raw, "what does the model do in the method?", strict=True)
    assert not matched                                       # words on every page don't select passages
    body, _, matched = attachments.retrieve_document_passages(raw, "what is kappa in the lemma?", strict=True)
    assert matched and "0.8731" in body
    body, _, matched = attachments.retrieve_document_passages(raw, "anything on page 99?", strict=True)
    assert matched and "0.8731" in body                      # an explicit page always counts


def test_pdf_snapshots_only_for_pages_about_the_question(tmp_path, monkeypatch):
    monkeypatch.setattr(attachments, "DOC_DIR", tmp_path / "tmp_files")
    monkeypatch.setattr(readers, "MIN_TEXT", 0)
    doc = pymupdf.open()
    doc.new_page().insert_text((60, 60), "Page 1 clean introduction text. " * 10)
    p2 = doc.new_page()
    p2.insert_text((60, 60), "Page 2 commutative diagram and matrix derivation.")
    for k in range(60):
        p2.draw_line((60 + k * 4, 120), (60 + k * 4, 240))
    meta = attachments.save_doc_upload(doc.tobytes(), "fig.pdf")
    doc.close()
    assert len(attachments.select_pdf_page_images([meta], query="Explain the matrix derivation")) == 1
    assert attachments.select_pdf_page_images([meta], query="Explain the proof of convergence") == []
    # a trigger word on the page ("derivation") is not topic overlap: the derivation of WHAT must match
    assert attachments.select_pdf_page_images([meta], query="Explain the derivation of the attention softmax") == []
    assert len(attachments.select_pdf_page_images([meta], query="Explain the commutative diagram derivation")) == 1


class _FakeResp:
    def __init__(self, ctype: str, body: bytes):
        self.status, self.headers, self._body = 200, {"Content-Type": ctype}, body

    def stream(self, n):
        yield self._body

    def release_conn(self):
        pass


def test_download_accepts_xml_only_when_asked(monkeypatch):
    from ml_researcher import urlreader
    xml = b'<?xml version="1.0"?><transcript><text start="1">hi</text></transcript>'
    monkeypatch.setattr(urlreader, "_check_host", lambda url: "203.0.113.7")
    monkeypatch.setattr(urlreader, "_get", lambda url, ip: _FakeResp("text/xml; charset=UTF-8", xml))
    url = "https://www.youtube.com/api/timedtext?v=kCc8FmEb1nY&lang=en"
    with pytest.raises(urlreader.ReadError, match="unsupported content type text/xml"):
        urlreader._download(url)                                        # default: HTML/PDF only
    assert urlreader._download(url, extra_types=urlreader.XML_TYPES) == (url, xml, "text/xml")
    with pytest.raises(urlreader.ReadError, match="text/xml"):
        urlreader.read(url)                                             # /read still refuses XML


def test_youtube_transcript_api_errors_and_scraper_fallback(monkeypatch):
    from ml_researcher import urlreader

    class TranscriptsDisabled(Exception):
        pass

    class DisabledApi:
        def fetch(self, video_id, languages=("en",)):
            raise TranscriptsDisabled("giant boilerplate with https://github.com/jdepoix/...")

    monkeypatch.setattr(tools, "_YouTubeTranscriptApi", DisabledApi)
    res = tools.youtube_transcript("kCc8FmEb1nY")
    assert res["status"] == "error"
    assert "disabled" in res["message"].lower()
    assert "github.com" not in res["message"]

    # Scraper fallback handles empty XML body without leaking lxml's "Document is empty"
    monkeypatch.setattr(tools, "_YouTubeTranscriptApi", None)
    watch = (
        b'{"captionTracks":[{"baseUrl":"https://www.youtube.com/api/timedtext?v=kCc8FmEb1nY&lang=en",'
        b'"languageCode":"en"}]}'
    )

    def fake_empty_xml(u, extra_types=()):
        return (u, watch, "text/html") if "watch?v=" in u else (u, b"", "text/xml")

    monkeypatch.setattr(urlreader, "_download", fake_empty_xml)
    empty_res = tools.youtube_transcript("kCc8FmEb1nY")
    assert empty_res["status"] == "error"
    assert "document is empty" not in empty_res["message"].lower()
    assert "empty caption track" in empty_res["message"].lower()


def test_youtube_transcript_translates_non_english_when_translatable(monkeypatch):
    class NoTranscriptFound(Exception):
        pass

    translated_to = []

    class FakeTrack:
        is_translatable = True

        def translate(self, lang):
            translated_to.append(lang)
            return SimpleNamespace(fetch=lambda: [SimpleNamespace(start=5.0, text="Translated to English.")])

        def fetch(self):
            return [SimpleNamespace(start=5.0, text="Original non-English.")]

    class NonEnglishApi:
        def fetch(self, video_id, languages=("en",)):
            raise NoTranscriptFound("no en")

        def list(self, video_id):
            return [FakeTrack()]

    monkeypatch.setattr(tools, "_YouTubeTranscriptApi", NonEnglishApi)
    res = tools.youtube_transcript("kCc8FmEb1nY")
    assert res["status"] == "ok"
    assert translated_to == ["en"]
    assert "Translated to English." in res["segments"][0]["text"]


# ------------------------------------------------------------------ researcher tool budget

def _scripted_llm(calls: list[tuple[str, dict]]):
    """RESEARCH_LLM stand-in: emits the scripted tool calls one per turn, then a final report."""
    script = list(calls)

    class LLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages, *a, **k):
            if g.FINAL_NOTE in str(messages[0].content) or not script:
                return AIMessage("final report")
            name, args = script.pop(0)
            return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{len(script)}"}])

    return LLM()


def test_researcher_allows_a_fourth_call_only_for_a_deep_read(monkeypatch):
    ran = []

    def search(query: str) -> dict:
        """Search."""
        ran.append(("search", query))
        return {"status": "ok", "items": [query]}

    def arxiv_read_paper(arxiv_id: str) -> dict:
        """Read."""
        ran.append(("read", arxiv_id))
        return {"status": "ok", "sections": [arxiv_id]}

    agent = g.make_researcher([search, arxiv_read_paper], "test source", "report")
    monkeypatch.setattr(g, "RESEARCH_LLM", _scripted_llm([("search", {"query": f"q{i}"}) for i in range(5)]))
    g.run_researcher(agent, "topic", "q0")
    assert [r[0] for r in ran] == ["search"] * g.MAX_SEARCH_CALLS          # 4th search refused, loop stops

    ran.clear()
    monkeypatch.setattr(g, "RESEARCH_LLM", _scripted_llm(
        [("search", {"query": f"q{i}"}) for i in range(3)] + [("arxiv_read_paper", {"arxiv_id": "2210.02747"})]))
    monkeypatch.setattr(g, "_check_followup_tool_allowlist", lambda *a, **k: None)
    g.run_researcher(agent, "topic", "q0")
    assert [r[0] for r in ran] == ["search", "search", "search", "read"]

    ran.clear()
    notes_only = g.make_researcher(search, "notes", "report")
    monkeypatch.setattr(g, "RESEARCH_LLM", _scripted_llm([("search", {"query": f"q{i}"}) for i in range(5)]))
    g.run_researcher(notes_only, "topic", "q0")
    assert len(ran) == g.MAX_SEARCH_CALLS                                  # search-only researchers: old cap


# ------------------------------------------------------------------ job store

def test_save_result_thread_with_stock_lock_does_not_deadlock():
    saver = SqliteSaver(sqlite3.connect(":memory:", check_same_thread=False))   # LangGraph's non-reentrant lock
    worker = threading.Thread(target=jobs._save_result_thread, daemon=True, args=(
        saver, "agent-t", "topic", "prompt", "## report", {"links": [], "source_hits": []}))
    worker.start()
    worker.join(timeout=60)
    assert not worker.is_alive(), "saving an agent result deadlocked"
    state = g.build_graph(checkpointer=saver).get_state({"configurable": {"thread_id": "agent-t"}})
    assert state.next == () and len(state.values["messages"]) == 2              # a finished turn


@pytest.fixture
def jobs_conn(tmp_path):
    conn = jobs.connect(tmp_path / "jobs.sqlite")
    yield conn
    conn.close()


def _set(conn, job_id, **cols):
    conn.execute(f"UPDATE agent_jobs SET {', '.join(f'{k} = ?' for k in cols)} WHERE id = ?", (*cols.values(), job_id))
    conn.commit()


def test_reaper_stops_stuck_and_unhonoured_cancel_jobs(jobs_conn):
    now = time.time()
    stuck = jobs.create_job(jobs_conn, "paper_to_code", "Stuck", {})
    _set(jobs_conn, stuck["id"], status="running", pid=os.getpid(), created_at=now - 10_000)
    cancel = jobs.create_job(jobs_conn, "paper_to_code", "Cancel", {})
    _set(jobs_conn, cancel["id"], status="running", pid=os.getpid(), cancel_requested=1, updated_at=now - 1_000)
    fresh = jobs.create_job(jobs_conn, "paper_to_code", "Fresh", {})
    _set(jobs_conn, fresh["id"], status="running", pid=os.getpid())
    assert jobs.reap_stale_jobs(jobs_conn) == 2
    assert jobs.get_job(jobs_conn, stuck["id"])["status"] == "failed"
    assert "time limit" in jobs.get_job(jobs_conn, stuck["id"])["error"]
    assert jobs.get_job(jobs_conn, cancel["id"])["status"] == "cancelled"
    assert jobs.get_job(jobs_conn, fresh["id"])["status"] == "running"          # healthy job untouched


def test_cancel_grace_counts_from_the_cancel_click_not_the_last_step(jobs_conn):
    j = jobs.create_job(jobs_conn, "paper_to_code", "Ignores cancel", {})
    _set(jobs_conn, j["id"], status="running", pid=os.getpid())
    assert jobs.request_cancel(jobs_conn, j["id"])
    first_click = jobs.get_job(jobs_conn, j["id"])["cancel_requested_at"]
    jobs.request_cancel(jobs_conn, j["id"])                                     # a second click doesn't reset it
    assert jobs.get_job(jobs_conn, j["id"])["cancel_requested_at"] == first_click
    _set(jobs_conn, j["id"], cancel_requested_at=time.time() - 1_000)
    jobs.append_step(jobs_conn, j["id"], "still logging steps")                # bumps updated_at to now
    assert jobs.reap_stale_jobs(jobs_conn) == 1
    assert jobs.get_job(jobs_conn, j["id"])["status"] == "cancelled"


def test_jobs_db_from_before_cancel_requested_at_is_migrated(tmp_path):
    path = tmp_path / "old_jobs.sqlite"
    old = sqlite3.connect(str(path))
    old.execute("""CREATE TABLE agent_jobs (id TEXT PRIMARY KEY, agent_id TEXT NOT NULL, title TEXT NOT NULL,
        params_json TEXT NOT NULL, status TEXT NOT NULL, steps_json TEXT NOT NULL, result_thread_id TEXT,
        result_summary TEXT, artifacts_json TEXT, error TEXT, pid INTEGER, cancel_requested INTEGER DEFAULT 0,
        created_at REAL NOT NULL, updated_at REAL NOT NULL)""")
    old.execute("INSERT INTO agent_jobs VALUES ('old1', 'flashcard_maker', 'Old', '{}', 'completed', '[]', "
                "'', '', '{}', '', NULL, 0, 1.0, 2.0)")
    old.commit()
    old.close()
    conn = jobs.connect(path)
    job = jobs.get_job(conn, "old1")
    assert job["status"] == "completed" and job["cancel_requested_at"] is None
    assert jobs.create_job(conn, "flashcard_maker", "New", {})["status"] == "queued"
    conn.close()


def test_reaper_never_trusts_or_signals_a_recycled_pid(jobs_conn):
    other = subprocess.Popen(["sleep", "30"])                                    # alive, but not our worker
    try:
        j = jobs.create_job(jobs_conn, "paper_to_code", "Recycled", {})
        _set(jobs_conn, j["id"], status="running", pid=other.pid, created_at=time.time() - 10_000)
        assert jobs.reap_stale_jobs(jobs_conn) == 1
        assert "stopped unexpectedly" in jobs.get_job(jobs_conn, j["id"])["error"]
        assert other.poll() is None                                               # not killed
    finally:
        other.kill()
        other.wait()


def test_run_job_does_not_restart_a_reaped_job(jobs_conn):
    j = jobs.create_job(jobs_conn, "flashcard_maker", "Late worker", {"topic": "x"})
    _set(jobs_conn, j["id"], status="failed", error="Queued job never started.")
    out = jobs.run_job(j["id"], conn=jobs_conn, saver=object(), study_conn=object())
    assert out["status"] == "failed" and out["error"] == "Queued job never started."


# ------------------------------------------------------------------ agents

def test_fit_sections_keeps_every_section():
    parts = ["A" * 30_000, "B" * 30_000, "C" * 500, "D" * 20_000]
    out = agents._fit_sections(parts, 46_000)
    assert len(out) <= 46_000
    assert all(ch in out for ch in "ABCD") and "C" * 500 in out              # short section kept whole
    assert agents._fit_sections(["x", "y"], 100) == "x\n\ny"


def test_keywords_paper_choice_and_code_file_ranking(monkeypatch):
    assert agents._keywords("Flow Matching for Generative Modeling") == "Flow Matching Generative Modeling"
    papers = [{"title": "A Survey of Diffusion"}, {"title": "Flow Matching for Generative Modeling"}]
    assert agents._pick_paper(papers, "flow matching generative modeling") == 1
    assert agents._pick_paper(papers, "something else entirely") == 0

    files = [{"repo": "o/r", "path": p, "url": f"https://github.com/o/r/blob/main/{p}"} for p in
             ("tests/test_model.py", "setup.py", "examples/train.py", "torchcfm/flow_matching.py", "utils/io.py")]
    monkeypatch.setattr(tools, "github_code_search", lambda q, repo="", max_results=3: {"status": "ok", "files": files})
    allowed: list[str] = []
    assert agents._pick_code_file("o/r", "Flow Matching", allowed)["path"] == "torchcfm/flow_matching.py"

    # Method files (path/loss/solver/sampler) beat generic backbones (models/unet.py)
    fm_files = {
        '"nn.Module" language:python': [
            {"repo": "o/fm", "path": "flow_matching/models/unet.py",
             "url": "https://github.com/o/fm/blob/main/flow_matching/models/unet.py"},
        ],
        "def language:python": [
            {"repo": "o/fm", "path": "flow_matching/path/path.py",
             "url": "https://github.com/o/fm/blob/main/flow_matching/path/path.py"},
            {"repo": "o/fm", "path": "flow_matching/utils.py",
             "url": "https://github.com/o/fm/blob/main/flow_matching/utils.py"},
        ],
    }
    monkeypatch.setattr(tools, "github_code_search",
                        lambda q, repo="", max_results=8: {"status": "ok", "files": fm_files.get(q, [])})
    picked_file = agents._pick_code_file(
        "o/fm", "Flow Matching", [], focus="Derive conditional vector field and training loss"
    )
    assert picked_file["path"] == "flow_matching/path/path.py"

    # Non-PyTorch (Keras/TF/JAX) repos without nn.Module still find code via def/class fallback,
    # and private / profiling helpers inside a keyword-named folder (rope/_nvtx.py) are penalized
    keras_files = {
        "class language:python": [
            {"repo": "o/roformer", "path": "rope/_nvtx.py",
             "url": "https://github.com/o/roformer/blob/main/rope/_nvtx.py"},
            {"repo": "o/roformer", "path": "train.py", "url": "https://github.com/o/roformer/blob/main/train.py"},
        ],
    }
    monkeypatch.setattr(tools, "github_code_search",
                        lambda q, repo="", max_results=8: {"status": "ok", "files": keras_files.get(q, [])})
    assert agents._pick_code_file("o/roformer", "RoPE", [])["path"] == "train.py"


def test_github_lookup_prefers_repos_citing_the_arxiv_id(monkeypatch):
    queries = []

    def fake_search(q, max_results=6):
        queries.append(q)
        if "in:readme" in q:
            return {"status": "ok", "repos": []}
        return {"status": "ok", "repos": [{"name": "o/cfm", "url": "https://github.com/o/cfm", "stars": 5}]}

    monkeypatch.setattr(tools, "github_search", fake_search)
    monkeypatch.setattr(tools, "github_read_file", lambda repo, path="README.md": {"status": "error"})
    monkeypatch.setattr(tools, "github_code_search", lambda q, repo="", max_results=3: {"status": "ok", "files": []})
    monkeypatch.setattr(tools, "github_list_files", lambda repo, path="": {"status": "ok", "files": []})
    ctx = _ctx()
    _, links = agents._fetch_top_github_implementation(
        "Flow Matching for Generative Modeling", [], ctx, arxiv_id="2210.02747")
    assert queries == ["2210.02747 in:readme language:python",
                       "Flow Matching language:python"]
    assert links == ["https://github.com/o/cfm"]
    assert any(label.startswith("Chose GitHub repo o/cfm") for label, *_ in ctx.state["steps"])

    # Canonical library (facebookresearch/flow_matching) beats unrelated/smaller repos when merged
    picked = agents._pick_repo([
        {"name": "jjunak-yun/FLowHigh_code", "stars": 125, "description": "Audio super-resolution"},
        {"name": "keishihara/flow-matching", "stars": 131, "description": "Flow Matching for Generative Modeling"},
        {"name": "facebookresearch/flow_matching", "stars": 4883,
         "description": "A PyTorch library for Flow Matching generative modeling"},
    ], "Flow Matching for Generative Modeling", cites_arxiv={"jjunak-yun/flowhigh_code", "keishihara/flow-matching"})
    assert picked["name"] == "facebookresearch/flow_matching"

    # Unrelated namesake repo (Hillobar/Rope face-swap) matches < 2 title keywords and loses to official arXiv repo
    rope_picked = agents._pick_repo([
        {"name": "Hillobar/Rope", "stars": 5422, "description": "GUI-focused roop face swapping"},
        {"name": "ZhuiyiTechnology/roformer", "stars": 1168, "description": "Rotary Transformer"},
    ], "RoFormer: Enhanced Transformer with Rotary Position Embedding", cites_arxiv={"zhuiyitechnology/roformer"})
    assert rope_picked["name"] == "ZhuiyiTechnology/roformer"


def test_code_auditor_passes_matched_paper_id_and_title_to_github(monkeypatch):
    seen = []
    monkeypatch.setattr(tools, "search_my_code", lambda q, top_k=8: {"status": "ok", "hits": []})
    monkeypatch.setattr(tools, "search_local_notes", lambda q, top_k=5: {"status": "ok", "hits": []})
    monkeypatch.setattr(tools, "arxiv_search", lambda q, max_results=3: {
        "status": "ok",
        "papers": [
            {"arxiv_id": "2210.02747", "title": "Flow Matching for Generative Modeling",
             "authors": "Lipman", "year": 2022, "url": "https://arxiv.org/abs/2210.02747", "abstract": "fm"},
        ],
    })
    monkeypatch.setattr(
        agents, "_fetch_top_github_implementation",
        lambda q, allowed, ctx, arxiv_id="", focus="": seen.append((q, arxiv_id)) or ("", []),
    )
    monkeypatch.setattr(g, "SANDBOX", None)
    monkeypatch.setattr(agents, "MAIN_LLM", FakeLLM(AIMessage("## Audit\nok")))

    agents.run_code_auditor({"project_query": "cfm_loss", "reference_topic": "Flow Matching for Generative Modeling",
                             "run_sandbox_check": False}, _ctx())
    assert seen == [("Flow Matching for Generative Modeling", "2210.02747")]

    # Single-word repo name ('nanoGPT') isn't hijacked by an unrelated arXiv paper title
    seen.clear()
    monkeypatch.setattr(tools, "arxiv_search", lambda q, max_results=3: {
        "status": "ok",
        "papers": [
            {"arxiv_id": "2506.22419", "title": "LLM Speedrunning Benchmark: Reproducing NanoGPT",
             "authors": "X", "year": 2025, "url": "https://arxiv.org/abs/2506.22419", "abstract": "bench"},
        ],
    })
    agents.run_code_auditor({"project_query": "CausalSelfAttention", "reference_topic": "nanoGPT",
                             "run_sandbox_check": False}, _ctx())
    assert seen == [("nanoGPT", "")]


def test_pick_repo_drops_daily_listing_repos_and_penalises_awesome_lists():
    picked = agents._pick_repo([
        {"name": "launchpad001/coronavirus_data_every_day", "stars": 1, "description": "Daily data tracker"},
        {"name": "user/awesome-rotary-papers", "stars": 400, "description": "Curated list of rotary position papers"},
        {"name": "naver-ai/rope-vit", "stars": 472, "description": "Rotary Position Embedding for Vision Transformer"},
    ], "Context-aware Rotary Position Embedding", cites_arxiv={"launchpad001/coronavirus_data_every_day"})
    assert picked["name"] == "naver-ai/rope-vit"


def test_find_canonical_paper_falls_back_from_s2_429_to_openalex(monkeypatch):
    def fake_get(url, **kw):
        if "semanticscholar.org" in url:
            return SimpleNamespace(status_code=429, raise_for_status=lambda: None, json=lambda: {})
        return SimpleNamespace(
            status_code=200,
            raise_for_status=lambda: None,
            json=lambda: {
                "results": [
                    {
                        "title": "Context-aware Rotary Position Embedding",
                        "publication_year": 2025,
                        "cited_by_count": 14,
                        "primary_location": {"landing_page_url": "https://arxiv.org/abs/2501.00001"},
                        "locations": [],
                        "authorships": [{"author": {"display_name": "Someone"}}],
                    },
                    {
                        "title": "RoFormer: Enhanced Transformer with Rotary Position Embedding",
                        "publication_year": 2023,
                        "cited_by_count": 8310,
                        "primary_location": {"landing_page_url": "http://arxiv.org/abs/2104.09864"},
                        "locations": [],
                        "authorships": [{"author": {"display_name": "Jianlin Su"}}],
                    },
                ]
            },
        )

    monkeypatch.setattr(tools.requests, "get", fake_get)
    monkeypatch.setattr(tools, "_pace", lambda *a, **k: None)
    allowed: list[str] = []
    canon = agents._resolve_canonical_paper("Rotary Position Embedding", allowed)
    assert canon is not None and canon["arxiv_id"] == "2104.09864"
    assert "https://arxiv.org/abs/2104.09864" in allowed


def test_canonical_paper_matches_abstract_penalises_surveys_and_stops_generic_words(monkeypatch):
    # Generic title words don't pollute GitHub keyword queries
    assert agents._keywords("A Survey of Novel Vision Transformer Approaches", 2) == "Vision Transformer"

    # Abstract matching lets 'ViT' hit 'An Image is Worth 16x16 Words' and penalises surveys
    monkeypatch.setattr(tools, "find_canonical_paper", lambda q, max_results=8: {
        "status": "ok",
        "source": "semantic_scholar",
        "papers": [
            {"arxiv_id": "2012.12556", "title": "A Survey on Vision Transformer", "citations": 6000,
             "abstract": "A comprehensive survey of Vision Transformer (ViT) methods.",
             "url": "https://arxiv.org/abs/2012.12556"},
            {"arxiv_id": "2010.11929", "title": "An Image is Worth 16x16 Words: Transformers for Image Recognition",
             "citations": 50000, "abstract": "We introduce Vision Transformer (ViT) applied directly to image patches.",
             "url": "https://arxiv.org/abs/2010.11929"},
        ],
    })
    assert agents._resolve_canonical_paper("ViT", [])["arxiv_id"] == "2010.11929"

    # Survey with more raw citations than an original paper still loses to the non-survey paper
    monkeypatch.setattr(tools, "find_canonical_paper", lambda q, max_results=8: {
        "status": "ok",
        "source": "semantic_scholar",
        "papers": [
            {"arxiv_id": "2301.00001", "title": "A Comprehensive Survey on Flow Matching", "citations": 2000,
             "abstract": "We review Flow Matching.", "url": "https://arxiv.org/abs/2301.00001"},
            {"arxiv_id": "2210.02747", "title": "Flow Matching for Generative Modeling", "citations": 500,
             "abstract": "We introduce Flow Matching.", "url": "https://arxiv.org/abs/2210.02747"},
        ],
    })
    assert agents._resolve_canonical_paper("Flow Matching", [])["arxiv_id"] == "2210.02747"

    # Single-word acronym 'RoPE' resolves to RoFormer via abstract, while 'nanoGPT' (casual mention) is ignored
    monkeypatch.setattr(tools, "find_canonical_paper", lambda q, max_results=8: {
        "status": "ok",
        "source": "openalex",
        "papers": [
            {"arxiv_id": "2104.09864", "title": "RoFormer: Enhanced Transformer with Rotary Position Embedding",
             "citations": 8310, "abstract": "We propose Rotary Position Embedding (RoPE) for transformers.",
             "url": "https://arxiv.org/abs/2104.09864"},
        ],
    })
    assert agents._resolve_canonical_paper("RoPE", [])["arxiv_id"] == "2104.09864"

    monkeypatch.setattr(tools, "find_canonical_paper", lambda q, max_results=8: {
        "status": "ok",
        "source": "openalex",
        "papers": [
            {"arxiv_id": "2502.07529", "title": "Training Deep Learning Models with Norm-Constrained LMOs",
             "citations": 265, "abstract": "We evaluate our optimizer on nanoGPT benchmarks.",
             "url": "https://arxiv.org/abs/2502.07529"},
        ],
    })
    assert agents._resolve_canonical_paper("nanoGPT", []) is None


def test_pick_code_file_prioritises_focus_and_falls_back_to_contents_api(monkeypatch):
    # 1) Big repo (timm): focus words ('Vision Transformer') come before long title and trigger a topic code search
    seen_queries = []

    def fake_code_search(q, repo="", max_results=8):
        seen_queries.append(q)
        if q == "Vision Transformer language:python":
            return {"status": "ok", "files": [
                {"repo": "huggingface/pytorch-image-models", "path": "timm/models/vision_transformer.py",
                 "url": "https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/vision_transformer.py"},
            ]}
        return {"status": "ok", "files": [
            {"repo": "huggingface/pytorch-image-models", "path": "inference.py",
             "url": "https://github.com/huggingface/pytorch-image-models/blob/main/inference.py"},
        ]}

    monkeypatch.setattr(tools, "github_code_search", fake_code_search)
    picked = agents._pick_code_file(
        "huggingface/pytorch-image-models",
        "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
        [],
        focus="Vision Transformer",
    )
    assert "Vision Transformer language:python" in seen_queries
    assert picked["path"] == "timm/models/vision_transformer.py"

    # 2) Repo missing from GitHub code search (DiT): falls back to top-level contents API and skips secret files
    monkeypatch.setattr(tools, "github_code_search", lambda q, repo="", max_results=8: {"status": "ok", "files": []})
    monkeypatch.setattr(tools.requests, "get", lambda url, **kw: SimpleNamespace(
        raise_for_status=lambda: None,
        json=lambda: [
            {"type": "file", "path": ".env", "html_url": "https://github.com/facebookresearch/DiT/blob/main/.env"},
            {"type": "file", "path": "download.py",
             "html_url": "https://github.com/facebookresearch/DiT/blob/main/download.py"},
            {"type": "file", "path": "models.py",
             "html_url": "https://github.com/facebookresearch/DiT/blob/main/models.py"},
            {"type": "dir", "path": "diffusion", "html_url": "https://github.com/facebookresearch/DiT/tree/main/diffusion"},
        ],
    ))
    dit_picked = agents._pick_code_file("facebookresearch/DiT", "Scalable Diffusion Models with Transformers", [])
    assert dit_picked["path"] == "models.py"


def test_tests_never_log_to_real_app_log():
    from ml_researcher import config, logging_config
    assert logging_config.LOG_DIR != config.DATA_DIR / "logs"
    assert logging_config.LOG_FILE.parent == logging_config.LOG_DIR
    assert "ml_researcher_test_logs_" in str(logging_config.LOG_DIR)


def test_lecture_notes_stop_without_captions(monkeypatch):
    llm = FakeLLM(AIMessage("should not be called"))
    monkeypatch.setattr(agents, "MAIN_LLM", llm)
    monkeypatch.setattr(tools, "youtube_transcript", lambda vid, query="", max_segments=8: {
        "status": "error", "message": "No public English captions available for this video."})
    with pytest.raises(ValueError, match="No usable captions"):
        agents.run_lecture_notes({"video_query": "kCc8FmEb1nY", "make_flashcards": True}, _ctx())
    assert llm.calls == []                                   # no notes or flashcards invented from the title


def test_deep_verifier_gathers_evidence_for_every_claim(monkeypatch):
    from ml_researcher import urlreader
    claims = [agents.ClaimToVerify(claim=f"claim {i}", search_query=f"query {i}") for i in range(1, 7)]
    asked = []
    monkeypatch.setattr(urlreader, "read", lambda u: {"url": u, "title": "Post", "text": "body", "chars": 4,
                                                      "truncated": False})
    monkeypatch.setattr(tools, "search_local_notes", lambda q, top_k=3: {"status": "ok", "hits": []})
    monkeypatch.setattr(tools, "arxiv_search", lambda q, max_results=2: asked.append(q) or {"status": "ok",
                                                                                             "papers": []})
    monkeypatch.setattr(g, "SANDBOX", None)
    final = FakeLLM(AIMessage("## Verification summary\nok"))

    class LLM:
        def with_structured_output(self, *a, **k):
            return FakeLLM(agents.ClaimList(claims=claims))

        def invoke(self, msgs, *a, **k):
            return final.invoke(msgs)

    monkeypatch.setattr(agents, "MAIN_LLM", LLM())
    agents.run_deep_verifier({"source_mode": "read_url", "read_url": "https://example.org/x"}, _ctx())
    assert asked == [f"query {i}" for i in range(1, 7)]
    assert "CLAIM 6: claim 6" in final.calls[0][1].content


def test_weak_cards_only_struggling(tmp_path):
    conn = study.connect(tmp_path / "study.sqlite")
    study.add_flashcards(conn, "t", "topic", [
        {"question": "Unreviewed card question?", "answer": "a"},
        {"question": "Lapsed card question here?", "answer": "b"},
    ])
    lapsed = next(c for c in study.list_cards(conn) if c["question"].startswith("Lapsed"))
    study.grade(conn, lapsed["id"], "again")
    assert [c["question"] for c in study.weak_cards(conn, only_struggling=True)] == ["Lapsed card question here?"]
    assert len(study.weak_cards(conn)) == 2                  # default behaviour unchanged for other callers
    conn.close()


def test_literature_radar_counts_web_searches_against_the_budget(monkeypatch):
    from ml_researcher import websearch
    web_calls = []
    monkeypatch.setattr(tools, "arxiv_search", lambda q, max_results=4: {"status": "ok", "papers": []})
    monkeypatch.setattr(tools, "search_local_notes", lambda q, top_k=4: {"status": "ok", "hits": []})
    monkeypatch.setattr(websearch, "available", lambda: True)
    monkeypatch.setattr(websearch, "search", lambda q: web_calls.append(q) or ("- none", [], {}))
    monkeypatch.setattr(agents, "MAIN_LLM", FakeLLM(AIMessage("## Executive digest\nok")))

    ctx = _ctx(max_llm_calls=3)
    agents.run_literature_radar({"topics": "a, b, c, d, e", "use_web": True}, ctx)
    assert len(web_calls) == 2 and ctx.state["calls"] == 3     # 2 searches + the digest, never over budget
    assert any(label.startswith("Skipped /web") for label, *_ in ctx.state["steps"])


# ------------------------------------------------------------------ pacing and theme

def test_pace_spaces_calls_to_one_api():
    t0 = time.monotonic()
    for _ in range(3):
        tools._pace("test_api", 0.15)
    assert time.monotonic() - t0 >= 0.29
    t1 = time.monotonic()
    tools._pace("other_api", 5.0)                             # a first call never waits
    assert time.monotonic() - t1 < 0.1


def test_theme_switch_failure_disables_toggle_not_app(monkeypatch):
    import streamlit as st

    from app_pages import shared
    monkeypatch.setattr(shared, "_theme_switch_ok", True)
    monkeypatch.setattr(st, "get_option", lambda key: "dark")

    def boom(*a, **k):
        raise AttributeError("private API removed")

    monkeypatch.setattr(st._config, "set_option", boom)
    assert shared.apply_theme("light") is False
    assert shared._theme_switch_ok is False
