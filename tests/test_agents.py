"""Unit, URL-security, and Streamlit UI tests for Tier 1 background agents:
  - Paper-to-Code Deep Dive (paper_to_code)
  - Code vs. Paper Auditor (code_auditor)
  - Flashcard Maker (flashcard_maker) + native study.sqlite integration & Anki TSV export
  - SQLite job store, cancellation, stale-PID reaping, and app_pages/agents.py UI
"""
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from ml_researcher import agents, attachments, jobs, pdfworker, readers, study, tools
from ml_researcher import graph as g
from tests.conftest import FakeLLM


@pytest.fixture
def agent_env(tmp_path, monkeypatch):
    jobs_conn = jobs.connect(tmp_path / "jobs.sqlite")
    study_conn = study.connect(tmp_path / "study.sqlite")
    ckpt_conn = sqlite3.connect(str(tmp_path / "checkpoints.sqlite"), check_same_thread=False)
    saver = SqliteSaver(ckpt_conn)
    saver.lock = jobs._lock
    monkeypatch.setattr(attachments, "DOC_DIR", tmp_path / "tmp_files")
    monkeypatch.setattr(attachments, "DOC_CACHE", tmp_path / "doc_extracts.json")
    monkeypatch.setattr(attachments, "_cache", {})
    monkeypatch.setattr(readers, "MIN_TEXT", 0)
    yield SimpleNamespace(jobs_conn=jobs_conn, study_conn=study_conn, saver=saver,
                          ckpt_path=tmp_path / "checkpoints.sqlite", tmp_path=tmp_path)
    ckpt_conn.close()
    jobs_conn.close()
    study_conn.close()


def _pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    pg = doc.new_page()
    pg.insert_textbox(pymupdf.Rect(50, 50, 560, 740), text, fontsize=11)
    blob = doc.tobytes()
    doc.close()
    return blob


def test_study_add_flashcards_and_anki_tsv(agent_env):
    cards = [
        {"question": "What is the Flow Matching loss?",
         "answer": "It regresses $v_\\theta(x_t, t)$ onto $u_t(x_t|x_1)$:\n$$\\mathcal{L} = \\|v_\\theta - u_t\\|^2$$",
         "category": "derivation"},
        {"question": "What is the Flow Matching loss?", "answer": "duplicate ignored", "category": "derivation"},
        {"question": "Why divide attention logits by $\\sqrt{d_k}$?",
         "answer": "To keep variance $O(1)$ so softmax does not saturate.",
         "category": "concept"},
    ]
    added = study.add_flashcards(agent_env.study_conn, "t-cards", "Flow Matching", cards)
    assert added == 2
    due = study.due(agent_env.study_conn)
    assert len(due) == 2
    # Pre-answered cards return stored answer with ZERO LLM calls
    assert "v_\\theta" in study.model_answer(agent_env.study_conn, due[0], llm=FakeLLM(RuntimeError("no LLM")))

    tsv = study.to_anki_tsv(cards[:1], tag="Flow Matching!")
    assert r"\(v_\theta(x_t, t)\)" in tsv
    assert r"\[\mathcal{L} = \|v_\theta - u_t\|^2\]" in tsv
    assert "<br>" in tsv and tsv.endswith("\tFlow_Matching derivation\n")


def test_jobs_lifecycle_cancel_and_stale_reaper(agent_env):
    j = jobs.create_job(agent_env.jobs_conn, "flashcard_maker", "Test deck", {"topic": "ViT"})
    assert j["status"] == "queued"
    assert jobs.request_cancel(agent_env.jobs_conn, j["id"]) is True
    assert jobs.get_job(agent_env.jobs_conn, j["id"])["status"] == "cancelled"

    # Reap a simulated crashed worker whose PID is dead
    j2 = jobs.create_job(agent_env.jobs_conn, "paper_to_code", "Dead worker", {"arxiv_id": "2210.02747"})
    agent_env.jobs_conn.execute(
        "UPDATE agent_jobs SET status = 'running', pid = 99999999 WHERE id = ?", (j2["id"],)
    )
    agent_env.jobs_conn.commit()
    assert jobs.reap_stale_jobs(agent_env.jobs_conn) == 1
    reaped = jobs.get_job(agent_env.jobs_conn, j2["id"])
    assert reaped["status"] == "failed" and "stopped unexpectedly" in reaped["error"]


def test_agent1_paper_to_code_end_to_end_and_url_security(agent_env, monkeypatch):
    # Arbitrary non-arXiv URL is rejected immediately
    bad = jobs.create_job(agent_env.jobs_conn, "paper_to_code", "Bad URL",
                          {"arxiv_id": "https://evil.example/paper.pdf"})
    res_bad = jobs.run_job(bad["id"], conn=agent_env.jobs_conn, saver=agent_env.saver,
                           study_conn=agent_env.study_conn)
    assert res_bad["status"] == "failed" and "Invalid arXiv ID" in res_bad["error"]

    monkeypatch.setattr(tools, "arxiv_read_paper", lambda aid, query="", max_sections=4: {
        "status": "ok", "arxiv_id": aid, "title": "Flow Matching for Generative Modeling",
        "url": f"https://arxiv.org/abs/{aid}",
        "sections": [{"index": 1, "text": "Conditional vector field u_t(x|x_1) = (x_1 - x)/(1 - t)."}],
    })
    monkeypatch.setattr(tools, "arxiv_citations", lambda aid, direction="both", max_results=5: {
        "status": "ok", "arxiv_id": aid, "title": "Flow Matching", "citation_count": 1500,
        "url": f"https://arxiv.org/abs/{aid}",
        "references": [{"title": "Neural ODE", "year": 2018, "citations": 9000,
                        "url": "https://arxiv.org/abs/1806.07366"}],
        "cited_by": [{"title": "Rectified Flow", "year": 2023, "citations": 800,
                      "url": "https://arxiv.org/abs/2209.03003"}],
    })
    monkeypatch.setattr(tools, "github_search", lambda q, max_results=4: {
        "status": "ok", "repos": [{"name": "atong01/conditional-flow-matching",
                                   "url": "https://github.com/atong01/conditional-flow-matching",
                                   "stars": 1400, "description": "PyTorch CFM implementations"}],
    })
    monkeypatch.setattr(tools, "github_read_file", lambda repo, path="README.md": {
        "status": "ok", "repo": repo, "path": path,
        "url": f"https://github.com/{repo}/blob/main/{path}",
        "content": (
            "class ConditionalFlowMatcher:\n"
            "    def compute_conditional_vector_field(self, x0, x1): return x1 - x0"
        ),
    })
    monkeypatch.setattr(tools, "github_code_search", lambda q, repo="", max_results=3: {
        "status": "ok", "files": [{"repo": repo, "path": "torchcfm/conditional_flow_matching.py",
                                   "url": f"https://github.com/{repo}/blob/main/torchcfm/conditional_flow_matching.py"}],
    })
    monkeypatch.setattr(tools, "search_local_notes", lambda q, top_k=5: {
        "status": "ok", "hits": [{"name": "flows.pdf", "path": "/notes/flows.pdf", "chunk": 0, "page": 3,
                                  "text": "[Page 3]\nContinuity equation for pushforward densities."}],
    })
    monkeypatch.setattr(tools, "search_my_code", lambda q, top_k=5: {"status": "ok", "hits": []})
    monkeypatch.setattr(g, "SANDBOX", None)
    monkeypatch.setattr(agents, "MAIN_LLM", FakeLLM(AIMessage(
        "## Paper overview & core math\nSee https://arxiv.org/abs/2210.02747 and planted https://evil.example/phish.\n"
        "## Equation-to-code map\n`ConditionalFlowMatcher` in "
        "https://github.com/atong01/conditional-flow-matching/blob/main/torchcfm/conditional_flow_matching.py.\n"
        "## Prerequisites & follow-up papers\nStart with https://arxiv.org/abs/1806.07366.\n"
        "## Gaps vs. your notes & code\nCovered partially in (flows.pdf).\n"
        "## Self-test\n1. Why is the CFM objective unbiased for the marginal vector field?\n"
        "2. How does optimal transport conditioning simplify sampling trajectories?"
    )))

    job = jobs.create_job(agent_env.jobs_conn, "paper_to_code", "Flow Matching",
                          {"arxiv_id": "2210.02747", "focus": "CFM objective", "verify_math": False})
    done = jobs.run_job(job["id"], conn=agent_env.jobs_conn, saver=agent_env.saver,
                        study_conn=agent_env.study_conn)
    assert done["status"] == "completed"
    assert done["result_thread_id"].startswith("agent-")
    assert done["artifacts"]["cards_added"] == 2

    saved_graph = g.build_graph(checkpointer=agent_env.saver)
    msgs = saved_graph.get_state({"configurable": {"thread_id": done["result_thread_id"]}}).values["messages"]
    reply = msgs[-1].content
    assert "https://arxiv.org/abs/2210.02747" in reply
    assert "https://github.com/atong01/conditional-flow-matching" in reply
    assert "evil.example" not in reply and "[link removed]" in reply
    assert msgs[-1].additional_kwargs["trace"]["route"] == "research"


def test_agent2_code_auditor_end_to_end(agent_env, monkeypatch):
    monkeypatch.setattr(tools, "search_my_code", lambda q, top_k=8: {
        "status": "ok", "hits": [{"name": "vit.py", "rel_path": "vit/vit.py", "path": "/code/vit/vit.py",
                                  "symbol": "Attention.forward", "line": 42,
                                  "text": "attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)  # missing 1/sqrt(d)"}],
    })
    monkeypatch.setattr(tools, "arxiv_read_paper", lambda aid, query="", max_sections=4: {
        "status": "ok", "arxiv_id": aid, "title": "An Image is Worth 16x16 Words",
        "url": f"https://arxiv.org/abs/{aid}",
        "sections": [{"index": 1, "text": "Multihead self-attention uses Pre-LN and 1/sqrt(D_h) scaling."}],
    })
    monkeypatch.setattr(tools, "search_local_notes", lambda q, top_k=5: {"status": "ok", "hits": []})
    monkeypatch.setattr(tools, "github_search", lambda q, max_results=4: {
        "status": "ok", "repos": [{"name": "karpathy/nanoGPT", "url": "https://github.com/karpathy/nanoGPT",
                                   "stars": 35000, "description": "Simple GPT"}],
    })
    monkeypatch.setattr(tools, "github_read_file", lambda repo, path="README.md": {
        "status": "ok", "repo": repo, "path": path,
        "url": f"https://github.com/{repo}/blob/main/{path}",
        "content": "att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))",
    })
    monkeypatch.setattr(tools, "github_code_search", lambda q, repo="", max_results=3: {"status": "ok", "files": []})
    monkeypatch.setattr(g, "SANDBOX", None)
    monkeypatch.setattr(agents, "MAIN_LLM", FakeLLM(AIMessage(
        "## Confirmed matches\nPatch projection matches.\n"
        "## Discrepancies & bugs\n`vit/vit.py :: Attention.forward (line 42)` omits $1/\\sqrt{d_k}$ scaling "
        "(compare https://arxiv.org/abs/2010.11929 and https://evil.example/bad).\n"
        "## Missing components & edge cases\nNone.\n"
        "## Concrete revision checklist\n- Add scaling.\n"
        "## Self-test\n1. What happens to softmax gradients when dot products are not divided by $\\sqrt{d_k}$?"
    )))

    job = jobs.create_job(agent_env.jobs_conn, "code_auditor", "vit vs ViT",
                          {"project_query": "vit Attention", "reference_topic": "ViT",
                           "arxiv_id": "2010.11929", "run_sandbox_check": False})
    done = jobs.run_job(job["id"], conn=agent_env.jobs_conn, saver=agent_env.saver,
                        study_conn=agent_env.study_conn)
    assert done["status"] == "completed"
    saved_graph = g.build_graph(checkpointer=agent_env.saver)
    state_vals = saved_graph.get_state({"configurable": {"thread_id": done["result_thread_id"]}}).values
    reply = state_vals["messages"][-1].content
    assert "vit/vit.py :: Attention.forward (line 42)" in reply
    assert "https://arxiv.org/abs/2010.11929" in reply
    assert "evil.example" not in reply


def test_agent3_flashcard_maker_from_notes_conversation_and_pdf(agent_env, monkeypatch):
    fake_deck = agents.FlashcardDeck(
        deck_title="Natural Gradient & Fisher Information",
        cards=[
            agents.FlashcardItem(
                question="How does the natural gradient update differ from Euclidean SGD?",
                answer="It preconditions by $F(\\theta)^{-1} \\nabla L(\\theta)$ (see https://evil.example/bad).",
                category="derivation",
                source_ref="fisher.pdf, p. 2",
            ),
            agents.FlashcardItem(
                question="What is the relationship between Fisher information and KL divergence?",
                answer=(
                    "The Fisher matrix is the local Hessian of "
                    "$D_{\\mathrm{KL}}(p_\\theta \\| p_{\\theta+d\\theta})$."
                ),
                category="concept",
                source_ref="fisher.pdf, p. 3",
            ),
        ],
    )
    monkeypatch.setattr(agents, "MAIN_LLM", FakeLLM(fake_deck))
    monkeypatch.setattr(tools, "search_local_notes", lambda q, top_k=10: {
        "status": "ok", "hits": [{"name": "fisher.pdf", "path": "/notes/fisher.pdf", "chunk": 0, "page": 2,
                                  "text": "[Page 2]\nNatural gradient uses inverse Fisher matrix F^{-1}."}],
    })
    monkeypatch.setattr(tools, "search_my_code", lambda q, top_k=5: {"status": "ok", "hits": []})

    # 1) Notes mode -> adds cards directly to study.sqlite AND scrubs planted evil.example URL!
    j1 = jobs.create_job(agent_env.jobs_conn, "flashcard_maker", "Fisher cards",
                         {"source_mode": "notes", "topic": "Fisher information", "count": 5, "save_to_review": True})
    done1 = jobs.run_job(j1["id"], conn=agent_env.jobs_conn, saver=agent_env.saver,
                         study_conn=agent_env.study_conn)
    assert done1["status"] == "completed"
    assert done1["artifacts"]["cards_added"] == 2
    assert len(done1["artifacts"]["flashcards"]) == 2
    assert all("evil.example" not in c["answer"] for c in done1["artifacts"]["flashcards"])
    assert len(study.due(agent_env.study_conn)) == 2

    # 2) Attached PDF mode
    pdf_meta = attachments.save_doc_upload(_pdf_bytes("Score matching avoids the partition function Z."), "score.pdf")
    j2 = jobs.create_job(agent_env.jobs_conn, "flashcard_maker", "Score PDF cards",
                         {"source_mode": "file", "file": pdf_meta, "count": 4, "save_to_review": False})
    done2 = jobs.run_job(j2["id"], conn=agent_env.jobs_conn, saver=agent_env.saver,
                         study_conn=agent_env.study_conn)
    assert done2["status"] == "completed"
    assert "cards_added" not in done2["artifacts"]        # save_to_review=False respected

    # 3) Existing conversation mode
    saved_graph = g.build_graph(checkpointer=agent_env.saver)
    saved_graph.update_state(
        {"configurable": {"thread_id": "existing-convo"}},
        {"messages": [HumanMessage("Explain Fisher"), AIMessage("Fisher is the curvature of KL.")],
         "topic": "Fisher curvature"},
    )
    j3 = jobs.create_job(agent_env.jobs_conn, "flashcard_maker", "Convo cards",
                         {"source_mode": "conversation", "thread_id": "existing-convo", "count": 4,
                          "save_to_review": True})
    done3 = jobs.run_job(j3["id"], conn=agent_env.jobs_conn, saver=agent_env.saver,
                         study_conn=agent_env.study_conn)
    assert done3["status"] == "completed"


def test_streamlit_agents_page_ui_launch_preview_and_cancel(agent_env, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import app_pages.shared as shared

    monkeypatch.setattr(shared, "CHECKPOINT_DB", agent_env.ckpt_path)
    shared.backend.clear()
    monkeypatch.setattr(jobs, "_conn", agent_env.jobs_conn)

    spawned = []
    monkeypatch.setattr(jobs, "spawn_worker", lambda jid, db_path=None: spawned.append(jid) or 12345)

    # Seed one completed flashcard job and one queued job
    j_done = jobs.create_job(agent_env.jobs_conn, "flashcard_maker", "Flashcards: Flow Matching",
                             {"source_mode": "notes", "topic": "Flow Matching"})
    agent_env.jobs_conn.execute(
        "UPDATE agent_jobs SET status = 'completed', result_thread_id = 'agent-flow-1', "
        "artifacts_json = ? WHERE id = ?",
        ('{"deck_title": "Flow Matching", "cards_added": 1, "flashcards": '
         '[{"question": "What is CFM?", "answer": "Conditional Flow Matching.", "category": "concept", '
         '"source_ref": "flows.pdf"}]}', j_done["id"]),
    )
    j_run = jobs.create_job(agent_env.jobs_conn, "paper_to_code", "arXiv:2210.02747", {"arxiv_id": "2210.02747"})
    agent_env.jobs_conn.commit()

    page_script = Path(__file__).resolve().parent.parent / "app_pages" / "agents.py"
    try:
        at = AppTest.from_file(page_script, default_timeout=30).run()
        assert not at.exception, f"Agents page failed: {at.exception}"

        # Verify flashcard preview + cancel button rendered
        assert any("Preview 1 flashcards" in e.label for e in at.expander)
        at = at.button(key=f"cancel_{j_run['id']}").click().run()
        assert not at.exception
        assert jobs.get_job(agent_env.jobs_conn, j_run["id"])["status"] == "cancelled"

        # Launch a Paper-to-Code agent via the first form
        at.text_input[0].set_value("2210.02747")
        at.text_input[1].set_value("Flow Matching")
        at = at.button[0].click().run()
        assert not at.exception
        assert len(spawned) == 1
        assert jobs.get_job(agent_env.jobs_conn, spawned[0])["agent_id"] == "paper_to_code"
    finally:
        shared.backend.clear()
        monkeypatch.setattr(jobs, "_conn", None)


def test_upload_on_the_agents_page_opened_first_is_read_in_the_helper(agent_env, monkeypatch):
    """ui.py switches the helper on for every page, not the Researcher page for itself."""
    from streamlit.testing.v1 import AppTest

    import app_pages.shared as shared

    monkeypatch.setattr(shared, "PREFS_FILE", agent_env.tmp_path / "ui_prefs.json")
    monkeypatch.setattr(shared, "CHECKPOINT_DB", agent_env.ckpt_path)
    monkeypatch.setattr(jobs, "_conn", agent_env.jobs_conn)
    monkeypatch.setattr(jobs, "spawn_worker", lambda jid, db_path=None: 12345)
    monkeypatch.setattr(pdfworker, "_on", False)
    monkeypatch.setattr(pdfworker, "use", lambda: monkeypatch.setattr(pdfworker, "_on", True))
    read = []
    monkeypatch.setattr(pdfworker, "_call", lambda name, *args: read.append(name))
    shared.backend.clear()
    try:
        at = AppTest.from_file(Path(__file__).resolve().parent.parent / "ui.py", default_timeout=30)
        at.switch_page("app_pages/agents.py").run()
        at.file_uploader(key="p2c_upload").set_value(("paper.pdf", _pdf_bytes("Attention."), "application/pdf"))
        next(b for b in at.button if "Start Paper-to-Code" in b.label).click().run()
        assert not at.exception and read == ["check_pdf"]
        assert [j["params"]["file"]["name"] for j in jobs.list_jobs(agent_env.jobs_conn)] == ["paper.pdf"]
    finally:
        shared.backend.clear()


def test_review_page_shows_flashcard_filter_decks_and_jump_target(agent_env, monkeypatch):
    """Even with many older Self-test cards overdue, jumping to Flashcards / a deck on Review
    immediately surfaces those flashcards and lets the user flip and browse all decks."""
    from streamlit.testing.v1 import AppTest

    import app_pages.shared as shared

    monkeypatch.setattr(shared, "CHECKPOINT_DB", agent_env.ckpt_path)
    shared.backend.clear()
    monkeypatch.setattr(study, "_conn", agent_env.study_conn)

    # Seed older brief Self-test cards (much earlier due timestamp) + brand-new Flashcard Maker deck
    brief = "## Self-test\n1. Older self-test question about canonical GLMs?\n2. Second older self-test question?"
    study.add_brief(agent_env.study_conn, "old-brief-thread", "GLM Notes", brief)
    agent_env.study_conn.execute("UPDATE cards SET due = due - 999999 WHERE thread_id = 'old-brief-thread'")
    agent_env.study_conn.commit()

    study.add_flashcards(
        agent_env.study_conn,
        thread_id="agent-flow-cards",
        topic="Flow Matching Deck",
        flashcards=[
            {"question": "What is the Optimal Transport conditional path in Flow Matching?",
             "answer": "Linear interpolation $x_t = (1-t)x_0 + t x_1$ with constant velocity $x_1 - x_0$.",
             "category": "derivation", "source_ref": "arXiv:2210.02747"},
        ],
    )

    decks = study.decks(agent_env.study_conn)
    assert decks[0]["thread_id"] == "agent-flow-cards" and decks[0]["kind"] == "flashcard"
    assert len(study.list_cards(agent_env.study_conn, kind="flashcard", search="Optimal Transport")) == 1

    page_script = Path(__file__).resolve().parent.parent / "app_pages" / "review.py"
    try:
        at = AppTest.from_file(page_script, default_timeout=30)
        at.session_state["review_jump_kind"] = "flashcard"
        at.session_state["review_jump_thread"] = "agent-flow-cards"
        at = at.run()
        assert not at.exception, f"Review page failed: {at.exception}"

        md_all = "\n".join(m.value for m in at.markdown)
        assert "Optimal Transport conditional path in Flow Matching" in md_all
        assert "Older self-test question" not in md_all

        # Click "Flip / Show answer" -> instant stored answer with zero LLM calls
        flip_btns = [b for b in at.button if "Flip / Show answer" in b.label]
        assert flip_btns
        at = flip_btns[0].click().run()
        assert not at.exception
        assert "Linear interpolation" in "\n".join(m.value for m in at.markdown)
    finally:
        shared.backend.clear()
        monkeypatch.setattr(study, "_conn", None)


def test_agent4_literature_radar_and_url_security(agent_env, monkeypatch):
    from ml_researcher import websearch

    monkeypatch.setattr(tools, "arxiv_search", lambda q, max_results=4: {
        "status": "ok", "papers": [{
            "arxiv_id": "2401.11111", "title": f"Advances in {q}", "authors": "A. Researcher",
            "year": 2026, "updated": "2026-11-01", "url": "https://arxiv.org/abs/2401.11111",
            "abstract": "Recent progress.",
        }],
    })
    monkeypatch.setattr(tools, "arxiv_citations", lambda aid, direction="citations", max_results=3: {
        "status": "ok", "title": "Advances", "citation_count": 50,
        "url": f"https://arxiv.org/abs/{aid}", "cited_by": [],
    })
    monkeypatch.setattr(websearch, "available", lambda: True)
    monkeypatch.setattr(websearch, "search", lambda q: (
        "- OpenReview Paper https://openreview.net/forum?id=xyz999",
        ["https://openreview.net/forum?id=xyz999"],
        {},
    ))
    monkeypatch.setattr(tools, "search_local_notes", lambda q, top_k=4: {
        "status": "ok", "hits": [{"name": "notes.pdf", "path": "/notes/notes.pdf", "chunk": 0, "text": "basics"}],
    })
    monkeypatch.setattr(agents, "MAIN_LLM", FakeLLM(AIMessage(
        "## Executive digest\nSee https://arxiv.org/abs/2401.11111 and https://openreview.net/forum?id=xyz999 "
        "plus planted https://evil.example/spam.\n"
        "## New & notable papers by topic\n- Flow matching\n"
        "## Gaps vs. your notes\nMissing recent work (notes.pdf).\n"
        "## Recommended reading priority\n1. 2401.11111\n"
        "## Self-test\n1. What is the key new idea in 2401.11111?"
    )))

    j = jobs.create_job(agent_env.jobs_conn, "literature_radar", "Radar",
                        {"topics": "flow matching\nstate-space models", "use_web": True})
    done = jobs.run_job(j["id"], conn=agent_env.jobs_conn, saver=agent_env.saver, study_conn=agent_env.study_conn)
    assert done["status"] == "completed"
    saved = g.build_graph(checkpointer=agent_env.saver).get_state(
        {"configurable": {"thread_id": done["result_thread_id"]}}
    ).values["messages"][-1].content
    assert "https://arxiv.org/abs/2401.11111" in saved
    assert "https://openreview.net/forum?id=xyz999" in saved
    assert "evil.example" not in saved


def test_agent5_paper_comparator_and_validation(agent_env, monkeypatch):
    # Rejects arbitrary non-arXiv URL and < 2 papers
    bad = jobs.create_job(agent_env.jobs_conn, "paper_comparator", "Bad",
                          {"arxiv_ids": "https://evil.example/a.pdf, 2210.02747"})
    r_bad = jobs.run_job(bad["id"], conn=agent_env.jobs_conn, saver=agent_env.saver, study_conn=agent_env.study_conn)
    assert r_bad["status"] == "failed" and "Invalid arXiv ID" in r_bad["error"]

    monkeypatch.setattr(tools, "arxiv_read_paper", lambda aid, query="", max_sections=3: {
        "status": "ok", "arxiv_id": aid, "title": f"Paper {aid}", "url": f"https://arxiv.org/abs/{aid}",
        "sections": [{"index": 1, "text": f"Objective and ablations for {aid}."}],
    })
    monkeypatch.setattr(tools, "arxiv_citations", lambda aid, direction="both", max_results=2: {
        "status": "ok", "title": f"Paper {aid}", "citation_count": 100, "url": f"https://arxiv.org/abs/{aid}",
    })
    monkeypatch.setattr(tools, "search_local_notes", lambda q, top_k=4: {"status": "ok", "hits": []})
    monkeypatch.setattr(g, "SANDBOX", None)
    monkeypatch.setattr(agents, "MAIN_LLM", FakeLLM(AIMessage(
        "## Side-by-side comparison matrix\n| Paper | Objective |\n|---|---|\n"
        "| https://arxiv.org/abs/2210.02747 | CFM |\n| https://arxiv.org/abs/2006.11239 | DDPM |\n"
        "## Mathematical & algorithmic differences\nPlanted https://evil.example/x.\n"
        "## Empirical & ablation trade-offs\nFlow matching uses fewer NFE.\n"
        "## Contradictions, assumptions & when to use each\nBoth match marginal scores.\n"
        "## Self-test\n1. When does Gaussian CFM reduce to score matching?"
    )))

    j = jobs.create_job(agent_env.jobs_conn, "paper_comparator", "CFM vs DDPM",
                        {"arxiv_ids": "2210.02747, 2006.11239", "axes": "objective, NFE", "verify_math": False})
    done = jobs.run_job(j["id"], conn=agent_env.jobs_conn, saver=agent_env.saver, study_conn=agent_env.study_conn)
    assert done["status"] == "completed"
    saved = g.build_graph(checkpointer=agent_env.saver).get_state(
        {"configurable": {"thread_id": done["result_thread_id"]}}
    ).values["messages"][-1].content
    assert "https://arxiv.org/abs/2210.02747" in saved and "https://arxiv.org/abs/2006.11239" in saved
    assert "evil.example" not in saved


def test_agents_go_on_without_a_pdf_that_ends_the_reader(agent_env, monkeypatch):
    """If they have enough other sources; the steps and the report say what is missing. Otherwise the job fails."""
    ok = attachments.save_doc_upload(_pdf_bytes("Score matching avoids the partition function Z."), "ok.pdf")
    stuck = attachments.save_doc_upload(_pdf_bytes("Never read."), "stuck.pdf")
    real = readers.read_sections

    def read(path, *args, **kwargs):
        if str(path) == stuck["path"]:
            raise pdfworker.HelperDied("the PDF reader got stuck on this file")
        return real(path, *args, **kwargs)
    monkeypatch.setattr(readers, "read_sections", read)
    monkeypatch.setattr(tools, "arxiv_read_paper", lambda aid, query="", max_sections=3: {
        "status": "ok", "arxiv_id": aid, "title": f"Paper {aid}", "url": f"https://arxiv.org/abs/{aid}",
        "sections": [{"index": 1, "text": f"Objective of {aid}."}]})
    monkeypatch.setattr(tools, "arxiv_citations", lambda aid, **k: {"status": "error"})
    monkeypatch.setattr(agents, "_fetch_top_github_implementation", lambda *a, **k: ("(none)", []))
    for search in ("search_local_notes", "search_my_code"):
        monkeypatch.setattr(tools, search, lambda q, top_k=4: {"status": "ok", "hits": []})
    monkeypatch.setattr(g, "SANDBOX", None)
    model = FakeLLM(AIMessage("## Report\nDone."))
    monkeypatch.setattr(agents, "MAIN_LLM", model)

    def run(agent, params):
        job = jobs.create_job(agent_env.jobs_conn, agent, "Title", params | {"verify_math": False})
        job = jobs.run_job(job["id"], conn=agent_env.jobs_conn, saver=agent_env.saver, study_conn=agent_env.study_conn)
        if job["status"] == "failed":
            return job["error"]
        saved = g.build_graph(checkpointer=agent_env.saver).get_state(
            {"configurable": {"thread_id": job["result_thread_id"]}}).values["messages"]
        assert [s["detail"] for s in job["steps"] if s["status"] == "error"] == [why]
        return saved[-1].content
    why = "'stuck.pdf': the PDF reader got stuck on this file"
    with_note, ids = f"> ⚠️ **Left out:** {why}\n\n## Report\nDone.", "2210.02747, 2006.11239"
    assert run("paper_comparator", {"arxiv_ids": ids, "files": [stuck]}) == with_note
    assert run("paper_comparator", {"arxiv_ids": "2210.02747", "files": [stuck, ok]}) == with_note
    assert run("paper_to_code", {"arxiv_id": "2210.02747", "file": stuck}) == with_note
    assert len(model.calls) == 3 and "stuck" not in str(model.calls)        # nothing about a file it can't see
    assert "partition function" in str(model.calls[1])                      # the other file was read
    for agent, params in (("paper_comparator", {"files": [ok, stuck]}), ("paper_to_code", {"file": stuck}),
                          ("flashcard_maker", {"source_mode": "file", "file": stuck}),
                          ("deep_verifier", {"source_mode": "file", "file": stuck})):
        assert run(agent, params) == f"HelperDied: {why}"
    assert len(model.calls) == 3


@pytest.fixture
def papers(agent_env, monkeypatch):
    """run(agent, params) -> (job, report or None, what the model was sent). arXiv answers 503 for the IDs in `down`; a
    PDF called stuck.pdf ends the reader; pdf(name) is an uploaded one."""
    down, model = set(), FakeLLM(AIMessage("## Report\nDone."))
    real = readers.read_sections

    def read(path, *args, **kwargs):
        if Path(path).name in stuck:
            raise pdfworker.HelperDied("the PDF reader got stuck on this file")
        return real(path, *args, **kwargs)

    def page(url):
        aid = url.rsplit("/", 1)[1]
        if aid in down:
            raise tools.urlreader.ReadError("HTTP 503")
        return {"url": url, "title": f"Paper {aid}", "text": f"The objective of {aid} is explained here. " * 5}
    stuck = set()
    monkeypatch.setattr(readers, "read_sections", read)
    monkeypatch.setattr(tools.urlreader, "read", page)
    monkeypatch.setattr(tools, "arxiv_citations", lambda aid, **k: {"status": "error"})
    monkeypatch.setattr(tools, "arxiv_search", lambda q, **k: {"status": "error", "message": "HTTP 503"})
    monkeypatch.setattr(agents, "_resolve_canonical_paper", lambda topic, urls: None)
    monkeypatch.setattr(agents, "_fetch_top_github_implementation", lambda *a, **k: ("(none)", []))
    for search in ("search_local_notes", "search_my_code"):
        monkeypatch.setattr(tools, search, lambda q, top_k=4: {"status": "ok", "hits": []})
    monkeypatch.setattr(g, "SANDBOX", None)
    monkeypatch.setattr(agents, "MAIN_LLM", model)

    def pdf(name):
        meta = attachments.save_doc_upload(_pdf_bytes(f"What {name} says about the partition function."), name)
        if name == "stuck.pdf":
            stuck.add(Path(meta["path"]).name)
        return meta

    def run(agent, params):
        model.calls.clear()
        job = jobs.create_job(agent_env.jobs_conn, agent, "Title", params | {"verify_math": False})
        job = jobs.run_job(job["id"], conn=agent_env.jobs_conn, saver=agent_env.saver, study_conn=agent_env.study_conn)
        if job["status"] == "failed":
            return job, None, model.calls
        saved = g.build_graph(checkpointer=agent_env.saver).get_state(
            {"configurable": {"thread_id": job["result_thread_id"]}}).values["messages"]
        return job, saved[-1].content, str(model.calls)
    return SimpleNamespace(run=run, pdf=pdf, down=down)


NO_A, NO_B = ("Could not read arXiv paper 2210.02747: HTTP 503", "Could not read arXiv paper 2006.11239: HTTP 503")
NO_PDF = "'stuck.pdf': the PDF reader got stuck on this file"
NO_SEARCH = "arXiv search for 'flow matching': HTTP 503"
TOO_FEW = "RuntimeError: Too few papers could be read: "
A, B = "2210.02747", "2006.11239"


@pytest.mark.parametrize("agent, params, files, why", [
    ("paper_comparator", {"arxiv_ids": f"{A} {B}"}, ["stuck.pdf"], [NO_A, NO_B]),        # the PDF can't save it
    ("paper_comparator", {"arxiv_ids": f"{A} {B}"}, ["good.pdf"], [NO_A, NO_B]),
    ("paper_comparator", {"arxiv_ids": A}, ["good.pdf", "stuck.pdf"], [NO_A, NO_PDF]),
    ("paper_to_code", {"topic": "flow matching"}, ["stuck.pdf"], [NO_PDF, NO_SEARCH]),
    ("paper_to_code", {"topic": "flow matching"}, [], [NO_SEARCH]),
    ("paper_to_code", {"arxiv_id": A}, ["stuck.pdf"], [NO_PDF, NO_A]),
    ("paper_to_code", {"arxiv_id": A}, [], [NO_A]),
])
def test_too_few_papers_read_fails_the_job_with_every_reason(agent, params, files, why, papers):
    papers.down.update((A, B))
    metas = [papers.pdf(name) for name in files]
    job, _, calls = papers.run(agent, params | ({"files": metas} if agent == "paper_comparator" else
                                                {"file": metas[0]} if metas else {}))
    assert (job["status"], job["error"]) == ("failed", TOO_FEW + "; ".join(why))
    assert not calls                                                # no model call for a report without papers


def test_a_report_names_and_does_not_count_the_papers_left_out(papers):
    papers.down.add(A)
    ok, stuck = papers.pdf("good.pdf"), papers.pdf("stuck.pdf")
    job, report, sent = papers.run("paper_comparator", {"arxiv_ids": f"{A}, {B}", "files": [stuck, ok]})
    assert job["result_summary"].startswith("Compared 2 papers across ")
    assert report == f"> ⚠️ **Left out:** {NO_A}; {NO_PDF}\n\n## Report\nDone."
    assert [s["detail"] for s in job["steps"] if s["status"] == "error"] == [NO_A, NO_PDF]
    assert "Compare papers: Paper 2006.11239 vs good.pdf" in sent and A not in sent and "stuck" not in sent

    job, report, sent = papers.run("paper_to_code", {"arxiv_id": A, "file": ok})
    assert report == f"> ⚠️ **Left out:** {NO_A}\n\n## Report\nDone." and "could not read" not in sent.lower()
    assert job["result_summary"] == "Paper-to-Code brief for good.pdf" and "partition function" in sent

    job, report, sent = papers.run("paper_to_code", {"topic": "flow matching", "file": ok})
    assert report.startswith(f"> ⚠️ **Left out:** {NO_SEARCH}\n\n")


def test_a_paper_without_any_text_was_not_read(papers, monkeypatch):
    """A scan, for example. An arXiv page can be empty as well."""
    empty = papers.pdf("scan.pdf")
    monkeypatch.setattr(attachments, "extract_document", lambda item: "")
    _, report, _ = papers.run("paper_comparator", {"arxiv_ids": f"{A}, {B}", "files": [empty]})
    assert report.startswith("> ⚠️ **Left out:** 'scan.pdf': no text could be read from this file\n\n")
    job, *_ = papers.run("paper_to_code", {"file": empty})
    assert job["error"] == TOO_FEW + "'scan.pdf': no text could be read from this file"


def test_agent6_weak_spot_tutor_and_agent7_lecture_notes(agent_env, monkeypatch):
    # Seed a high-lapse weak card
    study.add_flashcards(
        agent_env.study_conn, "old-deck", "Score Matching",
        [{"question": "Why does Denoising Score Matching avoid the trace of the Jacobian?",
          "answer": "Integration by parts shifts the derivative onto the known Gaussian perturbation kernel.",
          "category": "derivation"}],
    )
    cid = study.list_cards(agent_env.study_conn)[0]["id"]
    study.grade(agent_env.study_conn, cid, "again")       # lapses = 1
    assert study.weak_cards(agent_env.study_conn, limit=3)[0]["lapses"] == 1

    monkeypatch.setattr(tools, "search_local_notes", lambda q, top_k=6: {
        "status": "ok", "hits": [{"name": "score.pdf", "path": "/notes/score.pdf", "chunk": 0,
                                  "text": "Vincent (2011) proves DSM equivalence."}],
    })
    monkeypatch.setattr(tools, "youtube_search", lambda q, max_results=4: {
        "status": "ok", "videos": [{
            "video_id": "kCc8FmEb1nY", "title": "Score Matching Lecture", "channel": "ML Lab",
            "url": "https://www.youtube.com/watch?v=kCc8FmEb1nY", "published": "2025-01-01",
            "description": "Score matching explained",
        }],
    })
    monkeypatch.setattr(tools, "youtube_transcript", lambda vid, query="", max_segments=8: {
        "status": "ok", "video_id": vid, "url": f"https://www.youtube.com/watch?v={vid}",
        "segments": [{"timestamp": "23:40", "seconds": 1420,
                      "url": f"https://www.youtube.com/watch?v={vid}&t=1420s",
                      "text": "Integration by parts eliminates the Jacobian trace."}],
    })

    remedial_deck = agents.FlashcardDeck(
        deck_title="Remedial Score Matching",
        cards=[agents.FlashcardItem(
            question="What trick removes the Hessian trace in Denoising Score Matching?",
            answer="Integration by parts moves $\\nabla_x$ onto $\\log q_\\sigma(\\tilde{x}|x)$ (https://evil.example/a).",
            category="derivation", source_ref="score.pdf",
        )],
    )

    class DualLLM:
        def invoke(self, msgs, *a, **kw):
            return AIMessage(
                "## Diagnosed weak spots\nDSM derivation.\n"
                "## Bottom-up re-explanations & intuition\nSee https://www.youtube.com/watch?v=kCc8FmEb1nY&t=1420s "
                "and https://evil.example/drop.\n"
                "## Worked examples & sanity checks\nGaussian perturbation.\n"
                "## Recommended lecture timestamps & notes\n(score.pdf)\n"
                "## Self-test\n1. Derive DSM from ESM."
            )

        def with_structured_output(self, schema, **kw):
            return FakeLLM(remedial_deck)

    monkeypatch.setattr(agents, "MAIN_LLM", DualLLM())

    j_ws = jobs.create_job(agent_env.jobs_conn, "weak_spot_tutor", "Weak spots",
                           {"max_cards": 4, "make_remedial_cards": True, "save_to_review": True})
    done_ws = jobs.run_job(j_ws["id"], conn=agent_env.jobs_conn, saver=agent_env.saver,
                           study_conn=agent_env.study_conn)
    assert done_ws["status"] == "completed"
    assert done_ws["artifacts"]["cards_added"] == 1
    assert "evil.example" not in done_ws["artifacts"]["flashcards"][0]["answer"]

    # Agent 7 (#6): Lecture-to-Notes rejects non-YouTube URLs and keeps &t=1420s deep links
    bad_lec = jobs.create_job(agent_env.jobs_conn, "lecture_notes", "Bad URL",
                              {"video_query": "https://evil.example/watch?v=kCc8FmEb1nY"})
    r_bad = jobs.run_job(bad_lec["id"], conn=agent_env.jobs_conn, saver=agent_env.saver,
                         study_conn=agent_env.study_conn)
    assert r_bad["status"] == "failed" and "youtube.com" in r_bad["error"]

    j_lec = jobs.create_job(agent_env.jobs_conn, "lecture_notes", "Score Lecture",
                            {"video_query": "kCc8FmEb1nY", "notes_topic": "Score Matching",
                             "make_flashcards": False})
    done_lec = jobs.run_job(j_lec["id"], conn=agent_env.jobs_conn, saver=agent_env.saver,
                            study_conn=agent_env.study_conn)
    assert done_lec["status"] == "completed"
    lec_md = g.build_graph(checkpointer=agent_env.saver).get_state(
        {"configurable": {"thread_id": done_lec["result_thread_id"]}}
    ).values["messages"][-1].content
    assert "https://www.youtube.com/watch?v=kCc8FmEb1nY&t=1420s" in lec_md
    assert "evil.example" not in lec_md


def test_agent8_deep_verifier_and_agent9_repro_blueprint(agent_env, monkeypatch):
    from ml_researcher import sandbox, urlreader

    monkeypatch.setattr(urlreader, "read", lambda u: {
        "url": u, "title": "Blog on RoPE",
        "text": "RoPE preserves relative dot products via 2D rotations: $$R_m^T R_n = R_{n-m}$$.",
        "chars": 85, "truncated": False,
    })
    monkeypatch.setattr(tools, "search_local_notes", lambda q, top_k=4: {"status": "ok", "hits": []})
    monkeypatch.setattr(tools, "search_my_code", lambda q, top_k=4: {"status": "ok", "hits": []})
    monkeypatch.setattr(tools, "arxiv_search", lambda q, max_results=3: {
        "status": "ok", "papers": [{
            "arxiv_id": "2104.09864", "title": "RoFormer: Enhanced Transformer with Rotary Position Embedding",
            "authors": "J. Su", "year": 2021, "url": "https://arxiv.org/abs/2104.09864",
            "abstract": "Rotary position embeddings encode relative position.",
        }],
    })
    monkeypatch.setattr(tools, "arxiv_read_paper", lambda aid, query="", max_sections=3: {
        "status": "ok", "arxiv_id": aid, "title": "RoFormer", "url": f"https://arxiv.org/abs/{aid}",
        "sections": [{"index": 1, "text": "2D rotation matrix R_m applied pairwise to Q and K."}],
    })
    monkeypatch.setattr(tools, "github_search", lambda q, max_results=4: {
        "status": "ok", "repos": [{"name": "ZhuiyiTechnology/roformer",
                                   "url": "https://github.com/ZhuiyiTechnology/roformer",
                                   "stars": 2000, "description": "RoFormer"}],
    })
    monkeypatch.setattr(tools, "github_read_file", lambda repo, path="README.md": {
        "status": "ok", "repo": repo, "path": path,
        "url": f"https://github.com/{repo}/blob/main/{path}", "content": "def apply_rope(q, k): pass",
    })
    monkeypatch.setattr(tools, "github_code_search", lambda q, repo="", max_results=3: {"status": "ok", "files": []})
    monkeypatch.setattr(g, "SANDBOX", SimpleNamespace(
        run=lambda sys_p, txt: sandbox.SandboxRun(
            code="import sympy as sp\nprint('Result: R_m^T R_n == R_{n-m}')",
            output="CHECK || VERIFIED || R_m^T R_n = R_{n-m}\nResult: R_m^T R_n == R_{n-m}\n",
            prose="Verified.",
        )
    ))

    class VerifierAndBlueprintLLM:
        def invoke(self, msgs, *a, **kw):
            return AIMessage(
                "## Verification summary\nVerified via https://arxiv.org/abs/2104.09864 "
                "(bad https://evil.example/drop).\n"
                "## Claim-by-claim verdict table\n| # | Claim | Verdict | Evidence |\n|---|---|---|---|\n"
                "| 1 | $R_m^T R_n = R_{n-m}$ | Verified | SymPy |\n"
                "## Mathematical checks\nConfirmed.\n"
                "## Corrections & missing nuance\nNone.\n"
                "## Self-test\n1. Why does RoPE depend only on relative distance $n-m$?"
            )

        def with_structured_output(self, schema, **kw):
            return FakeLLM(agents.ClaimList(claims=[
                agents.ClaimToVerify(claim="RoPE satisfies R_m^T R_n = R_{n-m}", search_query="RoPE rotary embedding")
            ]))

    monkeypatch.setattr(agents, "MAIN_LLM", VerifierAndBlueprintLLM())

    j_ver = jobs.create_job(agent_env.jobs_conn, "deep_verifier", "Verify RoPE blog",
                            {"source_mode": "read_url", "read_url": "https://example.org/rope", "focus": "RoPE"})
    done_ver = jobs.run_job(j_ver["id"], conn=agent_env.jobs_conn, saver=agent_env.saver,
                            study_conn=agent_env.study_conn)
    assert done_ver["status"] == "completed"
    assert done_ver["artifacts"]["claims_checked"] == 1
    ver_md = g.build_graph(checkpointer=agent_env.saver).get_state(
        {"configurable": {"thread_id": done_ver["result_thread_id"]}}
    ).values["messages"][-1].content
    assert "https://arxiv.org/abs/2104.09864" in ver_md and "evil.example" not in ver_md

    j_rep = jobs.create_job(agent_env.jobs_conn, "repro_blueprint", "Repro RoPE",
                            {"algorithm": "RoPE", "arxiv_id": "2104.09864", "run_sandbox_test": True})
    done_rep = jobs.run_job(j_rep["id"], conn=agent_env.jobs_conn, saver=agent_env.saver,
                            study_conn=agent_env.study_conn)
    assert done_rep["status"] == "completed"
    assert any("hosted sandbox" in s["step"] for s in done_rep["steps"])


def test_streamlit_agents_page_renders_all_nine_agent_forms(agent_env, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import app_pages.shared as shared

    monkeypatch.setattr(shared, "CHECKPOINT_DB", agent_env.ckpt_path)
    shared.backend.clear()
    monkeypatch.setattr(jobs, "_conn", agent_env.jobs_conn)

    page_script = Path(__file__).resolve().parent.parent / "app_pages" / "agents.py"
    try:
        assert len(agents.AGENTS) == 9
        at = AppTest.from_file(page_script, default_timeout=30).run()
        assert not at.exception
        for aid in agents.AGENTS:
            at = at.selectbox(key="agent_picker").select(aid).run()
            assert not at.exception, f"Agent form '{aid}' raised: {at.exception}"
    finally:
        shared.backend.clear()
        monkeypatch.setattr(jobs, "_conn", None)
