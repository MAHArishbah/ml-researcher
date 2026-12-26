"""Agents page (registered in ui.py): launch any of the 9 background ML research agents and monitor runs."""
import re
import time
from datetime import datetime

import streamlit as st

from app_pages.login import require_login
from app_pages.shared import backend, list_threads
from ml_researcher import agents, attachments, jobs, study, tools
from ml_researcher.render import no_images, to_streamlit_md

require_login()
saver, _ = backend()
jobs_conn = jobs.connect()
threads = list_threads(saver)

STATUS_BADGE = {
    "queued": "⏳ Queued",
    "running": "🟡 Running",
    "completed": "✅ Completed",
    "failed": "❌ Failed",
    "cancelled": "⏹ Cancelled",
}


def _launch(agent_id: str, title: str, params: dict) -> None:
    job = jobs.create_job(jobs_conn, agent_id, title, params)
    jobs.spawn_worker(job["id"])
    st.session_state.agent_notice = f"Started **{agents.AGENTS[agent_id].name}** (`{job['id']}`) in the background."
    st.rerun()


def _save_optional_upload(uploaded) -> dict | None:
    if uploaded is None:
        return None
    kind, saved = attachments.save_any_upload(uploaded.getvalue(), uploaded.name)
    if kind != "file":
        raise ValueError("Please upload a document or code file (not an image) for this agent.")
    return saved


st.subheader("🤖 Research Agents")
st.caption(
    "Start focused background agents paced gently via the shared rate limiter (`BATCH_RPS`) so interactive chat stays "
    "responsive. You can switch pages or close this tab while an agent runs; finished reports open in **Researcher** "
    "and flashcards sync straight into **Review**."
)

if notice := st.session_state.pop("agent_notice", None):
    st.success(no_images(notice))
if err := st.session_state.pop("agent_error", None):
    st.error(no_images(err))

# Optional prefill from the Digest page (validated arXiv ID only; never starts an agent automatically)
if isinstance((prefill := st.session_state.pop("agent_prefill", None)), dict):
    parsed_pf = tools._parse_arxiv_id(str(prefill.get("arxiv_id") or ""))
    pf_agent = prefill.get("agent_id")
    if parsed_pf and pf_agent in agents.AGENTS:
        st.session_state.agent_picker = pf_agent
        if pf_agent == "paper_to_code":
            st.session_state.p2c_aid_input = parsed_pf[1]
        elif pf_agent == "flashcard_maker":
            st.session_state.fc_source_mode = "arXiv Paper"
            st.session_state.fc_aid_input = parsed_pf[1]

agent_ids = list(agents.AGENTS.keys())
selected_id = st.selectbox(
    "Choose an agent",
    agent_ids,
    format_func=lambda k: f"{agents.AGENTS[k].icon} {agents.AGENTS[k].name}",
    key="agent_picker",
)
spec = agents.AGENTS[selected_id]

with st.container(border=True):
    st.markdown(f"#### {spec.icon} {spec.name}")
    st.caption(spec.description)

    if selected_id == "paper_to_code":
        with st.form("form_paper_to_code", clear_on_submit=False):
            c1, c2 = st.columns(2)
            p2c_aid = c1.text_input("arXiv ID (optional)", placeholder="e.g. 2210.02747", key="p2c_aid_input")
            p2c_topic = c2.text_input("Paper title or topic", placeholder="e.g. Flow Matching for Generative Modeling")
            p2c_focus = st.text_input("Specific focus (optional)",
                                      placeholder="e.g. Derive conditional vector field and map to PyTorch code")
            p2c_file = st.file_uploader("Attach a paper PDF/DOCX/TEX (optional)", type=attachments.DOC_TYPES,
                                        key="p2c_upload")
            p2c_math = st.checkbox("Verify key derivations with SymPy (hosted sandbox)", value=True)
            if st.form_submit_button("▶ Start Paper-to-Code Agent", type="primary"):
                try:
                    if p2c_aid.strip() and not tools._parse_arxiv_id(p2c_aid.strip()):
                        raise ValueError("Invalid arXiv ID. Use an ID like '2210.02747' (arbitrary URLs are blocked).")
                    fmeta = _save_optional_upload(p2c_file)
                    if not p2c_aid.strip() and not p2c_topic.strip() and not fmeta:
                        raise ValueError("Enter an arXiv ID, a paper topic, or upload a PDF.")
                    title = p2c_topic.strip() or (f"arXiv:{p2c_aid.strip()}" if p2c_aid.strip() else fmeta["name"])
                    _launch("paper_to_code", title, {
                        "arxiv_id": p2c_aid.strip(),
                        "topic": p2c_topic.strip(),
                        "focus": p2c_focus.strip(),
                        "file": fmeta,
                        "verify_math": p2c_math,
                    })
                except ValueError as e:
                    st.session_state.agent_error = str(e)
                    st.rerun()

    elif selected_id == "code_auditor":
        with st.form("form_code_auditor", clear_on_submit=False):
            c1, c2 = st.columns(2)
            aud_code = c1.text_input("Your project / function query",
                                     placeholder="e.g. vit PatchEmbed or nanogpt CausalSelfAttention")
            aud_ref = c2.text_input("Reference paper / algorithm", placeholder="e.g. Vision Transformer (ViT)")
            aud_aid = st.text_input("Reference arXiv ID (optional)", placeholder="e.g. 2010.11929")
            aud_file = st.file_uploader("Or attach a code / notebook file (.py, .ipynb) (optional)",
                                        type=["py", "ipynb", "md", "tex", "json", "yaml", "yml"], key="aud_upload")
            aud_sbx = st.checkbox("Run SymPy / numerical sanity check when applicable", value=True)
            if st.form_submit_button("▶ Start Code Auditor Agent", type="primary"):
                try:
                    if aud_aid.strip() and not tools._parse_arxiv_id(aud_aid.strip()):
                        raise ValueError("Invalid arXiv ID. Use an ID like '2010.11929'.")
                    fmeta = _save_optional_upload(aud_file)
                    if not aud_code.strip() and not fmeta:
                        raise ValueError("Enter a code query from your projects or attach a .py/.ipynb file.")
                    if not aud_ref.strip() and not aud_aid.strip():
                        raise ValueError("Provide a reference paper topic or arXiv ID to audit against.")
                    lbl = aud_code.strip() or (fmeta["name"] if fmeta else "code")
                    title = f"{lbl} vs {aud_ref.strip() or f'arXiv:{aud_aid.strip()}'}"
                    _launch("code_auditor", title, {
                        "project_query": aud_code.strip(),
                        "reference_topic": aud_ref.strip(),
                        "arxiv_id": aud_aid.strip(),
                        "file": fmeta,
                        "run_sandbox_check": aud_sbx,
                    })
                except ValueError as e:
                    st.session_state.agent_error = str(e)
                    st.rerun()

    elif selected_id == "flashcard_maker":
        src_choice = st.segmented_control(
            "Flashcard source",
            ["My Notes & Code", "Existing Conversation", "Attached File", "arXiv Paper"],
            default="My Notes & Code",
            key="fc_source_mode",
        ) or "My Notes & Code"
        mode_map = {
            "My Notes & Code": "notes",
            "Existing Conversation": "conversation",
            "Attached File": "file",
            "arXiv Paper": "arxiv",
        }
        mode = mode_map[src_choice]
        with st.form("form_flashcards", clear_on_submit=False):
            fc_topic, fc_thread, fc_aid, fc_file = "", "", "", None
            if mode == "notes":
                fc_topic = st.text_input("Topic in your notes & code",
                                         placeholder="e.g. Fisher information and natural gradient")
            elif mode == "conversation":
                if threads:
                    fc_thread = st.selectbox("Conversation", threads, key="fc_thread_pick")
                else:
                    st.info("No saved conversations yet.")
                fc_topic = st.text_input("Focus / deck title (optional)",
                                         placeholder="Leave blank for the whole thread")
            elif mode == "file":
                fc_file = st.file_uploader("Upload PDF, Word, PowerPoint, LaTeX, Markdown or Notebook",
                                           type=attachments.DOC_TYPES, key="fc_upload")
                fc_topic = st.text_input("Focus / chapter (optional)",
                                         placeholder="e.g. Chapter 4 or leave blank for full file")
            elif mode == "arxiv":
                fc_aid = st.text_input("arXiv ID", placeholder="e.g. 2210.02747", key="fc_aid_input")
                fc_topic = st.text_input("Focus section (optional)", placeholder="e.g. training objective & sampling")

            c1, c2 = st.columns([1, 2])
            fc_count = c1.slider("Number of flashcards", min_value=3, max_value=25, value=10)
            fc_style = c2.selectbox(
                "Flashcard style",
                [
                    "Mixed (Concepts + Derivations + Code)",
                    "Math & Derivations",
                    "Conceptual & Intuition",
                    "Implementation & Gotchas",
                ],
            )
            fc_save = st.checkbox("Add flashcards directly to the Review page (SM-2 spaced repetition)", value=True)
            if st.form_submit_button("▶ Start Flashcard Maker Agent", type="primary"):
                try:
                    fmeta = None
                    if mode == "notes" and not fc_topic.strip():
                        raise ValueError("Enter a topic to build flashcards from your notes.")
                    if mode == "conversation" and not fc_thread:
                        raise ValueError("Choose an existing conversation.")
                    if mode == "file":
                        fmeta = _save_optional_upload(fc_file)
                        if not fmeta:
                            raise ValueError("Upload a document or code file.")
                    if mode == "arxiv" and not tools._parse_arxiv_id(fc_aid.strip()):
                        raise ValueError("Invalid arXiv ID. Use an ID like '2210.02747'.")
                    title = (fc_topic.strip() or fc_thread or (f"arXiv:{fc_aid.strip()}" if fc_aid.strip() else "")
                             or (fmeta["name"] if fmeta else "Flashcards"))
                    _launch("flashcard_maker", f"Flashcards: {title}", {
                        "source_mode": mode,
                        "topic": fc_topic.strip(),
                        "thread_id": fc_thread,
                        "arxiv_id": fc_aid.strip(),
                        "file": fmeta,
                        "count": fc_count,
                        "style": fc_style,
                        "save_to_review": fc_save,
                    })
                except ValueError as e:
                    st.session_state.agent_error = str(e)
                    st.rerun()

    elif selected_id == "literature_radar":
        with st.form("form_radar", clear_on_submit=False):
            rad_topics = st.text_area(
                "ML topics to track (1–5, comma- or newline-separated)",
                placeholder="flow matching\nstate-space models\ntest-time compute scaling",
                height=90,
            )
            rad_web = st.checkbox("Also check allowlisted /web venues (OpenReview, PMLR, NeurIPS, HF papers)",
                                  value=True)
            if st.form_submit_button("▶ Start Literature & Gap Radar", type="primary"):
                try:
                    parsed = [t.strip() for t in re.split(r"[\n,;]+", rad_topics) if t.strip()][:5]
                    if not parsed:
                        raise ValueError("Enter at least one ML topic to scan.")
                    _launch("literature_radar", f"Radar: {', '.join(parsed)[:80]}", {
                        "topics": "\n".join(parsed),
                        "use_web": rad_web,
                    })
                except ValueError as e:
                    st.session_state.agent_error = str(e)
                    st.rerun()

    elif selected_id == "paper_comparator":
        with st.form("form_comparator", clear_on_submit=False):
            cmp_ids = st.text_input("arXiv IDs to compare (2–4, comma-separated)",
                                    placeholder="e.g. 2210.02747, 2006.11239, 2011.13456")
            cmp_axes = st.text_input("Comparison axes",
                                     value="training objective, assumptions, sampling cost, empirical ablations")
            cmp_files = st.file_uploader("And/or attach PDFs to compare (up to 4 total papers)",
                                         type=attachments.DOC_TYPES, accept_multiple_files=True, key="cmp_upload")
            cmp_math = st.checkbox("Verify formula reductions/equivalences with SymPy", value=True)
            if st.form_submit_button("▶ Start Paper Comparator", type="primary"):
                try:
                    raw_ids, seen_base = [], set()
                    for raw in (x.strip() for x in re.split(r"[\s,;]+", cmp_ids) if x.strip()):
                        parsed_id = tools._parse_arxiv_id(raw)
                        if not parsed_id:
                            raise ValueError(f"Invalid arXiv ID '{raw}' (arbitrary URLs are blocked).")
                        if parsed_id[1] not in seen_base:     # same paper twice (or v1 and v2) counts once
                            seen_base.add(parsed_id[1])
                            raw_ids.append(raw)
                    saved_files = [m for f in (cmp_files or []) if (m := _save_optional_upload(f))]
                    total = len(raw_ids) + len(saved_files)
                    if total < 2 or total > 4:
                        raise ValueError("Provide between 2 and 4 papers (arXiv IDs and/or uploaded files).")
                    lbl = ", ".join(raw_ids + [f["name"] for f in saved_files])
                    _launch("paper_comparator", f"Compare: {lbl[:80]}", {
                        "arxiv_ids": ", ".join(raw_ids),
                        "files": saved_files,
                        "axes": cmp_axes.strip(),
                        "verify_math": cmp_math,
                    })
                except ValueError as e:
                    st.session_state.agent_error = str(e)
                    st.rerun()

    elif selected_id == "weak_spot_tutor":
        with st.form("form_weak_spot", clear_on_submit=False):
            c1, c2 = st.columns([1, 2])
            ws_n = c1.slider("Weakest cards to analyze", min_value=2, max_value=12, value=6)
            ws_filter = c2.text_input("Optional topic/keyword filter",
                                      placeholder="Leave blank to auto-pick your highest-lapse cards")
            ws_cards = st.checkbox("Generate cleaner remedial flashcards directly into Review", value=True)
            if st.form_submit_button("▶ Start Weak-Spot Tutor", type="primary"):
                title = f"Weak-Spot Tutor ({ws_filter.strip()})" if ws_filter.strip() else "Weak-Spot Tutor"
                _launch("weak_spot_tutor", title, {
                    "max_cards": ws_n,
                    "topic_filter": ws_filter.strip(),
                    "make_remedial_cards": ws_cards,
                    "save_to_review": ws_cards,
                })

    elif selected_id == "lecture_notes":
        with st.form("form_lecture", clear_on_submit=False):
            lec_vid = st.text_input("YouTube lecture search query, video ID, or https://youtube.com link",
                                    placeholder="e.g. Karpathy Let's build GPT from scratch  OR  kCc8FmEb1nY")
            lec_topic = st.text_input("Cross-link topic in your notes (optional)",
                                      placeholder="e.g. Transformer self-attention and layer norm")
            lec_cards = st.checkbox("Also generate 6 Review flashcards from the lecture", value=True)
            if st.form_submit_button("▶ Start Lecture-to-Notes Agent", type="primary"):
                try:
                    raw = lec_vid.strip()
                    if not raw:
                        raise ValueError("Enter a YouTube search query, 11-char video ID, or YouTube URL.")
                    if re.match(r"^https?://", raw, re.I) and not (
                        tools._is_youtube_https(raw) or raw.lower().startswith("https://youtu.be/")
                    ):
                        raise ValueError("Only https://youtube.com or https://youtu.be links are allowed.")
                    _launch("lecture_notes", f"Lecture: {raw[:70]}", {
                        "video_query": raw,
                        "notes_topic": lec_topic.strip(),
                        "make_flashcards": lec_cards,
                        "save_to_review": lec_cards,
                    })
                except ValueError as e:
                    st.session_state.agent_error = str(e)
                    st.rerun()

    elif selected_id == "deep_verifier":
        v_choice = st.segmented_control(
            "What to verify",
            ["Existing Conversation", "Attached File", "User-Typed HTTPS URL"],
            default="Existing Conversation",
            key="ver_source_mode",
        ) or "Existing Conversation"
        v_map = {
            "Existing Conversation": "conversation",
            "Attached File": "file",
            "User-Typed HTTPS URL": "read_url",
        }
        v_mode = v_map[v_choice]
        with st.form("form_verifier", clear_on_submit=False):
            ver_thread, ver_file, ver_url = "", None, ""
            if v_mode == "conversation":
                if threads:
                    ver_thread = st.selectbox("Conversation to verify", threads, key="ver_thread_pick")
                else:
                    st.info("No saved conversations yet.")
            elif v_mode == "file":
                ver_file = st.file_uploader("Upload draft or paper (PDF/DOCX/MD/TEX)",
                                            type=attachments.DOC_TYPES, key="ver_upload")
            elif v_mode == "read_url":
                ver_url = st.text_input("HTTPS article or arXiv URL (fetched via DNS-pinned urlreader)",
                                        placeholder="e.g. https://arxiv.org/abs/2210.02747")
            ver_focus = st.text_input("Focus claims (optional)",
                                      placeholder="e.g. Check convergence bounds and variance formulas")
            if st.form_submit_button("▶ Start Deep Fact & Math Verifier", type="primary"):
                try:
                    fmeta = None
                    if v_mode == "conversation" and not ver_thread:
                        raise ValueError("Select a conversation to verify.")
                    if v_mode == "file":
                        fmeta = _save_optional_upload(ver_file)
                        if not fmeta:
                            raise ValueError("Upload a document to verify.")
                    if v_mode == "read_url" and not ver_url.strip().lower().startswith("https://"):
                        raise ValueError("Only https:// URLs are allowed.")
                    title = ver_thread or (fmeta["name"] if fmeta else ver_url.strip()[:70])
                    _launch("deep_verifier", f"Verify: {title}", {
                        "source_mode": v_mode,
                        "thread_id": ver_thread,
                        "file": fmeta,
                        "read_url": ver_url.strip(),
                        "focus": ver_focus.strip(),
                    })
                except ValueError as e:
                    st.session_state.agent_error = str(e)
                    st.rerun()

    elif selected_id == "repro_blueprint":
        with st.form("form_repro", clear_on_submit=False):
            c1, c2 = st.columns(2)
            rep_algo = c1.text_input("Algorithm / module to reproduce",
                                     placeholder="e.g. RoPE, DDIM sampler, LoRA, RMSNorm")
            rep_aid = c2.text_input("Paper arXiv ID (optional)", placeholder="e.g. 2104.09864")
            rep_sbx = st.checkbox("Run deterministic NumPy/SymPy toy sanity test in hosted sandbox", value=True)
            if st.form_submit_button("▶ Start Repro Blueprint Agent", type="primary"):
                try:
                    if rep_aid.strip() and not tools._parse_arxiv_id(rep_aid.strip()):
                        raise ValueError("Invalid arXiv ID. Use an ID like '2104.09864' (arbitrary URLs are blocked).")
                    if not rep_algo.strip() and not rep_aid.strip():
                        raise ValueError("Enter an algorithm name or an arXiv ID.")
                    lbl = rep_algo.strip() or f"arXiv:{rep_aid.strip()}"
                    _launch("repro_blueprint", f"Repro: {lbl}", {
                        "algorithm": rep_algo.strip(),
                        "arxiv_id": rep_aid.strip(),
                        "run_sandbox_test": rep_sbx,
                    })
                except ValueError as e:
                    st.session_state.agent_error = str(e)
                    st.rerun()

st.divider()


def _fmt_duration(job: dict) -> str:
    end = time.time() if job["status"] in ("queued", "running") else job["updated_at"]
    secs = max(0, int(end - job["created_at"]))
    return f"{secs // 60}m {secs % 60}s" if secs >= 60 else f"{secs}s"


@st.fragment(run_every=5)              # seconds as a number: Streamlit loads pandas (~80 MB) to read "5s"
def runs_panel():
    jobs.reap_stale_jobs(jobs_conn)
    all_jobs = jobs.list_jobs(jobs_conn, limit=25)
    st.markdown(f"### Recent Agent Runs ({len(all_jobs)})")
    if not all_jobs:
        st.caption("No agent runs yet. Pick an agent above and click **▶ Start**.")
        return

    for job in all_jobs:
        jspec = agents.AGENTS.get(job["agent_id"])
        icon = jspec.icon if jspec else "🤖"
        name = jspec.name if jspec else job["agent_id"]
        badge = STATUS_BADGE.get(job["status"], job["status"])
        when = datetime.fromtimestamp(job["created_at"]).strftime("%Y-%m-%d %H:%M")

        with st.container(border=True):
            top_l, top_r = st.columns([4, 2])
            top_l.markdown(no_images(f"{icon} **{name}** — {job['title']}"))
            top_l.caption(f"{badge} · `{job['id']}` · started {when} · {_fmt_duration(job)}")

            with top_r:
                if job["status"] in ("queued", "running"):
                    if st.button("⏹ Cancel", key=f"cancel_{job['id']}", type="secondary"):
                        jobs.request_cancel(jobs_conn, job["id"])
                        st.rerun()
                else:
                    b_cols = st.columns(2)
                    if job["result_thread_id"] and b_cols[0].button(
                        "💬 Open in Chat", key=f"open_{job['id']}", type="primary"
                    ):
                        st.session_state.thread = job["result_thread_id"]
                        st.switch_page("app_pages/researcher.py")
                    if b_cols[-1].button("🗑 Remove", key=f"del_{job['id']}", type="tertiary"):
                        jobs.delete_job(jobs_conn, job["id"])
                        st.rerun()

            if job["error"]:
                st.error(no_images(job["error"]))

            artifacts = job.get("artifacts") or {}
            cards = artifacts.get("flashcards") or []
            if cards:
                added = artifacts.get("cards_added", 0)
                c_left, c_mid, c_right = st.columns([2.5, 1.5, 1.8])
                c_left.caption(
                    f"🃏 **{len(cards)} flashcards**"
                    + (f" · **{added} added** to Review queue" if added else "")
                )
                if c_mid.button("🔁 Study in Review", key=f"rev_{job['id']}", type="secondary"):
                    st.session_state.review_jump_kind = "flashcard"
                    if job["result_thread_id"]:
                        st.session_state.review_jump_thread = job["result_thread_id"]
                    st.switch_page("app_pages/review.py")
                tsv = study.to_anki_tsv(cards, tag=artifacts.get("deck_title") or job["title"])
                c_right.download_button(
                    "⬇ Anki (.tsv)",
                    data=tsv,
                    file_name=f"flashcards_{job['id']}.tsv",
                    mime="text/tab-separated-values",
                    key=f"anki_{job['id']}",
                    on_click="ignore",
                )
                with st.expander(f"Preview {len(cards)} flashcards"):
                    for i, c in enumerate(cards, 1):
                        ref = f" · *{c['source_ref']}*" if c.get("source_ref") else ""
                        st.markdown(no_images(f"**{i}. ({c.get('category', 'concept')}{ref})** ")
                                    + to_streamlit_md(c["question"]))
                        st.markdown(to_streamlit_md(f"> {c['answer']}"))

            if steps := job.get("steps"):
                with st.expander(f"Steps ({len(steps)})", expanded=job["status"] == "running"):
                    for idx, s in enumerate(steps):
                        mark = "✓" if s.get("status") == "ok" else "✗"
                        step_lbl = s.get("step", "")
                        detail = s.get("detail") or ""
                        if step_lbl == "Saved result thread" and detail:
                            if st.button(
                                no_images(f"{mark} {step_lbl} — {detail}  ↗"),
                                key=f"open_step_{job['id']}_{idx}",
                                type="tertiary",
                                help="Open this result thread in Chat",
                            ):
                                st.session_state.thread = detail
                                st.switch_page("app_pages/researcher.py")
                        else:
                            det = f" — `{detail}`" if detail else ""
                            st.write(no_images(f"{mark} {step_lbl}{det}"))


runs_panel()
