"""Review page (registered in ui.py): spaced repetition over the briefs' Self-test questions (study.py)."""
import time

import streamlit as st

from app_pages.shared import backend, list_threads
from ml_researcher import study
from ml_researcher.render import to_streamlit_md

saver, graph = backend()
conn = study.connect()


@st.cache_data(ttl=60, show_spinner=False)
def _sync(threads: tuple) -> int:
    """Collect new Self-test questions from every conversation (local reads only), at most once a minute."""
    with saver.lock:
        return study.sync(conn, graph, threads)


def _when(seconds: float) -> str:
    if seconds < 3600:
        return f"{max(1, round(seconds / 60))} min"
    if seconds < 86400:
        return f"{round(seconds / 3600)} h"
    return f"{round(seconds / 86400)} d"


new = _sync(tuple(list_threads(saver)))
s = study.stats(conn)
st.subheader("🔁 Review")
st.caption("Questions from your study briefs' Self-test sections, scheduled by spaced repetition: what you get "
           "wrong comes back in 10 minutes, what you know moves out to days and weeks.")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Due now", s["due"])
c2.metric("Due in 24 h", s["tomorrow"])
c3.metric("Learned", s["learned"], help="answered right at least twice in a row")
c4.metric("All questions", s["total"], delta=f"+{new} new" if new else None)

cards = study.due(conn, limit=1)
if not cards:
    nxt = conn.execute("SELECT MIN(due) FROM cards WHERE suspended = 0").fetchone()[0]
    st.success("Nothing due. " + (f"The next question is due in {_when(nxt - time.time())}." if nxt else
                                  "Questions appear here after a research turn writes a brief."))
    st.stop()

card = cards[0]
src = study.brief_of(conn, card)
state_key = f"review_{card['id']}"
view = st.session_state.setdefault(state_key, {"answer": None, "check": None})

with st.container(border=True):
    st.caption(f"{src['topic'] or src['thread_id']} · conversation **{src['thread_id']}**"
               + (f" · forgotten {card['lapses']}×" if card["lapses"] else ""))
    st.markdown(to_streamlit_md(card["question"]))
    attempt = st.text_area("Your answer (optional)", key=f"attempt_{card['id']}", height=120,
                           placeholder="Write your answer, then check it, or just show the model answer")
    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button("✓ Check my answer", disabled=not attempt.strip(), key=f"check_{card['id']}",
                 help="The model grades your answer against a model answer (1-2 model calls)"):
        with st.spinner("Checking…"):
            try:
                view["check"] = study.check_answer(conn, card, attempt)
                view["answer"] = card["answer"]
            except Exception as e:
                st.error(f"Check failed: {type(e).__name__}: {str(e)[:300]}")
    if b2.button("Show answer", key=f"show_{card['id']}",
                 help="A model answer written from this question's brief (one model call the first time)"):
        with st.spinner("Writing the model answer…"):
            try:
                view["answer"] = study.model_answer(conn, card)
            except Exception as e:
                st.error(f"Couldn't write the answer: {type(e).__name__}: {str(e)[:300]}")

    if chk := view["check"]:
        icon = {"correct": "✅", "partly correct": "🟡", "incorrect": "❌"}[chk["verdict"]]
        st.markdown(f"{icon} **{chk['verdict'].capitalize()}** — suggested: **{chk['suggested_grade']}**")
        st.markdown(to_streamlit_md(chk["feedback"]))
    if view["answer"]:
        with st.expander("Model answer", expanded=True):
            st.markdown(to_streamlit_md(view["answer"]))

st.markdown("**How well did you know it?**")
cols = st.columns(4)
for col, g in zip(cols, ("again", "hard", "good", "easy"), strict=True):
    nxt = study.schedule(card, g)
    if col.button(f"{g.capitalize()} · {_when(nxt['due'] - time.time())}", key=f"grade_{g}_{card['id']}",
                  type="primary" if view["check"] and view["check"]["suggested_grade"] == g else "secondary",
                  use_container_width=True):
        study.grade(conn, card["id"], g)
        st.session_state.pop(state_key, None)
        st.rerun()
if st.button("Skip this question for good", key=f"suspend_{card['id']}", type="tertiary"):
    study.suspend(conn, card["id"])
    st.session_state.pop(state_key, None)
    st.rerun()
