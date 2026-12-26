"""Review page (registered in ui.py): spaced repetition over Flashcards and Self-test questions (study.py)."""
import time

import streamlit as st

from app_pages.login import require_login
from app_pages.shared import backend, list_threads
from ml_researcher import study
from ml_researcher.render import no_images, to_streamlit_md

require_login()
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

KIND_LABELS = {"all": "All", "flashcard": "🃏 Flashcards", "self_test": "📝 Brief Self-test"}
LABEL_TO_KIND = {v: k for k, v in KIND_LABELS.items()}

# Apply incoming deep-link from Agents -> "Study in Review" or "Browse -> Study this deck"
if (jump_kind := st.session_state.pop("review_jump_kind", None)) and jump_kind in KIND_LABELS:
    st.session_state.review_kind_pick = KIND_LABELS[jump_kind]
if jump_thread := st.session_state.pop("review_jump_thread", None):
    st.session_state.review_deck_pick = jump_thread

st.subheader("🔁 Review & Flashcards")
st.caption(
    "Study flashcards from the **Flashcard Maker** agent and **Self-test** questions from your briefs with SM-2 "
    "spaced repetition. Filter by type or deck below, or browse all cards."
)

f_left, f_right = st.columns([1.4, 2.2])
# The widget's value lives only in session state (the Agents page's "Study in Review" jump sets it), so no
# default= here: Streamlit warns when a keyed widget gets both a default and a Session State value.
if st.session_state.get("review_kind_pick") not in KIND_LABELS.values():
    st.session_state.review_kind_pick = KIND_LABELS["all"]
with f_left:
    picked_kind_lbl = st.segmented_control(
        "Card type",
        list(KIND_LABELS.values()),
        key="review_kind_pick",
        label_visibility="collapsed",
    ) or KIND_LABELS["all"]
kind_val = LABEL_TO_KIND.get(picked_kind_lbl, "all")
kind_filter = None if kind_val == "all" else kind_val

deck_list = study.decks(conn, kind=kind_filter)
deck_options = ["__all__"] + [d["thread_id"] for d in deck_list]
deck_by_id = {d["thread_id"]: d for d in deck_list}
if st.session_state.get("review_deck_pick") not in deck_options:
    st.session_state.review_deck_pick = "__all__"


def _deck_label(tid: str) -> str:
    if tid == "__all__":
        return f"All decks ({len(deck_list)})"
    d = deck_by_id[tid]
    icon = "🃏" if d["kind"] == "flashcard" else "📝"
    topic = (d["topic"] or tid)[:60]
    return f"{icon} {topic} ({d['due']} due / {d['total']})"


with f_right:
    selected_deck = st.selectbox(
        "Deck / topic",
        deck_options,
        format_func=_deck_label,
        key="review_deck_pick",
        label_visibility="collapsed",
    )
thread_filter = None if selected_deck == "__all__" else selected_deck

s = study.stats(conn, thread_id=thread_filter, kind=kind_filter)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Due now", s["due"])
c2.metric("Due in 24 h", s["tomorrow"])
c3.metric("Learned", s["learned"], help="answered right at least twice in a row")
c4.metric("In this view", s["total"], delta=f"+{new} new" if new and not thread_filter and not kind_filter else None)
c5.metric("🃏 Flashcards", s["flashcards_total"],
          delta=f"{s['flashcards_due']} due" if s["flashcards_due"] else None)

tab_study, tab_browse = st.tabs([
    f"🎯 Study ({s['due']} due)",
    f"🃏 Browse Flashcards & Decks ({s['total']})",
])

with tab_study:
    cards = study.due(conn, limit=1, thread_id=thread_filter, kind=kind_filter)
    if not cards:
        if kind_filter == "flashcard" and s["flashcards_total"] == 0:
            st.info("No flashcards yet. Generate a deck from your notes, conversations, PDFs, or arXiv papers.")
            if st.button("🤖 Open Flashcard Maker Agent", type="primary", key="go_make_cards"):
                st.switch_page("app_pages/agents.py")
        else:
            where_sql, params = study._where(thread_id=thread_filter, kind=kind_filter)
            nxt = conn.execute(f"SELECT MIN(due) FROM cards WHERE {where_sql}", params).fetchone()[0]
            st.success(
                "Nothing due in this view. "
                + (f"The next card is due in {_when(nxt - time.time())}." if nxt
                   else "Generate flashcards in **Agents** or run a research turn to add cards.")
            )
    else:
        card = cards[0]
        src = study.brief_of(conn, card)
        state_key = f"review_{card['id']}"
        view = st.session_state.setdefault(state_key, {"answer": None, "check": None})

        with st.container(border=True):
            badge_parts = []
            if card["kind"] == "flashcard":
                badge_parts.append("🃏 **Flashcard**")
            else:
                badge_parts.append("📝 **Self-test**")
            if card.get("category"):
                badge_parts.append(card["category"])
            if card.get("source_ref"):
                badge_parts.append(card["source_ref"])
            badge_parts.append(src["topic"] or card["thread_id"])
            if card["lapses"]:
                badge_parts.append(f"forgotten {card['lapses']}×")
            st.caption(no_images(" · ".join(badge_parts)))

            st.markdown(to_streamlit_md(card["question"]))
            attempt = st.text_area(
                "Your answer (optional)", key=f"attempt_{card['id']}", height=120,
                placeholder="Write your answer, then check it, or flip the card to see the answer",
            )
            b1, b2, _ = st.columns([1.2, 1.2, 2.6])
            if b1.button("✓ Check my answer", disabled=not attempt.strip(), key=f"check_{card['id']}",
                         help="The model grades your answer against the reference answer"):
                with st.spinner("Checking…"):
                    try:
                        view["check"] = study.check_answer(conn, card, attempt)
                        view["answer"] = card["answer"]
                    except Exception as e:
                        st.error(no_images(f"Check failed: {type(e).__name__}: {str(e)[:300]}"))
            ans_lbl = "Flip / Show answer" if card.get("answer") else "Show answer"
            ans_help = ("Show the stored flashcard answer (instant, no model call)" if card.get("answer")
                        else "Write a model answer from this question's brief (one model call the first time)")
            if b2.button(ans_lbl, key=f"show_{card['id']}", help=ans_help):
                with st.spinner("Writing the model answer…"):
                    try:
                        view["answer"] = study.model_answer(conn, card)
                    except Exception as e:
                        st.error(no_images(f"Couldn't write the answer: {type(e).__name__}: {str(e)[:300]}"))

            if chk := view["check"]:
                icon = {"correct": "✅", "partly correct": "🟡", "incorrect": "❌"}[chk["verdict"]]
                st.markdown(f"{icon} **{chk['verdict'].capitalize()}** — suggested: **{chk['suggested_grade']}**")
                st.markdown(to_streamlit_md(chk["feedback"]))
            if view["answer"]:
                with st.expander("Answer", expanded=True):
                    st.markdown(to_streamlit_md(view["answer"]))

        st.markdown("**How well did you know it?**")
        cols = st.columns(4)
        for col, g in zip(cols, ("again", "hard", "good", "easy"), strict=True):
            nxt = study.schedule(card, g)
            if col.button(f"{g.capitalize()} · {_when(nxt['due'] - time.time())}", key=f"grade_{g}_{card['id']}",
                          type="primary" if view["check"] and view["check"]["suggested_grade"] == g else "secondary",
                          width="stretch"):
                study.grade(conn, card["id"], g)
                st.session_state.pop(state_key, None)
                st.rerun()
        if st.button("Skip this question for good", key=f"suspend_{card['id']}", type="tertiary"):
            study.suspend(conn, card["id"])
            st.session_state.pop(state_key, None)
            st.rerun()

with tab_browse:
    top_l, top_r = st.columns([3, 1.4])
    q_search = top_l.text_input("Search cards", placeholder="Filter by keyword, formula, or source…",
                                key="browse_search", label_visibility="collapsed")
    if top_r.button("🤖 Make New Flashcards", key="browse_make_cards", width="stretch"):
        st.switch_page("app_pages/agents.py")

    if not thread_filter and deck_list:
        st.markdown("#### Decks")
        for d in deck_list[:30]:
            icon = "🃏" if d["kind"] == "flashcard" else "📝"
            d_cards = study.list_cards(conn, thread_id=d["thread_id"], kind=kind_filter, limit=200)
            with st.container(border=True):
                dl, dm, dr = st.columns([4, 1.3, 1.3])
                dl.markdown(no_images(f"{icon} **{d['topic']}**"))
                dl.caption(no_images(f"{d['due']} due · {d['learned']} learned · {d['total']} total · "
                                     f"`{d['thread_id']}`"))
                if dm.button("🎯 Study deck", key=f"study_deck_{d['thread_id']}", type="secondary"):
                    st.session_state.review_jump_thread = d["thread_id"]
                    st.rerun()
                if any(c.get("answer") for c in d_cards):
                    tsv = study.to_anki_tsv(d_cards, tag=d["topic"])
                    dr.download_button(
                        "⬇ Anki (.tsv)",
                        data=tsv,
                        file_name=f"deck_{d['thread_id']}.tsv",
                        mime="text/tab-separated-values",
                        key=f"anki_deck_{d['thread_id']}",
                        on_click="ignore",
                    )

    shown_cards = study.list_cards(conn, thread_id=thread_filter, kind=kind_filter, search=q_search, limit=100)
    st.markdown(f"#### Cards ({len(shown_cards)})")
    if not shown_cards:
        st.caption("No matching cards in this view.")
    else:
        if any(c.get("answer") for c in shown_cards):
            tag_name = deck_by_id[thread_filter]["topic"] if thread_filter in deck_by_id else "residual"
            st.download_button(
                f"⬇ Export visible cards for Anki ({sum(bool(c.get('answer')) for c in shown_cards)} answered)",
                data=study.to_anki_tsv(shown_cards, tag=tag_name),
                file_name="flashcards_export.tsv",
                mime="text/tab-separated-values",
                key="anki_export_visible",
                on_click="ignore",
            )
        for idx, c in enumerate(shown_cards, 1):
            icon = "🃏" if c["kind"] == "flashcard" else "📝"
            meta_bits = [b for b in (c.get("category"), c.get("source_ref"), c["thread_id"]) if b]
            preview = " ".join(c["question"].split())[:95]
            with st.expander(no_images(f"{idx}. {icon} {preview}")):
                st.caption(no_images(" · ".join(meta_bits)))
                st.markdown(f"**Q:** {to_streamlit_md(c['question'])}")
                if c.get("answer"):
                    st.markdown(f"**A:** {to_streamlit_md(c['answer'])}")
                else:
                    st.caption("*(Answer will be generated on first click in the Study tab.)*")
