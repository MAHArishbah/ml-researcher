"""Nightly Digest page (registered in ui.py): morning shortlist of ML papers and verified lab/blog posts.

Security invariants enforced on this page:
  - Every piece of feed or model text is escaped via `render.plain()` — never `unsafe_allow_html`.
  - "Open" buttons use `st.link_button` ONLY when the stored URL re-passes the https + allowed-host +
    no-dot-segment check at render time.
  - "Deep dive" and "Flashcards" buttons appear ONLY for arXiv items with a regex-validated arXiv ID,
    prefill the existing agent form on the Agents page, and never start an agent automatically.
"""
from datetime import UTC, datetime

import streamlit as st

from app_pages.login import require_login
from ml_researcher import config, digest, digest_launcher, digest_sources, render, tools

require_login()
digest_conn = digest.connect()

STATUS_BADGE = {
    "queued": "⏳ Queued",
    "running": "🟡 Running",
    "completed": "✅ Completed",
    "failed": "❌ Failed",
    "cancelled": "⏹ Cancelled",
}


def _safe_render_url(item: dict) -> str:
    """Re-verify the stored URL at render time against https + source's allowed_link_hosts + no dot segments."""
    url = str(item.get("url") or "").strip()
    if not url:
        return ""
    allowed = digest_sources.allowed_hosts_for_item(item.get("source", ""), item.get("kind", ""))
    return url if digest_sources.is_safe_item_link(url, allowed) else ""


def _render_item_card(item: dict, actions: set[str], key_prefix: str) -> None:
    iid = item["id"]
    is_read = "read" in actions
    is_saved = "saved" in actions
    is_not_int = "not_interested" in actions

    safe_title = render.plain(item.get("title", ""))
    safe_source = render.plain(item.get("source", ""))
    safe_why = render.plain(item.get("why", ""))
    safe_summary = render.plain(item.get("summary", ""))
    safe_tags = [render.plain(t) for t in (item.get("tags") or [])[:3] if str(t).strip()]
    pub_date = render.plain(str(item.get("published") or "")[:10] or "—")
    rel = round(float(item.get("score") or 0))
    verdict = render.plain(str(item.get("verdict") or ""))
    safe_url = _safe_render_url(item)

    parsed_aid = (
        tools._parse_arxiv_id(item.get("arxiv_id", ""))
        if item.get("kind") == "paper" and item.get("arxiv_id")
        else None
    )

    with st.container(border=True):
        prefix = "✓ " if is_read else ""
        st.markdown(f"#### {prefix}{safe_title}")

        meta_bits = [safe_source, pub_date, f"Relevance: {rel}/10"]
        if verdict:
            meta_bits.append(verdict)
        if item.get("hf_upvotes"):
            meta_bits.append(f"HF {int(item['hf_upvotes'])}▲")
        if safe_tags:
            meta_bits.append("Tags: " + ", ".join(safe_tags))
        st.markdown(" · ".join(meta_bits))

        if safe_why:
            st.markdown(safe_why)
        elif safe_summary:
            st.markdown(safe_summary[:400])

        # Action row: Open (strictly re-validated), feedback toggles, and arXiv-only prefill buttons
        btn_cols = st.columns([1.0, 1.2, 1.3, 1.4, 1.2, 1.2])
        if safe_url:
            btn_cols[0].link_button("↗ Open", safe_url, width="stretch")
        else:
            btn_cols[0].caption("No link")

        read_lbl = "✓ Read" if is_read else "Mark read"
        if btn_cols[1].button(read_lbl, key=f"{key_prefix}_read_{iid}", width="stretch"):
            digest.set_feedback(digest_conn, iid, "read", active=not is_read)
            st.rerun()

        save_lbl = "🔖 Saved" if is_saved else "Save for later"
        if btn_cols[2].button(save_lbl, key=f"{key_prefix}_save_{iid}", width="stretch"):
            digest.set_feedback(digest_conn, iid, "saved", active=not is_saved)
            st.rerun()

        ni_lbl = "👎 Dismissed" if is_not_int else "Not interested"
        if btn_cols[3].button(ni_lbl, key=f"{key_prefix}_ni_{iid}", width="stretch"):
            digest.set_feedback(digest_conn, iid, "not_interested", active=not is_not_int)
            st.rerun()

        if parsed_aid:
            base_aid = parsed_aid[1]
            if btn_cols[4].button("📄 Deep dive", key=f"{key_prefix}_dd_{iid}", width="stretch"):
                st.session_state.agent_prefill = {"agent_id": "paper_to_code", "arxiv_id": base_aid}
                st.switch_page("app_pages/agents.py")
            if btn_cols[5].button("🃏 Flashcards", key=f"{key_prefix}_fc_{iid}", width="stretch"):
                st.session_state.agent_prefill = {
                    "agent_id": "flashcard_maker",
                    "source_mode": "arXiv Paper",
                    "arxiv_id": base_aid,
                }
                st.switch_page("app_pages/agents.py")


st.subheader("📰 Nightly Digest")
st.caption(
    "Ranked morning shortlist of new arXiv ML papers, Hugging Face Daily Papers (verified via arXiv), "
    "and verified lab & research blog posts."
)

if notice := st.session_state.pop("digest_notice", None):
    st.success(render.plain(notice))
if err := st.session_state.pop("digest_error", None):
    st.error(render.plain(err))

if not config.DIGEST_ENABLED:
    st.info("Nightly Digest is disabled (`DIGEST_ENABLED=false` in `.env`). You can still browse past digests below.")


@st.fragment(run_every=5)              # seconds as a number: Streamlit loads pandas (~80 MB) to read "5s"
def digest_run_panel():
    digest.reap_stale_runs(digest_conn)
    running = digest.active_run(digest_conn)
    recent_runs = digest.list_runs(digest_conn, limit=3)

    c_left, c_right = st.columns([3.5, 1.5])
    with c_left:
        if running:
            badge = STATUS_BADGE.get(running["status"], running["status"])
            st.markdown(f"**Current run:** {badge} · `{render.plain(running['id'])}`")
        elif recent_runs:
            last = recent_runs[0]
            badge = STATUS_BADGE.get(last["status"], last["status"])
            when = datetime.fromtimestamp(last["created_at"]).strftime("%Y-%m-%d %H:%M")
            st.caption(f"Last run: {badge} · {when}")
        else:
            st.caption("No digest runs yet. Click **▶ Run now** or schedule `scripts/nightly_digest.sh`.")

    with c_right:
        if running:
            if st.button("⏹ Cancel", key=f"digest_cancel_{running['id']}", type="secondary", width="stretch"):
                digest.request_cancel(digest_conn, running["id"])
                st.rerun()
        else:
            if st.button(
                "▶ Run now",
                key="digest_run_now",
                type="primary",
                disabled=not config.DIGEST_ENABLED,
                width="stretch",
            ):
                digest.reap_stale_runs(digest_conn)
                if digest.active_run(digest_conn):
                    st.session_state.digest_error = "A digest run is already active."
                else:
                    run_row = digest.create_run(digest_conn, {"max_items": config.DIGEST_MAX_ITEMS})
                    digest_launcher.spawn_run_worker(run_row["id"])
                    st.session_state.digest_notice = f"Started Nightly Digest run {run_row['id']} in the background."
                st.rerun()

    if running and running.get("steps"):
        with st.expander(f"Progress ({len(running['steps'])} steps)", expanded=True):
            for s in running["steps"]:
                mark = "✓" if s.get("status") == "ok" else "✗"
                step_txt = render.plain(s.get("step", ""))
                det = f" — {render.plain(s['detail'])}" if s.get("detail") else ""
                st.markdown(f"{mark} {step_txt}{det}")
    elif recent_runs and recent_runs[0]["status"] == "failed" and recent_runs[0].get("error"):
        st.error(render.plain(recent_runs[0]["error"]))


with st.container(border=True):
    digest_run_panel()

tab_digest, tab_saved = st.tabs(["📰 Morning Digest", "🔖 Saved for later"])

with tab_digest:
    dates = digest.list_digest_dates(digest_conn)
    today_str = datetime.now(UTC).strftime("%Y-%m-%d")
    if not dates:
        st.info("No morning digests saved yet. Click **▶ Run now** above or run `python -m ml_researcher.digest run`.")
    else:
        default_idx = dates.index(today_str) if today_str in dates else 0
        c_pick, c_chat, c_dl = st.columns([2.2, 1.4, 1.2])
        chosen_date = c_pick.selectbox("Digest date", dates, index=default_idx, key="digest_date_picker")
        dig = digest.get_digest(digest_conn, chosen_date)

        if dig:
            if dig.get("thread_id") and c_chat.button(
                "💬 Discuss in Chat", key=f"digest_chat_{dig['run_id']}", width="stretch"
            ):
                st.session_state.thread = dig["thread_id"]
                st.switch_page("app_pages/researcher.py")
            if dig.get("report_md"):
                c_dl.download_button(
                    "⬇ Download .md",
                    data=dig["report_md"],
                    file_name=f"digest-{chosen_date}.md",
                    mime="text/markdown",
                    key=f"digest_dl_{dig['run_id']}",
                    width="stretch",
                    on_click="ignore",
                )

            items = digest.get_items_by_ids(digest_conn, dig.get("item_ids") or [])
            fb_map = digest.get_feedback_map(digest_conn, [it["id"] for it in items])

            papers = [it for it in items if it["kind"] == "paper"]
            blogs = [it for it in items if it["kind"] == "blog"]

            if not items:
                st.info("No items were shortlisted in this digest.")
            else:
                if papers:
                    st.markdown(f"### Papers ({len(papers)})")
                    for it in papers:
                        _render_item_card(it, fb_map.get(it["id"], set()), f"dig_{chosen_date}")
                if blogs:
                    st.markdown(f"### Lab & blog posts ({len(blogs)})")
                    for it in blogs:
                        _render_item_card(it, fb_map.get(it["id"], set()), f"dig_{chosen_date}")

            flagged_ids = dig.get("flagged_ids") or []
            if flagged_ids:
                flagged_items = digest.get_items_by_ids(digest_conn, flagged_ids)
                if flagged_items:
                    with st.expander(f"⚠ Held back (suspicious text) ({len(flagged_items)})"):
                        for fit in flagged_items:
                            st.markdown(f"- {render.plain(fit['title'])} ({render.plain(fit['source'])})")

with tab_saved:
    saved_items = digest.list_saved_items(digest_conn)
    if not saved_items:
        st.caption("No saved items yet. Click **Save for later** on any card in a digest.")
    else:
        fb_saved = digest.get_feedback_map(digest_conn, [it["id"] for it in saved_items])
        for it in saved_items:
            _render_item_card(it, fb_saved.get(it["id"], set()), "saved")
