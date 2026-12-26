"""Nightly Architecture Lab page (registered in ui.py): pick a target (Shakespeare nanoGPT, Tiny ViT CIFAR-10),
launch sandboxed CPU A/B paper experiments, inspect live runs, compare learning curves & diffs, and download reports."""
import json
import re
import time
import tomllib
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import streamlit as st

from app_pages.login import require_login
from ml_researcher import lab, lab_backlog, lab_sandbox, lab_targets, tools
from ml_researcher.render import no_images, to_streamlit_md

require_login()
lab_conn = lab.connect()

STATUS_BADGE = {
    "queued": "⏳ Queued",
    "running": "🟡 Running",
    "completed": "✅ Completed",
    "refused": "⛔ Refused: not applicable",
    "failed": "❌ Failed",
    "cancelled": "⏹ Cancelled",
}

VERDICT_BADGE = {
    "WIN": "🏆 WIN (needs diff review)",
    "TIE": "➖ TIE",
    "LOSS": "🔻 LOSS",
    "FAILED": "❌ FAILED",
}


def _verdict_badge(exp: dict) -> str:
    v = exp["verdict"]
    base = VERDICT_BADGE.get(v, v)
    if v == "FAILED" or exp.get("confirmed"):
        return base
    if v == "WIN":
        return "🏆 WIN (unconfirmed, needs diff review)"
    return f"{base} (unconfirmed)"


def _fmt_delta_se(exp: dict) -> str | None:
    dm = exp.get("delta_metric")
    if dm is None:
        return None
    se = exp.get("delta_se")
    return f"{dm:+.4f} ± {se:.4f}" if se is not None else f"{dm:+.4f}"


def _fmt_duration(run: dict) -> str:
    end = time.time() if run["status"] in ("queued", "running") else run["updated_at"]
    secs = max(0, int(end - run["created_at"]))
    return f"{secs // 60}m {secs % 60}s" if secs >= 60 else f"{secs}s"


st.subheader("🧪 Nightly Architecture Lab")
st.caption(
    "Scouts recent ML architecture papers on arXiv (falling back to at most one unseen classic backlog paper), "
    "branches off the selected baseline target in an isolated git repo, implements each architectural change in "
    "`model.py`, and trains Baseline vs Variant on CPU inside a **zero-network Bubblewrap kernel sandbox**."
)

if notice := st.session_state.pop("lab_notice", None):
    st.success(no_images(notice))
if err := st.session_state.pop("lab_error", None):
    st.error(no_images(err))

targets = lab_targets.list_targets()
target_by_id = {t.id: t for t in targets}
target_ids = list(target_by_id.keys())
selected_tid = st.selectbox(
    "Lab target",
    target_ids,
    format_func=lambda tid: f"{target_by_id[tid].name} ({tid})",
    key="lab_target_picker",
)
target = target_by_id[selected_tid]

sbx_ok, sbx_info = lab_sandbox.sandbox_ready(target)
base = lab.latest_baseline(lab_conn, target_id=target.id)
seen_ids = lab.seen_arxiv_ids(lab_conn, target_id=target.id)
backlog_total = lab_targets.load_backlog(target)
backlog_remaining = [aid for aid in backlog_total if aid not in seen_ids]
try:
    data_path_preview = str(target.resolve_data_path())
    data_ok = True
except FileNotFoundError as e:
    data_path_preview = str(e)
    data_ok = False

with st.container(border=True):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sandbox", "Ready (bwrap)" if sbx_ok else "Unavailable")
    b_val = base.get(target.metric_key) if base else None
    c2.metric(
        f"Baseline {target.metric_label}",
        f"{b_val:.4f}" if b_val is not None else "Not trained yet",
        help=(
            f"{target.direction} is better · WIN: ≥ {target.win_threshold} & t ≥ {target.min_t_stat} "
            f"· {target.seeds} seed(s)"
        ),
    )
    b_tps = base.get(target.throughput_key) if base else None
    c3.metric(
        "Baseline speed",
        f"{b_tps:.0f} {target.throughput_label}" if b_tps else "—",
        help=f"{base.get('n_params', 0):,} params" if base else None,
    )
    c4.metric(
        "Seen / Backlog",
        f"{len(seen_ids)} / {len(backlog_remaining)}",
        help=f"{len(backlog_remaining)} of {len(backlog_total)} classic backlog papers remaining for {target.id}",
    )
    if not sbx_ok:
        st.error(no_images(f"Sandbox check failed: {sbx_info}"))
    elif not data_ok:
        st.warning(data_path_preview)
    else:
        st.caption(
            f"🔒 `{sbx_info}` · Repo: `{target.default_repo_dir}` · Reports: `{lab.LAB_REPORTS_DIR}`"
        )

with st.container(border=True):
    st.markdown(no_images(f"#### ▶ Run an Experiment Session — {target.name}"))
    st.caption(no_images(target.description))
    with st.form(f"form_nightly_lab_{target.id}", clear_on_submit=False):
        r1, r2, r3 = st.columns([1, 1.4, 2])
        max_papers = r1.number_input("Papers to test", min_value=1, max_value=lab.MAX_PAPERS_CAP, value=2, step=1)
        steps = r2.slider(
            "Training steps (CPU)",
            min_value=40,
            max_value=600,
            value=target.default_steps,
            step=20,
            help=f"Runs {target.seeds} seed(s) per model for {target.id}.",
        )
        arxiv_id = r3.text_input(
            "Specific arXiv ID (optional)",
            placeholder="Leave blank to scout new papers (or backlog), or e.g. 2305.13245",
        )
        o1, o2 = st.columns(2)
        force_paper = o1.checkbox(
            "Force applicability override (--force, for explicit arXiv ID only)",
            value=False,
        )
        retrain_base = o2.checkbox(
            "Force retrain baseline (otherwise cached baseline for this budget/seed is reused)",
            value=False,
        )
        submitted = st.form_submit_button(
            "▶ Start Nightly Lab Run", type="primary", disabled=not (sbx_ok and data_ok)
        )
        if submitted:
            try:
                aid = arxiv_id.strip()
                if aid and not tools._parse_arxiv_id(aid):
                    raise ValueError("Invalid arXiv ID. Use an ID like '2305.13245' (arbitrary URLs are blocked).")
                run = lab.create_run(lab_conn, {
                    "target_id": target.id,
                    "max_papers": int(max_papers),
                    "steps": int(steps),
                    "arxiv_id": aid,
                    "force": bool(force_paper),
                    "retrain_baseline": bool(retrain_base),
                }, target_id=target.id)
                lab.spawn_run_worker(run["id"])
                st.session_state.lab_notice = (
                    f"Started Nightly Lab session `{run['id']}` for **{target.name}** in the background "
                    f"({f'arXiv:{aid}' if aid else f'up to {int(max_papers)} papers'}, {int(steps)} steps)."
                )
                st.rerun()
            except ValueError as e:
                st.session_state.lab_error = str(e)
                st.rerun()

staged_dirs = lab_targets.list_staged_targets()
exp_title = "🔍 Discover Past Papers or Import New Target from GitHub" + (
    f" ({len(staged_dirs)} pending review)" if staged_dirs else ""
)
with st.expander(exp_title, expanded=bool(staged_dirs)):
    st.caption(
        "Read-only GitHub inspection (never clones or executes repo code). If the repo matches an existing target, "
        "suggests verified past papers for its backlog. If it does **not** match any existing target, drafts a new "
        "staged target (`model.py`, audited `train.py`, `lab_target.toml`, `backlog.txt`) for you to smoke-test in "
        "`bwrap` and explicitly approve."
    )
    disc_key = "lab_discover_latest"
    with st.form(f"form_discover_backlog_{target.id}", clear_on_submit=False):
        d1, d2 = st.columns([3.2, 1.2])
        repo_input = d1.text_input(
            "GitHub repo link or owner/repo (leave blank to find past papers for the selected target)",
            placeholder="e.g. https://github.com/MAHArishbah/nanoGPT_Project or https://github.com/owner/tiny-resnet",
        )
        disc_limit = d2.slider("Past papers", min_value=3, max_value=12, value=8, step=1)
        if st.form_submit_button("🔍 Analyze Repo & Find Past Papers", type="secondary"):
            try:
                with st.spinner("Inspecting repo architecture, matching targets & searching past arXiv papers..."):
                    res = lab_backlog.analyze_repo_or_stage_target(
                        lab_conn, repo=repo_input.strip(), active_target=target, limit=int(disc_limit)
                    )
                st.session_state[disc_key] = res
                if res.get("mode") == "staged_new_target":
                    st.session_state.lab_notice = (
                        f"Repo didn't match an existing target ({res.get('match_reason') or res['model_family']}). "
                        f"Drafted staged target **`{res['staged_target_id']}`** below for review & approval."
                    )
                st.rerun()
            except Exception as e:
                st.session_state.lab_error = f"Repo analysis failed: {e}"
                st.rerun()

    if (disc := st.session_state.get(disc_key)) and disc.get("mode") == "matched":
        matched_tgt = target_by_id.get(disc["matched_target_id"]) or target
        st.markdown(no_images(
            f"**Matched target:** `{matched_tgt.id}` ({matched_tgt.name})  \n"
            f"**Source:** `{disc['source_label']}` · **Files read:** `{', '.join(disc['files_read'])}`  \n"
            f"**Model family:** {disc['model_family']}  \n"
            f"**Already implemented (excluded):** {', '.join(disc['existing_components']) or 'none detected'}"
        ))
        sugs = disc.get("suggestions") or []
        if not sugs:
            st.info("No new qualifying past papers found (everything relevant may already be in backlog or seen).")
        else:
            with st.form(f"form_add_backlog_{matched_tgt.id}", clear_on_submit=False):
                chosen_entries: list[tuple[str, str]] = []
                for idx, s in enumerate(sugs):
                    meta_tag = f"{s.get('year') or '?'} · {s.get('citations', 0):,} cites"
                    checked = st.checkbox(
                        no_images(f"**{s['arxiv_id']}** — {s['short_name']} ({meta_tag})"),
                        value=True,
                        key=f"disc_pick_{matched_tgt.id}_{idx}_{s['arxiv_id']}",
                    )
                    st.caption(no_images(f"[{s['title']}]({s['url']}) — {s['why_relevant']}"))
                    if checked:
                        chosen_entries.append((s["arxiv_id"], s["short_name"]))
                if st.form_submit_button(f"➕ Add Selected to `{matched_tgt.id}` Backlog", type="primary"):
                    try:
                        added = lab_backlog.append_to_backlog(matched_tgt, chosen_entries)
                        st.session_state.pop(disc_key, None)
                        st.session_state.lab_notice = (
                            f"Added **{len(added)}** paper(s) to `{matched_tgt.id}/backlog.txt`: "
                            + (", ".join(f"`{a}`" for a in added) if added else "none (already present)")
                        )
                        st.rerun()
                    except Exception as e:
                        st.session_state.lab_error = str(e)
                        st.rerun()

    if staged_dirs:
        st.divider()
        st.markdown(f"#### 📝 Pending Staged Targets ({len(staged_dirs)}) — Review Before Activating")
        for sdir in staged_dirs:
            try:
                meta_file = sdir / "draft_meta.json"
                meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
                raw_m = tomllib.loads((sdir / "lab_target.toml").read_text(encoding="utf-8"))
            except Exception as e:
                with st.container(border=True):
                    st.error(no_images(f"Corrupted staged draft `{sdir.name}`: {e}"))
                    if st.button("🗑 Discard", key=f"staged_discard_bad_{sdir.name}", type="tertiary"):
                        lab_backlog.discard_staged_target(sdir.name)
                        st.rerun()
                continue
            sid = raw_m.get("id", sdir.name)
            with st.container(border=True):
                st.markdown(no_images(
                    f"**`{sid}`** — {raw_m.get('name', sid)}  \n"
                    f"Source: `{meta.get('source_label', '—')}` · Task harness: `{meta.get('task_family', '—')}` · "
                    f"Backlog papers: `{meta.get('suggestions_count', 0)}`"
                ))
                if meta.get("match_reason"):
                    st.caption(no_images(f"Why new target: {meta['match_reason']}"))
                if meta.get("ast_errors"):
                    st.warning(no_images("AST check warnings on drafted model.py: "
                                         + "; ".join(meta["ast_errors"][:3])))

                t_m, t_t, t_toml, t_bl = st.tabs(["model.py", "train.py (audited)", "lab_target.toml", "backlog.txt"])
                t_m.code((sdir / "model.py").read_text(encoding="utf-8"), language="python")
                t_t.code((sdir / "train.py").read_text(encoding="utf-8"), language="python")
                t_toml.code((sdir / "lab_target.toml").read_text(encoding="utf-8"), language="toml")
                t_bl.code(
                    (sdir / "backlog.txt").read_text(encoding="utf-8") if (sdir / "backlog.txt").is_file() else "",
                    language="text",
                )

                smoke_state_key = f"staged_smoke_{sid}"
                smoke_ok = lab_backlog.staged_smoke_is_valid(sdir)
                if sm_msg := st.session_state.get(smoke_state_key):
                    if sm_msg.startswith("PASS") and smoke_ok:
                        st.success(no_images(sm_msg))
                    elif not sm_msg.startswith("PASS"):
                        st.error(no_images(sm_msg))
                elif smoke_ok:
                    st.success(
                        f"PASS (recorded): {meta.get('smoke_n_params') or 0:,} params, "
                        f"grads={meta.get('smoke_grads_checked') or 0}"
                    )

                data_in = st.text_input(
                    "Local dataset path (inside ~/.ml_researcher/lab_data/ or LAB_ALLOWED_DATA_DIRS; no hidden files)",
                    value=str(raw_m.get("data", "")),
                    key=f"staged_data_{sid}",
                )
                venv_in = st.text_input(
                    "Optional custom venv path (venv/conda inside ~/.ml_researcher/; blank = default LAB_VENV)",
                    value=str(raw_m.get("venv", "")),
                    key=f"staged_venv_{sid}",
                )

                already_exists = (lab_targets.USER_TARGETS_DIR / sid).exists()
                confirm_overwrite = True
                if already_exists:
                    st.warning(f"A custom target named `{sid}` already exists in `~/.ml_researcher/lab_targets/`.")
                    confirm_overwrite = st.checkbox(
                        f"Overwrite existing custom target `{sid}`",
                        value=False,
                        key=f"staged_overwrite_{sid}",
                    )
                if not smoke_ok:
                    st.caption("Run **🧪 Smoke-Test in bwrap** and pass on the current `model.py` to enable approval.")

                b1, b2, b3 = st.columns([1.4, 1.8, 1.0])
                if b1.button("🧪 Smoke-Test in bwrap", key=f"staged_smoke_btn_{sid}", type="secondary"):
                    with st.spinner("Running smoke test inside zero-network bwrap sandbox..."):
                        try:
                            sm = lab_backlog.smoke_test_staged_target(sdir, venv=venv_in)
                        except Exception as e:
                            st.session_state[smoke_state_key] = f"FAIL: {e}"
                        else:
                            if sm.ok:
                                st.session_state[smoke_state_key] = (
                                    f"PASS: {sm.metrics.get('n_params', 0):,} params, "
                                    f"grads={sm.metrics.get('grads_checked', 0)}"
                                )
                            else:
                                st.session_state[smoke_state_key] = (
                                    f"FAIL: {sm.metrics.get('error') or sm.stderr[:240]}"
                                )
                    st.rerun()
                approve_disabled = (not smoke_ok) or (already_exists and not confirm_overwrite)
                if b2.button(
                    "✅ Approve & Activate Target",
                    key=f"staged_approve_{sid}",
                    type="primary",
                    disabled=approve_disabled,
                ):
                    try:
                        approved = lab_backlog.approve_staged_target(
                            sdir,
                            data_path=data_in,
                            venv=venv_in,
                            allow_overwrite=confirm_overwrite if already_exists else False,
                            conn=lab_conn,
                        )
                        st.session_state.pop(smoke_state_key, None)
                        st.session_state.pop(disc_key, None)
                        st.session_state.lab_notice = (
                            f"Approved and activated target **`{approved.id}`** "
                            f"(`data_sha256={approved.data_sha256[:12]}...`). Select it in **Lab target** above!"
                        )
                        st.rerun()
                    except Exception as e:
                        st.session_state.lab_error = f"Approval failed: {e}"
                        st.rerun()
                if b3.button("🗑 Discard", key=f"staged_discard_{sid}", type="tertiary"):
                    lab_backlog.discard_staged_target(sid)
                    st.session_state.pop(smoke_state_key, None)
                    st.rerun()

st.divider()


@st.fragment(run_every=5)              # seconds as a number: Streamlit loads pandas (~80 MB) to read "5s"
def lab_live_panel(active_target_id: str):
    tgt = target_by_id.get(active_target_id) or lab_targets.load_target(active_target_id)
    exps = lab.list_experiments(lab_conn, limit=50, target_id=tgt.id)

    # 1. Experiment Leaderboard (clickable Chat & arXiv links open in a new tab with zero Lab-page rerun lag)
    st.markdown(no_images(f"### Experiment Leaderboard — {tgt.name} ({len(exps)})"))
    pick_key = f"lab_inspect_exp_{tgt.id}"
    if not exps:
        st.caption(
            f"Completed `{tgt.id}` experiments will appear here with learning curves and git branch diffs."
        )
    else:
        st.caption(
            "Click **💬 Open** (or an arXiv ID) to open that paper's report chat / arXiv page in a **new tab**; "
            "select a row to inspect its inline report, learning curve & diff under **Selected Paper**."
        )

        # Fast map of run_id -> thread_id (under lab._lock) so every leaderboard row has a direct new-tab Chat link
        run_threads = lab.run_thread_map(lab_conn, {e["run_id"] for e in exps})

        table_rows = []
        for e in exps:
            vm = e.get("variant_metric")
            t_val = e.get("t_stat")
            tid_link = run_threads.get(e["run_id"], "")
            table_rows.append({
                "Verdict": _verdict_badge(e),
                "Chat": f"/?thread={quote(tid_link, safe='')}" if tid_link else None,
                "arXiv": e["url"] or None,
                "Paper": e["title"][:65],
                tgt.metric_label: round(vm, 4) if vm is not None else None,
                "Δ ± SE": _fmt_delta_se(e),
                "t": round(t_val, 2) if t_val is not None else None,
                "Seeds": e.get("seeds_used", 1),
                "Params": e["variant_params"],
                tgt.throughput_label: round(e["variant_tok_s"], 0) if e["variant_tok_s"] is not None else None,
                "Branch": e["branch"] or "—",
            })
        import pandas as pd  # ~80 MB, only needed once there are experiments to list
        tbl_event = st.dataframe(
            pd.DataFrame(table_rows),
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key=f"lab_table_{tgt.id}",
            column_config={
                "Chat": st.column_config.LinkColumn(
                    "Chat", display_text="💬 Open", help="Open this paper's report conversation in a new tab"
                ),
                "arXiv": st.column_config.LinkColumn(
                    "arXiv", display_text=r"abs/(.+)", help="Open the paper on arXiv in a new tab"
                ),
            },
        )

        sel_rows = tuple((tbl_event.selection.rows if tbl_event and tbl_event.selection else []) or ())
        last_tbl_key = f"lab_table_last_rows_{tgt.id}"
        rendered_ids_key = f"lab_table_rendered_ids_{tgt.id}"
        current_exp_ids = [e["id"] for e in exps]
        prev_rendered_ids = st.session_state.get(rendered_ids_key)
        new_last_rows, clicked_exp_id = lab.resolve_table_click_exp_id(
            sel_rows, st.session_state.get(last_tbl_key), prev_rendered_ids, current_exp_ids
        )
        st.session_state[last_tbl_key] = new_last_rows
        st.session_state[rendered_ids_key] = current_exp_ids
        if clicked_exp_id is not None:
            st.session_state[pick_key] = clicked_exp_id

    # 2. Recent Lab Runs
    lab.reap_stale_runs(lab_conn)
    runs = lab.list_runs(lab_conn, limit=15, target_id=tgt.id)
    st.divider()
    st.markdown(no_images(f"### Recent Lab Runs — {tgt.name} ({len(runs)})"))
    if not runs:
        st.caption(
            f"No runs for `{tgt.id}` yet. Start one above, or run "
            f"`bash scripts/nightly_lab.sh --target {tgt.id}`."
        )
    else:
        for run in runs:
            badge = STATUS_BADGE.get(run["status"], run["status"])
            when = datetime.fromtimestamp(run["created_at"]).strftime("%Y-%m-%d %H:%M")
            cfg = run.get("config") or {}
            scope = f"arXiv:{cfg['arxiv_id']}" if cfg.get("arxiv_id") else f"up to {cfg.get('max_papers', 2)} papers"
            steps_cfg = cfg.get("steps", tgt.default_steps)

            with st.container(border=True):
                top_l, top_r = st.columns([4, 2.2])
                top_l.markdown(no_images(f"🧪 **{tgt.name}** — {scope} · `{steps_cfg}` steps"))
                top_l.caption(
                    f"{badge} · `{run['id']}` · started {when} · {_fmt_duration(run)} · "
                    f"tested: {run['papers_tested']} · wins: {run['wins']}"
                )

                with top_r:
                    if run["status"] in ("queued", "running"):
                        if st.button("⏹ Cancel", key=f"lab_cancel_{run['id']}", type="secondary"):
                            lab.request_cancel(lab_conn, run["id"])
                            st.rerun()
                    else:
                        b1, b2, b3 = st.columns([1.4, 1.3, 0.9])
                        if run["thread_id"]:
                            b1.link_button(
                                "💬 Chat",
                                f"/?thread={quote(run['thread_id'], safe='')}",
                                type="primary",
                            )
                        if run["report_md"]:
                            fname = Path(run["report_path"]).name if run["report_path"] else f"lab_{run['id']}.md"
                            b2.download_button(
                                "⬇ .md",
                                data=run["report_md"],
                                file_name=fname,
                                mime="text/markdown",
                                key=f"lab_dl_{run['id']}",
                                on_click="ignore",
                            )
                        if b3.button("🗑", key=f"lab_del_{run['id']}", type="tertiary", help="Delete run record"):
                            lab.delete_run(lab_conn, run["id"])
                            st.rerun()

                if run["status"] == "refused":
                    if run["error"]:
                        st.caption(no_images(run["error"]))
                    refused_aid = str(cfg.get("arxiv_id") or "").strip()
                    if not refused_aid and run["error"] and (
                        m_aid := re.search(r"arXiv:([A-Za-z0-9._/-]+)", run["error"])
                    ):
                        refused_aid = m_aid.group(1).rstrip(".,;:")
                    aid_arg = refused_aid or "<arxiv_id>"
                    st.caption(
                        f"Override: `python -m ml_researcher.lab run --target {run['target_id']} "
                        f"--arxiv-id {aid_arg} --force`"
                    )
                elif run["error"]:
                    st.error(no_images(run["error"]))

                if run["report_path"]:
                    st.caption(f"📄 Local report: `{run['report_path']}`")

                if run["report_md"]:
                    with st.expander("Morning Summary Report"):
                        st.markdown(to_streamlit_md(run["report_md"]))

                if steps_list := run.get("steps"):
                    with st.expander(f"Steps ({len(steps_list)})", expanded=run["status"] == "running"):
                        for s in steps_list:
                            mark = {"ok": "✓", "refused": "⛔"}.get(s.get("status"), "✗")
                            det = f" — `{s['detail']}`" if s.get("detail") else ""
                            st.write(no_images(f"{mark} {s.get('step', '')}{det}"))

    # 3. Selected Paper Details
    if not exps:
        return

    st.divider()
    st.markdown("### Selected Paper")
    exp_by_id = {e["id"]: e for e in exps}
    exp_ids = list(exp_by_id.keys())
    if st.session_state.get(pick_key) not in exp_by_id:
        st.session_state[pick_key] = exp_ids[0]
    pick_id = st.selectbox(
        "Selected paper (click any row in the leaderboard above or choose here)",
        exp_ids,
        format_func=lambda eid: (
            f"{_verdict_badge(exp_by_id[eid])} · "
            f"arXiv:{exp_by_id[eid]['arxiv_id']} — {exp_by_id[eid]['title'][:60]}"
        ),
        key=pick_key,
    )
    exp = exp_by_id[pick_id]
    parent_run = lab.get_run(lab_conn, exp["run_id"])
    exp_thread_id = parent_run.get("thread_id", "") if parent_run else ""
    exp_report_md = parent_run.get("report_md", "") if parent_run else ""
    exp_report_path = parent_run.get("report_path", "") if parent_run else ""

    with st.container(border=True):
        hdr_l, hdr_r = st.columns([3.4, 2.2])
        hdr_l.markdown(no_images(f"#### {_verdict_badge(exp)} — [{exp['title']}]({exp['url']})"))
        if exp.get("change_summary"):
            hdr_l.markdown(to_streamlit_md(exp["change_summary"]))

        with hdr_r:
            a1, a2, a3 = st.columns([1.6, 1.1, 1.0])
            if exp_thread_id:
                a1.link_button(
                    "💬 Open in Chat",
                    f"/?thread={quote(exp_thread_id, safe='')}",
                    type="primary",
                    width="stretch",
                )
            if exp_report_md:
                fname = Path(exp_report_path).name if exp_report_path else f"lab_{exp['arxiv_id']}.md"
                a2.download_button(
                    "⬇ .md",
                    data=exp_report_md,
                    file_name=fname,
                    mime="text/markdown",
                    key=f"exp_dl_md_{exp['id']}",
                    on_click="ignore",
                )
            if exp.get("url"):
                a3.link_button("📄 arXiv", exp["url"])

        m1, m2, m3, m4 = st.columns(4)
        b_m = exp.get("baseline_metric")
        v_m = exp.get("variant_metric")
        d_m = exp.get("delta_metric")
        se_m = exp.get("delta_se")
        t_m = exp.get("t_stat")
        delta_col = "normal" if tgt.direction == "higher" else "inverse"
        se_note = f" ± {se_m:.4f}" if se_m is not None else ""
        m1.metric(
            f"Variant {tgt.metric_label}",
            f"{v_m:.4f}" if v_m is not None else "—",
            delta=f"{d_m:+.4f}{se_note} vs {b_m:.4f}" if d_m is not None and b_m is not None else None,
            delta_color=delta_col,
        )
        t_lbl = f" · t={t_m:+.2f}" if t_m is not None else (" · unconfirmed" if exp["verdict"] != "FAILED" else "")
        m2.metric("Seeds / Stat", f"{exp.get('seeds_used', 1)} seed(s){t_lbl}")
        m3.metric(
            "Params",
            f"{exp['variant_params']:,}" if exp.get("variant_params") else "—",
            delta=(
                f"{exp['variant_params'] - exp['baseline_params']:+,}"
                if exp.get("variant_params") and exp.get("baseline_params")
                else None
            ),
            delta_color="off",
        )
        m4.metric(
            "Throughput",
            f"{exp['variant_tok_s']:.0f} {tgt.throughput_label}" if exp.get("variant_tok_s") else "—",
        )

        if exp.get("error"):
            st.error(no_images(exp["error"]))

        tab_rep, tab_curve, tab_diff = st.tabs(["📄 Report & Paper Analysis", "📈 Learning Curve", "🧩 model.py Diff"])

        with tab_rep:
            if exp_report_md:
                if exp_report_path:
                    st.caption(f"Saved thread: `{exp_thread_id or '—'}` · Local report: `{exp_report_path}`")
                st.markdown(to_streamlit_md(exp_report_md))
            else:
                st.info("No saved report found for this experiment yet.")

        with tab_curve:
            metrics = exp.get("metrics") or {}
            b_curve = (metrics.get("baseline") or {}).get("curve") or []
            v_curve = (metrics.get("variant") or {}).get("curve") or []
            curve_key = "val_acc" if tgt.metric == "val_acc" else "val_loss"
            y_title = f"{tgt.metric_label} ({tgt.direction} is better)"
            curve_rows = []
            for pt in b_curve:
                if pt.get(curve_key) is not None:
                    curve_rows.append({"step": pt["step"], "value": pt[curve_key], "run": "Baseline"})
            for pt in v_curve:
                if pt.get(curve_key) is not None:
                    curve_rows.append({"step": pt["step"], "value": pt[curve_key], "run": f"Variant ({exp['slug']})"})
            if curve_rows:
                import altair as alt
                import pandas as pd
                df_curve = pd.DataFrame(curve_rows)
                chart = (
                    alt.Chart(df_curve)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X("step:Q", title="Training step"),
                        y=alt.Y("value:Q", title=y_title, scale=alt.Scale(zero=False)),
                        color=alt.Color("run:N", title="Model"),
                        tooltip=["run", "step", "value"],
                    )
                    .properties(height=280)
                )
                st.altair_chart(chart, width="stretch")
            else:
                st.caption("No learning curve recorded for this experiment.")

        with tab_diff:
            if exp.get("branch"):
                st.code(f"git -C {tgt.default_repo_dir} checkout {exp['branch']}", language="bash")
            if exp.get("diff_text"):
                st.code(exp["diff_text"], language="diff")
            else:
                st.caption("No diff recorded for this experiment.")


lab_live_panel(target.id)
