"""Nightly Architecture Lab page (registered in ui.py): pick a target (Shakespeare nanoGPT, Tiny ViT CIFAR-10),
launch sandboxed CPU A/B paper experiments, inspect live runs, compare learning curves & diffs, and download reports."""
import time
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from ml_researcher import lab, lab_sandbox, lab_targets, tools
from ml_researcher.render import to_streamlit_md

lab_conn = lab.connect()

STATUS_BADGE = {
    "queued": "⏳ Queued",
    "running": "🟡 Running",
    "completed": "✅ Completed",
    "failed": "❌ Failed",
    "cancelled": "⏹ Cancelled",
}

VERDICT_BADGE = {
    "WIN": "🏆 WIN (needs diff review)",
    "TIE": "➖ TIE",
    "LOSS": "🔻 LOSS",
    "FAILED": "❌ FAILED",
}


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
    st.success(notice)
if err := st.session_state.pop("lab_error", None):
    st.error(err)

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
        help=f"{target.direction} is better · WIN threshold: {target.win_threshold} · {target.seeds} seed(s)",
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
        st.error(f"Sandbox check failed: {sbx_info}")
    elif not data_ok:
        st.warning(data_path_preview)
    else:
        st.caption(
            f"🔒 `{sbx_info}` · Repo: `{target.default_repo_dir}` · Reports: `{lab.LAB_REPORTS_DIR}`"
        )

with st.container(border=True):
    st.markdown(f"#### ▶ Run an Experiment Session — {target.name}")
    st.caption(target.description)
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

st.divider()


@st.fragment(run_every="5s")
def lab_live_panel(active_target_id: str):
    tgt = lab_targets.load_target(active_target_id)
    lab.reap_stale_runs(lab_conn)
    runs = lab.list_runs(lab_conn, limit=15, target_id=tgt.id)
    st.markdown(f"### Recent Lab Runs — {tgt.name} ({len(runs)})")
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
                top_l.markdown(f"🧪 **{tgt.name}** — {scope} · `{steps_cfg}` steps")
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
                        if run["thread_id"] and b1.button(
                            "💬 Chat", key=f"lab_open_{run['id']}", type="primary"
                        ):
                            st.session_state.thread = run["thread_id"]
                            st.switch_page("app_pages/researcher.py")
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

                if run["error"]:
                    st.error(run["error"])

                if run["report_path"]:
                    st.caption(f"📄 Local report: `{run['report_path']}`")

                if run["report_md"]:
                    with st.expander("Morning Summary Report"):
                        st.markdown(to_streamlit_md(run["report_md"]))

                if steps_list := run.get("steps"):
                    with st.expander(f"Steps ({len(steps_list)})", expanded=run["status"] == "running"):
                        for s in steps_list:
                            mark = "✓" if s.get("status") == "ok" else "✗"
                            det = f" — `{s['detail']}`" if s.get("detail") else ""
                            st.write(f"{mark} {s.get('step', '')}{det}")

    st.divider()
    exps = lab.list_experiments(lab_conn, limit=50, target_id=tgt.id)
    st.markdown(f"### Experiment Leaderboard — {tgt.name} ({len(exps)})")
    if not exps:
        st.caption(
            f"Completed `{tgt.id}` experiments will appear here with learning curves and git branch diffs."
        )
        return

    table_rows = []
    for e in exps:
        vm = e.get("variant_metric")
        dm = e.get("delta_metric")
        table_rows.append({
            "Verdict": VERDICT_BADGE.get(e["verdict"], e["verdict"]),
            "arXiv": e["arxiv_id"],
            "Paper": e["title"][:65],
            tgt.metric_label: round(vm, 4) if vm is not None else None,
            "Δ": round(dm, 4) if dm is not None else None,
            "Seeds": e.get("seeds_used", 1),
            "Params": e["variant_params"],
            tgt.throughput_label: round(e["variant_tok_s"], 0) if e["variant_tok_s"] is not None else None,
            "Branch": e["branch"] or "—",
        })
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    pick_idx = st.selectbox(
        "Inspect experiment details, learning curve & diff",
        range(len(exps)),
        format_func=lambda i: (
            f"{VERDICT_BADGE.get(exps[i]['verdict'], exps[i]['verdict'])} · "
            f"arXiv:{exps[i]['arxiv_id']} — {exps[i]['title'][:60]}"
        ),
        key=f"lab_inspect_exp_{tgt.id}",
    )
    exp = exps[pick_idx]
    with st.container(border=True):
        st.markdown(f"#### {VERDICT_BADGE.get(exp['verdict'], exp['verdict'])} — [{exp['title']}]({exp['url']})")
        if exp.get("change_summary"):
            st.markdown(to_streamlit_md(exp["change_summary"]))

        m1, m2, m3, m4 = st.columns(4)
        b_m = exp.get("baseline_metric")
        v_m = exp.get("variant_metric")
        d_m = exp.get("delta_metric")
        delta_col = "normal" if tgt.direction == "higher" else "inverse"
        m1.metric(
            f"Variant {tgt.metric_label}",
            f"{v_m:.4f}" if v_m is not None else "—",
            delta=f"{d_m:+.4f} vs {b_m:.4f}" if d_m is not None and b_m is not None else None,
            delta_color=delta_col,
        )
        m2.metric("Seeds", str(exp.get("seeds_used", 1)))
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

        if exp.get("branch"):
            st.code(f"git -C {tgt.default_repo_dir} checkout {exp['branch']}", language="bash")
        if exp.get("error"):
            st.error(exp["error"])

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

        if exp.get("diff_text"):
            with st.expander("View `model.py` unified diff", expanded=False):
                st.code(exp["diff_text"], language="diff")


lab_live_panel(target.id)
