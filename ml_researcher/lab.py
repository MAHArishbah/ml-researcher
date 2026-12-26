"""Nightly Architecture Lab: discover ML architecture papers (or pull from a per-target classic backlog),
branch off a clean baseline target, implement each variant in `model.py`, train baseline vs variant inside
a zero-network Bubblewrap sandbox with identical budgets (single- or multi-seed), record metrics & verdicts,
and write a morning summary report.

CLI:
    python -m ml_researcher.lab init [--target nanogpt_shakespeare]
    python -m ml_researcher.lab baseline [--target nanogpt_shakespeare] [--steps 300]
    python -m ml_researcher.lab run [--target nanogpt_shakespeare] [--max-papers 2] [--steps 300]
                                    [--arxiv-id 2410.05258] [--force]
"""
from __future__ import annotations

import argparse
import contextlib
import difflib
import errno
import json
import logging
import math
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import arxiv
import google.auth.exceptions as google_auth_exc
import httpx
import requests
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel, Field, ValidationError

from . import conversations, guards, jobs, lab_sandbox, lab_targets, ratelimit, sources, tools
from . import graph as g
from .config import CHECKPOINT_DB, DATA_DIR, MAIN_MODEL, SQLITE_TIMEOUT_S, concurrent_pragmas, private_dir
from .llm import MAIN_LLM, LazyChatModel, structured
from .logging_config import setup_logging
from .prompts import prompt

log = logging.getLogger("ml_researcher.lab")

LAB_DB = DATA_DIR / "lab.sqlite"
LAB_REPO_DIR = Path(os.path.expanduser(os.getenv("LAB_REPO_DIR", str(DATA_DIR / "lab_repo"))))
LAB_REPORTS_DIR = Path(os.path.expanduser(os.getenv("LAB_REPORTS_DIR", str(DATA_DIR / "lab_reports"))))
DEFAULT_TARGET_ID = lab_targets.DEFAULT_TARGET_ID

# Hard anti-loop and resource guardrails
DEFAULT_MAX_PAPERS = 2
MAX_PAPERS_CAP = 4
DEFAULT_STEPS = 300
DEFAULT_EVAL_INTERVAL = 50
DEFAULT_BATCH_SIZE = 16
DEFAULT_BLOCK_SIZE = 128
DEFAULT_SEED = 1337
MAX_REPAIRS = 2                  # 1 initial attempt + up to 2 error-guided repairs (never loops forever)
MAX_BACKLOG_PROBES = 3           # max unseen backlog IDs checked per night when scouting yields 0 papers
MAX_NIGHTLY_LLM_CALLS = 14       # hard ceiling on LLM calls across a whole nightly session
MAX_NIGHTLY_WALL_S = 3600.0      # 1 hour hard wall-clock cap for a nightly run
SMOKE_TIMEOUT_S = 90
TRAIN_TIMEOUT_S = 900            # 15 min cap per single CPU training run
CODE_LLM_TIMEOUT_S = 240.0       # writing a full ~200-line model.py needs more than the 90 s chat timeout
WIN_DELTA = 0.01                 # default nanoGPT val_loss improvement threshold for WIN vs TIE vs LOSS

# Dedicated lazy chat model with a 240 s silence timeout for full-file model.py generation & repair
LAB_CODER_LLM = LazyChatModel(lambda: MAIN_MODEL, timeout=CODE_LLM_TIMEOUT_S)

_lock = threading.RLock()
_conn: sqlite3.Connection | None = None


class LabCancelled(Exception):
    """Raised when a running Nightly Lab session is cancelled."""


class LabBudgetExceeded(RuntimeError):
    """Raised when LLM-call or wall-clock budget is exhausted."""


class LabRefused(ValueError):
    """Raised when an explicit paper fails target applicability checks (not a runtime failure)."""


class ShortlistPick(BaseModel):
    arxiv_id: str = Field(description="arXiv ID exactly as given in <papers>, e.g. 2501.12345")
    slug: str = Field(description="short kebab-case slug, 2-4 words, e.g. gated-value-residual")
    change_summary: str = Field(description="1-2 sentences describing the exact architecture change to implement")
    why_testable: str = Field(description="1 sentence on why it fits the target cleanly")


class Shortlist(BaseModel):
    picks: list[ShortlistPick] = Field(default_factory=list)
    rejection_reason: str = Field(
        default="",
        description="short explanation when no candidates qualify under the target applicability rules",
    )


# ------------------------------------------------------------------ SQLite store & schema migration

def _table_cols(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _migrate_schema(conn: sqlite3.Connection) -> None:
    """Idempotently migrate pre-multi-target `lab.sqlite` schemas to per-target tables."""
    if "target_id" not in _table_cols(conn, "lab_runs"):
        conn.execute(
            f"ALTER TABLE lab_runs ADD COLUMN target_id TEXT NOT NULL DEFAULT '{DEFAULT_TARGET_ID}'"
        )

    exp_cols = _table_cols(conn, "lab_experiments")
    if "target_id" not in exp_cols:
        conn.execute(
            f"ALTER TABLE lab_experiments ADD COLUMN target_id TEXT NOT NULL DEFAULT '{DEFAULT_TARGET_ID}'"
        )
    added_metric_cols = False
    for col, spec in (
        ("metric_name", "TEXT NOT NULL DEFAULT 'val_loss'"),
        ("metric_direction", "TEXT NOT NULL DEFAULT 'lower'"),
        ("baseline_metric", "REAL"),
        ("variant_metric", "REAL"),
        ("delta_metric", "REAL"),
        ("seeds_used", "INTEGER NOT NULL DEFAULT 1"),
    ):
        if col not in exp_cols:
            conn.execute(f"ALTER TABLE lab_experiments ADD COLUMN {col} {spec}")
            added_metric_cols = True
    if added_metric_cols:
        conn.execute(
            "UPDATE lab_experiments SET "
            "baseline_metric = COALESCE(baseline_metric, baseline_val_loss), "
            "variant_metric = COALESCE(variant_metric, variant_val_loss), "
            "delta_metric = COALESCE(delta_metric, delta_val_loss)"
        )
    for col, spec in (
        ("t_stat", "REAL"),
        ("delta_se", "REAL"),
        ("confirmed", "INTEGER NOT NULL DEFAULT 0"),
    ):
        if col not in exp_cols:
            conn.execute(f"ALTER TABLE lab_experiments ADD COLUMN {col} {spec}")

    if "target_id" not in _table_cols(conn, "lab_baselines"):
        conn.execute(
            f"ALTER TABLE lab_baselines ADD COLUMN target_id TEXT NOT NULL DEFAULT '{DEFAULT_TARGET_ID}'"
        )

    # Migrate lab_seen_papers from PRIMARY KEY (arxiv_id) -> PRIMARY KEY (target_id, arxiv_id)
    if "target_id" not in _table_cols(conn, "lab_seen_papers"):
        conn.executescript(f"""
            CREATE TABLE lab_seen_papers_new (
                target_id TEXT NOT NULL DEFAULT '{DEFAULT_TARGET_ID}',
                arxiv_id TEXT NOT NULL,
                title TEXT DEFAULT '',
                decision TEXT NOT NULL,
                first_seen_at REAL NOT NULL,
                PRIMARY KEY (target_id, arxiv_id)
            );
            INSERT INTO lab_seen_papers_new (target_id, arxiv_id, title, decision, first_seen_at)
            SELECT '{DEFAULT_TARGET_ID}', arxiv_id, title, decision, first_seen_at FROM lab_seen_papers;
            DROP TABLE lab_seen_papers;
            ALTER TABLE lab_seen_papers_new RENAME TO lab_seen_papers;
        """)

    # One-time idempotent migration: convert historical applicability refusals from 'failed' to 'refused'
    conn.execute(
        "UPDATE lab_runs "
        "SET status = 'refused', error = substr(error, ?) "
        "WHERE status = 'failed' AND error LIKE 'ValueError: Refused arXiv:%'",
        (len("ValueError: ") + 1,),
    )

    conn.execute("CREATE INDEX IF NOT EXISTS lab_exp_target ON lab_experiments (target_id, created_at DESC)")
    conn.execute("CREATE INDEX IF NOT EXISTS lab_runs_target ON lab_runs (target_id, created_at DESC)")
    conn.commit()


def connect(path: Path | None = None) -> sqlite3.Connection:
    global _conn
    with _lock:
        if path is not None or _conn is None:
            if path is None:
                private_dir(LAB_DB.parent)
            conn = concurrent_pragmas(
                sqlite3.connect(str(path or LAB_DB), check_same_thread=False, timeout=SQLITE_TIMEOUT_S)
            )
            conn.executescript(f"""
                CREATE TABLE IF NOT EXISTS lab_runs (
                    id TEXT PRIMARY KEY,
                    target_id TEXT NOT NULL DEFAULT '{DEFAULT_TARGET_ID}',
                    status TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    steps_json TEXT NOT NULL,
                    papers_tested INTEGER DEFAULT 0,
                    wins INTEGER DEFAULT 0,
                    report_path TEXT DEFAULT '',
                    report_md TEXT DEFAULT '',
                    thread_id TEXT DEFAULT '',
                    error TEXT DEFAULT '',
                    pid INTEGER,
                    cancel_requested INTEGER DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS lab_experiments (
                    id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    target_id TEXT NOT NULL DEFAULT '{DEFAULT_TARGET_ID}',
                    arxiv_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    url TEXT NOT NULL,
                    slug TEXT NOT NULL,
                    branch TEXT NOT NULL,
                    status TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    change_summary TEXT DEFAULT '',
                    baseline_val_loss REAL,
                    variant_val_loss REAL,
                    delta_val_loss REAL,
                    baseline_bpb REAL,
                    variant_bpb REAL,
                    baseline_tok_s REAL,
                    variant_tok_s REAL,
                    baseline_params INTEGER,
                    variant_params INTEGER,
                    wall_s REAL,
                    repairs_used INTEGER DEFAULT 0,
                    diff_text TEXT DEFAULT '',
                    metrics_json TEXT DEFAULT '{{}}',
                    error TEXT DEFAULT '',
                    created_at REAL NOT NULL,
                    metric_name TEXT NOT NULL DEFAULT 'val_loss',
                    metric_direction TEXT NOT NULL DEFAULT 'lower',
                    baseline_metric REAL,
                    variant_metric REAL,
                    delta_metric REAL,
                    seeds_used INTEGER NOT NULL DEFAULT 1,
                    t_stat REAL,
                    delta_se REAL,
                    confirmed INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS lab_baselines (
                    fingerprint TEXT PRIMARY KEY,
                    target_id TEXT NOT NULL DEFAULT '{DEFAULT_TARGET_ID}',
                    metrics_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS lab_seen_papers (
                    target_id TEXT NOT NULL DEFAULT '{DEFAULT_TARGET_ID}',
                    arxiv_id TEXT NOT NULL,
                    title TEXT DEFAULT '',
                    decision TEXT NOT NULL,
                    first_seen_at REAL NOT NULL,
                    PRIMARY KEY (target_id, arxiv_id)
                );
                CREATE INDEX IF NOT EXISTS lab_exp_created ON lab_experiments (created_at DESC);
                CREATE INDEX IF NOT EXISTS lab_runs_created ON lab_runs (created_at DESC);
            """)
            _migrate_schema(conn)
            if path is not None:
                return conn
            _conn = conn
        return _conn


def _row_to_run(cols: list[str], row) -> dict:
    raw = dict(zip(cols, row, strict=True))
    cfg = json.loads(raw["config_json"] or "{}")
    tid = raw.get("target_id") or cfg.get("target_id") or DEFAULT_TARGET_ID
    return {
        "id": raw["id"],
        "target_id": tid,
        "status": raw["status"],
        "config": cfg,
        "steps": json.loads(raw["steps_json"] or "[]"),
        "papers_tested": raw["papers_tested"] or 0,
        "wins": raw["wins"] or 0,
        "report_path": raw["report_path"] or "",
        "report_md": raw["report_md"] or "",
        "thread_id": raw["thread_id"] or "",
        "error": raw["error"] or "",
        "pid": raw["pid"],
        "cancel_requested": bool(raw["cancel_requested"]),
        "created_at": raw["created_at"],
        "updated_at": raw["updated_at"],
    }


def _row_to_exp(cols: list[str], row) -> dict:
    raw = dict(zip(cols, row, strict=True))
    raw["metrics"] = json.loads(raw.pop("metrics_json") or "{}")
    raw["target_id"] = raw.get("target_id") or DEFAULT_TARGET_ID
    raw["metric_name"] = raw.get("metric_name") or "val_loss"
    raw["metric_direction"] = raw.get("metric_direction") or "lower"
    if raw.get("baseline_metric") is None:
        raw["baseline_metric"] = raw.get("baseline_val_loss")
    if raw.get("variant_metric") is None:
        raw["variant_metric"] = raw.get("variant_val_loss")
    if raw.get("delta_metric") is None:
        raw["delta_metric"] = raw.get("delta_val_loss")
    raw["seeds_used"] = raw.get("seeds_used") or 1
    raw["confirmed"] = bool(raw.get("confirmed"))
    return raw


def list_runs(conn: sqlite3.Connection, limit: int = 20, target_id: str | None = None) -> list[dict]:
    with _lock:
        if target_id:
            cur = conn.execute(
                "SELECT * FROM lab_runs WHERE target_id = ? ORDER BY created_at DESC LIMIT ?", (target_id, limit)
            )
        else:
            cur = conn.execute("SELECT * FROM lab_runs ORDER BY created_at DESC LIMIT ?", (limit,))
        cols = [d[0] for d in cur.description]
        return [_row_to_run(cols, r) for r in cur.fetchall()]


def get_run(conn: sqlite3.Connection, run_id: str) -> dict | None:
    with _lock:
        cur = conn.execute("SELECT * FROM lab_runs WHERE id = ?", (run_id,))
        row = cur.fetchone()
        if not row:
            return None
        return _row_to_run([d[0] for d in cur.description], row)


def list_experiments(
    conn: sqlite3.Connection,
    limit: int = 50,
    run_id: str | None = None,
    target_id: str | None = None,
) -> list[dict]:
    with _lock:
        if run_id:
            cur = conn.execute(
                "SELECT * FROM lab_experiments WHERE run_id = ? ORDER BY created_at DESC LIMIT ?",
                (run_id, limit),
            )
        elif target_id:
            cur = conn.execute(
                "SELECT * FROM lab_experiments WHERE target_id = ? ORDER BY created_at DESC LIMIT ?",
                (target_id, limit),
            )
        else:
            cur = conn.execute(
                "SELECT * FROM lab_experiments ORDER BY created_at DESC LIMIT ?", (limit,)
            )
        cols = [d[0] for d in cur.description]
        return [_row_to_exp(cols, r) for r in cur.fetchall()]


def seen_arxiv_ids(conn: sqlite3.Connection, target_id: str = DEFAULT_TARGET_ID) -> set[str]:
    with _lock:
        rows = conn.execute(
            "SELECT arxiv_id FROM lab_seen_papers WHERE target_id = ?", (target_id,)
        ).fetchall()
    return {r[0] for r in rows}


def mark_paper_seen(
    conn: sqlite3.Connection,
    arxiv_id: str,
    title: str,
    decision: str,
    target_id: str = DEFAULT_TARGET_ID,
) -> None:
    with _lock:
        conn.execute(
            "INSERT INTO lab_seen_papers (target_id, arxiv_id, title, decision, first_seen_at) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(target_id, arxiv_id) DO UPDATE SET decision = excluded.decision, "
            "title = COALESCE(NULLIF(excluded.title, ''), title)",
            (target_id, arxiv_id, title[:240], decision, time.time()),
        )
        conn.commit()


def create_run(conn: sqlite3.Connection, cfg: dict, target_id: str | None = None) -> dict:
    run_id = uuid.uuid4().hex[:10]
    now = time.time()
    cfg_copy = dict(cfg or {})
    tid = target_id or cfg_copy.get("target_id") or DEFAULT_TARGET_ID
    cfg_copy["target_id"] = tid
    with _lock:
        conn.execute(
            "INSERT INTO lab_runs (id, target_id, status, config_json, steps_json, created_at, updated_at) "
            "VALUES (?, ?, 'queued', ?, '[]', ?, ?)",
            (run_id, tid, json.dumps(cfg_copy), now, now),
        )
        conn.commit()
    return get_run(conn, run_id)


def append_step(conn: sqlite3.Connection, run_id: str, label: str, status: str = "ok", detail: str = "") -> None:
    now = time.time()
    with _lock:
        row = conn.execute("SELECT steps_json FROM lab_runs WHERE id = ?", (run_id,)).fetchone()
        if not row:
            return
        steps = json.loads(row[0] or "[]")
        steps.append({"step": label, "status": status, "detail": detail[:240], "ts": now})
        conn.execute(
            "UPDATE lab_runs SET steps_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(steps, ensure_ascii=False), now, run_id),
        )
        conn.commit()


def request_cancel(conn: sqlite3.Connection, run_id: str) -> bool:
    now = time.time()
    with _lock:
        cur = conn.execute(
            "UPDATE lab_runs SET cancel_requested = 1, "
            "status = CASE WHEN status = 'queued' THEN 'cancelled' ELSE status END, "
            "updated_at = ? WHERE id = ? AND status IN ('queued', 'running')",
            (now, run_id),
        )
        conn.commit()
        return cur.rowcount > 0


def is_cancelled(conn: sqlite3.Connection, run_id: str) -> bool:
    with _lock:
        row = conn.execute("SELECT cancel_requested FROM lab_runs WHERE id = ?", (run_id,)).fetchone()
    return bool(row and row[0])


def delete_run(conn: sqlite3.Connection, run_id: str) -> bool:
    with _lock:
        conn.execute("DELETE FROM lab_experiments WHERE run_id = ?", (run_id,))
        cur = conn.execute("DELETE FROM lab_runs WHERE id = ?", (run_id,))
        conn.commit()
        return cur.rowcount > 0


def clear_target_state(conn: sqlite3.Connection, target_id: str) -> None:
    """Clear cached baselines and seen-paper history for `target_id` (e.g. when overwriting a custom target)."""
    with _lock:
        conn.execute("DELETE FROM lab_baselines WHERE target_id = ?", (target_id,))
        conn.execute("DELETE FROM lab_seen_papers WHERE target_id = ?", (target_id,))
        conn.commit()


def run_thread_map(conn: sqlite3.Connection, run_ids: set[str] | list[str]) -> dict[str, str]:
    """Thread-safe lookup of `run_id -> thread_id` under `_lock` for leaderboard links."""
    ids = [rid for rid in run_ids if rid]
    if not ids:
        return {}
    q_marks = ",".join("?" for _ in ids)
    with _lock:
        rows = conn.execute(
            f"SELECT id, thread_id FROM lab_runs WHERE id IN ({q_marks})", tuple(ids)
        ).fetchall()
    return {rid: tid for rid, tid in rows if tid}


def resolve_table_click_exp_id(
    sel_rows: tuple[int, ...],
    last_sel_rows: tuple[int, ...] | None,
    prev_rendered_ids: list[str] | None,
    current_ids: list[str],
) -> tuple[tuple[int, ...], str | None]:
    """Map a Streamlit dataframe row-selection event to the experiment ID that was actually rendered at that row,
    preventing newly inserted top rows from shifting a user's click onto the wrong paper."""
    if sel_rows == last_sel_rows or not sel_rows:
        return sel_rows, None
    idx = sel_rows[0]
    id_map = prev_rendered_ids if prev_rendered_ids is not None else current_ids
    if 0 <= idx < len(id_map):
        return sel_rows, id_map[idx]
    return sel_rows, None


def latest_baseline(conn: sqlite3.Connection, target_id: str = DEFAULT_TARGET_ID) -> dict | None:
    with _lock:
        row = conn.execute(
            "SELECT metrics_json FROM lab_baselines WHERE target_id = ? ORDER BY created_at DESC LIMIT 1",
            (target_id,),
        ).fetchone()
    return json.loads(row[0]) if row else None


def _is_lab_worker(pid: int | None, run_id: str) -> bool:
    if not jobs._pid_alive(pid):
        return False
    if pid == os.getpid():
        return True
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return True
    if b"ml_researcher.lab" not in cmdline:
        return False
    argv = [a for a in cmdline.split(b"\x00") if a]
    # Matches detached UI workers (`ml_researcher.lab worker <run_id>`) and CLI runs (`ml_researcher.lab run ...`)
    return run_id.encode() in argv or b"run" in argv


def _stop_lab_worker(pid: int, run_id: str) -> None:
    if not pid or pid == os.getpid() or not _is_lab_worker(pid, run_id):
        return
    with contextlib.suppress(OSError):
        if hasattr(os, "killpg"):
            os.killpg(pid, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)


def reap_stale_runs(conn: sqlite3.Connection, stale_queued_s: float = 120.0) -> int:
    """Settle Nightly Lab runs whose worker died, exceeded wall-clock limit, or ignored cancel."""
    now, reaped = time.time(), 0
    with _lock:
        rows = conn.execute(
            "SELECT id, status, pid, created_at, updated_at, cancel_requested "
            "FROM lab_runs WHERE status IN ('running', 'queued')"
        ).fetchall()
        for rid, status, pid, created_at, updated_at, cancel_req in rows:
            new_status, err = None, ""
            if status == "running":
                if not _is_lab_worker(pid, rid):
                    new_status = "cancelled" if cancel_req else "failed"
                    err = "" if cancel_req else "Lab worker process stopped unexpectedly."
                elif cancel_req and (now - (updated_at or created_at)) > 30.0:
                    _stop_lab_worker(pid, rid)
                    new_status = "cancelled"
                elif (now - created_at) > (MAX_NIGHTLY_WALL_S + 300.0):
                    _stop_lab_worker(pid, rid)
                    new_status = "failed"
                    err = f"Lab run exceeded wall-clock limit ({int(MAX_NIGHTLY_WALL_S)} s) and was stopped."
            elif status == "queued" and (now - created_at) > stale_queued_s:
                new_status = "failed"
                err = "Lab worker never started."
            if new_status:
                conn.execute(
                    "UPDATE lab_runs SET status = ?, error = ?, updated_at = ? "
                    "WHERE id = ? AND status IN ('running', 'queued')",
                    (new_status, err, now, rid),
                )
                reaped += 1
        if reaped:
            conn.commit()
    return reaped


def spawn_run_worker(run_id: str, db_path: Path | None = None) -> int:
    cmd = [sys.executable, "-m", "ml_researcher.lab", "worker", run_id]
    if db_path is not None:
        cmd += ["--db", str(db_path)]
    proc = subprocess.Popen(
        cmd,
        cwd=str(Path(__file__).resolve().parent.parent),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return proc.pid


# ------------------------------------------------------------------ Baseline git repo & branches

def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Residual Lab",
        "GIT_AUTHOR_EMAIL": "lab@localhost",
        "GIT_COMMITTER_NAME": "Residual Lab",
        "GIT_COMMITTER_EMAIL": "lab@localhost",
    }
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        env=env,
        check=check,
    )


def _current_git_branch(repo: Path) -> str:
    res = _git(repo, "rev-parse", "--abbrev-ref", "HEAD", check=False)
    return res.stdout.strip() if res.returncode == 0 else ""


def _git_show_bytes(repo: Path, rev_path: str) -> bytes | None:
    res = subprocess.run(
        ["git", "-C", str(repo), "show", rev_path],
        capture_output=True,
        check=False,
    )
    return res.stdout if res.returncode == 0 else None


def _read_baseline_model_bytes(repo: Path) -> bytes:
    """Read baseline `model.py` from `main` even if the user left an `exp/...` branch checked out."""
    if (repo / ".git").exists() and _current_git_branch(repo) != "main":
        blob = _git_show_bytes(repo, "main:model.py")
        if blob is not None:
            return blob
    return (repo / "model.py").read_bytes()


def _sync_baseline_tree(tree_dir: Path, tgt: lab_targets.LabTarget, src_data: Path | None) -> list[str]:
    """Copy changed baseline files into `tree_dir` (which MUST be checked out on `main`) and return changed relpaths."""
    changed: list[str] = []
    for src_p, rel_name in (
        (tgt.model_path, "model.py"),
        (tgt.harness_path, "train.py"),
        (tgt.target_dir / "lab_target.toml", "lab_target.toml"),
    ):
        dst_p = tree_dir / rel_name
        src_bytes = src_p.read_bytes()
        if not dst_p.is_file() or dst_p.read_bytes() != src_bytes:
            dst_p.write_bytes(src_bytes)
            changed.append(rel_name)
    if src_data is not None:
        (tree_dir / "data").mkdir(exist_ok=True)
        dst_data = tree_dir / "data" / tgt.data_mount_name
        if src_data.resolve() != dst_data.resolve() and (
            not dst_data.is_file() or lab_sandbox.sha256_file(src_data) != lab_sandbox.sha256_file(dst_data)
        ):
            shutil.copyfile(src_data, dst_data)
            changed.append(f"data/{tgt.data_mount_name}")
    return changed


def ensure_lab_repo(
    repo_dir: Path | None = None,
    data_source: Path | None = None,
    target: lab_targets.LabTarget | None = None,
) -> Path:
    """Create or sync the isolated baseline git repo on branch `main` for `target` without ever clobbering a
    checked-out experiment branch (`exp/...`)."""
    tgt = target or lab_targets.load_target()
    repo = (repo_dir or tgt.default_repo_dir).resolve()
    private_dir(repo.parent)
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "data").mkdir(exist_ok=True)

    copy_data_into_repo = not tgt.data_mount_name.endswith((".tar.gz", ".tgz", ".zip"))

    if not (repo / ".git").exists():
        _git(repo, "init", "-b", "main")
        shutil.copyfile(tgt.model_path, repo / "model.py")
        shutil.copyfile(tgt.harness_path, repo / "train.py")
        shutil.copyfile(tgt.target_dir / "lab_target.toml", repo / "lab_target.toml")
        to_add = ["model.py", "train.py", "lab_target.toml", "README.md"]
        if copy_data_into_repo:
            src_data = tgt.resolve_data_path(explicit=data_source, repo_dir=repo)
            dest_data = repo / "data" / tgt.data_mount_name
            if src_data.resolve() != dest_data.resolve():
                shutil.copyfile(src_data, dest_data)
            to_add.append(f"data/{tgt.data_mount_name}")
        (repo / "README.md").write_text(
            f"# Nightly Architecture Lab Baseline — {tgt.name} (`{tgt.id}`)\n\n"
            f"{tgt.description}\n\n"
            "Nightly experiments branch off `main` as `exp/YYYYMMDD-<arxiv_id>-<slug>` and modify ONLY `model.py`.\n",
            encoding="utf-8",
        )
        _git(repo, "add", *to_add)
        _git(repo, "commit", "-m", f"Initialize {tgt.id} baseline")
        return repo

    src_data: Path | None = None
    if copy_data_into_repo:
        dst_data = repo / "data" / tgt.data_mount_name
        try:
            src_data = tgt.resolve_data_path(explicit=data_source, repo_dir=None)
        except FileNotFoundError:
            if dst_data.is_file():
                src_data = dst_data
            else:
                raise

    branch = _current_git_branch(repo)
    if branch == "main":
        changed = _sync_baseline_tree(repo, tgt, src_data)
        if changed:
            _git(repo, "add", *changed)
            if _git(repo, "diff", "--cached", "--quiet", check=False).returncode != 0:
                _git(repo, "commit", "-m", f"Sync {tgt.id} baseline from target manifest")
    else:
        # User checked out an experiment branch (or detached HEAD): check whether `main` needs syncing first,
        # and if so sync via an isolated temporary worktree on `main` so the user's checked-out branch is untouched.
        needs_sync = any(
            _git_show_bytes(repo, f"main:{rel}") != src_p.read_bytes()
            for src_p, rel in (
                (tgt.model_path, "model.py"),
                (tgt.harness_path, "train.py"),
                (tgt.target_dir / "lab_target.toml", "lab_target.toml"),
            )
        )
        if not needs_sync and src_data is not None:
            main_data_blob = _git_show_bytes(repo, f"main:data/{tgt.data_mount_name}")
            if main_data_blob is None or lab_sandbox.sha256_bytes(main_data_blob) != lab_sandbox.sha256_file(src_data):
                needs_sync = True
        if needs_sync:
            with tempfile.TemporaryDirectory(prefix="mlr-lab-sync-") as wt_tmp:
                wt_path = Path(wt_tmp) / "main_wt"
                try:
                    _git(repo, "worktree", "add", str(wt_path), "main")
                    changed = _sync_baseline_tree(wt_path, tgt, src_data)
                    if changed:
                        _git(wt_path, "add", *changed)
                        if _git(wt_path, "diff", "--cached", "--quiet", check=False).returncode != 0:
                            _git(wt_path, "commit", "-m", f"Sync {tgt.id} baseline from target manifest")
                finally:
                    _git(repo, "worktree", "remove", "--force", str(wt_path), check=False)
                    _git(repo, "worktree", "prune", check=False)
        if src_data is not None and not (repo / "data" / tgt.data_mount_name).is_file():
            shutil.copyfile(src_data, repo / "data" / tgt.data_mount_name)
    return repo


def _safe_slug(text: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "-", (text or "variant").lower()).strip("-")
    return clean[:32] or "variant"


def commit_experiment_branch(
    repo_dir: Path,
    branch_name: str,
    model_source: str,
    metadata: dict,
    diff_text: str,
) -> str:
    """Commit variant `model.py`, `experiment.json`, and `patch.diff` onto `branch_name` via an isolated git worktree
    so `main` is never modified or left dirty."""
    repo = repo_dir.resolve()
    existing = _git(repo, "branch", "--list", branch_name, check=False).stdout.strip()
    if existing:
        branch_name = f"{branch_name}-{uuid.uuid4().hex[:4]}"

    with tempfile.TemporaryDirectory(prefix="mlr-lab-wt-") as wt_tmp:
        wt_path = Path(wt_tmp) / "wt"
        try:
            _git(repo, "worktree", "add", "-b", branch_name, str(wt_path), "main")
            (wt_path / "model.py").write_text(model_source, encoding="utf-8")
            (wt_path / "experiment.json").write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            (wt_path / "patch.diff").write_text(diff_text, encoding="utf-8")
            _git(wt_path, "add", "model.py", "experiment.json", "patch.diff")
            verdict = metadata.get("verdict", "TESTED")
            aid = metadata.get("arxiv_id", "")
            _git(wt_path, "commit", "-m", f"[{verdict}] arXiv:{aid} {metadata.get('slug', '')}".strip())
        finally:
            _git(repo, "worktree", "remove", "--force", str(wt_path), check=False)
            _git(repo, "worktree", "prune", check=False)
    return branch_name


# ------------------------------------------------------------------ Anti-loop context & LLM wrappers

class LabBudget:
    """Enforces cooperative cancel + hard LLM call & wall-clock caps across a nightly lab session."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        run_id: str,
        max_llm_calls: int = MAX_NIGHTLY_LLM_CALLS,
        max_wall_s: float = MAX_NIGHTLY_WALL_S,
    ):
        self.conn = conn
        self.run_id = run_id
        self.max_llm_calls = max_llm_calls
        self.max_wall_s = max_wall_s
        self.llm_calls = 0
        self.started_at = time.monotonic()

    def check(self) -> None:
        if is_cancelled(self.conn, self.run_id):
            raise LabCancelled("Cancelled by user.")
        if (time.monotonic() - self.started_at) > self.max_wall_s:
            raise LabBudgetExceeded(f"Nightly lab exceeded wall-clock limit ({int(self.max_wall_s)} s).")

    def consume_llm(self) -> None:
        self.check()
        self.llm_calls += 1
        if self.llm_calls > self.max_llm_calls:
            raise LabBudgetExceeded(f"Nightly lab exceeded LLM call budget ({self.max_llm_calls}).")

    def step(self, label: str, status: str = "ok", detail: str = "") -> None:
        append_step(self.conn, self.run_id, label, status=status, detail=detail)


NETWORK_RETRY_WAITS_S = (30.0, 90.0)
NETWORK_RETRY_SLICE_S = 2.0

_TRANSIENT_NETWORK_TYPES = (
    google_auth_exc.TransportError,
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadTimeout,
    httpx.RemoteProtocolError,
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
)

_NON_TRANSIENT_TYPES = (
    google_auth_exc.RefreshError,
    LabRefused,
    LabBudgetExceeded,
    LabCancelled,
    ValueError,
    TypeError,
    json.JSONDecodeError,
    ValidationError,
)

_TRANSIENT_ERRNOS = frozenset({
    errno.ENETUNREACH,
    errno.EHOSTUNREACH,
    errno.ECONNRESET,
    errno.ECONNREFUSED,
    errno.ETIMEDOUT,
})


def _http_status_code(exc: BaseException) -> int | None:
    for attr in ("status_code", "code", "status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        val = getattr(resp, "status_code", None)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    return None


def _classify_single_error(exc: BaseException) -> str:
    if isinstance(exc, _NON_TRANSIENT_TYPES):
        return "non_transient"
    code = _http_status_code(exc)
    if code is not None and 400 <= code < 500 and code != 429:
        return "non_transient"
    if isinstance(exc, _TRANSIENT_NETWORK_TYPES):
        return "transient"
    if isinstance(exc, OSError) and getattr(exc, "errno", None) in _TRANSIENT_ERRNOS:
        return "transient"
    return "unknown"


def _is_transient_network_error(exc: BaseException) -> bool:
    """Return True if `exc` (or its __cause__/__context__ one level deep) is a retryable network drop."""
    first = _classify_single_error(exc)
    if first == "non_transient":
        return False
    if first == "transient":
        return True
    for inner in (getattr(exc, "__cause__", None), getattr(exc, "__context__", None)):
        if inner is None or inner is exc:
            continue
        cls = _classify_single_error(inner)
        if cls == "non_transient":
            return False
        if cls == "transient":
            return True
    return False


def _short_err_msg(exc: BaseException, limit: int = 160) -> str:
    first_line = str(exc).splitlines()[0] if str(exc) else ""
    return " ".join(first_line.split())[:limit]


def _sleep_with_cancel(budget: LabBudget, total_s: float, slice_s: float = NETWORK_RETRY_SLICE_S) -> None:
    """Sleep `total_s` seconds in short slices (<=2 s), checking cooperative cancel and wall-clock limits."""
    remaining = max(0.0, float(total_s))
    step = max(0.1, min(float(slice_s), NETWORK_RETRY_SLICE_S))
    while remaining > 0:
        budget.check()
        chunk = min(step, remaining)
        time.sleep(chunk)
        remaining -= chunk
    budget.check()


def _network_retry(budget: LabBudget, step: str, call):
    """Lab-only retry around transient network/transport errors (max 2 retries: 30 s, then 90 s)."""
    for attempt in range(len(NETWORK_RETRY_WAITS_S) + 1):
        try:
            return call()
        except Exception as e:
            if attempt >= len(NETWORK_RETRY_WAITS_S) or not _is_transient_network_error(e):
                raise
            wait_s = NETWORK_RETRY_WAITS_S[attempt]
            budget.check()
            if budget.llm_calls >= budget.max_llm_calls:
                budget.consume_llm()
            err_type = type(e).__name__
            log.warning(
                "lab %s transient network error (%s): %s; retrying in %ds",
                step, err_type, _short_err_msg(e), int(wait_s),
            )
            budget.step(f"Network error ({err_type}); retrying in {int(wait_s)}s", status="error")
            _sleep_with_cancel(budget, wait_s)
            budget.consume_llm()


def _llm_invoke(budget: LabBudget, runnable, messages: list):
    budget.consume_llm()

    def call():
        budget.check()
        return runnable.invoke(messages)

    return g._busy_retry("lab", lambda: _network_retry(budget, "invoke", call))


def _chunk_text(chunk) -> str:
    """Extract only plain text from a streaming LangChain chunk (ignoring empty Gemini thought-signature blocks)."""
    t = getattr(chunk, "text", None)
    if isinstance(t, str):
        return t
    if callable(t):
        val = t()
        if isinstance(val, str):
            return val
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b.get("text", "") for b in content
            if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
        )
    return ""


def _llm_stream_text(budget: LabBudget, runnable, messages: list) -> str:
    """Stream text chunks from `runnable` so long code/report generations never hit non-streaming ReadTimeout
    and respect cancel immediately between chunks."""
    budget.consume_llm()

    def call() -> str:
        parts: list[str] = []
        for chunk in runnable.stream(messages):
            budget.check()
            piece = _chunk_text(chunk)
            if piece:
                parts.append(piece)
        return "".join(parts)

    return g._busy_retry("lab", lambda: _network_retry(budget, "stream", call))


# ------------------------------------------------------------------ Multi-seed training & baseline cache

def _aggregate_seed_runs(seed_results: list[dict], target: lab_targets.LabTarget) -> dict:
    """Aggregate one or more per-seed sandbox metric dicts into a single summary dict (mean across seeds)."""
    if len(seed_results) == 1:
        m = dict(seed_results[0])
        val = m.get(target.metric_key)
        m["seeds_used"] = 1
        m["seed_values"] = [val] if val is not None else []
        m["metric_std"] = 0.0
        return m

    first = seed_results[0]
    vals = [r[target.metric_key] for r in seed_results if r.get(target.metric_key) is not None]
    mean_val = round(sum(vals) / len(vals), 5) if vals else None
    std_val = (
        round(math.sqrt(sum((v - mean_val) ** 2 for v in vals) / len(vals)), 5)
        if vals and mean_val is not None
        else None
    )

    agg: dict = {
        "ok": all(bool(r.get("ok")) for r in seed_results),
        "status": "ok" if all(r.get("ok") for r in seed_results) else "diverged",
        "n_params": first.get("n_params"),
        "steps": first.get("steps"),
        "target_steps": first.get("target_steps"),
        "seeds_used": len(seed_results),
        "seed_values": vals,
        "metric_std": std_val,
        "wall_s": round(sum(float(r.get("wall_s") or 0.0) for r in seed_results), 2),
        "peak_rss_mb": max((float(r.get("peak_rss_mb") or 0.0) for r in seed_results), default=0.0),
    }
    if mean_val is not None:
        agg[target.metric_key] = mean_val

    for k in ("final_val_loss", "best_val_loss", "final_val_acc", "best_val_acc", "final_bpb",
              "final_train_loss", "tokens_per_sec", "samples_per_sec"):
        nums = [float(r[k]) for r in seed_results if isinstance(r.get(k), (int, float))]
        if nums:
            agg[k] = round(sum(nums) / len(nums), 5 if "loss" in k or "bpb" in k or "acc" in k else 1)

    # Average curve points by step across seeds
    by_step: dict[int, list[dict]] = {}
    for r in seed_results:
        for pt in r.get("curve") or []:
            by_step.setdefault(int(pt["step"]), []).append(pt)
    avg_curve: list[dict] = []
    for step in sorted(by_step):
        pts = by_step[step]
        row: dict = {"step": step}
        for ck in ("train_loss", "val_loss", "val_acc", "elapsed_s"):
            nums = [float(p[ck]) for p in pts if isinstance(p.get(ck), (int, float))]
            if nums:
                row[ck] = round(sum(nums) / len(nums), 5 if ck != "elapsed_s" else 2)
        avg_curve.append(row)
    agg["curve"] = avg_curve
    return agg


def _train_multi_seed(
    model_src: str,
    data_path: Path,
    target: lab_targets.LabTarget,
    steps: int,
    eval_interval: int,
    batch_size: int,
    block_size: int | None,
    base_seed: int,
    seeds: int,
    budget: LabBudget | None = None,
    verify_data_hash: bool = True,
) -> tuple[bool, dict, str]:
    """Run `seeds` deterministic sandboxed training runs and aggregate their metrics."""
    per_seed: list[dict] = []
    for i in range(max(1, seeds)):
        if budget:
            budget.check()
        cur_seed = base_seed + i
        res = lab_sandbox.run_in_sandbox(
            model_src,
            data_path,
            mode="train",
            steps=steps,
            eval_interval=eval_interval,
            batch_size=batch_size,
            block_size=block_size,
            seed=cur_seed,
            timeout_s=TRAIN_TIMEOUT_S,
            target=target,
            verify_data_hash=verify_data_hash,
        )
        if not res.ok:
            err = str(res.metrics.get("error") or res.stderr[:300] or f"seed {cur_seed} failed")
            return False, res.metrics, f"Seed {cur_seed} failed: {err}" if seeds > 1 else err
        per_seed.append(res.metrics)
    return True, _aggregate_seed_runs(per_seed, target), ""


def _baseline_fingerprint(
    repo_dir: Path,
    target: lab_targets.LabTarget,
    data_path: Path,
    steps: int,
    batch_size: int,
    block_size: int | None,
    seed: int,
    seeds: int,
) -> str:
    data_hash = lab_sandbox.sha256_file(data_path)
    eff_hargs = dict(target.harness_args)
    if block_size is not None and "block_size" in eff_hargs:
        eff_hargs["block_size"] = block_size
    hargs_json = json.dumps(eff_hargs, sort_keys=True)
    h = lab_sandbox.sha256_bytes(
        target.id.encode()
        + b"|"
        + _read_baseline_model_bytes(repo_dir)
        + target.harness_path.read_bytes()
        + f"|{data_hash}|{steps}|{batch_size}|{block_size}|{seed}|{seeds}|{hargs_json}".encode()
    )
    return h[:24]


def get_or_run_baseline(
    conn: sqlite3.Connection,
    repo_dir: Path,
    steps: int | None = None,
    eval_interval: int | None = None,
    batch_size: int | None = None,
    block_size: int | None = None,
    seed: int = DEFAULT_SEED,
    seeds: int | None = None,
    force: bool = False,
    budget: LabBudget | None = None,
    target: lab_targets.LabTarget | None = None,
    data_path: Path | None = None,
    verify_data_hash: bool = True,
) -> dict:
    """Return cached baseline metrics for the exact (target, model, harness, data, budget, seeds), or train once."""
    tgt = target or lab_targets.load_target()
    eff_steps = steps if steps is not None else tgt.default_steps
    eff_eval = eval_interval if eval_interval is not None else tgt.default_eval_interval
    eff_batch = batch_size if batch_size is not None else tgt.default_batch_size
    eff_seeds = seeds if seeds is not None else tgt.seeds
    eff_data = data_path or tgt.resolve_data_path(repo_dir=repo_dir)

    fp = _baseline_fingerprint(repo_dir, tgt, eff_data, eff_steps, eff_batch, block_size, seed, eff_seeds)
    if not force:
        with _lock:
            row = conn.execute(
                "SELECT metrics_json FROM lab_baselines WHERE fingerprint = ? AND target_id = ?",
                (fp, tgt.id),
            ).fetchone()
        if row:
            return json.loads(row[0])

    if budget:
        budget.check()
        seed_note = f", {eff_seeds} seeds" if eff_seeds > 1 else ""
        budget.step(f"Training {tgt.id} baseline ({eff_steps} steps{seed_note} in bwrap sandbox)")
    model_src = _read_baseline_model_bytes(repo_dir).decode("utf-8")
    ok, metrics, err = _train_multi_seed(
        model_src, eff_data, tgt, eff_steps, eff_eval, eff_batch, block_size, seed, eff_seeds,
        budget=budget, verify_data_hash=verify_data_hash,
    )
    if not ok:
        raise RuntimeError(f"Baseline training failed in sandbox: {err}")
    with _lock:
        conn.execute(
            "INSERT OR REPLACE INTO lab_baselines (fingerprint, target_id, metrics_json, created_at) "
            "VALUES (?, ?, ?, ?)",
            (fp, tgt.id, json.dumps(metrics), time.time()),
        )
        conn.commit()
    return metrics


# ------------------------------------------------------------------ Scouting, pre-filter & classic backlog

ARXIV_RETRY_WAITS_S = (15.0, 45.0, 90.0)  # backoff when export.arxiv.org returns transient HTTP 429 / 503


def _is_transient_arxiv_error(exc: Exception) -> tuple[bool, str]:
    """True only for transient arXiv API failures (HTTP 429/5xx, UnexpectedEmptyPageError, connection/timeout errors).
    Never retries deterministic client errors like HTTP 400/404 even when the request URL contains '503'."""
    if isinstance(exc, arxiv.HTTPError):
        status = getattr(exc, "status", None)
        return status in (429, 500, 502, 503, 504), f"HTTP {status}"
    if isinstance(exc, arxiv.UnexpectedEmptyPageError):
        return True, "empty page"
    if isinstance(exc, (requests.exceptions.RequestException, TimeoutError, ConnectionError, OSError)):
        return True, type(exc).__name__
    return False, type(exc).__name__


def _arxiv_results_with_backoff(search: arxiv.Search, budget: LabBudget | None = None) -> list:
    """Fetch arXiv API results with pacing and backoff on transient HTTP 429/5xx, empty-page, and network errors."""
    client = arxiv.Client(delay_seconds=3.5, num_retries=0)
    for attempt in range(len(ARXIV_RETRY_WAITS_S) + 1):
        if budget:
            budget.check()
        tools._pace("arxiv_api", tools.ARXIV_API_GAP_S)
        try:
            return list(client.results(search))
        except Exception as e:
            is_transient, reason = _is_transient_arxiv_error(e)
            if not is_transient or attempt >= len(ARXIV_RETRY_WAITS_S):
                raise
            wait_s = ARXIV_RETRY_WAITS_S[attempt]
            log.warning("arXiv API transient %s (%s); backing off %.0fs", reason, str(e)[:120], wait_s)
            if budget:
                budget.step(f"arXiv API transient {reason}; retrying in {int(wait_s)}s", status="error")
            time.sleep(wait_s)
    return []


def _fetch_arxiv_paper(aid: str, budget: LabBudget | None = None) -> dict | None:
    results = _arxiv_results_with_backoff(arxiv.Search(id_list=[aid]), budget=budget)
    if not results:
        return None
    p = results[0]
    title = " ".join(p.title.split())
    primary_cat = getattr(p, "primary_category", "") or ""
    cats = [str(c).strip() for c in (getattr(p, "categories", None) or []) if str(c).strip()]
    if primary_cat and primary_cat not in cats:
        cats.insert(0, primary_cat)
    return {
        "arxiv_id": aid,
        "title": title,
        "url": f"https://arxiv.org/abs/{aid}",
        "year": p.published.year if getattr(p, "published", None) else None,
        "primary_category": primary_cat,
        "categories": cats,
        "abstract": p.summary.strip()[:2000],
    }


def _shortlist_candidates(
    candidates: list[dict],
    target: lab_targets.LabTarget,
    budget: LabBudget,
    cap: int,
) -> tuple[list[dict], str]:
    """Run `LAB_SHORTLIST` on pre-filtered candidates and return `(chosen_dicts, rejection_reason)`."""
    by_id = {c["arxiv_id"]: c for c in candidates}
    listing = "\n\n".join(
        f"[{c['arxiv_id']}] ({c.get('primary_category') or 'unknown'}) {c['title']} ({c['url']})\n"
        f"Abstract: {c['abstract']}"
        for c in candidates
    )
    if hits := guards.suspicious(listing):
        log.warning("suspicious phrases in scouted abstracts: %s", hits[:5])

    picked = _llm_invoke(budget, structured(MAIN_LLM, Shortlist), [
        SystemMessage(prompt(
            "LAB_SHORTLIST",
            max_papers=cap,
            target_description=target.description,
            shortlist_rules=target.shortlist_rules,
        )),
        HumanMessage(f"<papers>\n{listing}\n</papers>"),
    ])

    chosen: list[dict] = []
    chosen_ids: set[str] = set()
    for pick in (picked.picks or [])[:cap]:
        parsed = tools._parse_arxiv_id(pick.arxiv_id)
        aid = parsed[1] if parsed else pick.arxiv_id.strip()
        if aid not in by_id or aid in chosen_ids:
            continue
        chosen_ids.add(aid)
        base = by_id[aid]
        chosen.append({
            **base,
            "slug": _safe_slug(pick.slug or base["title"]),
            "change_summary": pick.change_summary.strip(),
            "why_testable": pick.why_testable.strip(),
        })
    reason = (getattr(picked, "rejection_reason", "") or "").strip()
    return chosen, reason


def scout_architecture_papers(
    conn: sqlite3.Connection,
    budget: LabBudget,
    max_papers: int = DEFAULT_MAX_PAPERS,
    explicit_arxiv_id: str = "",
    target: lab_targets.LabTarget | None = None,
    force: bool = False,
) -> list[dict]:
    """Find up to `max_papers` unseen qualifying papers for `target` (or validate a single explicit arXiv ID;
    falls back to at most 1 unseen classic backlog paper when scouting finds no new qualifying paper)."""
    tgt = target or lab_targets.load_target()
    cap = min(max(int(max_papers), 1), MAX_PAPERS_CAP)

    if explicit_arxiv_id.strip():
        parsed = tools._parse_arxiv_id(explicit_arxiv_id.strip())
        if not parsed:
            raise ValueError(f"Invalid arXiv ID '{explicit_arxiv_id}' (arbitrary URLs are blocked).")
        aid = parsed[1]
        budget.step(f"Fetching paper metadata for arXiv:{aid}")
        cand = _fetch_arxiv_paper(aid, budget=budget)
        if not cand:
            raise ValueError(f"arXiv paper '{aid}' not found.")

        if force:
            return [{
                **cand,
                "slug": _safe_slug(" ".join(cand["title"].split()[:4])),
                "change_summary": cand["title"],
                "why_testable": "Explicitly forced by user (--force).",
            }]

        ok_pre, pre_reason = lab_targets.pre_filter_candidate(cand, tgt)
        if not ok_pre:
            raise LabRefused(
                f"Refused arXiv:{aid} for target '{tgt.id}': {pre_reason}. Pass --force to override."
            )
        budget.step(f"Checking applicability of arXiv:{aid} for {tgt.id}")
        chosen, llm_reason = _shortlist_candidates([cand], tgt, budget, cap=1)
        if not chosen:
            why = llm_reason or "shortlist judge determined paper is not a clean model.py architecture change"
            raise LabRefused(
                f"Refused arXiv:{aid} for target '{tgt.id}': {why}. Pass --force to override."
            )
        return chosen

    already_seen = seen_arxiv_ids(conn, tgt.id)
    raw_candidates: dict[str, dict] = {}
    budget.step(f"Scouting recent arXiv papers for {tgt.id}")
    for q in tgt.scout_queries:
        budget.check()
        try:
            search = arxiv.Search(query=q, max_results=10, sort_by=arxiv.SortCriterion.SubmittedDate)
            for r in _arxiv_results_with_backoff(search, budget=budget):
                parsed = tools._parse_arxiv_id(r.entry_id)
                if not parsed:
                    continue
                aid = parsed[1]
                if aid in already_seen or aid in raw_candidates:
                    continue
                primary_cat = getattr(r, "primary_category", "") or ""
                cats = [str(c).strip() for c in (getattr(r, "categories", None) or []) if str(c).strip()]
                if primary_cat and primary_cat not in cats:
                    cats.insert(0, primary_cat)
                raw_candidates[aid] = {
                    "arxiv_id": aid,
                    "title": " ".join(r.title.split()),
                    "url": f"https://arxiv.org/abs/{aid}",
                    "year": r.published.year if getattr(r, "published", None) else None,
                    "primary_category": primary_cat,
                    "categories": cats,
                    "abstract": r.summary.strip()[:1200],
                }
        except Exception as e:
            log.warning("lab scout query failed: %s", e)

    # Hard deterministic pre-filter BEFORE calling the shortlist LLM
    surviving: list[dict] = []
    filtered_count = 0
    for aid, c in raw_candidates.items():
        ok_pre, _reason = lab_targets.pre_filter_candidate(c, tgt)
        if ok_pre:
            surviving.append(c)
        else:
            filtered_count += 1
            mark_paper_seen(conn, aid, c["title"], "filtered", target_id=tgt.id)
    if filtered_count:
        budget.step(f"Hard pre-filter dropped {filtered_count} off-domain candidate(s)")

    chosen: list[dict] = []
    if surviving:
        cand_list = surviving[:18]
        budget.step(f"Shortlisting top {cap} implementable papers from {len(cand_list)} candidates")
        chosen, _ = _shortlist_candidates(cand_list, tgt, budget, cap=cap)
        chosen_ids = {c["arxiv_id"] for c in chosen}
        for c in cand_list:
            if c["arxiv_id"] not in chosen_ids:
                mark_paper_seen(conn, c["arxiv_id"], c["title"], "skipped", target_id=tgt.id)

    if chosen:
        return chosen

    # Classic-paper backlog fallback: at most ONE unseen backlog paper per night, still applicability-checked
    backlog_ids = [aid for aid in lab_targets.load_backlog(tgt) if aid not in already_seen]
    if not backlog_ids:
        return []

    budget.step(f"No new qualifying papers; checking {tgt.id} classic backlog ({len(backlog_ids)} unseen)")
    probed = 0
    for aid in backlog_ids:
        if probed >= MAX_BACKLOG_PROBES:
            break
        budget.check()
        probed += 1
        try:
            cand = _fetch_arxiv_paper(aid, budget=budget)
        except Exception as e:
            log.warning("backlog fetch failed for %s: %s", aid, e)
            continue
        if not cand:
            continue
        ok_pre, pre_reason = lab_targets.pre_filter_candidate(cand, tgt)
        if not ok_pre:
            mark_paper_seen(conn, aid, cand["title"], "filtered", target_id=tgt.id)
            budget.step(f"Backlog arXiv:{aid} filtered", status="error", detail=pre_reason[:180])
            continue
        picked_list, _ = _shortlist_candidates([cand], tgt, budget, cap=1)
        if picked_list:
            picked_list[0]["from_backlog"] = True
            budget.step(f"Selected classic backlog paper arXiv:{aid}", detail=cand["title"][:120])
            return picked_list[:1]
        mark_paper_seen(conn, aid, cand["title"], "skipped", target_id=tgt.id)
    return []


# ------------------------------------------------------------------ Implementation, smoke test & verdicts

def _parse_model_response(raw: str) -> tuple[str, str]:
    """Extract (change_summary, model_py) from streamed LAB_IMPLEMENT output."""
    text = (raw or "").strip()
    summary = ""
    if m_sum := re.search(r"(?im)^CHANGE_SUMMARY:\s*(.+)$", text):
        summary = m_sum.group(1).strip()
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        code = max(blocks, key=len).strip() + "\n"
    else:
        cleaned = re.sub(r"(?im)^CHANGE_SUMMARY:.*$", "", text).strip()
        code = cleaned + ("\n" if cleaned and not cleaned.endswith("\n") else "")
    return summary, code


def _normalize_error(err: str) -> str:
    """Strip transient paths/line numbers for cycle detection across repeated repair failures."""
    return re.sub(r"line \d+|0x[0-9a-f]+|/tmp/[^\s]+", "<x>", (err or "").strip().lower())[:400]


def implement_and_smoke_test(
    paper: dict,
    baseline_model_src: str,
    data_path: Path | None,
    budget: LabBudget,
    max_repairs: int = MAX_REPAIRS,
    target: lab_targets.LabTarget | None = None,
) -> tuple[str | None, str, dict, int, str]:
    """Generate and smoke-test a variant `model.py` with strict anti-repetition guards.
    Returns (model_src_or_None, change_summary, smoke_metrics, repairs_used, error_msg)."""
    tgt = target or lab_targets.load_target()
    aid = paper["arxiv_id"]
    budget.check()
    budget.step(f"Reading paper sections for arXiv:{aid}")
    paper_res = tools.arxiv_read_paper(
        aid,
        query="architecture attention residual layer norm patch block equation algorithm",
        max_sections=4,
    )
    if paper_res.get("status") == "ok" and paper_res.get("sections"):
        paper_body = "\n\n".join(f"[Section {s['index']}]\n{s['text']}" for s in paper_res["sections"])
    else:
        paper_body = paper.get("abstract") or paper.get("title") or ""
    if hits := guards.suspicious(paper_body):
        log.warning("suspicious phrases in paper %s: %s", aid, hits[:5])

    baseline_digest = guards.digest(baseline_model_src.strip())
    seen_code: set[str] = {baseline_digest}
    seen_errors: set[str] = set()
    last_error = ""
    change_summary = paper.get("change_summary") or paper["title"]

    for attempt in range(max_repairs + 1):
        budget.check()
        label = (
            f"Implementing arXiv:{aid} variant" if attempt == 0
            else f"Repairing arXiv:{aid} variant (retry {attempt}/{max_repairs})"
        )
        budget.step(label)
        safe_err = last_error[:2000].replace("</", "&lt;/")
        err_block = f"\n\n<previous_error>\n{safe_err}\n</previous_error>" if last_error else ""
        safe_title = str(paper.get("title") or "").replace("</", "&lt;/")[:300]
        safe_change = str(paper.get("change_summary") or "").replace("</", "&lt;/")[:500]
        safe_body = paper_body[:12000].replace("</", "&lt;/")
        raw_reply = _llm_stream_text(budget, LAB_CODER_LLM, [
            SystemMessage(prompt("LAB_IMPLEMENT", target_description=tgt.description, contract=tgt.contract)),
            HumanMessage(
                f"TARGET: {tgt.name} ({tgt.id}) — arXiv:{aid}\n\n"
                f"<baseline_model_py>\n{baseline_model_src}\n</baseline_model_py>\n\n"
                f"<paper>\nTITLE: {safe_title}\nSUMMARY: {safe_change}\n\n{safe_body}\n</paper>{err_block}"
            ),
        ])
        parsed_summary, code = _parse_model_response(raw_reply)
        if parsed_summary:
            change_summary = parsed_summary

        # Anti-loop guard 1: identical to baseline or a previously tried broken patch
        code_hash = guards.digest(code.strip())
        if code_hash == baseline_digest:
            return None, change_summary, {}, attempt, "Aborted (no-op): generated model.py was identical to baseline."
        if code_hash in seen_code:
            return None, change_summary, {}, attempt, "Aborted (repetition loop): generated identical code twice."
        seen_code.add(code_hash)

        # Static sanity check + bwrap smoke test (checks driven by target manifest)
        smoke = lab_sandbox.run_in_sandbox(
            code, data_path, mode="smoke", timeout_s=SMOKE_TIMEOUT_S, target=tgt,
        )
        if smoke.ok:
            extra = (
                f", causality_diff={smoke.metrics.get('causality_max_diff')}"
                if "causality" in tgt.smoke_checks
                else f", grads={smoke.metrics.get('grads_checked', 0)}"
            )
            budget.step(
                f"Smoke test passed for arXiv:{aid}",
                detail=f"{smoke.metrics.get('n_params', 0):,} params{extra}",
            )
            return code, change_summary, smoke.metrics, attempt, ""

        last_error = smoke.metrics.get("error") or smoke.stderr or "smoke test failed"
        err_hash = guards.digest(_normalize_error(last_error))
        budget.step(f"Smoke test failed (attempt {attempt + 1})", status="error", detail=last_error[:180])

        # Anti-loop guard 2: exact same failure repeated -> stop instead of looping
        if err_hash in seen_errors:
            return None, change_summary, {}, attempt, f"Aborted (repeated error): {last_error[:300]}"
        seen_errors.add(err_hash)

    return None, change_summary, {}, max_repairs, f"Exhausted {max_repairs} repair retries: {last_error[:300]}"


def _clean_seed_values(values: list | tuple | None) -> list[float]:
    out: list[float] = []
    for x in values or ():
        if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)):
            out.append(float(x))
    return out


def evaluate_verdict(
    baseline_val: float | None,
    variant_val: float | None,
    ok: bool,
    direction: str = "lower",
    threshold: float = WIN_DELTA,
    baseline_seeds: list[float] | None = None,
    variant_seeds: list[float] | None = None,
    min_t_stat: float = 2.5,
) -> dict:
    """Classify WIN/TIE/LOSS/FAILED with Welch's two-sample t-statistic across per-seed metrics.

    - `improvement` is signed so positive always means the variant improved over baseline.
    - When both baseline and variant have >= 2 seeds and `se > 0`:
        * `WIN`  requires `improvement >= threshold` AND `t >= min_t_stat`
        * `LOSS` requires `improvement <= -threshold` AND `t <= -min_t_stat`
        * otherwise `TIE` (`confirmed = True`).
    - When either side has < 2 seeds or `se == 0`: uses the threshold-only rule and sets `confirmed = False`
      (keeping verdict strings strictly in `WIN`/`TIE`/`LOSS`/`FAILED`)."""
    if not ok:
        return {"verdict": "FAILED", "t_stat": None, "delta_se": None, "confirmed": False}

    b_seeds = _clean_seed_values(baseline_seeds)
    v_seeds = _clean_seed_values(variant_seeds)
    b_mean = (sum(b_seeds) / len(b_seeds)) if b_seeds else baseline_val
    v_mean = (sum(v_seeds) / len(v_seeds)) if v_seeds else variant_val
    if b_mean is None or v_mean is None:
        return {"verdict": "FAILED", "t_stat": None, "delta_se": None, "confirmed": False}

    raw_delta = float(v_mean) - float(b_mean)
    improvement = raw_delta if direction == "higher" else -raw_delta

    se: float | None = None
    if len(b_seeds) >= 2 and len(v_seeds) >= 2:
        var_b = sum((x - b_mean) ** 2 for x in b_seeds) / (len(b_seeds) - 1)
        var_v = sum((x - v_mean) ** 2 for x in v_seeds) / (len(v_seeds) - 1)
        se = math.sqrt(var_b / len(b_seeds) + var_v / len(v_seeds))

    if se is None or se == 0.0:
        if improvement >= threshold:
            verdict = "WIN"
        elif improvement <= -threshold:
            verdict = "LOSS"
        else:
            verdict = "TIE"
        return {
            "verdict": verdict,
            "t_stat": None,
            "delta_se": 0.0 if se == 0.0 else None,
            "confirmed": False,
        }

    t_val = improvement / se
    if improvement >= threshold and t_val >= min_t_stat:
        verdict = "WIN"
    elif improvement <= -threshold and t_val <= -min_t_stat:
        verdict = "LOSS"
    else:
        verdict = "TIE"
    return {
        "verdict": verdict,
        "t_stat": round(t_val, 4),
        "delta_se": round(se, 5),
        "confirmed": True,
    }


def classify_verdict(
    baseline_val: float | None,
    variant_val: float | None,
    ok: bool,
    direction: str = "lower",
    threshold: float = WIN_DELTA,
    baseline_seeds: list[float] | None = None,
    variant_seeds: list[float] | None = None,
    min_t_stat: float = 2.5,
) -> str:
    return evaluate_verdict(
        baseline_val,
        variant_val,
        ok,
        direction=direction,
        threshold=threshold,
        baseline_seeds=baseline_seeds,
        variant_seeds=variant_seeds,
        min_t_stat=min_t_stat,
    )["verdict"]


def _unified_diff(baseline_src: str, variant_src: str) -> str:
    lines = list(difflib.unified_diff(
        baseline_src.splitlines(),
        variant_src.splitlines(),
        fromfile="baseline/model.py",
        tofile="variant/model.py",
        lineterm="",
    ))
    return "\n".join(lines)[:20_000]


def _save_experiment(conn: sqlite3.Connection, exp: dict) -> None:
    with _lock:
        conn.execute(
            """
            INSERT INTO lab_experiments (
                id, run_id, target_id, arxiv_id, title, url, slug, branch, status, verdict, change_summary,
                baseline_val_loss, variant_val_loss, delta_val_loss,
                baseline_bpb, variant_bpb, baseline_tok_s, variant_tok_s,
                baseline_params, variant_params, wall_s, repairs_used,
                diff_text, metrics_json, error, created_at,
                metric_name, metric_direction, baseline_metric, variant_metric, delta_metric, seeds_used,
                t_stat, delta_se, confirmed
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?
            )
            """,
            (
                exp["id"], exp["run_id"], exp["target_id"], exp["arxiv_id"], exp["title"], exp["url"], exp["slug"],
                exp["branch"], exp["status"], exp["verdict"], exp.get("change_summary", ""),
                exp.get("baseline_val_loss"), exp.get("variant_val_loss"), exp.get("delta_val_loss"),
                exp.get("baseline_bpb"), exp.get("variant_bpb"),
                exp.get("baseline_tok_s"), exp.get("variant_tok_s"),
                exp.get("baseline_params"), exp.get("variant_params"),
                exp.get("wall_s"), exp.get("repairs_used", 0),
                exp.get("diff_text", ""), json.dumps(exp.get("metrics") or {}),
                exp.get("error", ""), exp["created_at"],
                exp.get("metric_name", "val_loss"), exp.get("metric_direction", "lower"),
                exp.get("baseline_metric"), exp.get("variant_metric"), exp.get("delta_metric"),
                exp.get("seeds_used", 1),
                exp.get("t_stat"), exp.get("delta_se"), 1 if exp.get("confirmed") else 0,
            ),
        )
        conn.commit()


def rejudge_experiments(
    conn: sqlite3.Connection,
    target_id: str | None = None,
    apply: bool = False,
) -> list[dict]:
    """Recompute `verdict`, `t_stat`, `delta_se`, and `confirmed` for stored experiments from their saved per-seed
    values without re-running training. When `apply=True`, persists updated columns and syncs `lab_runs.wins`."""
    exps = list_experiments(conn, limit=10_000, target_id=target_id or None)
    target_cache: dict[str, tuple[str, float, float]] = {}

    def _rules_for(exp: dict) -> tuple[str, float, float]:
        tid = exp["target_id"]
        if tid not in target_cache:
            try:
                t = lab_targets.load_target(tid)
                target_cache[tid] = (t.direction, t.win_threshold, t.min_t_stat)
            except Exception:
                fallback_thr = 1.5 if exp.get("metric_name") == "val_acc" else WIN_DELTA
                target_cache[tid] = (exp.get("metric_direction") or "lower", fallback_thr, 2.5)
        return target_cache[tid]

    results: list[dict] = []
    affected_runs: set[str] = set()
    updates: list[tuple] = []

    for exp in exps:
        direction, thr, min_t = _rules_for(exp)
        m = exp.get("metrics") or {}
        b_seeds = _clean_seed_values((m.get("baseline") or {}).get("seed_values"))
        v_seeds = _clean_seed_values((m.get("variant") or {}).get("seed_values"))
        ok = exp["status"] == "completed" and exp["verdict"] != "FAILED" and (
            exp.get("variant_metric") is not None or bool(v_seeds)
        )
        ev = evaluate_verdict(
            exp.get("baseline_metric"),
            exp.get("variant_metric"),
            ok,
            direction=direction,
            threshold=thr,
            baseline_seeds=b_seeds,
            variant_seeds=v_seeds,
            min_t_stat=min_t,
        )
        b_mean = round(sum(b_seeds) / len(b_seeds), 5) if b_seeds else exp.get("baseline_metric")
        v_mean = round(sum(v_seeds) / len(v_seeds), 5) if v_seeds else exp.get("variant_metric")
        delta = (
            round(v_mean - b_mean, 5)
            if (b_mean is not None and v_mean is not None and ok)
            else exp.get("delta_metric")
        )
        old_verdict = exp["verdict"]
        new_verdict = ev["verdict"]
        changed = (
            old_verdict != new_verdict
            or bool(exp.get("confirmed")) != ev["confirmed"]
            or exp.get("t_stat") != ev["t_stat"]
            or exp.get("delta_se") != ev["delta_se"]
        )
        results.append({
            "id": exp["id"],
            "run_id": exp["run_id"],
            "target_id": exp["target_id"],
            "arxiv_id": exp["arxiv_id"],
            "title": exp["title"],
            "old_verdict": old_verdict,
            "new_verdict": new_verdict,
            "verdict_changed": old_verdict != new_verdict,
            "changed": changed,
            "delta_metric": delta,
            "delta_se": ev["delta_se"],
            "t_stat": ev["t_stat"],
            "confirmed": ev["confirmed"],
            "seeds_used": max(len(v_seeds), len(b_seeds), exp.get("seeds_used") or 1),
        })
        if apply and changed:
            affected_runs.add(exp["run_id"])
            updates.append((
                new_verdict, b_mean, v_mean, delta, ev["t_stat"], ev["delta_se"],
                1 if ev["confirmed"] else 0, exp["id"],
            ))

    if apply and updates:
        with _lock:
            conn.executemany(
                "UPDATE lab_experiments SET verdict = ?, baseline_metric = ?, variant_metric = ?, "
                "delta_metric = ?, t_stat = ?, delta_se = ?, confirmed = ? WHERE id = ?",
                updates,
            )
            for rid in affected_runs:
                win_cnt = conn.execute(
                    "SELECT COUNT(*) FROM lab_experiments WHERE run_id = ? AND verdict = 'WIN'", (rid,)
                ).fetchone()[0]
                conn.execute("UPDATE lab_runs SET wins = ? WHERE id = ?", (win_cnt, rid))
            conn.commit()
    return results


def _fallback_report(
    run_id: str,
    target: lab_targets.LabTarget,
    baseline: dict,
    experiments: list[dict],
    repo_dir: Path,
) -> str:
    date_str = datetime.now(UTC).strftime("%Y-%m-%d")
    b_metric = baseline.get(target.metric_key)
    b_tps = baseline.get(target.throughput_key)
    seeds_str = f", `{baseline.get('seeds_used', target.seeds)}` seeds" if target.seeds > 1 else ""
    lines = [
        f"# Nightly Architecture Lab Report — {date_str} (`{run_id}`, `{target.id}`)",
        "",
        "## Executive summary",
        f"Baseline **{target.name}** (`{baseline.get('n_params', 0):,}` params, "
        f"`{baseline.get('steps', 0)}` steps{seeds_str}): **{target.metric_label} = {b_metric}**, "
        f"**{b_tps} {target.throughput_label}**.",
        f"Tested **{len(experiments)}** variant(s); repo branches saved in `{repo_dir}`.",
        "",
        "## Results table",
        f"| Paper | Branch | Verdict | {target.metric_label} (Δ ± SE, t) | Params | {target.throughput_label} | Wall |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in experiments:
        v_m = e.get("variant_metric")
        d_m = e.get("delta_metric")
        se_m = e.get("delta_se")
        t_m = e.get("t_stat")
        if v_m is not None and d_m is not None:
            se_part = f" ± {se_m:.4f}" if se_m is not None else ""
            t_part = f", t={t_m:+.2f}" if t_m is not None else ""
            m_cell = f"{v_m:.4f} ({d_m:+.4f}{se_part}{t_part})"
        else:
            m_cell = "—"
        params = f"{e['variant_params']:,}" if e.get("variant_params") else "—"
        tps = f"{e['variant_tok_s']:.0f}" if e.get("variant_tok_s") else "—"
        wall = f"{e['wall_s']:.1f}s" if e.get("wall_s") else "—"
        unconf = " (unconfirmed, 1 seed)" if e["verdict"] != "FAILED" and not e.get("confirmed") else ""
        if e["verdict"] == "WIN":
            verdict_lbl = (
                "WIN (needs diff review)"
                if e.get("confirmed")
                else "WIN (unconfirmed, 1 seed — needs diff review)"
            )
        else:
            verdict_lbl = f"{e['verdict']}{unconf}"
        lines.append(
            f"| [{e['title'][:55]}]({e['url']}) | `{e['branch'] or '—'}` | **{verdict_lbl}** "
            f"| {m_cell} | {params} | {tps} | {wall} |"
        )
    lines += [
        "",
        "> **Review note:** Branches are never auto-merged. Because `model.py` executes in the same sandboxed Python "
        "process as evaluation, review the `model.py` diff of every **WIN** before adopting it.",
        "",
        "## Experiment-by-experiment analysis",
    ]
    for e in experiments:
        lines.append(f"### {e['title']} (`arXiv:{e['arxiv_id']}`) — {e['verdict']}")
        lines.append(f"- **URL:** {e['url']}")
        if e.get("branch"):
            lines.append(f"- **Branch:** `{e['branch']}`")
        if e.get("change_summary"):
            lines.append(f"- **Change:** {e['change_summary']}")
        if e.get("error"):
            lines.append(f"- **Error:** `{e['error'][:300]}`")
        lines.append("")
    return "\n".join(lines).strip()


def _write_morning_report(
    run_id: str,
    target: lab_targets.LabTarget,
    baseline: dict,
    experiments: list[dict],
    repo_dir: Path,
    budget: LabBudget,
) -> tuple[str, Path]:
    allowed_urls = [e["url"] for e in experiments if e.get("url")]
    summary_payload = {
        "run_id": run_id,
        "target_id": target.id,
        "target_name": target.name,
        "metric": target.metric,
        "metric_label": target.metric_label,
        "metric_direction": target.direction,
        "win_threshold": target.win_threshold,
        "min_t_stat": target.min_t_stat,
        "seeds": target.seeds,
        "repo_dir": str(repo_dir),
        "baseline": {
            k: baseline.get(k)
            for k in (
                "n_params", "steps", "total_tokens", target.metric_key, "final_val_loss",
                "final_bpb", "final_val_acc", target.throughput_key, "wall_s", "peak_rss_mb",
                "seeds_used", "seed_values", "metric_std",
            )
            if k in baseline
        },
        "experiments": [
            {
                **{
                    k: e.get(k)
                    for k in (
                        "arxiv_id", "title", "url", "branch", "verdict", "confirmed", "change_summary",
                        "metric_name", "baseline_metric", "variant_metric", "delta_metric", "delta_se", "t_stat",
                        "baseline_val_loss", "variant_val_loss", "delta_val_loss",
                        "baseline_bpb", "variant_bpb", "baseline_tok_s", "variant_tok_s",
                        "baseline_params", "variant_params", "wall_s", "seeds_used", "repairs_used", "error",
                    )
                },
                "variant_seed_values": ((e.get("metrics") or {}).get("variant") or {}).get("seed_values"),
            }
            for e in experiments
        ],
    }

    report_md = ""
    if experiments and budget.llm_calls < budget.max_llm_calls:
        try:
            budget.step("Writing morning summary report")
            raw_md = _llm_stream_text(budget, MAIN_LLM, [
                SystemMessage(prompt(
                    "LAB_REPORT",
                    target_description=target.description,
                    metric_label=target.metric_label,
                    metric_direction=target.direction,
                )),
                HumanMessage(f"<results>\n{json.dumps(summary_payload, indent=2)}\n</results>"),
            ]).strip()
            cleaned, _ = guards.filter_urls(raw_md, allowed_urls)
            if cleaned:
                date_str = datetime.now(UTC).strftime("%Y-%m-%d")
                report_md = f"# Nightly Architecture Lab Report — {date_str} (`{run_id}`, `{target.id}`)\n\n{cleaned}"
        except Exception as e:
            log.warning("lab report LLM synthesis failed, using deterministic fallback: %s", e)

    if not report_md:
        report_md = _fallback_report(run_id, target, baseline, experiments, repo_dir)
        report_md, _ = guards.filter_urls(report_md, allowed_urls)

    private_dir(LAB_REPORTS_DIR)
    date_tag = datetime.now(UTC).strftime("%Y-%m-%d")
    report_path = LAB_REPORTS_DIR / f"{date_tag}_{target.id}_{run_id}.md"
    report_path.write_text(report_md + "\n", encoding="utf-8")
    (LAB_REPORTS_DIR / "latest.md").write_text(report_md + "\n", encoding="utf-8")
    (LAB_REPORTS_DIR / f"latest_{target.id}.md").write_text(report_md + "\n", encoding="utf-8")
    return report_md, report_path


def _save_report_thread(
    run_id: str,
    target: lab_targets.LabTarget,
    report_md: str,
    experiments: list[dict],
    steps: list[dict],
    checkpoint_db: Path | None = None,
) -> str:
    """Save the morning report as a finished conversation thread in checkpoints.sqlite so it opens in Chat."""
    db = checkpoint_db or CHECKPOINT_DB
    private_dir(db.parent)
    conn = concurrent_pragmas(sqlite3.connect(str(db), check_same_thread=False, timeout=SQLITE_TIMEOUT_S))
    try:
        saver = SqliteSaver(conn)
        saver.lock = threading.RLock()
        date_tag = datetime.now(UTC).strftime("%Y%m%d")
        thread_id = f"lab-{date_tag}-{run_id[:6]}"
        links = [e["url"] for e in experiments if e.get("url")]
        trace = sources.build_turn_trace(
            steps=[{"node": s["step"], "status": s["status"]} for s in steps],
            by_node=[{"node": "arxiv_researcher", "found": {"links": links, "files": []}}] if links else [],
            state_values={"route": "research", "allowed_urls": links, "source_hits": []},
            reply_text=report_md,
        )
        graph = g.build_graph(checkpointer=saver)
        user_prompt = f"Nightly Architecture Lab ({target.name}) summary ({datetime.now(UTC).strftime('%Y-%m-%d')})"
        ai_msg = AIMessage(content=report_md, id=f"lab-{uuid.uuid4().hex[:12]}", additional_kwargs={"trace": trace})
        graph.update_state(
            {"configurable": {"thread_id": thread_id}},
            {
                "messages": [HumanMessage(user_prompt, additional_kwargs={"typed": user_prompt}), ai_msg],
                "topic": f"Nightly Lab [{target.id}] ({datetime.now(UTC).strftime('%Y-%m-%d')})",
                "brief": report_md,
                "route": "research",
                "allowed_urls": links,
                "source_hits": [],
            },
            as_node="math_check",
        )
        with saver.lock:
            conversations.prune(saver.conn, [thread_id])
        return thread_id
    finally:
        with contextlib.suppress(Exception):
            conn.close()


def execute_run(
    run_id: str,
    conn: sqlite3.Connection | None = None,
    repo_dir: Path | None = None,
    checkpoint_db: Path | None = None,
    target: lab_targets.LabTarget | None = None,
    data_path: Path | None = None,
    verify_data_hash: bool = True,
) -> dict:
    """Execute a queued Nightly Lab run end-to-end for its configured target."""
    conn = conn or connect()
    run = get_run(conn, run_id)
    if not run:
        raise ValueError(f"Unknown lab run id: {run_id}")
    if run["cancel_requested"] or run["status"] == "cancelled":
        return run

    with _lock:
        started = conn.execute(
            "UPDATE lab_runs SET status = 'running', pid = ?, updated_at = ? WHERE id = ? AND status = 'queued'",
            (os.getpid(), time.time(), run_id),
        ).rowcount
        conn.commit()
    if not started:
        return get_run(conn, run_id)

    cfg = run["config"]
    tgt = target or lab_targets.load_target(run["target_id"])
    max_papers = min(max(int(cfg.get("max_papers") or DEFAULT_MAX_PAPERS), 1), MAX_PAPERS_CAP)
    steps = max(20, int(cfg.get("steps") or tgt.default_steps))
    eval_interval = max(10, int(cfg.get("eval_interval") or max(10, steps // 6)))
    batch_size = max(2, int(cfg.get("batch_size") or tgt.default_batch_size))
    block_size = int(cfg["block_size"]) if cfg.get("block_size") else None
    seed = int(cfg.get("seed") or DEFAULT_SEED)
    seeds = max(1, int(cfg.get("seeds") or tgt.seeds))
    explicit_aid = str(cfg.get("arxiv_id") or "").strip()
    force_paper = bool(cfg.get("force", False))
    force_baseline = bool(cfg.get("retrain_baseline", False))

    budget = LabBudget(conn, run_id)
    try:
        ok_sbx, sbx_info = lab_sandbox.sandbox_ready(tgt)
        if not ok_sbx:
            raise lab_sandbox.SandboxError(sbx_info)
        budget.step(f"Verified kernel sandbox ({tgt.id})", detail=sbx_info)

        repo = ensure_lab_repo(repo_dir, data_source=data_path, target=tgt)
        eff_data = data_path or tgt.resolve_data_path(repo_dir=repo)
        baseline_model_src = _read_baseline_model_bytes(repo).decode("utf-8")

        baseline = get_or_run_baseline(
            conn, repo, steps=steps, eval_interval=eval_interval,
            batch_size=batch_size, block_size=block_size, seed=seed, seeds=seeds,
            force=force_baseline, budget=budget, target=tgt,
            data_path=eff_data, verify_data_hash=verify_data_hash,
        )
        b_metric = baseline.get(tgt.metric_key)
        budget.step(
            "Baseline ready",
            detail=(
                f"{tgt.metric_label}={b_metric}, {baseline.get('n_params', 0):,} params"
                + (f" ({seeds} seeds)" if seeds > 1 else "")
            ),
        )

        papers = scout_architecture_papers(
            conn, budget, max_papers=max_papers, explicit_arxiv_id=explicit_aid, target=tgt, force=force_paper,
        )
        if not papers:
            budget.step(f"No new qualifying papers (or unseen backlog items) found for {tgt.id}")

        date_tag = datetime.now(UTC).strftime("%Y%m%d")
        experiments: list[dict] = []
        wins = 0
        for paper in papers:
            budget.check()
            aid = paper["arxiv_id"]
            slug = paper["slug"]
            exp_id = uuid.uuid4().hex[:10]
            base_branch = f"exp/{date_tag}-{aid.replace('/', '-')}-{slug}"

            variant_src, change_summary, _smoke, repairs, impl_err = implement_and_smoke_test(
                paper, baseline_model_src, eff_data, budget, target=tgt,
            )
            if not variant_src:
                mark_paper_seen(conn, aid, paper["title"], "failed", target_id=tgt.id)
                exp = {
                    "id": exp_id, "run_id": run_id, "target_id": tgt.id, "arxiv_id": aid,
                    "title": paper["title"], "url": paper["url"], "slug": slug, "branch": "",
                    "status": "failed", "verdict": "FAILED", "change_summary": change_summary,
                    "metric_name": tgt.metric, "metric_direction": tgt.direction,
                    "baseline_metric": b_metric, "variant_metric": None, "delta_metric": None,
                    "baseline_val_loss": baseline.get("final_val_loss"),
                    "baseline_bpb": baseline.get("final_bpb"),
                    "baseline_tok_s": baseline.get(tgt.throughput_key),
                    "baseline_params": baseline.get("n_params"),
                    "seeds_used": seeds, "repairs_used": repairs,
                    "t_stat": None, "delta_se": None, "confirmed": False,
                    "error": impl_err, "metrics": {"baseline": baseline}, "created_at": time.time(),
                }
                _save_experiment(conn, exp)
                experiments.append(exp)
                continue

            diff_text = _unified_diff(baseline_model_src, variant_src)
            seed_note = f", {seeds} seeds" if seeds > 1 else ""
            budget.step(f"Training arXiv:{aid} variant ({steps} steps{seed_note} in bwrap sandbox)")
            tr_ok, v_metrics, tr_err = _train_multi_seed(
                variant_src, eff_data, tgt, steps, eval_interval, batch_size, block_size, seed, seeds,
                budget=budget, verify_data_hash=verify_data_hash,
            )
            v_metric = v_metrics.get(tgt.metric_key) if tr_ok else None
            delta_m = round(v_metric - b_metric, 5) if (v_metric is not None and b_metric is not None) else None
            ev = evaluate_verdict(
                b_metric,
                v_metric,
                tr_ok,
                direction=tgt.direction,
                threshold=tgt.win_threshold,
                baseline_seeds=baseline.get("seed_values"),
                variant_seeds=v_metrics.get("seed_values") if tr_ok else None,
                min_t_stat=tgt.min_t_stat,
            )
            verdict = ev["verdict"]
            if verdict == "WIN":
                wins += 1

            b_vloss = baseline.get("final_val_loss")
            v_vloss = v_metrics.get("final_val_loss") if tr_ok else None
            d_vloss = round(v_vloss - b_vloss, 5) if (v_vloss is not None and b_vloss is not None) else None

            exp_meta = {
                "target_id": tgt.id, "arxiv_id": aid, "title": paper["title"], "url": paper["url"],
                "slug": slug, "verdict": verdict, "confirmed": ev["confirmed"],
                "t_stat": ev["t_stat"], "delta_se": ev["delta_se"], "change_summary": change_summary,
                "metric_name": tgt.metric, "metric_direction": tgt.direction,
                "baseline_metric": b_metric, "variant_metric": v_metric, "delta_metric": delta_m,
                "baseline_val_loss": b_vloss, "variant_val_loss": v_vloss, "delta_val_loss": d_vloss,
                "baseline_bpb": baseline.get("final_bpb"), "variant_bpb": v_metrics.get("final_bpb"),
                "baseline_tok_s": baseline.get(tgt.throughput_key),
                "variant_tok_s": v_metrics.get(tgt.throughput_key),
                "baseline_params": baseline.get("n_params"), "variant_params": v_metrics.get("n_params"),
                "wall_s": v_metrics.get("wall_s"), "seeds_used": seeds, "repairs_used": repairs,
            }
            branch = commit_experiment_branch(repo, base_branch, variant_src, exp_meta, diff_text)
            mark_paper_seen(conn, aid, paper["title"], "tested" if tr_ok else "failed", target_id=tgt.id)

            exp = {
                "id": exp_id, "run_id": run_id, **exp_meta, "branch": branch,
                "status": "completed" if tr_ok else "failed",
                "diff_text": diff_text,
                "metrics": {"baseline": baseline, "variant": v_metrics},
                "error": "" if tr_ok else tr_err,
                "created_at": time.time(),
            }
            _save_experiment(conn, exp)
            experiments.append(exp)
            t_note = f", SE={ev['delta_se']}, t={ev['t_stat']}" if ev["t_stat"] is not None else " (unconfirmed)"
            budget.step(
                f"Finished arXiv:{aid} -> {verdict}",
                status="ok" if tr_ok else "error",
                detail=f"branch={branch}, {tgt.metric}={v_metric} (Δ={delta_m}{t_note})",
            )

        report_md, report_path = _write_morning_report(run_id, tgt, baseline, experiments, repo, budget)
        cur_steps = (get_run(conn, run_id) or {}).get("steps", [])
        thread_id = _save_report_thread(run_id, tgt, report_md, experiments, cur_steps, checkpoint_db=checkpoint_db)
        budget.step("Saved report locally and in Chat", detail=f"{report_path.name} · {thread_id}")

        with _lock:
            conn.execute(
                "UPDATE lab_runs SET status = 'completed', papers_tested = ?, wins = ?, "
                "report_path = ?, report_md = ?, thread_id = ?, error = '', updated_at = ? "
                "WHERE id = ? AND status = 'running'",
                (len(experiments), wins, str(report_path), report_md, thread_id, time.time(), run_id),
            )
            conn.commit()
    except LabCancelled as e:
        append_step(conn, run_id, "Cancelled", status="error", detail=str(e))
        with _lock:
            conn.execute(
                "UPDATE lab_runs SET status = 'cancelled', error = '', updated_at = ? "
                "WHERE id = ? AND status = 'running'",
                (time.time(), run_id),
            )
            conn.commit()
    except LabRefused as e:
        reason = str(e).strip()[:400]
        append_step(conn, run_id, "Refused: not applicable", status="refused", detail=reason)
        with _lock:
            conn.execute(
                "UPDATE lab_runs SET status = 'refused', error = ?, updated_at = ? "
                "WHERE id = ? AND status = 'running'",
                (reason, time.time(), run_id),
            )
            conn.commit()
        log.info("nightly lab refused %s: %s", run_id, reason)
    except Exception as e:
        err = f"{type(e).__name__}: {str(e)[:400]}"
        append_step(conn, run_id, "Failed", status="error", detail=err)
        with _lock:
            conn.execute(
                "UPDATE lab_runs SET status = 'failed', error = ?, updated_at = ? "
                "WHERE id = ? AND status = 'running'",
                (err, time.time(), run_id),
            )
            conn.commit()
        log.error("nightly lab failed %s: %s", run_id, err)
    return get_run(conn, run_id)


def _format_refused_cli(reason: str) -> str:
    """Format a refusal reason as a clean single CLI line ending with the --force hint."""
    cleaned = " ".join((reason or "").split())
    cleaned = re.sub(r"^Refused:?\s+", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*(?:Pass|Use)\s+--force\s+to\s+override\.?$", "", cleaned, flags=re.I).rstrip(". ")
    return f"Refused: {cleaned or 'not applicable'}. Use --force to override."


def main() -> int:
    setup_logging(app="nightly_lab")
    ap = argparse.ArgumentParser(description="Nightly Architecture Lab (sandboxed multi-target CPU A/B runs).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize isolated baseline repo and check sandbox for a target")
    p_init.add_argument("--target", default=DEFAULT_TARGET_ID, help="Target ID (default: nanogpt_shakespeare)")

    p_base = sub.add_parser("baseline", help="Train (or show cached) baseline metrics in bwrap sandbox")
    p_base.add_argument("--target", default=DEFAULT_TARGET_ID, help="Target ID (default: nanogpt_shakespeare)")
    p_base.add_argument("--steps", type=int, default=None)
    p_base.add_argument("--force", action="store_true")

    p_run = sub.add_parser("run", help="Run a Nightly Lab session now")
    p_run.add_argument("--target", default=DEFAULT_TARGET_ID, help="Target ID (default: nanogpt_shakespeare)")
    p_run.add_argument("--max-papers", type=int, default=DEFAULT_MAX_PAPERS)
    p_run.add_argument("--steps", type=int, default=None)
    p_run.add_argument("--arxiv-id", default="", help="Optional specific arXiv ID to implement and test")
    p_run.add_argument("--force", action="store_true", help="Override applicability refusal for explicit --arxiv-id")
    p_run.add_argument("--retrain-baseline", action="store_true")

    p_wrk = sub.add_parser("worker", help="Internal worker: execute an existing queued run_id")
    p_wrk.add_argument("run_id")
    p_wrk.add_argument("--db", default="")

    p_disc = sub.add_parser(
        "discover-backlog",
        help="Inspect a GitHub repo and suggest past papers for a target backlog",
    )
    p_disc.add_argument("--target", default=DEFAULT_TARGET_ID, help="Target ID (default: nanogpt_shakespeare)")
    p_disc.add_argument(
        "--repo", default="", help="GitHub repo URL or owner/repo (optional; defaults to target baseline)"
    )
    p_disc.add_argument("--limit", type=int, default=8, help="Max suggestions (1-12)")
    p_disc.add_argument("--add", action="store_true", help="Append discovered papers directly to target's backlog.txt")

    p_rej = sub.add_parser(
        "rejudge",
        help="Recompute WIN/TIE/LOSS verdicts, SE, and t-stats for stored experiments from saved seed values",
    )
    p_rej.add_argument("--target", default="", help="Optional target ID filter (default: all targets)")
    p_rej.add_argument("--apply", action="store_true", help="Persist updated verdicts/stats (default is dry-run)")

    args = ap.parse_args()
    if args.cmd == "init":
        tgt = lab_targets.load_target(args.target)
        ok, info = lab_sandbox.sandbox_ready(tgt)
        print(f"Target: {tgt.id} ({tgt.name})")
        print(f"Sandbox: {'READY' if ok else 'NOT READY'} ({info})")
        repo = ensure_lab_repo(target=tgt)
        print(f"Baseline git repo: {repo}")
        return 0 if ok else 1

    if args.cmd == "baseline":
        tgt = lab_targets.load_target(args.target)
        conn = connect()
        repo = ensure_lab_repo(target=tgt)
        m = get_or_run_baseline(conn, repo, steps=args.steps, force=args.force, target=tgt)
        print(json.dumps(m, indent=2))
        return 0

    if args.cmd == "run":
        ratelimit.batch_mode()
        tgt = lab_targets.load_target(args.target)
        conn = connect()
        run = create_run(conn, {
            "target_id": tgt.id,
            "max_papers": args.max_papers,
            "steps": args.steps or tgt.default_steps,
            "arxiv_id": args.arxiv_id,
            "force": args.force,
            "retrain_baseline": args.retrain_baseline,
        }, target_id=tgt.id)
        out = execute_run(run["id"], conn=conn, target=tgt)
        if out["status"] == "refused":
            print(_format_refused_cli(out["error"]))
            return 3
        print(f"Run {out['id']} [{tgt.id}]: {out['status']} | tested={out['papers_tested']} | wins={out['wins']}")
        if out["report_path"]:
            print(f"Report: {out['report_path']}")
        if out["thread_id"]:
            print(f"Chat thread: {out['thread_id']}")
        if out["error"]:
            print(f"Error: {out['error']}", file=sys.stderr)
            return 1
        return 0

    if args.cmd == "worker":
        ratelimit.batch_mode()
        conn = connect(Path(args.db)) if args.db else connect()
        out = execute_run(args.run_id, conn=conn)
        return 0 if out and out["status"] == "completed" else 1

    if args.cmd == "discover-backlog":
        from . import lab_backlog

        ratelimit.batch_mode()
        tgt = lab_targets.load_target(args.target)
        conn = connect()
        res = lab_backlog.analyze_repo_or_stage_target(conn, repo=args.repo, active_target=tgt, limit=args.limit)
        print(f"Mode: {res['mode']} | Source: {res['source_label']} ({', '.join(res['files_read'])})")
        print(f"Model family: {res['model_family']}")
        print(f"Already present: {', '.join(res['existing_components']) or 'none'}")
        if res["mode"] == "staged_new_target":
            print(f"Staged new target: {res['staged_target_id']} -> {res['staged_dir']}")
            print("Review, smoke-test, and approve it on the Nightly Lab UI before running.")
        for s in res["suggestions"]:
            meta = f"{s.get('year') or '?'}, {s['citations']} cites"
            print(f"  {s['arxiv_id']}  # {s['short_name']} ({meta}) — {s['why_relevant']}")
        if args.add and res["mode"] == "matched" and res["suggestions"]:
            matched = lab_targets.load_target(res["matched_target_id"])
            added = lab_backlog.append_to_backlog(
                matched, [(s["arxiv_id"], s["short_name"]) for s in res["suggestions"]]
            )
            print(f"Added {len(added)} paper(s) to {matched.backlog_path}")
        return 0

    if args.cmd == "rejudge":
        conn = connect()
        rows = rejudge_experiments(conn, target_id=args.target.strip() or None, apply=args.apply)
        mode_lbl = "APPLIED" if args.apply else "DRY-RUN (pass --apply to write)"
        v_changed = sum(1 for r in rows if r["verdict_changed"])
        print(f"Rejudge [{mode_lbl}]: {len(rows)} experiment(s), {v_changed} verdict change(s)")
        for r in rows:
            d_str = f"{r['delta_metric']:+.4f}" if r["delta_metric"] is not None else "—"
            se_str = f" ± {r['delta_se']:.4f}" if r["delta_se"] is not None else ""
            t_str = f"t={r['t_stat']:+.2f}" if r["t_stat"] is not None else "t=—"
            conf_str = "confirmed" if r["confirmed"] else f"unconfirmed ({r['seeds_used']} seed)"
            arrow = f"{r['old_verdict']} -> {r['new_verdict']}"
            flag = " *" if r["verdict_changed"] else ""
            print(
                f"  [{r['target_id']}] arXiv:{r['arxiv_id']} ({r['title'][:42]}): "
                f"{arrow}{flag} | Δ={d_str}{se_str} | {t_str} | {conf_str}"
            )
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
