"""Background agent job store and detached worker runner.

Jobs live in ~/.ml_researcher/jobs.sqlite (owner-only DATA_DIR). Clicking 'Start Agent' in the UI creates a
queued row and spawns `python -m ml_researcher.jobs run <job_id>` as a detached process so closing the browser
tab or switching pages never interrupts a running agent. Background workers switch to ratelimit.batch_mode()
(BATCH_RPS=1, sharing ~/.ml_researcher/pacer.slot) so they never starve interactive chat turns.
"""
import argparse
import contextlib
import json
import logging
import os
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from . import conversations, pdfworker, ratelimit, sources, study
from .config import CHECKPOINT_DB, DATA_DIR, SQLITE_TIMEOUT_S, concurrent_pragmas, private_dir
from .graph import build_graph
from .logging_config import setup_logging

log = logging.getLogger("ml_researcher.jobs")
JOBS_DB = DATA_DIR / "jobs.sqlite"
DEFAULT_MAX_WALL_SECS = 600
_lock = threading.RLock()
_conn: sqlite3.Connection | None = None


class JobCancelled(Exception):
    """Raised when a user clicks Cancel on a running background agent."""


def connect(path: Path | None = None) -> sqlite3.Connection:
    global _conn
    with _lock:
        if path is not None or _conn is None:
            if path is None:
                private_dir(JOBS_DB.parent)
            conn = concurrent_pragmas(sqlite3.connect(str(path or JOBS_DB), check_same_thread=False,
                                                      timeout=SQLITE_TIMEOUT_S))
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS agent_jobs (
                    id TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    steps_json TEXT NOT NULL,
                    result_thread_id TEXT,
                    result_summary TEXT,
                    artifacts_json TEXT,
                    error TEXT,
                    pid INTEGER,
                    cancel_requested INTEGER DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    cancel_requested_at REAL
                );
                CREATE INDEX IF NOT EXISTS jobs_created ON agent_jobs (created_at DESC);
            """)
            cols = {r[1] for r in conn.execute("PRAGMA table_info(agent_jobs)").fetchall()}
            if "cancel_requested_at" not in cols:        # jobs.sqlite created before this column existed
                conn.execute("ALTER TABLE agent_jobs ADD COLUMN cancel_requested_at REAL")
                conn.commit()
            if path is not None:
                return conn
            _conn = conn
        return _conn


def _row_to_job(row) -> dict:
    keys = (
        "id", "agent_id", "title", "params_json", "status", "steps_json",
        "result_thread_id", "result_summary", "artifacts_json", "error",
        "pid", "cancel_requested", "created_at", "updated_at", "cancel_requested_at",
    )
    raw = dict(zip(keys, row, strict=True))
    return {
        "id": raw["id"],
        "agent_id": raw["agent_id"],
        "title": raw["title"],
        "params": json.loads(raw["params_json"] or "{}"),
        "status": raw["status"],
        "steps": json.loads(raw["steps_json"] or "[]"),
        "result_thread_id": raw["result_thread_id"] or "",
        "result_summary": raw["result_summary"] or "",
        "artifacts": json.loads(raw["artifacts_json"] or "{}"),
        "error": raw["error"] or "",
        "pid": raw["pid"],
        "cancel_requested": bool(raw["cancel_requested"]),
        "created_at": raw["created_at"],
        "updated_at": raw["updated_at"],
        "cancel_requested_at": raw["cancel_requested_at"],
    }


def create_job(conn: sqlite3.Connection, agent_id: str, title: str, params: dict) -> dict:
    job_id = uuid.uuid4().hex[:12]
    now = time.time()
    clean_title = " ".join((title or agent_id).split())[:140]
    with _lock:
        conn.execute(
            "INSERT INTO agent_jobs (id, agent_id, title, params_json, status, steps_json, "
            "artifacts_json, cancel_requested, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, 'queued', '[]', '{}', 0, ?, ?)",
            (job_id, agent_id, clean_title, json.dumps(params or {}, ensure_ascii=False), now, now),
        )
        conn.commit()
    return get_job(conn, job_id)


def get_job(conn: sqlite3.Connection, job_id: str) -> dict | None:
    with _lock:
        row = conn.execute("SELECT * FROM agent_jobs WHERE id = ?", (job_id,)).fetchone()
    return _row_to_job(row) if row else None


def list_jobs(conn: sqlite3.Connection, limit: int = 30) -> list[dict]:
    with _lock:
        rows = conn.execute(
            "SELECT * FROM agent_jobs ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_row_to_job(r) for r in rows]


def append_step(conn: sqlite3.Connection, job_id: str, step: str, status: str = "ok", detail: str = "") -> None:
    now = time.time()
    with _lock:
        row = conn.execute("SELECT steps_json FROM agent_jobs WHERE id = ?", (job_id,)).fetchone()
        if not row:
            return
        steps = json.loads(row[0] or "[]")
        steps.append({"step": step, "status": status, "detail": detail[:240], "ts": now})
        conn.execute(
            "UPDATE agent_jobs SET steps_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(steps, ensure_ascii=False), now, job_id),
        )
        conn.commit()


def request_cancel(conn: sqlite3.Connection, job_id: str) -> bool:
    now = time.time()
    with _lock:
        cur = conn.execute(
            "UPDATE agent_jobs SET cancel_requested = 1, "
            "cancel_requested_at = COALESCE(cancel_requested_at, ?), "     # the FIRST click starts the grace
            "status = CASE WHEN status = 'queued' THEN 'cancelled' ELSE status END, "
            "updated_at = ? WHERE id = ? AND status IN ('queued', 'running')",
            (now, now, job_id),
        )
        conn.commit()
        return cur.rowcount > 0


def is_cancelled(conn: sqlite3.Connection, job_id: str) -> bool:
    with _lock:
        row = conn.execute("SELECT cancel_requested FROM agent_jobs WHERE id = ?", (job_id,)).fetchone()
    return bool(row and row[0])


def delete_job(conn: sqlite3.Connection, job_id: str) -> bool:
    with _lock:
        cur = conn.execute("DELETE FROM agent_jobs WHERE id = ?", (job_id,))
        conn.commit()
        return cur.rowcount > 0


WALL_GRACE_S = 120.0            # a running job past its agent's max_wall_secs + this is stuck: stop it
CANCEL_GRACE_S = 90.0           # a cancel the worker hasn't honoured after this long: stop the worker


def _pid_alive_windows(pid: int) -> bool:   # pragma: no cover - native Windows only
    """os.kill(pid, 0) on Windows sends CTRL_C_EVENT (0) instead of probing, so ask the kernel instead."""
    import ctypes
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259   # STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        return _pid_alive_windows(pid)
    with contextlib.suppress(ChildProcessError, OSError):
        os.waitpid(pid, os.WNOHANG)          # reap our own exited worker so it doesn't linger as a zombie
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    try:                                     # Linux: a zombie still answers kill(0) but is dead
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state != "Z"
    except (OSError, IndexError):
        return True


def _is_worker(pid: int | None, job_id: str) -> bool:
    """True if `pid` is alive AND is this job's worker (or this very process, for in-process runs): a recycled
    PID belonging to some other program is never treated as the worker, and never signalled."""
    if not _pid_alive(pid):
        return False
    if pid == os.getpid():
        return True
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return True                          # no /proc (not Linux): trust the liveness check
    return b"ml_researcher.jobs" in cmdline and job_id.encode() in cmdline


def _stop_worker(pid: int, job_id: str) -> None:
    """SIGTERM the worker's process group (spawn_worker starts it in its own session), only if it is ours."""
    if not pid or pid == os.getpid() or not _is_worker(pid, job_id):
        return
    with contextlib.suppress(OSError):
        if hasattr(os, "killpg"):
            os.killpg(pid, signal.SIGTERM)   # POSIX: the worker's whole session
        else:                                # pragma: no cover - native Windows: TerminateProcess
            os.kill(pid, signal.SIGTERM)


def _wall_limit(agent_id: str) -> float:
    try:
        from .agents import AGENTS
        spec = AGENTS.get(agent_id)
        return float(spec.max_wall_secs) if spec else DEFAULT_MAX_WALL_SECS
    except Exception:
        return DEFAULT_MAX_WALL_SECS


def reap_stale_jobs(conn: sqlite3.Connection, stale_queued_s: float = 120.0) -> int:
    """Settle jobs that can no longer finish on their own:
      - 'running' whose worker died (or whose PID now belongs to another program) -> failed / cancelled;
      - 'running' past the agent's wall-clock limit + WALL_GRACE_S (e.g. a hung model call) -> worker stopped, failed;
      - 'running' with a cancel requested more than CANCEL_GRACE_S ago -> worker stopped, cancelled;
      - 'queued' that never started within stale_queued_s -> failed."""
    now, reaped = time.time(), 0
    with _lock:
        rows = conn.execute(
            "SELECT id, agent_id, status, pid, created_at, updated_at, cancel_requested, cancel_requested_at "
            "FROM agent_jobs WHERE status IN ('running', 'queued')"
        ).fetchall()
        for jid, agent_id, status, pid, created_at, updated_at, cancel_req, cancel_at in rows:
            new_status, err = None, ""
            # grace runs from the cancel click itself: step logging (which bumps updated_at) can't extend it;
            # updated_at is only the fallback for cancels recorded before cancel_requested_at existed
            cancel_since = cancel_at if cancel_at is not None else updated_at
            if status == "running" and pid and not _is_worker(pid, jid):
                new_status = "cancelled" if cancel_req else "failed"
                err = "" if cancel_req else "Background worker process stopped unexpectedly."
            elif status == "running" and cancel_req and (now - cancel_since) > CANCEL_GRACE_S:
                _stop_worker(pid, jid)
                new_status = "cancelled"
            elif status == "running" and (now - created_at) > _wall_limit(agent_id) + WALL_GRACE_S:
                _stop_worker(pid, jid)
                new_status = "failed"
                err = f"Stopped: exceeded the {int(_wall_limit(agent_id))} s time limit (a step stopped responding)."
            elif status == "queued" and (now - updated_at) > stale_queued_s:
                new_status, err = "failed", "Queued job never started."
            if new_status:
                conn.execute(
                    "UPDATE agent_jobs SET status = ?, error = ?, updated_at = ? WHERE id = ?",
                    (new_status, err, now, jid),
                )
                reaped += 1
        if reaped:
            conn.commit()
    return reaped


def spawn_worker(job_id: str, db_path: Path | None = None) -> int:
    """Spawn a detached subprocess to execute `job_id` so UI navigation or tab closes never abort it."""
    cmd = [sys.executable, "-m", "ml_researcher.jobs", "run", job_id]
    if db_path is not None:
        cmd += ["--db", str(db_path)]
    detach = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
              if os.name == "nt" else {"start_new_session": True})      # start_new_session is POSIX-only
    proc = subprocess.Popen(
        cmd,
        cwd=str(Path(__file__).resolve().parent.parent),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **detach,
    )
    return proc.pid


def _thread_slug(agent_id: str, title: str, job_id: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "-", (title or agent_id).lower()).strip("-")[:32]
    return f"agent-{clean or agent_id}-{job_id[:6]}"


class JobContext:
    """Execution handle passed to an agent: logs steps, enforces cancel flag and wall-clock/call budgets."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        job_id: str,
        checkpoint_saver,
        study_conn: sqlite3.Connection,
        max_wall_secs: float = DEFAULT_MAX_WALL_SECS,
        max_llm_calls: int = 8,
    ):
        self.conn = conn
        self.job_id = job_id
        self.saver = checkpoint_saver
        self.study_conn = study_conn
        self.started_at = time.monotonic()
        self.max_wall_secs = max_wall_secs
        self.max_llm_calls = max_llm_calls
        self.llm_calls = 0
        self.left_out: list[str] = []        # uploaded files the agent had to do without, and why

    def check_cancel(self) -> None:
        if is_cancelled(self.conn, self.job_id):
            raise JobCancelled("Cancelled by user.")
        if (time.monotonic() - self.started_at) > self.max_wall_secs:
            raise TimeoutError(f"Agent exceeded wall-clock limit ({int(self.max_wall_secs)} s).")

    def consume_llm_budget(self, n: int = 1) -> None:
        """Count n model calls (chat, structured, grounded search or hosted-sandbox runs) before making them."""
        self.check_cancel()
        self.llm_calls += n
        if self.llm_calls > self.max_llm_calls:
            raise RuntimeError(f"Agent exceeded LLM call budget ({self.max_llm_calls}).")

    def has_llm_budget(self, reserve: int = 0) -> bool:
        """True if one more call fits while still leaving `reserve` calls (e.g. for the final write-up)."""
        return self.llm_calls + 1 + reserve <= self.max_llm_calls

    def step(self, label: str, status: str = "ok", detail: str = "") -> None:
        append_step(self.conn, self.job_id, label, status=status, detail=detail)

    def leave_out(self, problem: str) -> None:
        """The agent goes on without an uploaded file. The steps show it, run_job() puts it on top of the report."""
        self.step("Left out an attached file", status="error", detail=problem)
        self.left_out.append(problem)


def _save_result_thread(
    saver,
    thread_id: str,
    topic: str,
    user_prompt: str,
    report_md: str,
    trace: dict,
    attached_files: list | None = None,
) -> None:
    """Persist an agent's output as a standard conversation thread so the user can follow up or export PDF.
    Written as the graph's last node (math_check -> END), so the thread is a finished turn with nothing pending.
    The saver takes its own lock inside update_state; holding saver.lock around it here would deadlock with
    LangGraph's default non-reentrant lock, so only prune (a raw SQL call on the same connection) is locked."""
    graph = build_graph(checkpointer=saver)
    u_extra = {"typed": user_prompt}
    if attached_files:
        u_extra["files"] = attached_files
    ai_msg = AIMessage(content=report_md, id=f"agent-{uuid.uuid4().hex[:12]}", additional_kwargs={"trace": trace})
    cfg = {"configurable": {"thread_id": thread_id}}
    graph.update_state(cfg, {
        "messages": [HumanMessage(user_prompt, additional_kwargs=u_extra), ai_msg],
        "topic": topic,
        "brief": report_md,
        "route": "research",
        "source_hits": trace.get("source_hits") or [],
        "allowed_urls": trace.get("links") or [],
    }, as_node="math_check")
    lock = getattr(saver, "lock", None)
    with lock if lock is not None else contextlib.nullcontext():
        conversations.prune(saver.conn, [thread_id])


def run_job(
    job_id: str,
    conn: sqlite3.Connection | None = None,
    saver=None,
    study_conn: sqlite3.Connection | None = None,
    checkpoint_db: Path | None = None,
) -> dict:
    """Execute one queued agent job end-to-end, persisting steps, result thread, flashcards, and telemetry."""
    from .agents import AGENTS

    conn = conn or connect()
    job = get_job(conn, job_id)
    if not job:
        raise ValueError(f"Unknown job id: {job_id}")
    if job["cancel_requested"] or job["status"] == "cancelled":
        with _lock:
            conn.execute("UPDATE agent_jobs SET status = 'cancelled', updated_at = ? WHERE id = ?",
                         (time.time(), job_id))
            conn.commit()
        return get_job(conn, job_id)

    spec = AGENTS.get(job["agent_id"])
    if spec is None:
        with _lock:
            conn.execute("UPDATE agent_jobs SET status = 'failed', error = ?, updated_at = ? WHERE id = ?",
                         (f"Unknown agent type: {job['agent_id']}", time.time(), job_id))
            conn.commit()
        return get_job(conn, job_id)

    t0 = time.monotonic()
    with _lock:                              # only a still-queued job starts (not one the reaper already failed)
        started = conn.execute(
            "UPDATE agent_jobs SET status = 'running', pid = ?, updated_at = ? WHERE id = ? AND status = 'queued'",
            (os.getpid(), time.time(), job_id),
        ).rowcount
        conn.commit()
    if not started:
        return get_job(conn, job_id)

    own_saver_conn = None
    if saver is None:
        db = checkpoint_db or CHECKPOINT_DB
        private_dir(db.parent)
        own_saver_conn = concurrent_pragmas(sqlite3.connect(str(db), check_same_thread=False,
                                                            timeout=SQLITE_TIMEOUT_S))
        saver = SqliteSaver(own_saver_conn)
        saver.lock = threading.RLock()
    s_conn = study_conn or study.connect()

    ctx = JobContext(
        conn=conn,
        job_id=job_id,
        checkpoint_saver=saver,
        study_conn=s_conn,
        max_wall_secs=spec.max_wall_secs,
        max_llm_calls=spec.max_llm_calls,
    )
    # Terminal status writes below only apply while the job is still 'running': if the reaper already settled it
    # (time limit / unhonoured cancel) a worker finishing at that moment can't flip it back.
    try:
        ctx.step(f"Started {spec.name}")
        result = spec.runner(job["params"], ctx)
        ctx.check_cancel()
        if ctx.left_out:
            result["report"] = f"> ⚠️ **Left out:** {'; '.join(ctx.left_out)}\n\n{result['report']}"

        thread_id = _thread_slug(job["agent_id"], result.get("topic") or job["title"], job_id)
        trace = sources.build_turn_trace(
            steps=[{"node": s["step"], "status": s["status"]} for s in (get_job(conn, job_id) or {}).get("steps", [])],
            by_node=result.get("by_node") or [],
            state_values={
                "route": "research",
                "allowed_urls": result.get("allowed_urls") or [],
                "source_hits": result.get("source_hits") or [],
            },
            attached_files=result.get("attached_files") or [],
            reply_text=result["report"],
        )
        _save_result_thread(
            saver=saver,
            thread_id=thread_id,
            topic=result.get("topic") or job["title"],
            user_prompt=result.get("user_prompt") or job["title"],
            report_md=result["report"],
            trace=trace,
            attached_files=result.get("attached_files") or [],
        )

        artifacts = dict(result.get("artifacts") or {})
        if flashcards := result.get("flashcards"):
            artifacts["flashcards"] = flashcards
            if job["params"].get("save_to_review", True):
                added = study.add_flashcards(
                    s_conn,
                    thread_id=thread_id,
                    topic=result.get("topic") or job["title"],
                    flashcards=flashcards,
                    source_text=result["report"],
                )
                artifacts["cards_added"] = added
                ctx.step(f"Added {added} flashcards to Review queue")
        elif "## Self-test" in result["report"]:
            added = study.add_brief(s_conn, thread_id, result.get("topic") or job["title"], result["report"])
            if added:
                artifacts["cards_added"] = added

        ctx.step("Saved result thread", detail=thread_id)
        now = time.time()
        with _lock:
            conn.execute(
                "UPDATE agent_jobs SET status = 'completed', result_thread_id = ?, result_summary = ?, "
                "artifacts_json = ?, error = '', updated_at = ? WHERE id = ? AND status = 'running'",
                (thread_id, result.get("summary") or "", json.dumps(artifacts, ensure_ascii=False), now, job_id),
            )
            conn.commit()
        log.info("agent_job completed %s (%s) in %dms", job_id, job["agent_id"],
                 round((time.monotonic() - t0) * 1000),
                 extra={"json_fields": {"event": "agent_job", "job_id": job_id, "agent_id": job["agent_id"],
                                        "status": "completed", "thread_id": thread_id,
                                        "duration_ms": round((time.monotonic() - t0) * 1000)}})
    except JobCancelled as e:
        append_step(conn, job_id, "Cancelled", status="error", detail=str(e))
        with _lock:
            conn.execute("UPDATE agent_jobs SET status = 'cancelled', error = '', updated_at = ? "
                         "WHERE id = ? AND status = 'running'", (time.time(), job_id))
            conn.commit()
    except Exception as e:
        err = f"{type(e).__name__}: {str(e)[:400]}"
        append_step(conn, job_id, "Failed", status="error", detail=err)
        with _lock:
            conn.execute("UPDATE agent_jobs SET status = 'failed', error = ?, updated_at = ? "
                         "WHERE id = ? AND status = 'running'", (err, time.time(), job_id))
            conn.commit()
        log.error("agent_job failed %s (%s): %s", job_id, job["agent_id"], err,
                  extra={"json_fields": {"event": "agent_job", "job_id": job_id, "agent_id": job["agent_id"],
                                         "status": "failed", "error": err}})
    finally:
        if own_saver_conn is not None:
            with contextlib.suppress(Exception):
                own_saver_conn.close()
    return get_job(conn, job_id)


def main():
    setup_logging(app="agent_worker")
    ratelimit.batch_mode()                       # background agents pace gently so interactive chat stays fast
    pdfworker.use()                              # a PDF that never ends or crashes the reader fails alone
    ap = argparse.ArgumentParser(description="Run a background Residual agent job.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="Execute a queued job by id")
    p_run.add_argument("job_id")
    p_run.add_argument("--db", default="", help="Optional jobs sqlite path")
    args = ap.parse_args()
    if args.cmd == "run":
        conn = connect(Path(args.db)) if args.db else connect()
        run_job(args.job_id, conn=conn)


if __name__ == "__main__":
    main()
