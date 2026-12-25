"""The local JSON-lines log as DataFrames, for the dashboard page (app_pages/dashboard.py).

requests: one row per turn (event "request");  steps: one row per graph node run, with start/end;
retries: model calls that were retried (SDK "Retrying ... raised X" lines and the app's 429 back-offs);
tools: one row per tool call (event "tool_call"): tool, status, hits, duration, query.

Incremental loading: rotated files (agent.jsonl.5 .. agent.jsonl.1) are immutable once rotated and parsed at
most once per file version; the active agent.jsonl is seeked from the last complete newline offset on each
refresh, so 30-second dashboard polls parse only newly appended lines instead of re-reading up to 60 MB.
"""
import json
import re
import threading
from pathlib import Path

import pandas as pd

from .logging_config import LOG_FILE

RESEARCHERS = {"arxiv_researcher", "notes_researcher", "code_researcher", "github_researcher",
               "youtube_researcher", "web_researcher", "activity_researcher"}
PHASE_OF = {"vision": "route", "read_file": "route", "router": "route", "planner": "plan",
            **dict.fromkeys(RESEARCHERS, "research"),
            "reviewer": "review", "followup": "review", "python_check": "review",
            "synthesizer": "write", "answer": "write", "math_check": "write"}
PHASES = ["route", "plan", "research", "review", "write", "unfinished / waiting"]
_RETRY = re.compile(r"raised (\w+)")

_cache_lock = threading.Lock()
_rotated_cache: dict[tuple, tuple[list, list, list, list]] = {}
_active: dict = {"path": "", "inode": None, "offset": 0, "head": b"", "buckets": ([], [], [], [])}


def log_files() -> list[Path]:
    """Current log plus rotated ones, oldest first (agent.jsonl.5 ... agent.jsonl.1, agent.jsonl)."""
    return sorted(LOG_FILE.parent.glob(LOG_FILE.name + "*"), reverse=True)


def signature() -> tuple:
    """Changes whenever a log file changes: the cache key for load()."""
    out = []
    for f in log_files():
        try:
            st = f.stat()
            out.append((str(f), st.st_mtime_ns, st.st_size))
        except OSError:
            continue
    return tuple(out)


def _parse_lines(lines) -> tuple[list, list, list, list]:
    requests, steps, retries, tools = [], [], [], []
    for line in lines:
        if not line:
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        event = e.get("event")
        if event == "request":
            requests.append(e)
        elif event == "step":
            steps.append(e)
        elif event == "tool_call":
            tools.append(e)
        elif event == "model_backoff":
            retries.append({"ts": e["ts"], "cause": "429 busy"})
        elif e.get("logger") == "google_genai._api_client" and (m := _RETRY.search(e.get("message", ""))):
            retries.append({"ts": e["ts"], "cause": m.group(1)})
    return requests, steps, retries, tools


def _read_active(f: Path, st) -> tuple[list, list, list, list]:
    """Incrementally tail the active log file; resets automatically on rotation or truncation."""
    inode = (st.st_dev, st.st_ino)
    with f.open("rb") as fh:
        head = fh.read(128)
        same = (_active["path"] == str(f) and _active["inode"] == inode and st.st_size >= _active["offset"]
                and (_active["offset"] == 0 or head == _active["head"]))
        if not same:
            _active.update(path=str(f), inode=inode, offset=0, head=head, buckets=([], [], [], []))
        fh.seek(_active["offset"])
        chunk = fh.read()
    if not chunk:
        return tuple(list(b) for b in _active["buckets"])
    cut = chunk.rfind(b"\n")
    if cut >= 0:
        complete = chunk[:cut].decode("utf-8", errors="replace").splitlines()
        for dst, src in zip(_active["buckets"], _parse_lines(complete), strict=True):
            dst.extend(src)
        _active["offset"] += cut + 1
        if _active["offset"] <= 128:
            _active["head"] = head
    out = tuple(list(b) for b in _active["buckets"])
    tail = chunk[cut + 1:]
    if tail:                                                 # unterminated trailing line: don't advance offset yet
        extra = _parse_lines(tail.decode("utf-8", errors="replace").splitlines())
        for dst, src in zip(out, extra, strict=True):
            dst.extend(src)
    return out


def reset_cache() -> None:
    """Clear in-memory parsed log state (used by tests)."""
    with _cache_lock:
        _rotated_cache.clear()
        _active.update(path="", inode=None, offset=0, head=b"", buckets=([], [], [], []))


def load() -> dict:
    requests, steps, retries, tools = [], [], [], []
    with _cache_lock:
        live_rotated_keys = set()
        for f in log_files():
            try:
                st = f.stat()
            except OSError:
                continue
            if f == LOG_FILE:
                buckets = _read_active(f, st)
            else:
                key = (str(f), st.st_mtime_ns, st.st_size)
                live_rotated_keys.add(key)
                if key not in _rotated_cache:
                    text = f.read_text(encoding="utf-8", errors="replace")
                    _rotated_cache[key] = _parse_lines(text.splitlines())
                buckets = _rotated_cache[key]
            for dst, src in zip((requests, steps, retries, tools), buckets, strict=True):
                dst.extend(src)
        for stale in set(_rotated_cache) - live_rotated_keys:
            del _rotated_cache[stale]

    req = pd.DataFrame(requests)
    if not req.empty:
        req = req.drop_duplicates("request_id", keep="last")
        req["ts"] = pd.to_datetime(req["ts"], utc=True)
        req["model"] = req["main_model"].fillna("not logged") if "main_model" in req else "not logged"
        req["latency_s"] = req["latency_ms"] / 1000
        req["ttft_s"] = req["ttft_ms"] / 1000
        req["start"] = req["ts"] - pd.to_timedelta(req["latency_ms"].fillna(0), unit="ms")
    stp = pd.DataFrame(steps)
    if not stp.empty:
        stp = stp.drop_duplicates(["request_id", "node", "ts"])
        stp["end"] = pd.to_datetime(stp["ts"], utc=True)
        stp["start"] = stp["end"] - pd.to_timedelta(stp["duration_ms"].fillna(0), unit="ms")
        stp["phase"] = stp["node"].map(PHASE_OF).fillna(PHASES[-1])
    rt = pd.DataFrame(retries, columns=["ts", "cause"])
    rt["ts"] = pd.to_datetime(rt["ts"], utc=True)
    tc = pd.DataFrame(tools, columns=["ts", "request_id", "tool", "status", "hits", "duration_ms", "query", "error"])
    tc = tc.drop_duplicates(["request_id", "tool", "ts"])
    tc["ts"] = pd.to_datetime(tc["ts"], utc=True)
    return {"requests": req, "steps": stp, "retries": rt, "tools": tc}


def tool_quality(calls: pd.DataFrame) -> pd.DataFrame:
    """Per tool, from the per-call log lines: calls, share empty / error / not run (duplicate or over budget),
    mean hits and p50 / p95 seconds of the calls that ran."""
    if calls.empty:
        return pd.DataFrame()
    ran = calls[~calls["status"].isin(["duplicate", "budget"])]
    rows = []
    for tool, g in calls.groupby("tool"):
        r = ran[ran["tool"] == tool]
        secs = r["duration_ms"].dropna() / 1000
        rows.append({"tool": tool, "calls": len(g), "empty": (g["status"] == "empty").mean(),
                     "error": (g["status"] == "error").mean(),
                     "not run": g["status"].isin(["duplicate", "budget"]).mean(),
                     "mean hits": r["hits"].mean(),
                     "p50 (s)": secs.quantile(0.5) if len(secs) else None,
                     "p95 (s)": secs.quantile(0.95) if len(secs) else None})
    return pd.DataFrame(rows).sort_values("calls", ascending=False)


def phase_spans(req: pd.DataFrame, steps: pd.DataFrame) -> pd.DataFrame:
    """Wall-clock seconds per phase for each request (parallel researchers count once: first start to last
    end), plus "unfinished / waiting" = the rest of the latency: a step still running when the turn failed or was
    stopped, or time between steps. One row per (request_id, phase)."""
    if req.empty or steps.empty:
        return pd.DataFrame(columns=["request_id", "phase", "seconds"])
    s = steps[steps["request_id"].isin(req["request_id"])]
    spans = (s.groupby(["request_id", "phase"])
             .agg(first=("start", "min"), last=("end", "max")).reset_index())
    spans["seconds"] = (spans["last"] - spans["first"]).dt.total_seconds()
    other = (req.set_index("request_id")["latency_s"]
             - spans.groupby("request_id")["seconds"].sum()).clip(lower=0).dropna()
    rest = other.rename("seconds").reset_index().assign(phase=PHASES[-1])
    return pd.concat([spans[["request_id", "phase", "seconds"]], rest], ignore_index=True)


def tool_counts(req: pd.DataFrame) -> pd.DataFrame:
    """Calls per tool: total, per turn, and share of turns that used it. Research and activity turns (own runs and
    commits) have different tools, so each tool is compared with the turns of its own kind."""
    parts = []
    for route in ("research", "activity"):
        turns = req[req["route"] == route] if not req.empty else req
        rows = [(tool, n) for counts in turns.get("tool_call_counts", pd.Series(dtype=object)).dropna()
                for tool, n in counts.items()]
        if rows:
            out = (pd.DataFrame(rows, columns=["tool", "n"]).groupby("tool")
                   .agg(calls=("n", "sum"), turns=("n", "size")).reset_index())
            parts.append(out.assign(per_turn=out["calls"] / len(turns), turns_using=out["turns"] / len(turns)))
    if not parts:
        return pd.DataFrame(columns=["tool", "calls", "per_turn", "turns_using"])
    return pd.concat(parts, ignore_index=True).sort_values("calls", ascending=False)
