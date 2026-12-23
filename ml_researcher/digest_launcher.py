"""Detached worker launcher for the Nightly Digest.

Kept isolated in a tiny module so digest.py, digest_sources.py, and app_pages/digest.py never import
`subprocess`. Uses a fixed argv with no shell=True and accepts only a validated hex run_id.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

_RUN_ID_RE = re.compile(r"^[a-f0-9]{8,32}$")


def spawn_run_worker(run_id: str, db_path: Path | None = None) -> int:
    """Spawn a detached worker process for a queued digest run_id."""
    if not isinstance(run_id, str) or not _RUN_ID_RE.fullmatch(run_id):
        raise ValueError(f"Invalid digest run_id: {run_id!r}")
    cmd = [sys.executable, "-m", "ml_researcher.digest", "worker", run_id]
    if db_path is not None:
        cmd += ["--db", str(Path(db_path).resolve())]
    detach = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
        if os.name == "nt"
        else {"start_new_session": True}
    )
    proc = subprocess.Popen(
        cmd,
        cwd=str(Path(__file__).resolve().parent.parent),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        shell=False,
        **detach,
    )
    return proc.pid
