"""One pacer for every model call in this process: chat models (any provider), embeddings, captions, caches.

Calls are spaced evenly at `rps` (no bursts), across all threads. Interactive use runs at LLM_RPS;
batch jobs (ingest, evaluate) call batch_mode() to drop to BATCH_RPS, so long runs look like steady,
modest traffic instead of spikes of thousands of requests.

On top of each process's own pace, ALL processes (UI, chat, a scheduled ingest, an eval job) share one
combined limit of LLM_RPS calls per second, coordinated through a locked file. So running the UI while
the daily ingest works never adds up to more than LLM_RPS against the project.

Other services (Cohere, arXiv, YouTube ...) have limits of their own: space() keeps their calls apart, in this
process and, through one locked file per service, across all of them.
"""
import asyncio
import logging
import os
import threading
import time
from pathlib import Path

from langchain_core.rate_limiters import BaseRateLimiter

from .config import BATCH_RPS, LLM_RPS

try:                                       # POSIX file locks; native Windows Python has no fcntl
    import fcntl
except ImportError:                        # pragma: no cover - not on Linux/WSL/macOS
    fcntl = None

log = logging.getLogger("ml_researcher.ratelimit")
SHARED = Path(os.path.expanduser("~/.ml_researcher/pacer.slot"))   # next free slot (wall-clock s), all processes
_shared_lock = threading.Lock()


def _book(path: Path, gap: float, blocking: bool = True, max_ahead: float | None = None) -> float | None:
    """Book the next slot on the timeline kept in `path` (one slot per `gap` seconds, all processes) and return the
    wait; blocking=False books only a free slot and returns None otherwise. A slot more than max_ahead seconds away
    is not a queue but a clock that was set back: the timeline then starts again from now."""
    with _shared_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)              # other processes wait here
            try:
                f.seek(0)
                raw = f.read().strip()
                now = time.time()
                start = max(now, float(raw) if raw else 0.0)
                if max_ahead is not None and start - now > max_ahead:
                    start = now
                if not blocking and start > now:
                    return None
                f.seek(0)
                f.truncate()
                f.write(repr(start + gap))
                f.flush()
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
    return start - now


def _reserve_shared(rps: float, blocking: bool = True) -> float | None:
    """Book the next slot on the cross-process timeline (one slot per 1/rps s) and return the wait; coordinates
    separate processes (UI, terminal chat, agent workers, ingest). blocking=False books only a free slot and
    returns None otherwise. Falls back to no extra wait if the file can't be used (or there is no fcntl, as on
    native Windows), so pacing never breaks a call."""
    if fcntl is None:
        return 0.0
    try:
        return _book(SHARED, 1 / rps, blocking)
    except (OSError, ValueError) as e:
        log.warning("shared rate limit unavailable, using per-process pace only: %s", e)
        return 0.0


_next_slot: dict[str, float] = {}                      # service -> monotonic time of this process's next free slot
_space_lock = threading.Lock()
MAX_AHEAD_S = 600.0


def space(service: str, gap: float) -> None:
    """Wait until `service` may be called again: at least `gap` seconds after the last call, whichever thread or
    process made it. If the shared file can't be used, calls are still spaced within this process."""
    with _space_lock:
        now = time.monotonic()
        slot = max(now, _next_slot.get(service, 0.0))
        _next_slot[service] = slot + gap
    if slot > now:
        time.sleep(slot - now)
    if fcntl is None:
        return
    try:
        wait_s = _book(SHARED.with_name(f"pacer.{service}.slot"), gap, max_ahead=MAX_AHEAD_S)
    except (OSError, ValueError) as e:
        log.warning("shared pace for %s unavailable, using per-process pace only: %s", service, e)
        return
    if wait_s:
        time.sleep(wait_s)


class Pacer(BaseRateLimiter):
    def __init__(self, rps: float):
        self._lock = threading.Lock()
        self._next = 0.0                         # monotonic time of the next free slot
        self.rps = rps if rps > 0 else None

    def set_rate(self, rps: float) -> None:
        with self._lock:
            self.rps = rps if rps > 0 else None

    def _reserve(self, blocking: bool = True) -> float | None:
        """Book this process's next slot (threads included) and return the wait; with blocking=False only a free
        slot is booked, else None."""
        with self._lock:
            if not self.rps:
                return 0.0
            now = time.monotonic()
            start = max(now, self._next)
            if not blocking and start > now:
                return None
            self._next = start + 1 / self.rps
            return start - now

    def acquire(self, *, blocking: bool = True) -> bool:     # used by LangChain chat models
        """Wait for this process's pace, then the combined cross-process limit. blocking=False (LangChain's
        contract): return False instead of waiting when no slot is free right now."""
        wait = self._reserve(blocking)
        if wait is None:
            return False
        if wait > 0:
            time.sleep(wait)
        if LLM_RPS > 0:
            wait = _reserve_shared(LLM_RPS, blocking)
            if wait is None:
                return False
            if wait > 0:
                time.sleep(wait)
        return True

    async def aacquire(self, *, blocking: bool = True) -> bool:
        wait = self._reserve(blocking)
        if wait is None:
            return False
        if wait > 0:
            await asyncio.sleep(wait)
        if LLM_RPS > 0:                                       # file lock: off the event loop
            wait = await asyncio.to_thread(_reserve_shared, LLM_RPS, blocking)
            if wait is None:
                return False
            if wait > 0:
                await asyncio.sleep(wait)
        return True


PACER = Pacer(LLM_RPS)


def wait() -> None:
    """Call before every direct google-genai request (LangChain Gemini models pace each HTTP attempt through
    llm._pace_request; other providers use PACER as LangChain's rate_limiter)."""
    PACER.acquire()


def batch_mode() -> None:
    PACER.set_rate(BATCH_RPS)
    log.info("batch mode: model calls paced at %s/s", BATCH_RPS)
    print(f"batch mode: model calls limited to {BATCH_RPS}/s")
