"""Read PDFs in a helper process, so the app doesn't keep the PDF library and what it leaves behind.

PyMuPDF, its table model and one paper leave ~170 MB in the process that read them, and a large paper needs several
hundred MB while it is read. The app only needs the text. A helper does the reading, answers further calls for
IDLE_SECONDS, then exits and all of it goes back to the system. A PDF that crashes the library ends the helper, not
the app. Off until use() is called: the UI, the terminal chat, agent jobs and ingest do.

A PDF can also keep the library busy for ever. It holds Python's lock meanwhile, so no code of ours runs in the helper:
the operating system ends it, after PAGE_SECONDS on one page or as soon as the app has ended. And it can make the
library take more and more memory: the app watches that while it waits, and ends the helper above config.PDF_MEMORY_MB.

The helper makes no model calls: when a page needs a caption it asks the app, whose vision.caption() does it with the
usual cache and pacing. Messages are JSON + raw bytes, never pickle: a PDF is untrusted input."""
import atexit
import contextlib
import functools
import json
import os
import re
import select
import signal
import struct
import subprocess
import sys
import threading
from pathlib import Path

from . import config

IDLE_SECONDS = 120
PAGE_SECONDS = 180                           # for one page: each page starts the clock again, so long PDFs finish
_on = _closing = False
_free: list["_Helper"] = []                  # started helpers that aren't reading anything right now
_busy: set["_Helper"] = set()                # and those that are
_lock = threading.Lock()


class HelperDied(RuntimeError):
    """The helper ended in the middle of a call: it was stuck, needed too much memory, or the PDF library crashed."""


def use() -> None:
    """From now on, functions marked @in_helper run in a helper process. Not on Windows: it lacks what ends a helper."""
    global _on
    if sys.platform == "win32":
        return
    if not _on:
        # Exit functions run in reverse order. This import registers the one that waits for the worker threads, so
        # ours must be registered after it.
        import concurrent.futures.thread  # noqa: F401
        getattr(threading, "_register_atexit", atexit.register)(_app_closes)
    _on = True


def _app_closes() -> None:
    """At exit Python first waits for its worker threads, and one of them may be waiting for a stuck helper."""
    global _closing
    with _lock:
        _closing = True
        for helper in _busy:
            helper.proc.kill()


# ---------- messages ----------
def _send(pipe, message) -> None:
    blobs = []

    def pack(o):
        if isinstance(o, Path):
            return {"$path": str(o.absolute())}
        if isinstance(o, bytes | bytearray | memoryview):
            blobs.append(o)
            return {"$bytes": len(o)}
        raise TypeError(f"can't send {type(o).__name__} to or from the PDF helper")
    head = json.dumps(message, default=pack).encode()
    pipe.write(struct.pack("<Q", len(head)) + head)
    for b in blobs:
        pipe.write(b)
    pipe.flush()


MAX_IPC_HEADER_BYTES = 16 * 1024 * 1024      # 16 MiB JSON metadata cap
MAX_IPC_BLOB_BYTES = 64 * 1024 * 1024        # 64 MiB binary blob cap


def _read(pipe, n: int) -> bytes:
    if not isinstance(n, int) or n < 0 or n > MAX_IPC_BLOB_BYTES:
        raise EOFError
    data = pipe.read(n)
    if len(data) != n:
        raise EOFError
    return data


def _receive(pipe):
    head_len = struct.unpack("<Q", _read(pipe, 8))[0]
    if head_len > MAX_IPC_HEADER_BYTES:
        raise EOFError
    head = _read(pipe, head_len)

    def unpack(d):                           # called in the order the objects end, which is the order of the blobs
        if "$path" in d:
            return Path(d["$path"])
        return _read(pipe, d["$bytes"]) if "$bytes" in d else d
    return json.loads(head, object_hook=unpack)


# ---------- the app's side ----------
class _Helper:
    def __init__(self):
        theirs, ours = os.pipe()             # nothing is ever written to it; our end closes however the app ends
        self.alive = os.fdopen(ours, "wb", 0)
        child_env = config.minimal_subprocess_env({"ML_RESEARCHER_NO_DOTENV": "1", "LOG_TO_GCP": "false"})
        try:
            self.proc = subprocess.Popen([sys.executable, "-m", "ml_researcher.pdfworker",
                                          str(IDLE_SECONDS), str(PAGE_SECONDS), str(theirs)],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, pass_fds=[theirs],
                                         cwd=Path(__file__).resolve().parent.parent, env=child_env)
        except OSError:
            self.alive.close()
            raise
        finally:
            os.close(theirs)
        self.used = False                    # answered a call before

    def close(self) -> None:
        self.proc.kill()
        self.proc.wait()
        for pipe in (self.proc.stdin, self.proc.stdout, self.alive):
            with contextlib.suppress(OSError):
                pipe.close()

    def _memory_mb(self) -> float:
        """What it really uses, swapped-out parts included. (Not the address space: that is far larger and harmless.)"""
        with contextlib.suppress(OSError):   # it has just ended, or this system has no /proc
            status = Path(f"/proc/{self.proc.pid}/status").read_text()
            return sum(map(int, re.findall(r"^Vm(?:RSS|Swap):\s*(\d+) kB", status, re.M))) / 1024
        return 0

    def _wait(self) -> None:
        """Until it says something or ends, but never let it take more memory than allowed."""
        said = select.poll()
        said.register(self.proc.stdout, select.POLLIN)
        while not said.poll(100):            # ms: a page can add several hundred MB per second
            if 0 < config.PDF_MEMORY_MB < self._memory_mb():
                self.proc.kill()             # it would need as much again: don't try another helper
                raise HelperDied(f"the PDF reader needed over {config.PDF_MEMORY_MB:,} MB of memory for this file "
                                 "(PDF_MEMORY_MB in .env sets this limit)")

    def _exit_code(self) -> int | None:
        with contextlib.suppress(subprocess.TimeoutExpired):
            return self.proc.wait(5)
        return None

    def call(self, name: str, args: tuple, kwargs: dict, caption):
        """Raises EOFError if the helper exited cleanly while idle (exit code 0): nothing was done yet."""
        heard = False
        try:
            _send(self.proc.stdin, [name, args, kwargs])
            while True:
                self._wait()
                kind, *rest = _receive(self.proc.stdout)
                heard = True
                if kind == "caption":
                    try:
                        text = caption(*rest[0], **rest[1])
                    except Exception as e:
                        raise _CaptionFailed(e) from None
                    _send(self.proc.stdin, text)
                elif kind == "ok":
                    self.used = True
                    return rest[0]
                else:
                    error, text = rest           # same name and text; PyMuPDF's own errors are RuntimeErrors too
                    self.used = True
                    raise _Raised((ValueError if error == "ValueError" else type(error, (RuntimeError,), {}))(text))
        except (EOFError, OSError) as e:
            if _closing:
                raise RuntimeError("the app is closing") from e
            code = self._exit_code()
            if code == -signal.SIGALRM:      # it would be again: don't try another helper
                raise HelperDied(f"the PDF reader got stuck on this file (over {PAGE_SECONDS} s on one page)") from e
            if self.used and not heard and code == 0:
                raise EOFError from e
            raise HelperDied("the PDF reader stopped unexpectedly") from e


class _Raised(Exception):
    """Carries an error of the function itself: the helper is fine."""


class _CantStart(Exception):
    pass


class _CaptionFailed(Exception):
    """Carries an error of the app's caption(): the helper is stuck half-way through its page."""


def _call(name: str, args: tuple, kwargs: dict, caption):
    while True:
        dead = []
        with _lock:
            if _closing:
                raise RuntimeError("the app is closing")
            helper = None
            while _free:
                cand = _free.pop()
                if cand.proc.poll() is None:
                    helper = cand
                    break
                dead.append(cand)
            if helper is None:
                try:
                    helper = _Helper()
                except OSError as e:         # e.g. too many processes: read it here instead, as without the helper
                    raise _CantStart from e
            _busy.add(helper)
        for old in dead:
            old.close()
        keep = False
        try:
            result = helper.call(name, args, kwargs, caption)
            keep = True
            return result
        except _Raised as e:
            keep = True
            raise e.args[0] from None
        except _CaptionFailed as e:
            raise e.args[0]                  # noqa: B904 - exactly as if caption() had been called directly
        except EOFError:                     # an idle helper that had just exited: use another one
            continue
        finally:
            with _lock:
                _busy.discard(helper)
                if keep:
                    _free.append(helper)
            if not keep:                     # died, or a caption failed half-way through: never reuse it
                helper.close()


def in_helper(fix=lambda result: result):
    """Run a function of readers.py in the helper once use() was called. fix restores what JSON changes (tuples)."""
    def mark(fn):
        @functools.wraps(fn)
        def run(*args, **kwargs):
            if not _on:
                return fn(*args, **kwargs)
            from . import readers
            try:
                return fix(_call(fn.__name__, args, kwargs, lambda *a, **k: readers.caption(*a, **k)))
            except _CantStart:
                return fn(*args, **kwargs)
        return run
    return mark


# ---------- the helper's side ----------
_page_seconds = 0.0                          # 0 everywhere but in the helper


def working() -> None:
    """Called for every page: the helper now has PAGE_SECONDS for it. Outside the helper this does nothing."""
    if _page_seconds:
        signal.setitimer(signal.ITIMER_REAL, _page_seconds)


def _end_with_app(pipe: int) -> None:
    """The system ends this process when the app's end of the pipe closes, also in the middle of a page."""
    import fcntl  # not at the top: Windows doesn't have it, and the app imports this file too
    with contextlib.suppress(OSError):                   # a system that can't do this: PAGE_SECONDS still ends us
        fcntl.fcntl(pipe, fcntl.F_SETOWN, os.getpid())
        fcntl.fcntl(pipe, fcntl.F_SETFL, os.O_ASYNC)     # = send SIGIO
    closed = select.poll()
    closed.register(pipe, select.POLLHUP)
    if closed.poll(0):                                   # already before that
        os._exit(0)


def _threads_sleep_while_waiting() -> None:
    """PyMuPDF's table model runs one thread per core, and by default they keep the cores busy while they wait for work.
    Several helpers at once (ingest) then slow each other down: three took twice as long. Same threads, same results."""
    with contextlib.suppress(Exception):                 # another version of the libraries: slower, but it works
        import onnxruntime

        class SessionOptions(onnxruntime.SessionOptions):
            def __init__(self):
                super().__init__()
                self.add_session_config_entry("session.intra_op.allow_spinning", "0")
        onnxruntime.SessionOptions = SessionOptions      # PyMuPDF makes its options with this name


def main() -> None:
    global _page_seconds
    ends_us = (signal.SIGALRM, signal.SIGIO)
    for s in ends_us:                                    # by the system itself: a Python function would have to wait
        signal.signal(s, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, ends_us)
    signal.signal(signal.SIGINT, signal.SIG_IGN)         # Ctrl+C in the terminal is for the app; we end with it
    idle, _page_seconds = float(sys.argv[1]), float(sys.argv[2])
    _end_with_app(int(sys.argv[3]))
    working()                                            # loading the libraries must end as well
    inp, out = sys.stdin.buffer, os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                                        # anything a library prints must not end up in the messages
    _threads_sleep_while_waiting()                       # before PyMuPDF is loaded

    def tell(message):
        signal.setitimer(signal.ITIMER_REAL, 0)          # the app may take minutes, e.g. waiting for its model
        _send(out, message)

    def caption(*args, **kwargs):
        tell(["caption", args, kwargs])
        text = _receive(inp)
        working()
        return text
    # stands in for vision.py: it would load LangChain (~60 MB) and could make model calls
    vision = type(sys)("ml_researcher.vision")
    vision.caption, vision.prepare = caption, None
    sys.modules["ml_researcher.vision"] = vision
    from ml_researcher import pdfworker, readers
    pdfworker._page_seconds = _page_seconds              # readers.py calls that copy of this file, not __main__
    while True:
        timer = threading.Timer(idle, os._exit, (0,))
        timer.daemon = True
        timer.start()
        try:
            name, args, kwargs = _receive(inp)
        except EOFError:                                 # the app has closed
            return
        timer.cancel()
        working()
        try:
            answer = ["ok", getattr(readers, name)(*args, **kwargs)]
        except EOFError:
            return
        except Exception as e:
            answer = ["error", "ValueError" if isinstance(e, ValueError) else type(e).__name__, str(e)]
        tell(answer)


if __name__ == "__main__":
    main()
