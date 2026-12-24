"""Read PDFs in a helper process, so the app doesn't keep the PDF library and what it leaves behind.

PyMuPDF, its table model and one paper leave ~170 MB in the process that read them, and a large paper needs several
hundred MB while it is read. The app only needs the text. A helper does the reading, answers further calls for
IDLE_SECONDS, then exits and all of it goes back to the system. A PDF that crashes the library ends the helper, not
the app. Off by default: ingest and the agent workers end after their work anyway. The UI calls use().

The helper makes no model calls: when a page needs a caption it asks the app, whose vision.caption() does it with the
usual cache and pacing. Messages are JSON + raw bytes, never pickle: a PDF is untrusted input."""
import contextlib
import functools
import json
import os
import signal
import struct
import subprocess
import sys
import threading
from pathlib import Path

IDLE_SECONDS = 120
_on = False
_free: list["_Helper"] = []                  # started helpers that aren't reading anything right now
_lock = threading.Lock()


class HelperDied(RuntimeError):
    """The helper ended in the middle of a call (the PDF library crashed, or the system ran out of memory)."""


def use() -> None:
    """From now on, functions marked @in_helper run in a helper process."""
    global _on
    _on = True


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


def _read(pipe, n: int) -> bytes:
    data = pipe.read(n)
    if len(data) != n:
        raise EOFError
    return data


def _receive(pipe):
    head = _read(pipe, struct.unpack("<Q", _read(pipe, 8))[0])

    def unpack(d):                           # called in the order the objects end, which is the order of the blobs
        if "$path" in d:
            return Path(d["$path"])
        return _read(pipe, d["$bytes"]) if "$bytes" in d else d
    return json.loads(head, object_hook=unpack)


# ---------- the app's side ----------
class _Helper:
    def __init__(self):
        self.proc = subprocess.Popen([sys.executable, "-m", "ml_researcher.pdfworker", str(IDLE_SECONDS)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     cwd=Path(__file__).resolve().parent.parent)
        self.used = False                    # answered a call before

    def close(self) -> None:
        self.proc.kill()
        self.proc.wait()
        for pipe in (self.proc.stdin, self.proc.stdout):
            with contextlib.suppress(OSError):
                pipe.close()

    def call(self, name: str, args: tuple, kwargs: dict, caption):
        """Raises EOFError if the helper was already gone (it had been idle too long): nothing was done yet."""
        heard = False
        try:
            _send(self.proc.stdin, [name, args, kwargs])
            while True:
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
            if self.used and not heard:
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
        with _lock:
            helper = _free.pop() if _free else None
        if helper is None:
            try:
                helper = _Helper()
            except OSError as e:             # e.g. too many processes: read it here instead, as without the helper
                raise _CantStart from e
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
            if keep:
                with _lock:
                    _free.append(helper)
            else:                            # died, or a caption failed half-way through: never reuse it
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
def main() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)         # Ctrl+C in the terminal is for the app; we end with it
    idle = float(sys.argv[1])
    inp, out = sys.stdin.buffer, os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                                        # anything a library prints must not end up in the messages

    def caption(*args, **kwargs):
        _send(out, ["caption", args, kwargs])
        return _receive(inp)
    # stands in for vision.py: it would load LangChain (~60 MB) and could make model calls
    vision = type(sys)("ml_researcher.vision")
    vision.caption, vision.prepare = caption, None
    sys.modules["ml_researcher.vision"] = vision
    from ml_researcher import readers
    while True:
        timer = threading.Timer(idle, os._exit, (0,))
        timer.daemon = True
        timer.start()
        try:
            name, args, kwargs = _receive(inp)
        except EOFError:                                 # the app has closed
            return
        timer.cancel()
        try:
            answer = ["ok", getattr(readers, name)(*args, **kwargs)]
        except EOFError:
            return
        except Exception as e:
            answer = ["error", "ValueError" if isinstance(e, ValueError) else type(e).__name__, str(e)]
        _send(out, answer)


if __name__ == "__main__":
    main()
