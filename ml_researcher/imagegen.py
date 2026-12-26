"""Explicit-only AI illustrations via Gemini on Vertex AI (`/imagine <description>`).

Security & cost invariants:
  - Off by default (`IMAGE_GEN=false`); requires an explicit non-empty `IMAGE_MODEL` too.
  - Triggered ONLY by a literal `/imagine <description>` typed by the user (never by the router, model,
    tools, agents, Nightly Lab, Nightly Digest, or evals).
  - Text-to-image only: sends solely the user's description capped at `IMAGE_MAX_PROMPT_CHARS` (never
    attachments, notes, conversation history, memory, or tool output).
  - Uses `llm.genai_client(retry_attempts=1)` so every Google HTTP request goes through the shared
    `_pace_request` httpx hook; at most 1 retry, only on HTTP 429/503 after a 10 s wait.
  - Cross-process daily cap at `~/.ml_researcher/imagegen_usage.json` protected by an OS file lock,
    reserved BEFORE the call and refunded only if the request never left the machine.
  - Returned bytes are treated as untrusted: strictly 1 inline image with MIME image/png|jpeg|webp,
    <= 15 MB, <= 4096x4096 px, decompression-bomb guarded, decoded with Pillow (`load()`) and freshly
    re-encoded as a clean PNG (stripping metadata and trailing junk) into `~/.ml_researcher/generated/`.
  - Paths read back from SQLite are validated with `_in_generated()` (no symlinks, no `..`, regular PNG
    directly inside `GENERATED_DIR`). Captions have all URLs stripped (`guards.filter_urls(..., [])`).
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import logging
import os
import re
import threading
import time
import warnings
from collections.abc import Callable
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from PIL import Image

from . import config, guards

try:                                       # POSIX file locks; native Windows Python has no fcntl
    import fcntl
except ImportError:                        # pragma: no cover - not on Linux/WSL/macOS
    fcntl = None

log = logging.getLogger("ml_researcher.imagegen")

IMAGINE_CMD = re.compile(r"^\s*/imagine(?:\s+|$)", re.IGNORECASE)
GENERATED_DIR = config.DATA_DIR / "generated"
USAGE_FILE = config.DATA_DIR / "imagegen_usage.json"
GENERATED_CAPTION = "AI-generated illustration — may be inaccurate; not a source"

ALLOWED_MIMES = frozenset({"image/png", "image/jpeg", "image/webp"})
ALLOWED_FORMATS = frozenset({"PNG", "JPEG", "WEBP"})
MAX_IMAGE_BYTES = 15 * 1024 * 1024         # 15 MB
MAX_IMAGE_SIDE = 4096                      # 4096 x 4096 px max
MAX_IMAGE_PIXELS = MAX_IMAGE_SIDE * MAX_IMAGE_SIDE
MAX_CAPTION_CHARS = 300
RETRY_WAIT_S = 10.0                        # single retry after 10 s on 429/503 only

_CTRL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_BLOCKED_FINISH_REASONS = frozenset({
    "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII",
    "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION",
})
DECLINED_MSG = "The image model declined this request"
NO_IMAGE_MSG = "No image was returned. Try a shorter, purely visual description."
IMAGE_SYSTEM_INSTRUCTION = (
    "You are a technical illustrator for a machine learning study assistant. "
    "Always generate exactly one clear, well-labeled diagram or visual illustration "
    "depicting the user's description. Never reply with text alone."
)

_usage_lock = threading.Lock()
_pil_lock = threading.Lock()
_client_lock = threading.Lock()
_client = None


class ImageGenError(Exception):
    """User-facing refusal or failure during `/imagine` generation. The message is shown in the chat;
    `log_fields` holds diagnostics (API error, finish reason) that go to the app log only."""

    def __init__(self, message: str, **log_fields):
        super().__init__(message)
        self.log_fields = log_fields


class ImageGenCancelled(Exception):
    """Raised when the user clicks Stop during `/imagine` generation."""


def parse_imagine(message: str) -> str | None:
    """Return the description after a leading `/imagine` command typed by the user, or None if absent or empty.
    Only matches at the start of the message so questions mentioning '/imagine' never trigger a paid request."""
    text = message or ""
    m = IMAGINE_CMD.match(text)
    if not m:
        return None
    desc = re.sub(r"\s+", " ", text[m.end():]).strip()
    return desc or None


def _today_key() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def _update_usage_locked(f, updater):
    """Read, update, and rewrite usage JSON while `f` holds an exclusive lock."""
    f.seek(0)
    raw = f.read().strip()
    data = {}
    if raw:
        with contextlib.suppress(json.JSONDecodeError, ValueError):
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                data = {str(k): int(v) for k, v in parsed.items()
                        if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and v >= 0}
    res = updater(data)
    # Keep at most the most recent 30 date entries so the file stays tiny
    if len(data) > 30:
        for old_k in sorted(data)[:-30]:
            del data[old_k]
    f.seek(0)
    f.truncate()
    f.write(json.dumps(data, sort_keys=True))
    f.flush()
    with contextlib.suppress(OSError):
        os.fsync(f.fileno())
    return res


def _reserve_daily_slot(day: str, cap: int) -> tuple[bool, int]:
    """Atomically reserve one daily slot across threads and processes before the API call.
    Returns (reserved, count_after_or_current)."""
    config.private_dir(USAGE_FILE.parent)
    with _usage_lock, open(USAGE_FILE, "a+", encoding="utf-8") as f:
        if fcntl is not None:
            fcntl.flock(f, fcntl.LOCK_EX)
        try:
            def _try_reserve(data: dict) -> tuple[bool, int]:
                used = data.get(day, 0)
                if used >= cap:
                    return False, used
                data[day] = used + 1
                return True, used + 1
            return _update_usage_locked(f, _try_reserve)
        finally:
            if fcntl is not None:
                fcntl.flock(f, fcntl.LOCK_UN)


def _release_daily_slot(day: str) -> None:
    """Refund a reserved slot ONLY when a request never left the machine."""
    if not USAGE_FILE.exists():
        return
    with _usage_lock, open(USAGE_FILE, "a+", encoding="utf-8") as f:
        if fcntl is not None:
            fcntl.flock(f, fcntl.LOCK_EX)
        try:
            def _dec(data: dict) -> None:
                if data.get(day, 0) > 0:
                    data[day] -= 1
            _update_usage_locked(f, _dec)
        finally:
            if fcntl is not None:
                fcntl.flock(f, fcntl.LOCK_UN)


def _get_client():
    """Shared Vertex AI google-genai Client wired with `llm._pace_request`, dedicated `IMAGE_TIMEOUT`,
    and `retry_attempts=1`."""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                from . import llm
                _client = llm.genai_client(timeout=config.IMAGE_TIMEOUT, retry_attempts=1)
    return _client


def _retryable_status(exc: Exception) -> int | None:
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and val in (429, 503):
            return val
    return None


def _safe_api_error_message(exc: Exception) -> str:
    """Map provider exceptions to static user-facing messages with zero raw Google error text or project IDs."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(code, int):
        by_code = {
            400: "The image model rejected the request (HTTP 400).",
            403: "Permission denied for the image model (HTTP 403). Check Vertex AI billing and permissions.",
            404: "Configured IMAGE_MODEL was not found on Vertex AI (HTTP 404). Check IMAGE_MODEL and location.",
            429: "The image model is busy (HTTP 429). Please try again in a minute.",
            503: "The image service is temporarily unavailable (HTTP 503). Please try again shortly.",
            504: "Image generation timed out on the server (HTTP 504). Please try again.",
        }
        return by_code.get(code, f"Image generation failed (HTTP {code}).")
    if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():
        return "Image generation timed out. Please try again."
    return "Image generation failed. Check the app log for details."


def _error_log_fields(exc: Exception, prompt_text: str) -> dict:
    """What really went wrong, for the local app log only. The prompt is cut out when LOG_PROMPTS is off, since
    providers can echo it."""
    text = str(exc)
    if prompt_text and not config.LOG_PROMPTS:
        text = text.replace(prompt_text, "[prompt]")
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return {"error_type": type(exc).__name__, "http_status": code if isinstance(code, int) else None,
            "error": re.sub(r"\s+", " ", _CTRL_CHARS.sub("", text)).strip()[:300]}


def _sleep_cancelable(seconds: float, should_stop: Callable[[], bool] | None) -> None:
    deadline = time.monotonic() + max(0.0, seconds)
    while True:
        if should_stop and should_stop():
            raise ImageGenCancelled()
        rem = deadline - time.monotonic()
        if rem <= 0:
            return
        time.sleep(min(0.2, rem))


def _call_generate_cancelable(client, model_id: str, prompt_text: str, gen_cfg,
                              should_stop: Callable[[], bool] | None):
    """Run one `generate_content` call while polling `should_stop()` so Stop interrupts promptly."""
    if should_stop is None:
        return client.models.generate_content(model=model_id, contents=[prompt_text], config=gen_cfg)
    result: dict = {}
    done = threading.Event()

    def _worker():
        try:
            result["resp"] = client.models.generate_content(
                model=model_id, contents=[prompt_text], config=gen_cfg
            )
        except BaseException as exc:
            result["err"] = exc
        finally:
            done.set()

    threading.Thread(target=_worker, daemon=True).start()
    while not done.wait(0.2):
        if should_stop():
            raise ImageGenCancelled()
    if should_stop():
        raise ImageGenCancelled()
    if "err" in result:
        raise result["err"]
    return result["resp"]


def _finish_reason_name(cand) -> str:
    fr = getattr(cand, "finish_reason", None)
    if fr is None:
        return ""
    name = getattr(fr, "name", None) or str(fr)
    return name.rsplit(".", 1)[-1].upper()


def _sanitize_caption(parts: list[str]) -> str:
    raw = " ".join(p.strip() for p in parts if isinstance(p, str) and p.strip())
    raw = _CTRL_CHARS.sub("", raw)
    raw = re.sub(r"\s+", " ", raw).strip()[:MAX_CAPTION_CHARS]
    if not raw:
        return ""
    cleaned, _ = guards.filter_urls(raw, [])   # empty allow-list: zero links ever
    return cleaned.strip()[:MAX_CAPTION_CHARS]


def _extract_response(resp) -> tuple[bytes, str, str]:
    """Validate response structure: strictly ONE inline image with allowed MIME, plus optional caption text."""
    candidates = getattr(resp, "candidates", None) or []
    if not candidates:                         # a blocked prompt has no candidates, only prompt_feedback
        block = getattr(getattr(resp, "prompt_feedback", None), "block_reason", None)
        if block:
            raise ImageGenError(DECLINED_MSG, block_reason=str(getattr(block, "name", None) or block))
        raise ImageGenError(NO_IMAGE_MSG, finish_reason="NO_CANDIDATES")
    cand = candidates[0]
    fr = _finish_reason_name(cand)
    if fr in _BLOCKED_FINISH_REASONS:
        raise ImageGenError(DECLINED_MSG, finish_reason=fr)
    content = getattr(cand, "content", None)
    parts = getattr(content, "parts", None) or []
    images: list[tuple[bytes, str]] = []
    texts: list[str] = []
    for part in parts:
        if getattr(part, "thought", False):        # skip reasoning text and intermediate thought draft images
            continue
        inline = getattr(part, "inline_data", None)
        if inline is not None and getattr(inline, "data", None) is not None:
            mime = str(getattr(inline, "mime_type", "") or "").split(";")[0].strip().lower()
            raw = inline.data
            if isinstance(raw, str):
                try:
                    raw = base64.b64decode(raw, validate=True)
                except Exception:
                    raise ImageGenError("The image model returned invalid image data") from None
            elif isinstance(raw, bytearray):
                raw = bytes(raw)
            if not isinstance(raw, bytes):
                raise ImageGenError("The image model returned invalid image data")
            images.append((raw, mime))
        elif getattr(part, "text", None):
            texts.append(str(part.text))

    if len(images) == 0:                       # not a safety block: usually the model answered in text
        raise ImageGenError(NO_IMAGE_MSG, finish_reason=fr or "UNKNOWN", text_chars=sum(map(len, texts)))
    if len(images) > 1:
        raise ImageGenError("The image model returned multiple images; refused")

    raw_bytes, mime = images[0]
    if mime not in ALLOWED_MIMES:
        raise ImageGenError(f"Unsupported image type ({mime or 'unknown'}); refused")
    return raw_bytes, mime, _sanitize_caption(texts)


def _validate_and_reencode_png(raw_bytes: bytes, mime: str) -> tuple[bytes, int, int]:
    """Validate untrusted image bytes (<= 15 MB, <= 4096x4096 px, bomb-safe Pillow decode) and re-encode
    as a fresh PNG with no metadata chunks or trailing bytes. Returns (png_bytes, width, height)."""
    if not raw_bytes:
        raise ImageGenError("The image model returned empty image data")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise ImageGenError("Generated image exceeded 15 MB limit; refused")
    if mime not in ALLOWED_MIMES:
        raise ImageGenError(f"Unsupported image type ({mime or 'unknown'}); refused")

    with _pil_lock:
        prev_max = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    fmt = (im.format or "").upper()
                    if fmt not in ALLOWED_FORMATS:
                        raise ImageGenError("Generated file is not a supported image; refused")
                    w, h = im.size
                    if w <= 0 or h <= 0 or w > MAX_IMAGE_SIDE or h > MAX_IMAGE_SIDE or (w * h) > MAX_IMAGE_PIXELS:
                        raise ImageGenError(
                            f"Generated image dimensions ({w}x{h}) exceed {MAX_IMAGE_SIDE}x{MAX_IMAGE_SIDE}; refused"
                        )
                    im.load()                      # force full decode (catches bombs & corrupt payloads)
                    has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
                    clean = im.convert("RGBA" if has_alpha else "RGB")
                    buf = io.BytesIO()
                    clean.save(buf, format="PNG")  # fresh PNG: strips EXIF/tEXt/ICC and any trailing bytes
                    png_bytes = buf.getvalue()
        except ImageGenError:
            raise
        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            raise ImageGenError("Generated image rejected by decompression-bomb guard") from None
        except Exception:
            raise ImageGenError("Generated bytes could not be decoded as a valid image") from None
        finally:
            Image.MAX_IMAGE_PIXELS = prev_max

    if len(png_bytes) > MAX_IMAGE_BYTES:
        raise ImageGenError("Re-encoded PNG exceeded 15 MB limit; refused")
    return png_bytes, w, h


def _save_png(png_bytes: bytes) -> Path:
    folder = config.private_dir(GENERATED_DIR)
    name = f"{hashlib.sha256(png_bytes).hexdigest()[:24]}.png"
    path = folder / name
    if not path.exists():
        path.write_bytes(png_bytes)
        with contextlib.suppress(OSError):
            path.chmod(0o600)
    return path


@lru_cache(maxsize=16)
def _as_jpeg(path: str, mtime_ns: int) -> bytes | None:
    with Image.open(path) as im:
        if im.format in ("JPEG", "GIF") or im.mode in ("RGBA", "LA", "P") or im.width > 1460:
            return None                          # st.image sends these as they are, or resizes them itself
        out = io.BytesIO()
        im.save(out, format="JPEG", quality=90)
    return out.getvalue()


def for_display(path: str) -> bytes | str:
    """What to give st.image. It turns an opaque PNG into a JPEG on every redraw (~60 ms each); this does the same
    conversion once per picture. Falls back to the path, i.e. to what st.image does by itself."""
    try:
        return _as_jpeg(path, Path(path).stat().st_mtime_ns) or path
    except Exception:
        return path


def _in_generated(path: str | Path) -> Path | None:
    """Resolved regular PNG file directly inside GENERATED_DIR, or None.
    Never trusts paths read back from the database: blocks `..`, symlinks, and outside paths."""
    if not path:
        return None
    try:
        raw = Path(path)
        if ".." in raw.parts or raw.is_symlink():
            return None
        root = GENERATED_DIR.resolve()
        resolved = raw.resolve()
        if resolved.parent != root or resolved.is_symlink() or not resolved.is_file():
            return None
        if resolved.suffix.lower() != ".png":
            return None
        return resolved
    except (OSError, ValueError):
        return None


def delete_generated(paths) -> int:
    """Delete generated illustrations that pass `_in_generated()`. Returns count deleted."""
    gone = 0
    for path in paths:
        if (p := _in_generated(path)) is None:
            continue
        p.unlink(missing_ok=True)
        gone += 1
    return gone


def all_generated() -> list[Path]:
    """Regular PNG files directly inside GENERATED_DIR (symlinks ignored)."""
    if not GENERATED_DIR.exists():
        return []
    return sorted(p for p in GENERATED_DIR.glob("*.png") if not p.is_symlink() and p.is_file())


def _log_event(
    event: str,
    level: int,
    msg: str,
    prompt_text: str,
    request_id: str | None = None,
    thread_id: str | None = None,
    **fields,
) -> None:
    payload = {"event": event, **fields}
    if request_id:
        payload["request_id"] = request_id
    if thread_id:
        payload["thread_id"] = thread_id
    if config.LOG_PROMPTS and prompt_text:
        payload["prompt"] = prompt_text[:500]
    log.log(level, msg, extra={"json_fields": payload})


def generate(
    description: str,
    *,
    should_stop: Callable[[], bool] | None = None,
    request_id: str | None = None,
    thread_id: str | None = None,
) -> dict:
    """Generate ONE illustration from a text description.
    Returns {'path', 'caption', 'model', 'ms'} or raises ImageGenError / ImageGenCancelled."""
    if should_stop and should_stop():
        raise ImageGenCancelled()
    desc = re.sub(r"\s+", " ", (description or "")).strip()
    if not config.IMAGE_GEN:
        raise ImageGenError("AI illustrations are off (set IMAGE_GEN=true and IMAGE_MODEL in .env to enable).")
    model_id = (config.IMAGE_MODEL or "").strip()
    if not model_id:
        raise ImageGenError(
            "IMAGE_MODEL is not set. Add IMAGE_MODEL=gemini-3.1-flash-image to .env and restart."
        )
    if not desc:
        raise ImageGenError("Provide a short description after /imagine.")

    prompt_text = desc[:config.IMAGE_MAX_PROMPT_CHARS]
    cap = min(max(int(config.IMAGE_DAILY_CAP), 1), 50)
    day = _today_key()

    if should_stop and should_stop():
        raise ImageGenCancelled()

    reserved, used = _reserve_daily_slot(day, cap)
    if not reserved:
        _log_event(
            "image_cap_reached", logging.WARNING,
            f"image daily cap reached ({used}/{cap})",
            prompt_text, request_id=request_id, thread_id=thread_id,
            model=model_id, cap=cap, used=used, date=day,
        )
        raise ImageGenError(f"Daily image limit ({cap}) reached; it resets at midnight")

    t0 = time.monotonic()
    request_sent = False
    try:
        from google.genai import types as genai_types
        if should_stop and should_stop():
            raise ImageGenCancelled()
        client = _get_client()
        gen_cfg = genai_types.GenerateContentConfig(
            system_instruction=IMAGE_SYSTEM_INSTRUCTION,
            response_modalities=["IMAGE"],
            candidate_count=1,
        )
        resp = None
        for attempt in range(2):                     # initial call + at most 1 retry on 429/503 after 10 s
            if should_stop and should_stop():
                raise ImageGenCancelled()
            request_sent = True
            try:
                resp = _call_generate_cancelable(client, model_id, prompt_text, gen_cfg, should_stop)
                break
            except ImageGenCancelled:
                raise
            except Exception as e:
                status = _retryable_status(e)
                if attempt == 0 and status is not None:
                    log.warning("image model returned HTTP %s; retrying once in %.0f s", status, RETRY_WAIT_S)
                    _sleep_cancelable(RETRY_WAIT_S, should_stop)
                    continue
                raise ImageGenError(_safe_api_error_message(e), **_error_log_fields(e, prompt_text)) from None

        raw_bytes, mime, caption = _extract_response(resp)
        png_bytes, width, height = _validate_and_reencode_png(raw_bytes, mime)
        out_path = _save_png(png_bytes)
        elapsed_ms = round((time.monotonic() - t0) * 1000)
        _log_event(
            "image_generated", logging.INFO,
            f"image generated ({model_id}, {width}x{height}, {len(png_bytes)} bytes, {elapsed_ms} ms)",
            prompt_text, request_id=request_id, thread_id=thread_id,
            model=model_id, ms=elapsed_ms, bytes=len(png_bytes), width=width, height=height,
        )
        return {
            "path": str(out_path),
            "caption": caption,
            "model": model_id,
            "ms": elapsed_ms,
        }
    except ImageGenCancelled:
        if not request_sent:
            _release_daily_slot(day)
        elapsed_ms = round((time.monotonic() - t0) * 1000)
        _log_event(
            "image_refused", logging.INFO,
            "image generation cancelled by user",
            prompt_text, request_id=request_id, thread_id=thread_id,
            model=model_id, ms=elapsed_ms, reason="cancelled",
        )
        raise
    except ImageGenError as e:
        if not request_sent:
            _release_daily_slot(day)
        elapsed_ms = round((time.monotonic() - t0) * 1000)
        _log_event(
            "image_refused", logging.WARNING,
            f"image refused: {e}",
            prompt_text, request_id=request_id, thread_id=thread_id,
            model=model_id, ms=elapsed_ms, reason=str(e)[:200], **e.log_fields,
        )
        raise
    except Exception as e:
        if not request_sent:
            _release_daily_slot(day)
        elapsed_ms = round((time.monotonic() - t0) * 1000)
        _log_event(
            "image_refused", logging.ERROR,
            f"image generation setup failed: {type(e).__name__}",
            prompt_text, request_id=request_id, thread_id=thread_id,
            model=model_id, ms=elapsed_ms, reason=type(e).__name__, **_error_log_fields(e, prompt_text),
        )
        raise ImageGenError("Image generation is unavailable. Check your Vertex AI configuration and logs.") from None
